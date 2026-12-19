//! Single-writer daemon store (`StoreWriter: !Clone`), durable worker/attempt leases,
//! restart reconciliation blocking GC, and unified disk budget across
//! `Model | Partial | Staging | Derived` (`tfs-315`, `tfs-316`).
//!
//! Architecture contract:
//! - Only ONE daemon (`Engine` / `Calcifer`) opens [`StoreWriter`] on a store root by acquiring
//!   an exclusive non-blocking OS lock on `<root>/writer.lock`.
//! - Worker processes open the store strictly read-only via [`cozytensors::ReadOnlyStore`] and
//!   stream weights via [`cozytensors::DirectReader`] (zero writes, zero GC from workers).
//! - Live worker/attempt leases persist durably under `<root>/leases/<lease_id>.json`.
//! - On writer startup/restart, [`StoreWriter`] enters [`WriterState::Reconciling`]: GC and
//!   orphan-staging sweeps are **strictly blocked** until live workers and attempts re-register
//!   their leases and [`StoreWriter::complete_reconciliation`] transitions to [`WriterState::Active`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use cozytensors::format::{is_digest, segment, Header, ObjectRef};
use cozytensors::{ExecLayout, ReadOnlyStore};
use serde::{Deserialize, Serialize};

use super::retention::list;
use super::{fail, invalid, sync_dir, Error, Result, Store, GRACE};

/// Subdirectory storing durable JSON lease records across daemon restarts.
pub(crate) const LEASES_DIR: &str = "leases";
/// Subdirectory storing daemon-managed staging artifacts accounted in the unified disk budget.
const STAGING_DIR: &str = "staging";
/// Subdirectory storing store-local derived artifacts accounted in the unified disk budget.
const DERIVED_DIR: &str = "derived";
/// Exclusive daemon lock file preventing split-brain concurrent writers.
const WRITER_LOCK_FILE: &str = "writer.lock";

/// Lifecycle state of [`StoreWriter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriterState {
    /// Writer just started/restarted and is reconciling live worker incarnations & attempts.
    /// GC and orphan-staging reclamation are strictly blocked in this state (`tfs-316`).
    Reconciling,
    /// Reconciliation completed; GC may reclaim unleased orphans, staging, partials, derived
    /// data, and unleased model chunks under disk pressure while preserving all leased roots.
    Active,
}

/// Categories accounted under [`StoreWriter`]'s single unified disk budget (`tfs-315`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DiskBudgetCategory {
    Model,
    Partial,
    Staging,
    Derived,
}

/// Unified disk usage snapshot across all four store categories.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiskBudgetSnapshot {
    pub limit_bytes: u64,
    pub model_bytes: u64,
    pub partial_bytes: u64,
    pub staging_bytes: u64,
    pub derived_bytes: u64,
}

impl DiskBudgetSnapshot {
    /// Total bytes accounted across `Model | Partial | Staging | Derived`.
    pub const fn total_bytes(self) -> u64 {
        self.model_bytes
            .saturating_add(self.partial_bytes)
            .saturating_add(self.staging_bytes)
            .saturating_add(self.derived_bytes)
    }

    /// Remaining bytes available under `limit_bytes`.
    pub const fn available_bytes(self) -> u64 {
        self.limit_bytes.saturating_sub(self.total_bytes())
    }

    /// Bytes currently exceeding `limit_bytes` (0 when within budget).
    pub const fn over_budget_bytes(self) -> u64 {
        self.total_bytes().saturating_sub(self.limit_bytes)
    }
}

/// Validated lease identifier (`<lease_id>` file stem under `<root>/leases/`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LeaseId(String);

impl LeaseId {
    /// Construct a validated [`LeaseId`] (single path segment, ASCII `[A-Za-z0-9._-]`).
    pub fn new(raw: impl Into<String>) -> Result<Self> {
        let s = raw.into();
        let valid = !s.is_empty()
            && s.len() <= 128
            && segment(&s)
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
        if !valid {
            return Err(Error::Invalid {
                path: PathBuf::from(LEASES_DIR),
                why: format!("invalid lease_id {s:?}"),
            });
        }
        Ok(Self(s))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Durable lease record persisted under `<root>/leases/<lease_id>.json` (`tfs-316`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerLeaseRecord {
    /// Unique stable lease identifier.
    pub lease_id: LeaseId,
    /// Permanent worker process incarnation identifier (changes on worker restart).
    pub worker_incarnation: String,
    /// Active execution attempt identifier.
    pub attempt_id: String,
    /// Individual chunk/object SHA-256 digests pinned by this worker/attempt.
    #[serde(default)]
    pub content_shas: BTreeSet<String>,
    /// Model checkpoint/header/tree SHA-256 digests whose full closures are pinned.
    #[serde(default)]
    pub model_ids: BTreeSet<String>,
    /// Active daemon-managed staging artifact IDs owned by this attempt.
    #[serde(default)]
    pub staging_ids: BTreeSet<String>,
    /// Active resumable transfer (`tmp/partial-<sha256>`) digests owned by this attempt.
    #[serde(default)]
    pub partial_shas: BTreeSet<String>,
}

impl WorkerLeaseRecord {
    /// Validate all digests and staging identifiers in this lease record.
    pub fn validate(&self) -> Result<()> {
        let _ = LeaseId::new(self.lease_id.as_str())?;
        if self.worker_incarnation.trim().is_empty() {
            return Err(invalid(LEASES_DIR, "worker_incarnation must be non-empty"));
        }
        if self.attempt_id.trim().is_empty() {
            return Err(invalid(LEASES_DIR, "attempt_id must be non-empty"));
        }
        for sha in &self.content_shas {
            if !is_digest(sha) {
                return Err(invalid(
                    LEASES_DIR,
                    format!("lease content_sha {sha:?} is not 64 lowercase hex digits"),
                ));
            }
        }
        for sha in &self.model_ids {
            if !is_digest(sha) {
                return Err(invalid(
                    LEASES_DIR,
                    format!("lease model_id {sha:?} is not 64 lowercase hex digits"),
                ));
            }
        }
        for sha in &self.partial_shas {
            if !is_digest(sha) {
                return Err(invalid(
                    LEASES_DIR,
                    format!("lease partial_sha {sha:?} is not 64 lowercase hex digits"),
                ));
            }
        }
        for sid in &self.staging_ids {
            if !segment(sid) {
                return Err(invalid(
                    STAGING_DIR,
                    format!("lease staging_id {sid:?} is not a valid path segment"),
                ));
            }
        }
        Ok(())
    }
}

/// Outcome of transitioning [`StoreWriter`] from [`WriterState::Reconciling`] to [`WriterState::Active`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReconciliationSummary {
    /// Number of live worker/attempt leases confirmed during reconciliation.
    pub reconciled_leases: usize,
    /// Number of stale pre-restart lease records retired because their owners did not report in.
    pub expired_prior_leases: usize,
}

/// Outcome of a [`StoreWriter::gc`] pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GcReport {
    pub state: WriterState,
    /// `true` when GC was refused because [`StoreWriter`] is still in [`WriterState::Reconciling`].
    pub blocked_reconciling: bool,
    pub evicted_staging: Vec<String>,
    pub evicted_derived: Vec<String>,
    pub evicted_partials: Vec<String>,
    pub evicted_blobs: Vec<String>,
    pub evicted_temps: Vec<String>,
    pub reclaimed_bytes: u64,
    pub retained_leased_blobs: usize,
}

impl GcReport {
    fn blocked() -> Self {
        Self {
            state: WriterState::Reconciling,
            blocked_reconciling: true,
            evicted_staging: Vec::new(),
            evicted_derived: Vec::new(),
            evicted_partials: Vec::new(),
            evicted_blobs: Vec::new(),
            evicted_temps: Vec::new(),
            reclaimed_bytes: 0,
            retained_leased_blobs: 0,
        }
    }
}

/// Exclusive single-writer daemon store handle (`!Clone`, `tfs-315` + `tfs-316`).
///
/// Acquires `<root>/writer.lock` exclusively on [`StoreWriter::open`] and starts in
/// [`WriterState::Reconciling`] so GC cannot evict weights still streamed by permanent GPU
/// workers until reconciliation completes.
#[derive(Debug)]
pub struct StoreWriter {
    store: Store,
    /// Exclusive OS file lock held for the lifetime of this daemon writer (`!Clone`).
    _writer_lock: File,
    limit_bytes: u64,
    /// Grace window protecting freshly admitted unleased blobs and in-flight atomic temp writes
    /// before GC may sweep them (defaults to [`GRACE`], matching `Store::collect`).
    grace: Duration,
    state: WriterState,
    /// Persisted leases loaded from `<root>/leases/` on startup/restart before reconciliation.
    prior_leases: BTreeMap<LeaseId, WorkerLeaseRecord>,
    /// Confirmed live leases (reconciled during startup or registered after becoming `Active`).
    active_leases: BTreeMap<LeaseId, WorkerLeaseRecord>,
}

impl StoreWriter {
    /// Open the exclusive single-writer daemon store at `root` under unified disk `limit_bytes`.
    ///
    /// - Fails loudly with `WouldBlock` (`Code::STORE_BUSY`) if another [`StoreWriter`] already
    ///   holds `<root>/writer.lock`.
    /// - Loads all durable lease files from `<root>/leases/`.
    /// - Enters [`WriterState::Reconciling`] (blocking GC until [`Self::complete_reconciliation`]).
    pub fn open(root: impl Into<PathBuf>, limit_bytes: u64) -> Result<Self> {
        let store = Store::open(root)?;
        let root_path = store.root().to_path_buf();

        for sub in [LEASES_DIR, STAGING_DIR, DERIVED_DIR] {
            let dir = root_path.join(sub);
            fs::create_dir_all(&dir).map_err(fail("create", &dir))?;
        }

        let lock_path = root_path.join(WRITER_LOCK_FILE);
        let lock_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(fail("open", &lock_path))?;
        match lock_file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                return Err(fail("lock", &lock_path)(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "another StoreWriter daemon already holds the exclusive store lock",
                )));
            }
            Err(TryLockError::Error(err)) => return Err(fail("lock", &lock_path)(err)),
        }

        let prior_leases = load_durable_leases(&root_path)?;

        Ok(Self {
            store,
            _writer_lock: lock_file,
            limit_bytes,
            grace: GRACE,
            state: WriterState::Reconciling,
            prior_leases,
            active_leases: BTreeMap::new(),
        })
    }

    /// Current writer lifecycle state ([`WriterState::Reconciling`] or [`WriterState::Active`]).
    pub fn state(&self) -> WriterState {
        self.state
    }

    /// Underlying CAS [`Store`] handle.
    pub fn store(&self) -> &Store {
        &self.store
    }

    /// Open a strictly read-only [`ReadOnlyStore`] handle for concurrent worker readers.
    pub fn read_only_store(&self) -> cozytensors::store::Result<ReadOnlyStore> {
        ReadOnlyStore::open(self.store.root())
    }

    /// Unified disk budget limit across `Model | Partial | Staging | Derived`.
    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    /// Update the unified disk budget limit.
    pub fn set_limit_bytes(&mut self, limit_bytes: u64) {
        self.limit_bytes = limit_bytes;
    }

    /// Grace window protecting newly admitted unleased blobs and in-flight temp files from GC.
    pub fn grace(&self) -> Duration {
        self.grace
    }

    /// Override the GC grace window (defaults to [`GRACE`] = 1 hour).
    pub fn set_grace(&mut self, grace: Duration) {
        self.grace = grace;
    }

    /// Scan live disk usage across all four unified budget categories.
    pub fn budget_snapshot(&self) -> Result<DiskBudgetSnapshot> {
        let root = self.store.root();
        let model_bytes = self
            .store
            .objects()?
            .values()
            .map(|(len, _)| *len)
            .sum::<u64>();
        let partial_bytes = sum_dir_files(&root.join("tmp"), |name| name.starts_with("partial-"))?;
        let staging_bytes = sum_dir_files(&root.join(STAGING_DIR), |_| true)?;
        let derived_bytes = sum_dir_files(&root.join(DERIVED_DIR), |_| true)?;
        Ok(DiskBudgetSnapshot {
            limit_bytes: self.limit_bytes,
            model_bytes,
            partial_bytes,
            staging_bytes,
            derived_bytes,
        })
    }

    /// Admit raw verified bytes into the CAS blob store under the daemon's ownership.
    pub fn put_blob(&mut self, bytes: &[u8]) -> Result<ObjectRef> {
        self.store.put_bytes(bytes)
    }

    /// Publish a `cozytensors/1` [`Header`] into the CAS store, strictly enforcing
    /// [`ExecLayout::validate_header`] BEFORE writing any bytes (`tfs-315`, `tfs-316`).
    ///
    /// Loudly refuses non-canonical encodings such as ComfyUI NVFP4
    /// (`nibble_order="high_first"`, `scale_layout="cublas_128x4"`) or reciprocal NVFP4
    /// (`global_scale="divide"`), as well as malformed GGML descriptors.
    pub fn publish_header(&mut self, header: &Header) -> Result<ObjectRef> {
        ExecLayout::validate_header(header)?;
        let bytes = header.to_cbor()?;
        self.store.put_bytes(&bytes)
    }

    /// Write a daemon-managed staging file under `<root>/staging/<staging_id>`.
    pub fn create_staging(&mut self, staging_id: &str, bytes: &[u8]) -> Result<PathBuf> {
        if !segment(staging_id) {
            return Err(invalid(
                STAGING_DIR,
                format!("staging_id {staging_id:?} is not a valid path segment"),
            ));
        }
        let path = self.store.root().join(STAGING_DIR).join(staging_id);
        write_atomic(&path, bytes, self.store.flushes())?;
        Ok(path)
    }

    /// Write a store-local derived artifact under `<root>/derived/<derived_id>`.
    pub fn create_derived(&mut self, derived_id: &str, bytes: &[u8]) -> Result<PathBuf> {
        if !segment(derived_id) {
            return Err(invalid(
                DERIVED_DIR,
                format!("derived_id {derived_id:?} is not a valid path segment"),
            ));
        }
        let path = self.store.root().join(DERIVED_DIR).join(derived_id);
        write_atomic(&path, bytes, self.store.flushes())?;
        Ok(path)
    }

    /// Register a new durable worker/attempt lease (persisted to `<root>/leases/<lease_id>.json`).
    pub fn register_lease(&mut self, record: WorkerLeaseRecord) -> Result<LeaseId> {
        record.validate()?;
        let id = record.lease_id.clone();
        persist_lease(self.store.root(), &record, self.store.flushes())?;
        self.active_leases.insert(id.clone(), record);
        self.prior_leases.remove(&id);
        Ok(id)
    }

    /// Reconcile a still-live worker incarnation / attempt lease during [`WriterState::Reconciling`].
    ///
    /// Persists the reconciled lease durably and removes it from the unconfirmed pre-restart set.
    pub fn reconcile_lease(&mut self, record: WorkerLeaseRecord) -> Result<LeaseId> {
        self.register_lease(record)
    }

    /// Finish startup/restart lease reconciliation and unblock GC (`tfs-316`).
    ///
    /// Any pre-restart lease record in `<root>/leases/` that was NOT re-registered by a live
    /// worker incarnation / attempt is retired from disk; all reconciled leases stay pinned.
    pub fn complete_reconciliation(&mut self) -> Result<ReconciliationSummary> {
        if self.state == WriterState::Active {
            return Ok(ReconciliationSummary {
                reconciled_leases: self.active_leases.len(),
                expired_prior_leases: 0,
            });
        }
        let expired = std::mem::take(&mut self.prior_leases);
        let expired_count = expired.len();
        for lease_id in expired.keys() {
            remove_lease_file(self.store.root(), lease_id, self.store.flushes())?;
        }
        self.state = WriterState::Active;
        Ok(ReconciliationSummary {
            reconciled_leases: self.active_leases.len(),
            expired_prior_leases: expired_count,
        })
    }

    /// Release a live worker/attempt lease and remove its durable record from `<root>/leases/`.
    pub fn release_lease(&mut self, lease_id: &LeaseId) -> Result<bool> {
        let removed_active = self.active_leases.remove(lease_id).is_some();
        let removed_prior = self.prior_leases.remove(lease_id).is_some();
        remove_lease_file(self.store.root(), lease_id, self.store.flushes())?;
        Ok(removed_active || removed_prior)
    }

    /// All currently effective leases (active leases, plus unconfirmed prior leases while reconciling).
    pub fn effective_leases(&self) -> Vec<WorkerLeaseRecord> {
        let mut all: BTreeMap<LeaseId, WorkerLeaseRecord> = self.prior_leases.clone();
        for (id, rec) in &self.active_leases {
            all.insert(id.clone(), rec.clone());
        }
        all.into_values().collect()
    }

    /// True if `sha256` is pinned directly or via model closure by any effective lease.
    pub fn is_blob_leased(&self, sha256: &str) -> Result<bool> {
        let protected = self.protected_sets()?;
        Ok(protected.blobs.contains(sha256))
    }

    /// Run garbage collection & disk-pressure reclamation (`tfs-315`, `tfs-316`).
    ///
    /// - While in [`WriterState::Reconciling`]: **strictly blocked** (returns
    ///   `blocked_reconciling = true` with zero deletions).
    /// - Once [`WriterState::Active`]:
    ///   1. Reclaims truly orphaned staging files (`staging/<id>` not owned by any live lease).
    ///   2. When over unified `limit_bytes` or `force_target_free_bytes > 0`, reclaims unleased
    ///      `Derived` files, unleased `Partial` transfers, and unleased CAS blobs — NEVER
    ///      evicting any chunk, model closure, partial, or staging artifact pinned by a live lease.
    pub fn gc(&mut self, force_target_free_bytes: u64) -> Result<GcReport> {
        if self.state == WriterState::Reconciling {
            return Ok(GcReport::blocked());
        }

        let now = SystemTime::now();
        let cutoff = now.checked_sub(self.grace).unwrap_or(SystemTime::UNIX_EPOCH);
        let protected = self.protected_sets()?;
        let mut report = GcReport {
            state: self.state,
            blocked_reconciling: false,
            evicted_staging: Vec::new(),
            evicted_derived: Vec::new(),
            evicted_partials: Vec::new(),
            evicted_blobs: Vec::new(),
            evicted_temps: Vec::new(),
            reclaimed_bytes: 0,
            retained_leased_blobs: 0,
        };

        // Step 1: Always reclaim truly orphaned staging artifacts after reconciliation completes.
        let staging_dir = self.store.root().join(STAGING_DIR);
        for path in list(&staging_dir)? {
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with('.') || protected.staging_ids.contains(name) {
                continue;
            }
            if let Some(len) = remove_file_len(&path)? {
                report.evicted_staging.push(name.to_owned());
                report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(len);
            }
        }

        let snap = self.budget_snapshot()?;
        let mut need = snap.over_budget_bytes().max(force_target_free_bytes);
        if force_target_free_bytes != u64::MAX {
            need = need.saturating_sub(report.reclaimed_bytes);
        }

        // Step 2: Reclaim unleased Derived artifacts under pressure.
        if need > 0 {
            let derived_dir = self.store.root().join(DERIVED_DIR);
            for path in list(&derived_dir)? {
                if need == 0 {
                    break;
                }
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if name.starts_with('.') {
                    continue;
                }
                if let Some(len) = remove_file_len(&path)? {
                    report.evicted_derived.push(name.to_owned());
                    report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(len);
                    if force_target_free_bytes != u64::MAX {
                        need = need.saturating_sub(len);
                    }
                }
            }
        }

        // Step 3: Reclaim unleased Partial transfers under pressure (preserving leased partials).
        if need > 0 {
            let tmp_dir = self.store.root().join("tmp");
            for path in list(&tmp_dir)? {
                if need == 0 {
                    break;
                }
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                let Some(rest) = name.strip_prefix("partial-") else {
                    continue;
                };
                let sha = rest.strip_suffix(".held").unwrap_or(rest);
                if protected.partial_shas.contains(sha) {
                    continue;
                }
                if let Some(len) = remove_file_len(&path)? {
                    report.evicted_partials.push(name.to_owned());
                    report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(len);
                    if force_target_free_bytes != u64::MAX {
                        need = need.saturating_sub(len);
                    }
                }
            }
        }

        // Step 4: Reclaim unleased CAS blobs past `self.grace` under pressure
        // (NEVER evicting any leased blob or newly admitted chunk still inside `self.grace`!).
        let mut blobs: Vec<(String, u64, SystemTime)> = self
            .store
            .objects()?
            .into_iter()
            .map(|(sha, (len, mtime))| (sha, len, mtime))
            .collect();
        // Evict oldest unleased blobs first, deterministically broken by digest.
        blobs.sort_by(|a, b| (a.2, &a.0).cmp(&(b.2, &b.0)));

        // Also respect Store-level roots (live Hold files, file roots, local/ refs).
        let store_roots = self.store.holders_except(None, false)?;

        for (sha, len, mtime) in blobs {
            let is_leased = protected.blobs.contains(&sha);
            if is_leased {
                report.retained_leased_blobs += 1;
                continue;
            }
            if need == 0 {
                continue;
            }
            if store_roots.contains_key(&sha) {
                continue;
            }
            if !self.grace.is_zero() && mtime >= cutoff {
                continue;
            }
            let blob_path = self.store.object_path(&sha);
            if let Some(removed_len) = remove_file_checked(&blob_path, (!self.grace.is_zero()).then_some(cutoff))? {
                report.evicted_blobs.push(sha);
                report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(removed_len.max(len));
                if force_target_free_bytes != u64::MAX {
                    need = need.saturating_sub(removed_len);
                }
            }
        }

        if !report.evicted_blobs.is_empty() {
            let _ = self.store.stamp_eviction();
        }

        // Step 5: Sweep abandoned `.tmp-<pid>-*` files left by crashed atomic writes in
        // `leases/`, `staging/`, and `derived/` once past `self.grace` or owned by a dead PID.
        self.sweep_stale_temps(cutoff, &mut report)?;
        Ok(report)
    }

    fn sweep_stale_temps(&self, cutoff: SystemTime, report: &mut GcReport) -> Result<()> {
        for sub in [LEASES_DIR, STAGING_DIR, DERIVED_DIR] {
            for path in list(&self.store.root().join(sub))? {
                let Some(name) = path.file_name().and_then(|n| n.to_str()).filter(|n| n.starts_with(".tmp-")) else {
                    continue;
                };
                let meta = match fs::symlink_metadata(&path) {
                    Ok(m) if m.is_file() => m,
                    Ok(_) => continue,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => return Err(fail("stat", &path)(e)),
                };
                let mtime = meta.modified().map_err(fail("stat", &path))?;
                if is_stale_temp(name, mtime, cutoff, self.grace) {
                    if let Some(len) = remove_file_len(&path)? {
                        report.evicted_temps.push(format!("{sub}/{name}"));
                        report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(len);
                    }
                }
            }
        }
        Ok(())
    }

    fn protected_sets(&self) -> Result<ProtectedSets> {
        let mut out = ProtectedSets::default();
        for lease in self.effective_leases() {
            out.blobs.extend(lease.content_shas.iter().cloned());
            out.staging_ids.extend(lease.staging_ids.iter().cloned());
            out.partial_shas.extend(lease.partial_shas.iter().cloned());
            for model_sha in &lease.model_ids {
                out.blobs.insert(model_sha.clone());
                let path = self.store.object_path(model_sha);
                if let Ok(meta) = fs::metadata(&path) {
                    let obj = ObjectRef {
                        sha256: model_sha.clone(),
                        length: meta.len(),
                    };
                    if let Ok(closure) = self.store.closure(&obj) {
                        for item in closure {
                            out.blobs.insert(item.sha256);
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

#[derive(Default)]
struct ProtectedSets {
    blobs: BTreeSet<String>,
    staging_ids: BTreeSet<String>,
    partial_shas: BTreeSet<String>,
}

/// Read all durable lease files from `<root>/leases/*.json` (used both by [`StoreWriter::open`]
/// and by [`Store::holders_except`] so `Store::collect_garbage` also honors durable leases).
pub(crate) fn load_durable_leases(root: &Path) -> Result<BTreeMap<LeaseId, WorkerLeaseRecord>> {
    let dir = root.join(LEASES_DIR);
    let mut leases = BTreeMap::new();
    for path in list(&dir)? {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.ends_with(".json") || name.starts_with('.') {
            continue;
        }
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(fail("read", &path)(e)),
        };
        let record: WorkerLeaseRecord =
            serde_json::from_slice(&bytes).map_err(|e| invalid(&path, e))?;
        record.validate()?;
        leases.insert(record.lease_id.clone(), record);
    }
    Ok(leases)
}

fn persist_lease(root: &Path, record: &WorkerLeaseRecord, flush: bool) -> Result<()> {
    let dir = root.join(LEASES_DIR);
    fs::create_dir_all(&dir).map_err(fail("create", &dir))?;
    let path = dir.join(format!("{}.json", record.lease_id.as_str()));
    let bytes = serde_json::to_vec(record).map_err(|e| invalid(&path, e))?;
    write_atomic(&path, &bytes, flush)
}

fn remove_lease_file(root: &Path, lease_id: &LeaseId, flush: bool) -> Result<()> {
    let dir = root.join(LEASES_DIR);
    let path = dir.join(format!("{}.json", lease_id.as_str()));
    match fs::remove_file(&path) {
        Ok(()) => {
            if flush {
                sync_dir(&dir)?;
            }
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(fail("remove", &path)(e)),
    }
}

fn write_atomic(path: &Path, bytes: &[u8], flush: bool) -> Result<()> {
    let parent = path.parent().expect("atomic target has parent");
    let created = !parent.is_dir();
    if created {
        fs::create_dir_all(parent).map_err(fail("create", parent))?;
    }
    let tmp = parent.join(format!(
        ".tmp-{}-{}",
        std::process::id(),
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("record")
    ));
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&tmp)
        .map_err(fail("create", &tmp))?;
    if let Err(err) = file
        .write_all(bytes)
        .and_then(|()| if flush { file.sync_data() } else { Ok(()) })
    {
        let _ = fs::remove_file(&tmp);
        return Err(fail("write", &tmp)(err));
    }
    drop(file);
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(fail("rename", path)(err));
    }
    if flush {
        if created {
            if let Some(grandparent) = parent.parent() {
                sync_dir(grandparent)?;
            }
        }
        sync_dir(parent)?;
    }
    Ok(())
}

fn is_stale_temp(name: &str, mtime: SystemTime, cutoff: SystemTime, grace: Duration) -> bool {
    if grace.is_zero() || mtime < cutoff {
        return true;
    }
    name.strip_prefix(".tmp-")
        .and_then(|rest| rest.split('-').next())
        .and_then(|pid_str| pid_str.parse::<u32>().ok())
        .is_some_and(|pid| pid != std::process::id() && !is_pid_alive(pid))
}

#[cfg(unix)]
fn is_pid_alive(pid: u32) -> bool {
    let Some(pid) = i32::try_from(pid).ok().and_then(rustix::process::Pid::from_raw) else {
        return false;
    };
    matches!(rustix::process::test_kill_process(pid), Ok(()) | Err(rustix::io::Errno::PERM))
}

#[cfg(not(unix))]
fn is_pid_alive(pid: u32) -> bool {
    pid == std::process::id()
}

fn sum_dir_files(dir: &Path, keep: impl Fn(&str) -> bool) -> Result<u64> {
    let mut total = 0u64;
    for path in list(dir)? {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') || !keep(name) {
            continue;
        }
        match fs::symlink_metadata(&path) {
            Ok(meta) if meta.is_file() => total = total.saturating_add(meta.len()),
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(fail("stat", &path)(e)),
        }
    }
    Ok(total)
}

fn remove_file_len(path: &Path) -> Result<Option<u64>> {
    remove_file_checked(path, None)
}

fn remove_file_checked(path: &Path, older_than: Option<SystemTime>) -> Result<Option<u64>> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) if m.is_file() => m,
        Ok(_) => return Ok(None),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(fail("stat", path)(e)),
    };
    if let Some(cutoff) = older_than {
        if meta.modified().map_err(fail("stat", path))? >= cutoff {
            return Ok(None);
        }
    }
    let len = meta.len();
    match fs::remove_file(path) {
        Ok(()) => Ok(Some(len)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(fail("remove", path)(e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cozytensors::direct::{
        DeviceTransferSink, DirectPlan, DirectReader, DirectReaderConfig, StagingSlot,
    };
    use cozytensors::format::{
        Body, ClassRef, Component, Dtype, Encoding, GlobalScale, Location, Metadata, NibbleOrder,
        Part, ScaleLayout, Tensor,
    };
    use cozytensors::host_budget::{HostCreditKind, HostMemoryBudget, HostMemoryLimits};
    use cozytensors::sha256::{hex, Sha256};
    use cozytensors::GgmlQuant;

    /// Streaming sink that verifies incremental window bytes into a running SHA-256 hash using
    /// only ONE bounded staging slot (no full 72 MiB allocation in RAM!) and charges credits
    /// against [`HostMemoryBudget`].
    struct BudgetedHashSink {
        staging: Vec<u8>,
        hasher: Sha256,
        expected_cursor: u64,
        bytes_received: u64,
        windows_received: usize,
    }

    impl BudgetedHashSink {
        fn new(window_bytes: usize) -> Self {
            Self {
                staging: vec![0u8; window_bytes],
                hasher: Sha256::new(),
                expected_cursor: 0,
                bytes_received: 0,
                windows_received: 0,
            }
        }

        fn finish_digest(self) -> String {
            hex(&self.hasher.finish())
        }
    }

    impl DeviceTransferSink for BudgetedHashSink {
        fn acquire_staging_slot(&mut self, max_bytes: usize) -> io::Result<StagingSlot<'_>> {
            let cap = max_bytes.min(self.staging.len());
            Ok(StagingSlot {
                slot_id: 0,
                buf: &mut self.staging[..cap],
            })
        }

        fn submit_window(
            &mut self,
            slot_id: usize,
            region_offset: u64,
            len: usize,
        ) -> io::Result<()> {
            assert_eq!(slot_id, 0);
            assert_eq!(
                region_offset, self.expected_cursor,
                "windows must arrive contiguously in order"
            );
            self.hasher.update(&self.staging[..len]);
            self.expected_cursor += len as u64;
            self.bytes_received += len as u64;
            self.windows_received += 1;
            Ok(())
        }

        fn finish(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn exclusive_writer_lock_refuses_second_concurrent_daemon() {
        let dir = tempfile::tempdir().unwrap();
        let writer1 = StoreWriter::open(dir.path(), 1 << 30).unwrap();
        assert_eq!(writer1.state(), WriterState::Reconciling);

        let err = StoreWriter::open(dir.path(), 1 << 30).unwrap_err();
        assert_eq!(err.refusal().code, crate::err::Code::STORE_BUSY);

        drop(writer1);
        // Once the first writer drops, a restarted daemon opens cleanly.
        let writer2 = StoreWriter::open(dir.path(), 1 << 30).unwrap();
        assert_eq!(writer2.state(), WriterState::Reconciling);
    }

    #[test]
    fn canonical_exec_layout_enforced_on_publish_and_readonly_open() {
        let dir = tempfile::tempdir().unwrap();
        let mut writer = StoreWriter::open(dir.path(), 1 << 30).unwrap();
        writer.complete_reconciliation().unwrap();

        let blob = vec![0x3Cu8; 16 * 4096];
        let chunk_ref = writer.put_blob(&blob).unwrap();

        let nvfp4_parts = || {
            vec![
                Part {
                    role: "weight".into(),
                    dtype: Dtype::F4,
                    shape: vec![64, 64],
                    chunk: 0,
                    offset: 0,
                    length: 2048,
                },
                Part {
                    role: "scale".into(),
                    dtype: Dtype::F8_E4M3,
                    shape: vec![64, 4],
                    chunk: 0,
                    offset: 4096,
                    length: 256,
                },
                Part {
                    role: "scale_2".into(),
                    dtype: Dtype::F32,
                    shape: vec![1],
                    chunk: 0,
                    offset: 8192,
                    length: 4,
                },
            ]
        };

        // RED: Malformed ComfyUI / reciprocal NVFP4 MUST be rejected loudly on publish AND open!
        for (label, enc, expect_substr) in [
            (
                "comfy high_first",
                Encoding::nvfp4(GlobalScale::Multiply, NibbleOrder::HighFirst, ScaleLayout::RowMajor),
                "high_first",
            ),
            (
                "comfy cublas_128x4",
                Encoding::nvfp4(GlobalScale::Multiply, NibbleOrder::LowFirst, ScaleLayout::Cublas128x4),
                "cublas_128x4",
            ),
            (
                "compressed-tensors divide",
                Encoding::nvfp4(GlobalScale::Divide, NibbleOrder::LowFirst, ScaleLayout::RowMajor),
                "divide",
            ),
        ] {
            let bad_header = Header::new(
                vec![chunk_ref.clone()],
                None,
                vec![Component {
                    name: "transformer".into(),
                    class: ClassRef::new("cozy", "1", "DiT"),
                    tensors: vec![Tensor {
                        key: "blocks.0.attn.to_q.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![64, 64],
                        body: Body::Encoded {
                            encoding: enc,
                            parts: nvfp4_parts(),
                        },
                    }],
                    ..Default::default()
                }],
                Metadata::new(),
            )
            .unwrap();

            // 1. Rejected loudly on publish.
            let pub_err = writer.publish_header(&bad_header).unwrap_err();
            assert!(
                pub_err.to_string().contains(expect_substr),
                "{label}: expected publish refusal containing {expect_substr:?}, got: {pub_err}"
            );

            // 2. Even if raw bytes enter CAS out-of-band, rejected loudly on read-only open!
            let raw_ref = writer.put_blob(&bad_header.to_cbor().unwrap()).unwrap();
            let ro = writer.read_only_store().unwrap();
            let open_err = ro.open_canonical_checkpoint(&raw_ref).unwrap_err();
            assert!(
                open_err.to_string().contains(expect_substr),
                "{label}: expected open refusal containing {expect_substr:?}, got: {open_err}"
            );
        }

        // GREEN: Canonical NVFP4 + ALL 4 canonical GGML variants accepted & roundtripped on publish AND open!
        let mut tensors = vec![Tensor {
            key: "blocks.0.attn.to_q.weight".into(),
            dtype: Dtype::BF16,
            shape: vec![64, 64],
            body: Body::Encoded {
                encoding: Encoding::nvfp4(
                    GlobalScale::Multiply,
                    NibbleOrder::LowFirst,
                    ScaleLayout::RowMajor,
                ),
                parts: nvfp4_parts(),
            },
        }];
        let mut offset = 12288u64;
        for &quant in GgmlQuant::ALL {
            let rows = 4u64;
            let cols = 256u64;
            let blocks = cols / quant.block_size();
            let len = rows * blocks * quant.struct_bytes();
            tensors.push(Tensor {
                key: format!("llm.layers.0.{}.weight", quant.scheme_name()),
                dtype: Dtype::BF16,
                shape: vec![rows, cols],
                body: Body::Encoded {
                    encoding: Encoding::ggml(quant),
                    parts: vec![Part {
                        role: "blocks".into(),
                        dtype: Dtype::U8,
                        shape: vec![rows, blocks, quant.struct_bytes()],
                        chunk: 0,
                        offset,
                        length: len,
                    }],
                },
            });
            offset = (offset + len).next_multiple_of(4096);
        }

        let good_header = Header::new(
            vec![chunk_ref],
            None,
            vec![Component {
                name: "unified".into(),
                class: ClassRef::new("cozy", "1", "Unified"),
                tensors,
                ..Default::default()
            }],
            Metadata::new(),
        )
        .unwrap();

        let published_ref = writer.publish_header(&good_header).unwrap();
        let ro = writer.read_only_store().unwrap();
        let ck = ro.open_canonical_checkpoint(&published_ref).unwrap();
        assert_eq!(ck.header(), &good_header);
        for (_, t) in ck.header().tensors() {
            assert!(ExecLayout::validate_canonical(t).is_ok());
        }
    }

    /// `tfs-316` Red/Green — Live store recovery:
    /// Two concurrent read-only workers stream a >64 MiB logical group (72 MiB across two
    /// `<= 64 MiB` chunks) window-by-window via `cozytensors::DirectReader` under a shared
    /// `HostMemoryBudget`. Mid-stream, `StoreWriter` restarts, severe disk pressure is applied
    /// BOTH during `Reconciling` AND after reconciliation completes.
    #[test]
    fn live_store_recovery_two_workers_stream_gt64mib_group_across_writer_restart_and_disk_pressure() {
        const MIB: u64 = 1 << 20;
        const CHUNK0_LEN: u64 = 64 * MIB;
        const CHUNK1_LEN: u64 = 8 * MIB;
        const GROUP_TOTAL_LEN: u64 = CHUNK0_LEN + CHUNK1_LEN; // 72 MiB (> 64 MiB!)
        const WINDOW_BYTES: u64 = 12 * MIB; // 6 windows of 12 MiB each

        let dir = tempfile::tempdir().unwrap();
        let mut writer = StoreWriter::open(dir.path(), 256 * MIB).unwrap();
        writer.complete_reconciliation().unwrap();

        // Stream deterministic 64 MiB chunk 0 + 8 MiB chunk 1 directly through `Store::admit`
        // (1 MiB buffer at a time -> tiny peak RAM) while computing expected full-group SHA-256.
        let mut expected_group_hash = Sha256::new();
        let write_pattern_chunk = |store: &Store, seed: u8, len: u64, hasher: &mut Sha256| -> ObjectRef {
            let mut admit = store.admit(None).unwrap();
            let mut page = vec![0u8; MIB as usize];
            let mut written = 0u64;
            let mut idx = 0u64;
            while written < len {
                let take = (len - written).min(MIB) as usize;
                for (i, b) in page[..take].iter_mut().enumerate() {
                    *b = seed.wrapping_add(((idx + i as u64) % 251) as u8);
                }
                admit.write_all(&page[..take]).unwrap();
                hasher.update(&page[..take]);
                written += take as u64;
                idx += take as u64;
            }
            admit.finish().unwrap()
        };

        let chunk0_ref = write_pattern_chunk(writer.store(), 0x11, CHUNK0_LEN, &mut expected_group_hash);
        let chunk1_ref = write_pattern_chunk(writer.store(), 0x77, CHUNK1_LEN, &mut expected_group_hash);
        let expected_digest = hex(&expected_group_hash.finish());

        // Publish header with ONE logical group `group_id = 7` spanning 72 MiB (>64 MiB) across
        // two `<= 64 MiB` chunks (tensor 0 = 40 MiB in chunk 0; tensor 1 = 32 MiB spanning chunk 0 + chunk 1).
        let mut header = Header::new(
            vec![chunk0_ref.clone(), chunk1_ref.clone()],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("cozy", "1", "DiT"),
                tensors: vec![
                    Tensor {
                        key: "block.0.attn.qkv".into(),
                        dtype: Dtype::U8,
                        shape: vec![40 * MIB],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 0,
                            length: 40 * MIB,
                        }),
                    },
                    Tensor {
                        key: "block.0.mlp.proj".into(),
                        dtype: Dtype::U8,
                        shape: vec![32 * MIB],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 40 * MIB,
                            length: 32 * MIB,
                        }),
                    },
                ],
                ..Default::default()
            }],
            Metadata::new(),
        )
        .unwrap();
        header
            .set_tensor_group_id("transformer", "block.0.attn.qkv", Some(7))
            .unwrap();
        header
            .set_tensor_group_id("transformer", "block.0.mlp.proj", Some(7))
            .unwrap();
        let header_ref = writer.publish_header(&header).unwrap();

        // Also seed an orphan staging file (owned by a worker that will die during restart) and
        // an unleased extra blob + a leased resumable partial transfer.
        let _orphan_staging_path = writer
            .create_staging("orphan-stage-dead-worker", &vec![0xEEu8; 256 * 1024])
            .unwrap();
        let _live_staging_path = writer
            .create_staging("live-stage-worker-a", &vec![0xAAu8; 128 * 1024])
            .unwrap();
        let unleased_blob = writer.put_blob(&vec![0xCCu8; 256 * 1024]).unwrap();
        // Age all seeded blobs past the 1-hour `GRACE` window so post-reconciliation pressure GC
        // tests lease protection against evictable blobs (fresh-chunk grace is verified separately).
        let aged = SystemTime::now() - GRACE - Duration::from_secs(60);
        for obj in [&chunk0_ref, &chunk1_ref, &header_ref, &unleased_blob] {
            let path = writer.store().object_path(&obj.sha256);
            platform::durable::set_times(&path, fs::FileTimes::new().set_modified(aged)).unwrap();
        }

        let lease_a = WorkerLeaseRecord {
            lease_id: LeaseId::new("worker-a-attempt-1").unwrap(),
            worker_incarnation: "worker-a-inc-1".into(),
            attempt_id: "attempt-1".into(),
            content_shas: BTreeSet::from([chunk0_ref.sha256.clone(), chunk1_ref.sha256.clone()]),
            model_ids: BTreeSet::from([header_ref.sha256.clone()]),
            staging_ids: BTreeSet::from(["live-stage-worker-a".into()]),
            partial_shas: BTreeSet::new(),
        };
        let lease_b = WorkerLeaseRecord {
            lease_id: LeaseId::new("worker-b-attempt-2").unwrap(),
            worker_incarnation: "worker-b-inc-1".into(),
            attempt_id: "attempt-2".into(),
            content_shas: BTreeSet::from([chunk0_ref.sha256.clone(), chunk1_ref.sha256.clone()]),
            model_ids: BTreeSet::from([header_ref.sha256.clone()]),
            staging_ids: BTreeSet::new(),
            partial_shas: BTreeSet::new(),
        };
        let lease_dead = WorkerLeaseRecord {
            lease_id: LeaseId::new("worker-dead-attempt-0").unwrap(),
            worker_incarnation: "worker-dead-inc-0".into(),
            attempt_id: "attempt-0".into(),
            content_shas: BTreeSet::new(),
            model_ids: BTreeSet::new(),
            staging_ids: BTreeSet::from(["orphan-stage-dead-worker".into()]),
            partial_shas: BTreeSet::new(),
        };
        writer.register_lease(lease_a.clone()).unwrap();
        writer.register_lease(lease_b.clone()).unwrap();
        writer.register_lease(lease_dead).unwrap();

        // Scheduler-issued aggregate host budget capping two concurrent workers' staging windows
        // strictly at 32 MiB total (2 × 12 MiB = 24 MiB fits; a 3rd 12 MiB window would deny!).
        let host_budget = HostMemoryBudget::new(HostMemoryLimits {
            node_limit_bytes: 64 * MIB,
            cgroup_limit_bytes: Some(36 * MIB),
            safety_headroom_bytes: 4 * MIB, // effective cap = 32 MiB
        });
        let credit_a = host_budget
            .try_acquire("worker-a", HostCreditKind::DirectStagingWindow, WINDOW_BYTES)
            .unwrap();
        let credit_b = host_budget
            .try_acquire("worker-b", HostCreditKind::DirectStagingWindow, WINDOW_BYTES)
            .unwrap();
        assert!(
            host_budget
                .try_acquire("worker-c", HostCreditKind::DirectStagingWindow, WINDOW_BYTES)
                .is_err(),
            "3rd 12 MiB staging window must be denied under 32 MiB effective cgroup cap"
        );

        // Two independent strictly read-only workers open the store via `cozytensors::ReadOnlyStore`.
        let ro_a = ReadOnlyStore::open(dir.path()).unwrap();
        let ro_b = ReadOnlyStore::open(dir.path()).unwrap();
        let ck_a = ro_a.open_canonical_checkpoint(&header_ref).unwrap();
        let ck_b = ro_b.open_canonical_checkpoint(&header_ref).unwrap();
        let plan_a = DirectPlan::from_logical_group(ck_a.header(), "transformer", 7).unwrap();
        let plan_b = DirectPlan::from_logical_group(ck_b.header(), "transformer", 7).unwrap();
        assert_eq!(plan_a.region_len, GROUP_TOTAL_LEN);
        assert_eq!(plan_b.region_len, GROUP_TOTAL_LEN);

        let reader = DirectReader::new(DirectReaderConfig {
            threads: 2,
            window_bytes: WINDOW_BYTES as usize,
            direct_io: true,
        });
        let mut sink_a = BudgetedHashSink::new(WINDOW_BYTES as usize);
        let mut sink_b = BudgetedHashSink::new(WINDOW_BYTES as usize);

        // Phase 1: Both workers stream first half (windows 0..3 = 0..36 MiB).
        let mid = 3 * WINDOW_BYTES;
        let s_a1 = reader
            .stream_range_into(&plan_a, 0, mid, |idx| {
                ck_a.chunk_path(idx).map_err(|e| io::Error::other(e.to_string()))
            }, &mut sink_a)
            .unwrap();
        let s_b1 = reader
            .stream_range_into(&plan_b, 0, mid, |idx| {
                ck_b.chunk_path(idx).map_err(|e| io::Error::other(e.to_string()))
            }, &mut sink_b)
            .unwrap();
        host_budget.record_read_stats(&s_a1);
        host_budget.record_read_stats(&s_b1);
        assert_eq!(host_budget.snapshot().shared_page_cache_hit_bytes, 0);

        // Phase 2: CRASH / RESTART StoreWriter mid-stream with severe disk budget pressure (1 MiB cap)!
        drop(writer);
        let mut restarted = StoreWriter::open(dir.path(), 1 * MIB).unwrap();
        assert_eq!(restarted.state(), WriterState::Reconciling);

        // Severe GC pressure BEFORE reconciliation completes MUST BE BLOCKED!
        let blocked_gc = restarted.gc(u64::MAX).unwrap();
        assert!(blocked_gc.blocked_reconciling);
        assert!(blocked_gc.evicted_blobs.is_empty());
        assert!(blocked_gc.evicted_staging.is_empty());
        assert!(dir.path().join(STAGING_DIR).join("orphan-stage-dead-worker").exists());
        assert!(restarted.store().holds(&unleased_blob));

        // Phase 3: Reconcile live workers A & B (dead worker does NOT report in), then complete reconciliation.
        restarted.reconcile_lease(lease_a.clone()).unwrap();
        restarted.reconcile_lease(lease_b.clone()).unwrap();
        let recon = restarted.complete_reconciliation().unwrap();
        assert_eq!(recon.reconciled_leases, 2);
        assert_eq!(recon.expired_prior_leases, 1);
        assert_eq!(restarted.state(), WriterState::Active);

        // Apply severe disk pressure AFTER reconciliation completes:
        // - Dead worker's orphan staging & unleased blob MUST be reclaimed!
        // - Live worker A's staging & BOTH chunks of the 72 MiB group MUST be retained!
        let active_gc = restarted.gc(u64::MAX).unwrap();
        assert!(!active_gc.blocked_reconciling);
        assert!(
            active_gc
                .evicted_staging
                .contains(&"orphan-stage-dead-worker".to_owned()),
            "orphan staging must be reclaimed after reconciliation"
        );
        assert!(
            dir.path().join(STAGING_DIR).join("live-stage-worker-a").exists(),
            "live worker staging must be preserved"
        );
        assert!(
            active_gc.evicted_blobs.contains(&unleased_blob.sha256),
            "unleased blob must be reclaimed under severe disk pressure"
        );
        assert!(
            !active_gc.evicted_blobs.contains(&chunk0_ref.sha256)
                && !active_gc.evicted_blobs.contains(&chunk1_ref.sha256),
            "leased 72 MiB logical group chunks must NEVER be evicted while workers stream"
        );
        assert!(restarted.store().holds(&chunk0_ref));
        assert!(restarted.store().holds(&chunk1_ref));

        // Phase 4: Both read-only workers stream the remaining windows (36 MiB..72 MiB, crossing
        // the 64 MiB chunk boundary into chunk 1!) with uninterrupted reads and exact byte integrity!
        let s_a2 = reader
            .stream_range_into(&plan_a, mid, GROUP_TOTAL_LEN, |idx| {
                ck_a.chunk_path(idx).map_err(|e| io::Error::other(e.to_string()))
            }, &mut sink_a)
            .unwrap();
        let s_b2 = reader
            .stream_range_into(&plan_b, mid, GROUP_TOTAL_LEN, |idx| {
                ck_b.chunk_path(idx).map_err(|e| io::Error::other(e.to_string()))
            }, &mut sink_b)
            .unwrap();
        host_budget.record_read_stats(&s_a2);
        host_budget.record_read_stats(&s_b2);

        assert_eq!(sink_a.bytes_received, GROUP_TOTAL_LEN);
        assert_eq!(sink_b.bytes_received, GROUP_TOTAL_LEN);
        assert_eq!(sink_a.windows_received, 6);
        assert_eq!(sink_b.windows_received, 6);
        assert_eq!(sink_a.finish_digest(), expected_digest);
        assert_eq!(sink_b.finish_digest(), expected_digest);

        let host_snap = host_budget.snapshot();
        assert!(host_snap.peak_allocated_bytes <= host_snap.effective_cap_bytes);
        assert_eq!(host_snap.shared_page_cache_hit_bytes, 0);

        // Phase 5: Worker A exits & releases its lease; Worker B still holds its lease -> chunks STAY!
        credit_a.release();
        restarted.release_lease(&lease_a.lease_id).unwrap();
        let mid_gc = restarted.gc(u64::MAX).unwrap();
        assert!(
            mid_gc.evicted_staging.contains(&"live-stage-worker-a".to_owned()),
            "worker A's staging should be reclaimed once worker A releases"
        );
        assert!(
            restarted.store().holds(&chunk0_ref) && restarted.store().holds(&chunk1_ref),
            "chunks must remain retained while worker B still holds its lease"
        );

        // Phase 6: Last owner (Worker B) exits & releases its lease -> chunks & header ARE reclaimed!
        credit_b.release();
        restarted.release_lease(&lease_b.lease_id).unwrap();
        let final_gc = restarted.gc(u64::MAX).unwrap();
        assert!(final_gc.evicted_blobs.contains(&chunk0_ref.sha256));
        assert!(final_gc.evicted_blobs.contains(&chunk1_ref.sha256));
        assert!(final_gc.evicted_blobs.contains(&header_ref.sha256));
        assert_eq!(restarted.budget_snapshot().unwrap().total_bytes(), 0);
        assert_eq!(host_budget.snapshot().total_allocated_bytes, 0);
    }

    #[test]
    fn gc_preserves_fresh_chunks_inside_grace_and_sweeps_expired_chunks_and_stale_temps() {
        let dir = tempfile::tempdir().unwrap();
        let mut writer = StoreWriter::open(dir.path(), 0).unwrap();
        assert_eq!(writer.grace(), GRACE);
        writer.complete_reconciliation().unwrap();

        let fresh_chunk = writer.put_blob(&vec![0x11u8; 64 * 1024]).unwrap();
        let expired_chunk = writer.put_blob(&vec![0x22u8; 64 * 1024]).unwrap();
        let past_grace = SystemTime::now() - GRACE - Duration::from_secs(60);
        let backdate = |p: &Path, t: SystemTime| {
            platform::durable::set_times(p, fs::FileTimes::new().set_modified(t)).unwrap();
        };
        backdate(&writer.store().object_path(&expired_chunk.sha256), past_grace);

        let live_pid = std::process::id();
        let fresh_tmp = dir.path().join(LEASES_DIR).join(format!(".tmp-{live_pid}-fresh.json"));
        let aged_tmp = dir.path().join(STAGING_DIR).join(format!(".tmp-{live_pid}-aged"));
        let dead_tmp = dir.path().join(DERIVED_DIR).join(format!(".tmp-{}-crashed", u32::MAX));
        fs::write(&fresh_tmp, b"in-flight").unwrap();
        fs::write(&aged_tmp, b"abandoned-old").unwrap();
        fs::write(&dead_tmp, b"abandoned-dead").unwrap();
        backdate(&aged_tmp, past_grace);

        let report = writer.gc(u64::MAX).unwrap();
        assert!(writer.store().holds(&fresh_chunk) && !report.evicted_blobs.contains(&fresh_chunk.sha256));
        assert!(!writer.store().holds(&expired_chunk) && report.evicted_blobs.contains(&expired_chunk.sha256));
        assert!(fresh_tmp.exists() && !aged_tmp.exists() && !dead_tmp.exists());
        assert!(report.evicted_temps.contains(&format!("{STAGING_DIR}/.tmp-{live_pid}-aged")));
        assert!(report.evicted_temps.contains(&format!("{DERIVED_DIR}/.tmp-{}-crashed", u32::MAX)));

        writer.set_grace(Duration::from_secs(120));
        let past_custom = SystemTime::now() - Duration::from_secs(180);
        backdate(&writer.store().object_path(&fresh_chunk.sha256), past_custom);
        backdate(&fresh_tmp, past_custom);
        let report2 = writer.gc(u64::MAX).unwrap();
        assert!(report2.evicted_blobs.contains(&fresh_chunk.sha256) && !writer.store().holds(&fresh_chunk));
        assert!(!fresh_tmp.exists() && report2.evicted_temps.contains(&format!("{LEASES_DIR}/.tmp-{live_pid}-fresh.json")));
    }
}
