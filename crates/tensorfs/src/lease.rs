//! Atomic GC lease table for TensorFS (`cozy-creator#4351`, Phase 2).
//!
//! Eliminates the TOCTOU window where disk GC / LRU eviction deletes a checkpoint manifest,
//! chunk, or companion asset while an active run, executor load, or `ReadThrough` fetch is still
//! reading or materializing it.
//!
//! Every [`StoreLease`] is RAII-scoped: dropping (or unwinding on panic) releases its pin
//! automatically with zero leaks. Optional TTLs expire lazily on query/GC so abandoned pins never
//! wedge disk reclamation indefinitely.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::time::{Duration, Instant, SystemTime};

use crate::store::retention::Hold;

/// Monotonic identifier for an active lease inside a [`LeaseTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LeaseId(u64);

impl LeaseId {
    /// Numeric value of this lease identifier, for logs and diagnostics.
    pub fn as_u64(self) -> u64 {
        self.0
    }
}

/// What a [`StoreLease`] pins against garbage collection and LRU eviction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LeaseScope {
    /// Pin a checkpoint manifest (header or commit digest) and its full closure.
    Checkpoint(String),
    /// Pin a checkpoint manifest together with the selected components' chunks and companion assets.
    Components {
        digest: String,
        components: BTreeSet<String>,
    },
    /// Pin an explicit set of object SHA-256 digests.
    Objects(BTreeSet<String>),
}

/// Point-in-time diagnostic view of one active lease in a [`LeaseTable`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseSnapshot {
    pub id: LeaseId,
    pub owner: String,
    pub scope: LeaseScope,
    pub objects: BTreeSet<String>,
    pub acquired_at: SystemTime,
    pub expires_at: Option<SystemTime>,
}

struct LeaseEntry {
    id: LeaseId,
    owner: String,
    scope: LeaseScope,
    objects: BTreeSet<String>,
    acquired_at: SystemTime,
    expires_at: Option<SystemTime>,
    /// Monotonic expiry deadline (immune to wall-clock jumps); `None` means no expiration.
    deadline: Option<Instant>,
    /// Optional OS-level cross-process hold so external processes' GC also respects this lease.
    hold: Option<Arc<Hold>>,
}

#[derive(Default)]
struct LeaseState {
    entries: BTreeMap<LeaseId, LeaseEntry>,
    /// Reference count per normalized bare 64-hex object digest across all active entries.
    object_counts: HashMap<String, usize>,
}

impl LeaseState {
    fn insert(&mut self, entry: LeaseEntry) {
        for digest in &entry.objects {
            *self.object_counts.entry(digest.clone()).or_insert(0) += 1;
        }
        self.entries.insert(entry.id, entry);
    }

    fn remove(&mut self, id: LeaseId) -> Option<LeaseEntry> {
        let entry = self.entries.remove(&id)?;
        for digest in &entry.objects {
            if let Some(count) = self.object_counts.get_mut(digest) {
                *count -= 1;
                if *count == 0 {
                    self.object_counts.remove(digest);
                }
            }
        }
        Some(entry)
    }

    fn extend_in_memory(&mut self, id: LeaseId, digests: &[String]) -> bool {
        let Some(entry) = self.entries.get_mut(&id) else {
            return false;
        };
        for digest in digests {
            if !digest.is_empty() && entry.objects.insert(digest.clone()) {
                *self.object_counts.entry(digest.clone()).or_insert(0) += 1;
            }
        }
        true
    }

    fn prune_expired(&mut self, now: Instant) -> Vec<LeaseEntry> {
        let expired_ids: Vec<LeaseId> = self
            .entries
            .values()
            .filter(|entry| entry.deadline.is_some_and(|exp| exp <= now))
            .map(|entry| entry.id)
            .collect();
        let mut removed = Vec::with_capacity(expired_ids.len());
        for id in expired_ids {
            if let Some(entry) = self.remove(id) {
                removed.push(entry);
            }
        }
        removed
    }
}

fn compute_expiry(
    now_wall: SystemTime,
    now_mono: Instant,
    ttl: Option<Duration>,
) -> (Option<SystemTime>, Option<Instant>) {
    match ttl {
        None => (None, None),
        Some(d) => match now_mono.checked_add(d) {
            // Overflow (e.g. Duration::MAX) means "never expires", never immediate expiry.
            Some(deadline) => (now_wall.checked_add(d), Some(deadline)),
            None => (None, None),
        },
    }
}

/// Thread-safe table of active GC leases shared by a [`crate::store::Store`] and its
/// [`crate::service::Service`].
///
/// Every GC sweep, lane eviction, model removal, and custody retirement consults this table
/// atomically and refuses to delete any leased object.
#[derive(Debug)]
pub struct LeaseTable {
    next_id: AtomicU64,
    state: Mutex<LeaseState>,
}

impl std::fmt::Debug for LeaseState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LeaseState")
            .field("active_leases", &self.entries.len())
            .field("leased_objects", &self.object_counts.len())
            .finish()
    }
}

impl LeaseTable {
    /// Create a fresh standalone lease table.
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            next_id: AtomicU64::new(1),
            state: Mutex::new(LeaseState::default()),
        })
    }

    /// Acquire a lease pinning `objects` under `scope` for `owner` (with optional `ttl`).
    ///
    /// Returns an RAII [`StoreLease`] that automatically releases the pin when dropped.
    pub fn acquire(
        self: &Arc<Self>,
        scope: LeaseScope,
        objects: BTreeSet<String>,
        owner: impl Into<String>,
        ttl: Option<Duration>,
    ) -> StoreLease {
        self.acquire_with_hold(scope, objects, owner, ttl, None)
    }

    /// Acquire a lease optionally backed by an on-disk cross-process [`Hold`].
    pub(crate) fn acquire_with_hold(
        self: &Arc<Self>,
        scope: LeaseScope,
        objects: BTreeSet<String>,
        owner: impl Into<String>,
        ttl: Option<Duration>,
        hold: Option<Arc<Hold>>,
    ) -> StoreLease {
        let now_wall = SystemTime::now();
        let now_mono = Instant::now();
        let id = LeaseId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let normalized_objects: BTreeSet<String> = objects
            .into_iter()
            .map(|d| normalize_digest(&d))
            .filter(|d| !d.is_empty())
            .collect();
        let (expires_at, deadline) = compute_expiry(now_wall, now_mono, ttl);
        let entry = LeaseEntry {
            id,
            owner: owner.into(),
            scope: normalize_scope(scope),
            objects: normalized_objects,
            acquired_at: now_wall,
            expires_at,
            deadline,
            hold,
        };
        let expired = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let expired = state.prune_expired(now_mono);
            state.insert(entry);
            expired
        };
        // Drop any expired backing holds outside the mutex.
        drop(expired);
        StoreLease {
            table: Arc::clone(self),
            id,
            active: true,
        }
    }

    /// Release lease `id` immediately. Idempotent: returns `true` if the lease was active.
    pub fn release(&self, id: LeaseId) -> bool {
        let removed = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.remove(id)
        };
        let was_active = removed.is_some();
        drop(removed);
        was_active
    }

    /// Prune all TTL-expired leases and return how many were removed.
    pub fn prune_expired(&self) -> usize {
        let now = Instant::now();
        let expired = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.prune_expired(now)
        };
        let count = expired.len();
        drop(expired);
        count
    }

    /// True if `digest` (bare 64-hex or `sha256:<hex>`) is currently pinned by any active lease.
    pub fn is_object_leased(&self, digest: &str) -> bool {
        let now = Instant::now();
        let normalized = normalize_digest(digest);
        if normalized.is_empty() {
            return false;
        }
        let (leased, expired) = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let expired = state.prune_expired(now);
            let leased = state.object_counts.contains_key(&normalized);
            (leased, expired)
        };
        drop(expired);
        leased
    }

    /// Snapshot of all currently leased object SHA-256 digests.
    pub fn leased_objects(&self) -> BTreeSet<String> {
        let now = Instant::now();
        let (objects, expired) = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let expired = state.prune_expired(now);
            let objects = state.object_counts.keys().cloned().collect();
            (objects, expired)
        };
        drop(expired);
        objects
    }

    /// Snapshot of every currently active lease (excluding any that have passed their TTL).
    pub fn active_leases(&self) -> Vec<LeaseSnapshot> {
        let now = Instant::now();
        let (snapshots, expired) = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let expired = state.prune_expired(now);
            let snapshots = state
                .entries
                .values()
                .map(|entry| LeaseSnapshot {
                    id: entry.id,
                    owner: entry.owner.clone(),
                    scope: entry.scope.clone(),
                    objects: entry.objects.clone(),
                    acquired_at: entry.acquired_at,
                    expires_at: entry.expires_at,
                })
                .collect();
            (snapshots, expired)
        };
        drop(expired);
        snapshots
    }

    /// Number of currently active leases (after pruning expired entries).
    pub fn active_count(&self) -> usize {
        let now = Instant::now();
        let (count, expired) = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let expired = state.prune_expired(now);
            (state.entries.len(), expired)
        };
        drop(expired);
        count
    }

    /// Add additional object digests to an active lease. Returns `false` if the lease is gone.
    ///
    /// Lock ordering invariant: NEVER acquires `gc.lock` (via `Hold::extend`) while holding
    /// `self.state`. Store-backed leases always acquire `gc.lock` BEFORE locking `self.state`
    /// (`gc.lock -> LeaseTable.state`), matching GC and `Store::acquire_lease` to guarantee
    /// AB-BA deadlock freedom.
    pub fn extend_lease(&self, id: LeaseId, digests: impl IntoIterator<Item = String>) -> bool {
        let incoming: Vec<String> = digests
            .into_iter()
            .map(|d| normalize_digest(&d))
            .filter(|d| !d.is_empty())
            .collect();
        let now = Instant::now();
        // Phase 1: short lock on `self.state` only — inspect whether a backing OS `Hold` exists
        // and which digests are new. For standalone tables (no backing `Hold`), update directly.
        let (hold_and_new, expired) = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let expired = state.prune_expired(now);
            let Some(entry) = state.entries.get(&id) else {
                drop(state);
                drop(expired);
                return false;
            };
            let to_add: Vec<String> = incoming
                .into_iter()
                .filter(|d| !entry.objects.contains(d))
                .collect();
            if to_add.is_empty() {
                drop(state);
                drop(expired);
                return true;
            }
            if let Some(hold) = &entry.hold {
                (Some((Arc::clone(hold), to_add)), expired)
            } else {
                let ok = state.extend_in_memory(id, &to_add);
                drop(state);
                drop(expired);
                return ok;
            }
        };
        drop(expired);

        // Phase 2 (store-backed lease): `self.state` is NOT held. Follow global lock order
        // `gc.lock -> LeaseTable.state`.
        let Some((hold, to_add)) = hold_and_new else {
            return true;
        };
        let _fence = hold.acquire();
        let _ = hold.extend(to_add.iter().cloned());
        let now2 = Instant::now();
        let (ok, expired2) = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let expired2 = state.prune_expired(now2);
            let ok = state.extend_in_memory(id, &to_add);
            (ok, expired2)
        };
        drop(expired2);
        drop(_fence);
        drop(hold);
        ok
    }

    /// Update the TTL of an active lease (`None` clears expiration). Returns `false` if gone.
    pub fn renew_lease(&self, id: LeaseId, ttl: Option<Duration>) -> bool {
        let now_wall = SystemTime::now();
        let now_mono = Instant::now();
        let (ok, expired) = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let expired = state.prune_expired(now_mono);
            let ok = match state.entries.get_mut(&id) {
                Some(entry) => {
                    let (expires_at, deadline) = compute_expiry(now_wall, now_mono, ttl);
                    entry.expires_at = expires_at;
                    entry.deadline = deadline;
                    true
                }
                None => false,
            };
            (ok, expired)
        };
        drop(expired);
        ok
    }

    /// Snapshot of a single lease if it is still active.
    pub fn snapshot(&self, id: LeaseId) -> Option<LeaseSnapshot> {
        let now = Instant::now();
        let (snap, expired) = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let expired = state.prune_expired(now);
            let snap = state.entries.get(&id).map(|entry| LeaseSnapshot {
                id: entry.id,
                owner: entry.owner.clone(),
                scope: entry.scope.clone(),
                objects: entry.objects.clone(),
                acquired_at: entry.acquired_at,
                expires_at: entry.expires_at,
            });
            (snap, expired)
        };
        drop(expired);
        snap
    }
}

/// RAII handle to an active pin in a [`LeaseTable`].
///
/// Dropping a [`StoreLease`] (including during stack unwinding from a panic or early error return)
/// automatically releases its pin so no object can remain permanently wedged.
#[derive(Debug)]
pub struct StoreLease {
    table: Arc<LeaseTable>,
    id: LeaseId,
    active: bool,
}

impl StoreLease {
    /// Unique identifier for this lease.
    pub fn id(&self) -> LeaseId {
        self.id
    }

    /// True if this lease is still active (neither explicitly released nor TTL-expired).
    pub fn is_active(&self) -> bool {
        self.active && self.table.snapshot(self.id).is_some()
    }

    /// Snapshot of this lease's metadata and pinned digests, or `None` if already released/expired.
    pub fn snapshot(&self) -> Option<LeaseSnapshot> {
        if !self.active {
            return None;
        }
        self.table.snapshot(self.id)
    }

    /// Owner tag recorded on this lease (e.g. run id, `"read_through"`, `"warm_cache"`).
    pub fn owner(&self) -> Option<String> {
        self.snapshot().map(|s| s.owner)
    }

    /// Scope pinned by this lease.
    pub fn scope(&self) -> Option<LeaseScope> {
        self.snapshot().map(|s| s.scope)
    }

    /// Concrete object digests currently pinned by this lease.
    pub fn objects(&self) -> BTreeSet<String> {
        self.snapshot().map(|s| s.objects).unwrap_or_default()
    }

    /// Pin additional object digests under this same lease.
    pub fn extend_objects(&self, digests: impl IntoIterator<Item = String>) -> bool {
        if !self.active {
            return false;
        }
        self.table.extend_lease(self.id, digests)
    }

    /// Renew or clear the TTL on this lease.
    pub fn renew(&self, ttl: Option<Duration>) -> bool {
        if !self.active {
            return false;
        }
        self.table.renew_lease(self.id, ttl)
    }

    /// Explicitly release this lease now (consuming it). Returns `true` if it was still active.
    pub fn release(mut self) -> bool {
        if !self.active {
            return false;
        }
        self.active = false;
        self.table.release(self.id)
    }
}

impl Drop for StoreLease {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            self.table.release(self.id);
        }
    }
}

/// Normalize a digest string by trimming whitespace and stripping any optional `sha256:` prefix.
pub(crate) fn normalize_digest(raw: &str) -> String {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix("sha256:")
        .unwrap_or(trimmed)
        .to_owned()
}

fn normalize_scope(scope: LeaseScope) -> LeaseScope {
    match scope {
        LeaseScope::Checkpoint(digest) => LeaseScope::Checkpoint(normalize_digest(&digest)),
        LeaseScope::Components { digest, components } => LeaseScope::Components {
            digest: normalize_digest(&digest),
            components,
        },
        LeaseScope::Objects(objects) => LeaseScope::Objects(
            objects
                .into_iter()
                .map(|d| normalize_digest(&d))
                .filter(|d| !d.is_empty())
                .collect(),
        ),
    }
}

/// Process-wide weak registry keyed by canonical store root so independent `Store::open(root)`
/// handles within the same process share one atomic [`LeaseTable`].
pub(crate) fn for_root(root: &Path) -> Arc<LeaseTable> {
    static REGISTRY: OnceLock<Mutex<HashMap<PathBuf, Weak<LeaseTable>>>> = OnceLock::new();
    let registry = REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = registry.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(existing) = map.get(root).and_then(Weak::upgrade) {
        return existing;
    }
    if map.len() >= 32 {
        map.retain(|_, weak| weak.strong_count() > 0);
    }
    let table = LeaseTable::new();
    map.insert(root.to_path_buf(), Arc::downgrade(&table));
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn fake_digest(tag: u8) -> String {
        format!("{tag:02x}").repeat(32)
    }

    #[test]
    fn raii_drop_and_panic_unwind_release_leases_with_zero_leaks() {
        let table = LeaseTable::new();
        let d1 = fake_digest(0x11);
        let d2 = fake_digest(0x22);

        // Normal early drop releases cleanly.
        {
            let lease = table.acquire(
                LeaseScope::Objects(BTreeSet::from([d1.clone()])),
                BTreeSet::from([d1.clone()]),
                "run-normal",
                None,
            );
            assert!(lease.is_active());
            assert_eq!(table.active_count(), 1);
            assert!(table.is_object_leased(&d1));
            assert!(table.is_object_leased(&format!("sha256:{d1}")));
        }
        assert_eq!(table.active_count(), 0);
        assert!(!table.is_object_leased(&d1));

        // Panic/unwind MUST still drop the StoreLease cleanly.
        let table_for_panic = Arc::clone(&table);
        let d2_for_panic = d2.clone();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _lease = table_for_panic.acquire(
                LeaseScope::Checkpoint(d2_for_panic.clone()),
                BTreeSet::from([d2_for_panic.clone()]),
                "run-panicked",
                None,
            );
            assert_eq!(table_for_panic.active_count(), 1);
            assert!(table_for_panic.is_object_leased(&d2_for_panic));
            panic!("simulated mid-load panic");
        }));
        assert!(panicked.is_err());
        assert_eq!(
            table.active_count(),
            0,
            "panicking while holding StoreLease must never leak pins"
        );
        assert!(!table.is_object_leased(&d2));
        assert!(table.active_leases().is_empty());
    }

    #[test]
    fn overlapping_leases_refcount_shared_digests_and_respect_ttl() {
        let table = LeaseTable::new();
        let shared = fake_digest(0xAA);
        let only_b = fake_digest(0xBB);

        let lease_a = table.acquire(
            LeaseScope::Objects(BTreeSet::from([shared.clone()])),
            BTreeSet::from([shared.clone()]),
            "run-a",
            None,
        );
        let lease_b = table.acquire(
            LeaseScope::Objects(BTreeSet::from([shared.clone(), only_b.clone()])),
            BTreeSet::from([shared.clone(), only_b.clone()]),
            "run-b",
            Some(Duration::from_millis(30)),
        );

        assert_eq!(table.active_count(), 2);
        assert!(table.is_object_leased(&shared));
        assert!(table.is_object_leased(&only_b));

        // Wait for lease_b's TTL to expire even before lease_b is dropped.
        thread::sleep(Duration::from_millis(50));
        assert_eq!(table.active_count(), 1);
        assert!(table.is_object_leased(&shared), "lease_a still pins shared");
        assert!(!table.is_object_leased(&only_b), "expired lease_b must stop pinning only_b");
        assert!(!lease_b.is_active());

        // Dropping an already-expired lease is idempotent and does not underflow refcounts.
        drop(lease_b);
        assert_eq!(table.active_count(), 1);
        assert!(table.is_object_leased(&shared));

        assert!(lease_a.release());
        assert_eq!(table.active_count(), 0);
        assert!(!table.is_object_leased(&shared));
    }

    #[test]
    fn extend_and_renew_update_active_lease_atomically() {
        let table = LeaseTable::new();
        let d1 = fake_digest(0x01);
        let d2 = fake_digest(0x02);
        let lease = table.acquire(
            LeaseScope::Checkpoint(d1.clone()),
            BTreeSet::from([d1.clone()]),
            "read_through",
            Some(Duration::from_secs(60)),
        );
        assert!(lease.extend_objects([format!("sha256:{d2}")]));
        assert!(table.is_object_leased(&d2));
        assert!(lease.objects().contains(&d2));
        assert!(lease.renew(None));
        assert!(lease.snapshot().unwrap().expires_at.is_none());
        drop(lease);
        assert!(!table.is_object_leased(&d1));
        assert!(!table.is_object_leased(&d2));
    }

    #[test]
    fn ttl_duration_overflow_never_expires_immediately() {
        let table = LeaseTable::new();
        let d = fake_digest(0x77);
        let lease = table.acquire(
            LeaseScope::Objects(BTreeSet::from([d.clone()])),
            BTreeSet::from([d.clone()]),
            "overflow-ttl",
            Some(Duration::MAX),
        );
        assert!(lease.is_active(), "Duration::MAX TTL must never expire immediately");
        assert!(table.is_object_leased(&d));
        assert!(lease.snapshot().unwrap().expires_at.is_none());
        assert!(lease.renew(Some(Duration::MAX)));
        assert!(lease.is_active());
    }

    #[test]
    fn concurrent_extend_objects_vs_collect_garbage_never_deadlocks_and_pins_from_empty_scope() {
        use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
        use crate::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

        // Start from an EMPTY scope so `Store::acquire_lease` must still create a backing `Hold`.
        let lease = Arc::new(
            store
                .acquire_lease(LeaseScope::Objects(BTreeSet::new()), "extend-stress", None)
                .unwrap(),
        );
        let blobs: Vec<_> = (0..32u8)
            .map(|i| {
                let obj = store.put_bytes(&vec![i.wrapping_add(1); 1024]).unwrap();
                let old = SystemTime::now()
                    .checked_sub(Duration::from_secs(7200))
                    .unwrap();
                platform::durable::set_times(
                    &store.path(&obj).unwrap(),
                    std::fs::FileTimes::new().set_modified(old),
                )
                .unwrap();
                obj
            })
            .collect();

        // Pin blob 0 immediately before GC starts so we verify both pin persistence and lock order.
        assert!(lease.extend_objects([blobs[0].sha256.clone()]));

        let stop = Arc::new(AtomicBool::new(false));
        let gc_store = store.clone();
        let gc_stop = Arc::clone(&stop);
        let gc_thread = thread::spawn(move || {
            for _ in 0..80 {
                if gc_stop.load(AtomicOrdering::Acquire) {
                    break;
                }
                let _ = gc_store.collect_garbage(u64::MAX, Duration::ZERO);
                thread::yield_now();
            }
        });

        let extend_lease_a = Arc::clone(&lease);
        let digests_a: Vec<String> = blobs[1..16].iter().map(|o| o.sha256.clone()).collect();
        let extend_a = thread::spawn(move || {
            for d in digests_a {
                assert!(extend_lease_a.extend_objects([d]));
                thread::yield_now();
            }
        });

        let extend_lease_b = Arc::clone(&lease);
        let digests_b: Vec<String> = blobs[16..].iter().map(|o| o.sha256.clone()).collect();
        let extend_b = thread::spawn(move || {
            for d in digests_b {
                assert!(extend_lease_b.extend_objects([d]));
                thread::yield_now();
            }
        });

        extend_a.join().unwrap();
        extend_b.join().unwrap();
        stop.store(true, AtomicOrdering::Release);
        gc_thread.join().unwrap();

        // Blob 0 (extended onto the initially-empty lease before GC) must survive both in-memory
        // and cross-process hold protection!
        assert!(store.holds(&blobs[0]), "blob extended onto initially-empty lease must survive GC");
        assert!(store.leases().is_object_leased(&blobs[0].sha256));
    }
}
