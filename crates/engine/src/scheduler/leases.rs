//! Bounded per-worker-incarnation TensorFS lease registry (`C2`).
//!
//! Single authority owning resident TensorFS [`tensorfs::store::StoreWriter`] leases for permanent
//! `NodeScheduler` workers and standalone workers (`cozy-llama`, CPU, `.wasm`):
//! - At most 1 active resident lease ID per `(WorkerLeaseOwner, construction)`.
//! - Prewarm / cold `Load` keep an armed [`LoadLeaseAttempt::Pending`] guard until acknowledged
//!   (`reply.ok && quiescent`); refusals and RPC errors release immediately.
//! - Warm hits reuse the resident lease when `(owner, construction)` covers the exact digests.
//! - Unload moves resident leases to `unloading` until confirmed unloaded (FIFO `Hello` barrier
//!   confirming absence from `hello.active_leases`, or standalone release) or worker exit.
//! - Worker exit, kill, retirement, or incarnation advance marks that incarnation retired and
//!   releases all resident & unloading leases, rejecting any racing late `Load` commit.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use executor_api::PhysicalGpuId;
use crate::storage::SharedStoreWriter;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum WorkerLeaseOwner {
    Permanent { gpu: PhysicalGpuId, incarnation: u64 },
    Standalone { pid: u32, incarnation: u64 },
}

impl WorkerLeaseOwner {
    /// Preserve `-pid-{pid}` parsed by `tensorfs::store::writer::LeaseGate::holders`.
    fn worker_id(&self, pid: Option<u32>, label: &str) -> String {
        match self {
            Self::Permanent { gpu, incarnation } => match pid {
                Some(p) => format!("gpu-{gpu}-inc-{incarnation}-{label}-pid-{p}"),
                None => format!("gpu-{gpu}-inc-{incarnation}-{label}"),
            },
            Self::Standalone { pid, incarnation } => format!("standalone-inc-{incarnation}-{label}-pid-{pid}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ResidentLease { lease_id: String, construction: String, digests: BTreeSet<String> }

/// Armed RAII guard for one TensorFS lease ID; releases on `Drop` unless disarmed.
pub(crate) struct ScopedLeaseGuard {
    writer_slot: Option<Arc<Mutex<Option<SharedStoreWriter>>>>,
    lease_id: Option<String>,
}
impl ScopedLeaseGuard {
    pub(crate) fn empty() -> Self { Self { writer_slot: None, lease_id: None } }
    pub(crate) fn lease_ids(&self) -> Vec<String> { self.lease_id.iter().cloned().collect() }
    pub(crate) fn disarm(&mut self) -> Option<String> { self.writer_slot = None; self.lease_id.take() }
}
impl Drop for ScopedLeaseGuard {
    fn drop(&mut self) {
        if let (Some(slot), Some(id)) = (self.writer_slot.take(), self.lease_id.take()) {
            release_ids_via_slot(&slot, &[id]);
        }
    }
}

/// Guarded result of preparing a TensorFS lease for a worker `Load` (cold load or prewarm).
pub(crate) enum LoadLeaseAttempt {
    None,
    Reused { lease_id: String },
    Pending { table: Arc<WorkerLeaseTable>, key: (WorkerLeaseOwner, String), digests: BTreeSet<String>, guard: ScopedLeaseGuard },
}
impl LoadLeaseAttempt {
    pub(crate) fn lease_ids(&self) -> Vec<String> {
        match self {
            Self::None => Vec::new(),
            Self::Reused { lease_id } => vec![lease_id.clone()],
            Self::Pending { guard, .. } => guard.lease_ids(),
        }
    }
    pub(crate) fn commit(self) -> Option<String> {
        match self {
            Self::None => None,
            Self::Reused { lease_id } => Some(lease_id),
            Self::Pending { table, key, digests, mut guard } => {
                let lease_id = guard.disarm()?;
                let construction = key.1.clone();
                table.commit_resident(key, ResidentLease { lease_id: lease_id.clone(), construction, digests }).then_some(lease_id)
            }
        }
    }
}

/// Bounded cap on retained `(pid, incarnation)` tombstones for exited standalone executors.
const MAX_RETIRED_STANDALONE: usize = 4_096;

#[derive(Default)]
struct LeaseTableState {
    resident: BTreeMap<(WorkerLeaseOwner, String), ResidentLease>,
    unloading: BTreeMap<WorkerLeaseOwner, BTreeMap<String, ResidentLease>>,
    retired_permanent: BTreeMap<PhysicalGpuId, u64>,
    retired_standalone: BTreeSet<(u32, u64)>,
    retired_standalone_order: VecDeque<(u32, u64)>,
}
impl LeaseTableState {
    fn is_retired(&self, owner: &WorkerLeaseOwner) -> bool {
        match owner {
            WorkerLeaseOwner::Permanent { gpu, incarnation } => self.retired_permanent.get(gpu).is_some_and(|&r| *incarnation <= r),
            WorkerLeaseOwner::Standalone { pid, incarnation } => self.retired_standalone.contains(&(*pid, *incarnation)),
        }
    }
    fn mark_retired(&mut self, owner: &WorkerLeaseOwner) {
        match owner {
            WorkerLeaseOwner::Permanent { gpu, incarnation } => {
                let entry = self.retired_permanent.entry(gpu.clone()).or_insert(0);
                *entry = (*entry).max(*incarnation);
            }
            WorkerLeaseOwner::Standalone { pid, incarnation } => {
                let key = (*pid, *incarnation);
                if self.retired_standalone.insert(key) {
                    self.retired_standalone_order.push_back(key);
                    while self.retired_standalone.len() > MAX_RETIRED_STANDALONE {
                        let Some(evicted) = self.retired_standalone_order.pop_front() else { break };
                        self.retired_standalone.remove(&evicted);
                    }
                }
            }
        }
    }
    fn take_resident_where(&mut self, pred: impl Fn(&WorkerLeaseOwner, &str) -> bool) -> Vec<String> {
        let keys: Vec<_> = self.resident.keys().filter(|(o, c)| pred(o, c)).cloned().collect();
        keys.into_iter().filter_map(|k| self.resident.remove(&k).map(|r| r.lease_id)).collect()
    }
}

/// Single-authority registry of bounded per-worker-incarnation TensorFS leases (`C2`).
/// Lock order: NEVER lock `writer` / `StoreWriter` while holding `state`.
pub(crate) struct WorkerLeaseTable {
    writer: Arc<Mutex<Option<SharedStoreWriter>>>,
    next_standalone_incarnation: AtomicU64,
    state: Mutex<LeaseTableState>,
}
impl Default for WorkerLeaseTable {
    fn default() -> Self { Self::new(Arc::new(Mutex::new(None))) }
}
impl WorkerLeaseTable {
    pub(crate) fn new(writer: Arc<Mutex<Option<SharedStoreWriter>>>) -> Self {
        Self { writer, next_standalone_incarnation: AtomicU64::new(1), state: Mutex::new(LeaseTableState::default()) }
    }
    /// Allocate a strictly monotonic non-zero incarnation for a standalone executor (`cozy-llama`,
    /// CPU, `.wasm`) so OS PID reuse never collides with a retired `(pid, old_incarnation)`.
    pub(crate) fn next_standalone_incarnation(&self) -> u64 {
        self.next_standalone_incarnation.fetch_add(1, Ordering::Relaxed)
    }
    fn state(&self) -> MutexGuard<'_, LeaseTableState> { self.state.lock().unwrap_or_else(PoisonError::into_inner) }
    pub(crate) fn set_store_writer(&self, writer: SharedStoreWriter) { *self.writer.lock().unwrap_or_else(PoisonError::into_inner) = Some(writer); }
    pub(crate) fn clear_store_writer(&self) { self.writer.lock().unwrap_or_else(PoisonError::into_inner).take(); }
    fn current_writer(&self) -> Option<SharedStoreWriter> { self.writer.lock().unwrap_or_else(PoisonError::into_inner).clone() }

    fn acquire_raw(&self, digests: &BTreeSet<String>, worker_id: String) -> io::Result<Option<ScopedLeaseGuard>> {
        let Some(writer) = (!digests.is_empty()).then(|| self.current_writer()).flatten() else { return Ok(None) };
        let id = writer.lock().unwrap_or_else(PoisonError::into_inner)
            .acquire_lease(digests.iter().cloned(), worker_id).map_err(crate::storage::io_error)?;
        Ok(Some(ScopedLeaseGuard { writer_slot: Some(Arc::clone(&self.writer)), lease_id: Some(id) }))
    }

    pub(crate) fn register_permanent_owner(&self, gpu: &PhysicalGpuId, incarnation: u64) -> Vec<String> {
        let ids = {
            let mut st = self.state();
            if incarnation > 1 {
                let prev = st.retired_permanent.entry(gpu.clone()).or_insert(0);
                *prev = (*prev).max(incarnation.saturating_sub(1));
            }
            let stale = |o: &WorkerLeaseOwner| matches!(o, WorkerLeaseOwner::Permanent { gpu: g, incarnation: i } if g == gpu && *i != incarnation);
            let mut out = st.take_resident_where(|o, _| stale(o));
            let stale_u: Vec<_> = st.unloading.keys().filter(|o| stale(o)).cloned().collect();
            for o in stale_u { if let Some(m) = st.unloading.remove(&o) { out.extend(m.into_keys()); } }
            out
        };
        release_ids_via_slot(&self.writer, &ids);
        ids
    }

    pub(crate) fn prepare_load_lease(
        self: &Arc<Self>, owner: &WorkerLeaseOwner, pid: Option<u32>, construction: &str, raw_digests: &BTreeSet<String>,
    ) -> io::Result<LoadLeaseAttempt> {
        let (digests, key) = (normalize_digests(raw_digests), (owner.clone(), construction.to_owned()));
        {
            let st = self.state();
            if st.is_retired(owner) {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, format!("worker lease owner {owner:?} already exited")));
            }
            if digests.is_empty() {
                return Ok(st.resident.get(&key).map_or(LoadLeaseAttempt::None, |r| LoadLeaseAttempt::Reused { lease_id: r.lease_id.clone() }));
            }
            if let Some(existing) = st.resident.get(&key).filter(|r| r.digests == digests) {
                return Ok(LoadLeaseAttempt::Reused { lease_id: existing.lease_id.clone() });
            }
        }
        let Some(guard) = self.acquire_raw(&digests, owner.worker_id(pid, construction))? else { return Ok(LoadLeaseAttempt::None) };
        Ok(LoadLeaseAttempt::Pending { table: Arc::clone(self), key, digests, guard })
    }

    pub(crate) fn ensure_warm_lease(
        self: &Arc<Self>, owner: &WorkerLeaseOwner, pid: Option<u32>, construction: &str, raw_digests: &BTreeSet<String>,
    ) -> io::Result<Option<String>> {
        Ok(self.prepare_load_lease(owner, pid, construction, raw_digests)?.commit())
    }

    fn commit_resident(&self, key: (WorkerLeaseOwner, String), rec: ResidentLease) -> bool {
        let (ok, drop_ids) = {
            let mut st = self.state();
            if st.is_retired(&key.0) {
                (false, vec![rec.lease_id])
            } else {
                let prev = st.resident.insert(key, rec.clone()).filter(|p| p.lease_id != rec.lease_id).map(|p| p.lease_id).into_iter().collect();
                (true, prev)
            }
        };
        release_ids_via_slot(&self.writer, &drop_ids);
        ok
    }

    pub(crate) fn uncovered_digests(&self, owner: &WorkerLeaseOwner, construction: &str, raw_digests: &BTreeSet<String>) -> BTreeSet<String> {
        let mut needed = normalize_digests(raw_digests);
        if let Some(existing) = (!needed.is_empty()).then(|| self.state()).and_then(|st| st.resident.get(&(owner.clone(), construction.to_owned())).cloned()) {
            needed.retain(|d| !existing.digests.contains(d));
        }
        needed
    }

    pub(crate) fn acquire_scoped_lease(
        &self, owner: &WorkerLeaseOwner, pid: Option<u32>, label: &str, raw_digests: &BTreeSet<String>,
    ) -> io::Result<ScopedLeaseGuard> {
        let digests = normalize_digests(raw_digests);
        if digests.is_empty() || self.current_writer().is_none() { return Ok(ScopedLeaseGuard::empty()); }
        if self.state().is_retired(owner) {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, format!("worker lease owner {owner:?} already exited")));
        }
        Ok(self.acquire_raw(&digests, owner.worker_id(pid, label))?.unwrap_or_else(ScopedLeaseGuard::empty))
    }

    pub(crate) fn begin_unload(&self, owner: &WorkerLeaseOwner, constructions: &[String]) -> Vec<String> {
        let mut st = self.state();
        let mut pending = Vec::new();
        for c in constructions {
            if let Some(rec) = st.resident.remove(&(owner.clone(), c.clone())) {
                st.unloading.entry(owner.clone()).or_default().insert(rec.lease_id.clone(), rec);
            }
            if let Some(u) = st.unloading.get(owner) {
                for r in u.values().filter(|r| &r.construction == c) {
                    if !pending.contains(&r.lease_id) {
                        pending.push(r.lease_id.clone());
                    }
                }
            }
        }
        pending
    }

    pub(crate) fn reconcile_unloading_from_hello(&self, owner: &WorkerLeaseOwner, worker_active_leases: &[String]) -> Vec<String> {
        let active: BTreeSet<&str> = worker_active_leases.iter().map(String::as_str).collect();
        let ids = {
            let mut st = self.state();
            let mut confirmed = Vec::new();
            let mut empty = false;
            if let Some(pending) = st.unloading.get_mut(owner) {
                let done: Vec<String> = pending.keys().filter(|id| !active.contains(id.as_str())).cloned().collect();
                for id in done { if pending.remove(&id).is_some() { confirmed.push(id); } }
                empty = pending.is_empty();
            }
            if empty { st.unloading.remove(owner); }
            confirmed
        };
        release_ids_via_slot(&self.writer, &ids);
        ids
    }

    pub(crate) fn release_construction_now(&self, owner: &WorkerLeaseOwner, construction: &str) -> Vec<String> {
        let ids: Vec<String> = self.state().resident.remove(&(owner.clone(), construction.to_owned())).map(|r| r.lease_id).into_iter().collect();
        release_ids_via_slot(&self.writer, &ids);
        ids
    }

    pub(crate) fn release_standalone_pid_constructions(&self, pid: u32, constructions: &[String]) -> Vec<String> {
        let ids = self.state().take_resident_where(|o, c| matches!(o, WorkerLeaseOwner::Standalone { pid: p, .. } if *p == pid) && constructions.iter().any(|x| x == c));
        release_ids_via_slot(&self.writer, &ids);
        ids
    }

    pub(crate) fn release_owner(&self, owner: &WorkerLeaseOwner) -> Vec<String> {
        let ids = {
            let mut st = self.state();
            st.mark_retired(owner);
            let mut out = st.take_resident_where(|o, _| o == owner);
            if let Some(p) = st.unloading.remove(owner) { out.extend(p.into_keys()); }
            out
        };
        release_ids_via_slot(&self.writer, &ids);
        ids
    }

    pub(crate) fn release_all(&self) -> Vec<String> {
        let ids = {
            let mut st = self.state();
            let mut out: Vec<String> = std::mem::take(&mut st.resident).into_values().map(|r| r.lease_id).collect();
            for p in std::mem::take(&mut st.unloading).into_values() { out.extend(p.into_keys()); }
            out
        };
        release_ids_via_slot(&self.writer, &ids);
        ids
    }

    pub(crate) fn active_lease_ids(&self) -> BTreeSet<String> {
        let st = self.state();
        let mut out: BTreeSet<String> = st.resident.values().map(|r| r.lease_id.clone()).collect();
        for p in st.unloading.values() { out.extend(p.keys().cloned()); }
        out
    }

    pub(crate) fn resident_constructions(&self, owner: &WorkerLeaseOwner) -> Vec<String> {
        self.state().resident.keys().filter(|(o, _)| o == owner).map(|(_, c)| c.clone()).collect()
    }

    pub(crate) fn unloading_constructions(&self, owner: &WorkerLeaseOwner) -> Vec<String> {
        self.state().unloading.get(owner)
            .map(|m| m.values().map(|r| r.construction.clone()).collect())
            .unwrap_or_default()
    }

    pub(crate) fn has_resident(&self, owner: &WorkerLeaseOwner, construction: &str) -> bool {
        self.state().resident.contains_key(&(owner.clone(), construction.to_owned()))
    }

    #[cfg(test)]
    pub(crate) fn owner_lease_ids(&self, owner: &WorkerLeaseOwner) -> BTreeSet<String> {
        let st = self.state();
        let mut out: BTreeSet<String> = st.resident.iter().filter(|((o, _), _)| o == owner).map(|(_, r)| r.lease_id.clone()).collect();
        if let Some(p) = st.unloading.get(owner) { out.extend(p.keys().cloned()); }
        out
    }
}

fn normalize_digests(raw: &BTreeSet<String>) -> BTreeSet<String> {
    raw.iter().map(|d| d.trim().trim_start_matches("sha256:")).filter(|d| tensorfs::format::is_digest(d)).map(str::to_owned).collect()
}

fn release_ids_via_slot(slot: &Arc<Mutex<Option<SharedStoreWriter>>>, ids: &[String]) {
    if ids.is_empty() { return; }
    let Some(writer) = slot.lock().unwrap_or_else(PoisonError::into_inner).clone() else { return };
    let mut guard = writer.lock().unwrap_or_else(PoisonError::into_inner);
    for id in ids { let _ = guard.release_lease(id); }
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;
    use tensorfs::store::{StoreWriter, StoreWriterOptions};

    pub(crate) fn open_active_writer(dir: &std::path::Path) -> SharedStoreWriter {
        let mut w = StoreWriter::open_with_options(dir, StoreWriterOptions { zero_trace: false, ..Default::default() }).expect("open");
        w.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).expect("reconcile");
        Arc::new(Mutex::new(w))
    }

    pub(crate) fn lease_snapshot(writer: &SharedStoreWriter) -> (BTreeSet<String>, u64) {
        let w = writer.lock().unwrap();
        let store = w.store();
        let bytes = w.leased_digests().iter().map(|sha| std::fs::symlink_metadata(store.object_path(sha)).map(|m| m.len()).unwrap_or(0)).sum();
        (w.active_lease_ids(), bytes)
    }

    pub(crate) fn lease_counts(writer: &SharedStoreWriter) -> (usize, u64) {
        let (ids, bytes) = lease_snapshot(writer);
        (ids.len(), bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::{lease_counts, lease_snapshot, open_active_writer};
    use super::*;
    use std::time::Duration;

    #[test]
    fn resident_lease_bounds_ids_rejects_retired_commits_and_tracks_confirmed_unload() {
        let dir = tempfile::tempdir().expect("tempdir");
        let writer = open_active_writer(dir.path());
        let handle = writer.lock().unwrap().handle();
        let obj_a = handle.put_bytes(&vec![0x11u8; 4096]).expect("put a");
        let obj_b = handle.put_bytes(&vec![0x22u8; 8192]).expect("put b");
        let digests_a = BTreeSet::from([obj_a.sha256.clone()]);
        let digests_ab = BTreeSet::from([obj_a.sha256.clone(), obj_b.sha256.clone()]);
        let gpu0 = PhysicalGpuId::new("GPU-00000000-0000-0000-0000-000000000000");
        let owner = WorkerLeaseOwner::Permanent { gpu: gpu0.clone(), incarnation: 1 };

        let table = Arc::new(WorkerLeaseTable::default());
        table.set_store_writer(Arc::clone(&writer));
        table.register_permanent_owner(&gpu0, 1);

        {
            let pending = table.prepare_load_lease(&owner, Some(1001), "c-flux", &digests_a).expect("prepare");
            assert_eq!(pending.lease_ids().len(), 1);
            assert_eq!(lease_counts(&writer), (1, 4096));
        }
        assert_eq!(lease_counts(&writer), (0, 0));

        let id1 = table.prepare_load_lease(&owner, Some(1001), "c-flux", &digests_a).expect("prepare").commit().expect("id1");
        for _ in 0..100 {
            assert_eq!(table.ensure_warm_lease(&owner, Some(1001), "c-flux", &digests_a).expect("warm").as_deref(), Some(id1.as_str()));
        }
        assert_eq!(lease_snapshot(&writer), (BTreeSet::from([id1.clone()]), 4096));
        let id2 = table.prepare_load_lease(&owner, Some(1001), "c-flux", &digests_ab).expect("swap").commit().expect("id2");
        assert_ne!(id1, id2);
        assert_eq!(lease_snapshot(&writer), (BTreeSet::from([id2.clone()]), 12288));

        assert_eq!(table.begin_unload(&owner, &["c-flux".into()]), vec![id2.clone()]);
        assert!(table.reconcile_unloading_from_hello(&owner, &[id2.clone()]).is_empty());
        assert_eq!(lease_counts(&writer), (1, 12288));
        assert_eq!(table.reconcile_unloading_from_hello(&owner, &[]), vec![id2]);
        assert_eq!(lease_counts(&writer), (0, 0));

        let racing = table.prepare_load_lease(&owner, Some(1001), "c-race", &digests_a).expect("race");
        table.release_owner(&owner);
        assert!(racing.commit().is_none());
        assert_eq!(lease_counts(&writer), (0, 0));
        let gc = writer.lock().unwrap().gc(u64::MAX, Duration::ZERO).expect("gc");
        assert_eq!(gc.bytes, 12288);
        assert_eq!(writer.lock().unwrap().disk_budget().expect("budget").model_bytes, 0);
    }

    #[test]
    fn standalone_reused_pid_with_fresh_incarnation_succeeds_and_retired_set_is_bounded() {
        let dir = tempfile::tempdir().expect("tempdir");
        let writer = open_active_writer(dir.path());
        let handle = writer.lock().unwrap().handle();
        let obj_a = handle.put_bytes(&vec![0x33u8; 4096]).expect("put a");
        let obj_b = handle.put_bytes(&vec![0x44u8; 8192]).expect("put b");
        let (digests_a, digests_b) = (BTreeSet::from([obj_a.sha256]), BTreeSet::from([obj_b.sha256]));
        let table = Arc::new(WorkerLeaseTable::default());
        table.set_store_writer(Arc::clone(&writer));

        let inc1 = table.next_standalone_incarnation();
        assert_eq!(inc1, 1);
        let old_owner = WorkerLeaseOwner::Standalone { pid: 4242, incarnation: inc1 };
        let id1 = table.prepare_load_lease(&old_owner, Some(4242), "c-llama", &digests_a).expect("old").commit().expect("id1");
        assert_eq!(lease_snapshot(&writer), (BTreeSet::from([id1]), 4096));

        let racing = table.prepare_load_lease(&old_owner, Some(4242), "c-race", &digests_b).expect("race");
        table.release_owner(&old_owner);
        assert!(racing.commit().is_none());
        assert_eq!(lease_counts(&writer), (0, 0));
        assert_eq!(table.prepare_load_lease(&old_owner, Some(4242), "c-llama", &digests_a).err().map(|e| e.kind()), Some(io::ErrorKind::BrokenPipe));

        // OS reuses PID 4242 for a new standalone child: fresh monotonic incarnation succeeds.
        let inc2 = table.next_standalone_incarnation();
        assert_eq!(inc2, 2);
        let new_owner = WorkerLeaseOwner::Standalone { pid: 4242, incarnation: inc2 };
        let id2 = table.prepare_load_lease(&new_owner, Some(4242), "c-llama", &digests_a).expect("new").commit().expect("id2");
        let scoped = table.acquire_scoped_lease(&new_owner, Some(4242), "invoke-2", &digests_b).expect("scoped");
        assert_eq!(lease_counts(&writer), (2, 12288));
        drop(scoped);
        assert_eq!(lease_snapshot(&writer), (BTreeSet::from([id2]), 4096));

        // Old incarnation stays retired and duplicate retirement leaves new_owner intact.
        assert_eq!(table.acquire_scoped_lease(&old_owner, Some(4242), "stale", &digests_a).err().map(|e| e.kind()), Some(io::ErrorKind::BrokenPipe));
        assert!(table.release_owner(&old_owner).is_empty() && table.has_resident(&new_owner, "c-llama"));
        table.release_owner(&new_owner);
        assert_eq!(lease_counts(&writer), (0, 0));

        // Bounding check: retiring beyond MAX_RETIRED_STANDALONE stays capped via FIFO eviction.
        let mut last_owner = None;
        for i in 0..(MAX_RETIRED_STANDALONE + 256) {
            let owner = WorkerLeaseOwner::Standalone { pid: 10_000 + (i as u32), incarnation: table.next_standalone_incarnation() };
            table.release_owner(&owner);
            last_owner = Some(owner);
        }
        let counts = { let st = table.state(); (st.retired_standalone.len(), st.retired_standalone_order.len()) };
        assert_eq!(counts, (MAX_RETIRED_STANDALONE, MAX_RETIRED_STANDALONE));
        let last_owner = last_owner.expect("last_owner");
        assert_eq!(table.prepare_load_lease(&last_owner, Some(99_999), "c-llama", &digests_a).err().map(|e| e.kind()), Some(io::ErrorKind::BrokenPipe));
    }
}
