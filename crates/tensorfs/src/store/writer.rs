//! Single-writer TensorFS store authority (`tfs-315`, `tfs-316`):
//! `!Clone` [`StoreWriter`] holding exclusive `<root>/owner.lock` (`STORE_BUSY`), unified
//! [`DiskBudget`] (`Model | Partial | Staging | Derived`), fail-closed
//! [`crate::ExecLayout::validate_header`] on publish/ingest, durable pinned `leases/<id>.json`
//! (in-memory under `zero_trace`), and `WriterState::Reconciling -> Active` boot safety gate.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use super::gc::Collected;
use super::retention::list;
use super::{fail, invalid, normalize_digest, platform, Error, Partial, Result, Store};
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
    pub swept_orphan_partials: usize, pub swept_orphan_staging: usize,
}
#[derive(Clone, Debug, Default)]
pub struct StoreWriterOptions {
    pub zero_trace: bool, pub budget_limit_bytes: Option<u64>,
    pub derived_dir: Option<PathBuf>, pub take_over_holder: Option<String>,
}
#[derive(Debug)]
pub(crate) struct OwnerLock(File);
impl OwnerLock {
    pub(crate) fn acquire(real: &Path, take_over_holder: Option<&str>) -> Result<Self> {
        let lock_path = real.join(OWNER_LOCK);
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(false)
            .open(&lock_path).map_err(fail("open", &lock_path))?;
        if !platform::lock::try_claim(&file).map_err(platform("lock", &lock_path))? {
            match take_over_holder {
                Some(h) => tracing::warn!("tensorfs: {} owner.lock held by {h}; taking over", real.display()),
                None => return Err(Error::StoreBusy { path: real.to_path_buf() }),
            }
        }
        Ok(Self(file))
    }
}
impl Drop for OwnerLock { fn drop(&mut self) { let _ = self.0.unlock(); } }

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
    pub(crate) fn is_reconciling(&self) -> bool { self.state == WriterState::Reconciling }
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

/// Single-writer authority for a TensorFS store root (`!Clone`; wrap in `Arc<Mutex<_>>` only at
/// the single daemon owner).
#[derive(Debug)]
pub struct StoreWriter {
    store: Store, _owner_lock: OwnerLock, gate: Arc<Mutex<LeaseGate>>, zero_trace: bool,
    budget_limit_bytes: Option<u64>, derived_dir: Option<PathBuf>, staging_dirs: Vec<PathBuf>,
}

impl StoreWriter {
    pub fn open_exclusive(root: impl Into<PathBuf>) -> Result<Self> { Self::open_with_options(root, StoreWriterOptions::default()) }

    pub fn open_with_options(root: impl Into<PathBuf>, options: StoreWriterOptions) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root).map_err(fail("create", &root))?;
        let real = platform::durable::canonical(&root).map_err(platform("resolve", &root))?;
        let _owner_lock = OwnerLock::acquire(&real, options.take_over_holder.as_deref())?;
        let persisted = if options.zero_trace { BTreeMap::new() } else {
            let dir = real.join(LEASES_DIR);
            fs::create_dir_all(&dir).map_err(fail("create", &dir))?;
            load_persisted_leases(&dir)?
        };
        let gate = Arc::new(Mutex::new(LeaseGate::reconciling(persisted)));
        let store = Store::open_with_gate(&real, Arc::clone(&gate))?;
        Ok(Self { store, _owner_lock, gate, zero_trace: options.zero_trace, budget_limit_bytes: options.budget_limit_bytes, derived_dir: options.derived_dir, staging_dirs: Vec::new() })
    }

    fn gate(&self) -> MutexGuard<'_, LeaseGate> { self.gate.lock().unwrap_or_else(PoisonError::into_inner) }
    pub fn root(&self) -> &Path { self.store.root() }
    pub fn store(&self) -> &Store { &self.store }
    pub fn state(&self) -> WriterState { self.gate().state }
    pub fn is_reconciling(&self) -> bool { self.state() == WriterState::Reconciling }
    pub fn active_lease_ids(&self) -> BTreeSet<LeaseId> { self.gate().leases.keys().cloned().collect() }
    pub fn leased_digests(&self) -> BTreeSet<String> { self.gate().leased_digests() }
    pub fn add_staging_dir(&mut self, dir: PathBuf) { if !self.staging_dirs.contains(&dir) { self.staging_dirs.push(dir); } }

    pub fn disk_budget(&self) -> Result<DiskBudget> {
        let model_bytes = self.store.objects()?.values().map(|(len, _)| *len).sum();
        let (mut partial_bytes, mut staging_bytes) = (0u64, 0u64);
        for entry in list(&self.root().join("tmp"))? {
            if entry.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("partial-")) {
                if let Ok(m) = fs::symlink_metadata(&entry) { if m.is_file() { partial_bytes = partial_bytes.saturating_add(m.len()); } }
            } else { staging_bytes = staging_bytes.saturating_add(tree_bytes(&entry)); }
        }
        for dir in &self.staging_dirs { staging_bytes = staging_bytes.saturating_add(tree_bytes(dir)); }
        let derived_bytes = self.derived_dir.as_deref().map_or_else(|| crate::derived::usage_on(self.root()), crate::derived::dir_bytes);
        Ok(DiskBudget { model_bytes, partial_bytes, staging_bytes, derived_bytes, limit_bytes: self.budget_limit_bytes })
    }

    pub fn acquire_lease(&mut self, digests: impl IntoIterator<Item = String>, worker_id: impl Into<String>) -> Result<LeaseId> {
        let mut normalized = BTreeSet::new();
        for raw in digests {
            let sha = normalize_digest(&raw);
            if !is_digest(sha) { return Err(invalid(self.root(), format!("{raw:?} is not a sha256 digest"))); }
            normalized.insert(sha.to_owned());
        }
        let lease_id = next_lease_id();
        let rec = LeaseRecord { lease_id: lease_id.clone(), worker_id: worker_id.into(), digests: normalized, created_at_ms: now_ms() };
        if !self.zero_trace {
            let path = self.lease_path(&lease_id)?;
            self.store.commit(&path, &serde_json::to_vec(&rec).map_err(|e| invalid(&path, e))?, true)?;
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
        let (swept_orphan_partials, swept_orphan_staging) = self.store.sweep_orphan_tmp(live_partials)?;
        Ok(ReconciliationReport { retained_leases: retained, released_leases: orphaned, swept_orphan_partials, swept_orphan_staging })
    }

    pub fn complete_reconciliation(&mut self, live_leases: &BTreeSet<LeaseId>, live_partials: &BTreeSet<String>) -> Result<ReconciliationReport> {
        let (orphaned, retained) = {
            let mut gate = self.gate();
            let (mut o, mut r) = (Vec::new(), Vec::new());
            for id in gate.leases.keys() { if gate.boot_leases.contains(id) && !live_leases.contains(id) { o.push(id.clone()); } else { r.push(id.clone()); } }
            for id in &o { gate.leases.remove(id); }
            gate.boot_leases.clear(); gate.state = WriterState::Active;
            (o, r)
        };
        self.complete_reconciliation_cleanup(orphaned, live_partials, retained)
    }

    pub fn gc(&mut self, need: u64, older_than: Duration) -> Result<Collected> { self.store.ensure_not_reconciling()?; self.store.collect_garbage(need, older_than) }

    pub fn make_room(&mut self, incoming: u64) -> Result<Collected> {
        self.store.ensure_not_reconciling()?;
        let mut all = self.store.make_room(incoming)?;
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
    fn enforce_budget(&mut self, incoming: u64) -> Result<()> {
        if self.budget_shortfall(incoming)? == 0 { return Ok(()); }
        if !self.is_reconciling() { let _ = self.make_room(incoming)?; }
        if self.budget_shortfall(incoming)? > 0 { return Err(Error::Full { op: "budget", path: self.root().to_path_buf() }); }
        Ok(())
    }
    pub fn put_bytes(&mut self, bytes: &[u8]) -> Result<ObjectRef> {
        let obj = ObjectRef::of(bytes);
        if !self.store.holds(&obj) { self.enforce_budget(obj.length)?; }
        self.store.put_bytes(bytes)
    }
    pub fn partial(&mut self, object: &ObjectRef) -> Result<Partial> { self.enforce_budget(object.length)?; self.store.partial(object) }
    pub fn used<'a>(&mut self, name: &str, objects: impl IntoIterator<Item = &'a ObjectRef>) -> Result<()> { self.store.used(name, objects) }
    pub fn publish_header(&mut self, header_bytes: &[u8]) -> Result<ObjectRef> {
        crate::ExecLayout::validate_header(&Header::from_cbor(header_bytes)?)?;
        self.put_bytes(header_bytes)
    }
    pub fn publish_tree(&mut self, tree: &Tree) -> Result<ObjectRef> {
        let (_, href) = tree.header()?;
        if self.store.holds(href) { crate::ExecLayout::validate_header(&Header::from_cbor(&self.store.read(href)?)?)?; }
        self.put_bytes(&tree.to_json()?)
    }
    pub fn admit_folder(&mut self, dir: &Path, lane: &str) -> Result<(ObjectRef, Vec<ObjectRef>)> {
        for p in super::folder_files(dir, "")?.into_iter().filter(|p| is_header(p)) {
            let at = dir.join(&p);
            crate::ExecLayout::validate_header(&Header::from_cbor(&fs::read(&at).map_err(fail("read", &at))?)?)?;
        }
        self.store.admit_folder(dir, lane)
    }
    pub fn admit_file(&mut self, path: &Path, lane: &str) -> Result<ObjectRef> {
        crate::ExecLayout::validate_header(&super::file::header(path)?.2)?;
        self.store.admit_file(path, lane)
    }
    fn lease_path(&self, lease_id: &str) -> Result<PathBuf> {
        if lease_id.is_empty() || !lease_id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
            return Err(invalid(self.root(), format!("invalid lease id {lease_id:?}")));
        }
        Ok(self.root().join(LEASES_DIR).join(format!("{lease_id}.json")))
    }
}

fn load_persisted_leases(dir: &Path) -> Result<BTreeMap<LeaseId, LeaseRecord>> {
    let mut leases = BTreeMap::new();
    for path in list(dir)?.into_iter().filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json")) {
        let rec: LeaseRecord = serde_json::from_slice(&fs::read(&path).map_err(fail("read", &path))?).map_err(|e| invalid(&path, e))?;
        leases.insert(rec.lease_id.clone(), rec);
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
        #[allow(deprecated)]
        let legacy_err = Store::open(dir.path()).unwrap_err();
        assert!(matches!(legacy_err, Error::StoreBusy { .. }));
        drop(w1);
        assert_eq!(StoreWriter::open_exclusive(dir.path()).unwrap().state(), WriterState::Reconciling);
    }

    #[test]
    fn multi_worker_restart_reconciliation_protects_64mib_group_across_windows() {
        let dir = tempfile::tempdir().unwrap();
        let mut w1 = StoreWriter::open_exclusive(dir.path()).unwrap();
        w1.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();

        let chunk_len = 17usize << 20; // 4 × 17 MiB = 68 MiB (>64 MiB logical group)
        let payloads: Vec<Vec<u8>> = (0..4u8).map(|i| { let mut b = vec![0x30u8.wrapping_add(i); chunk_len]; (b[0], b[chunk_len - 1]) = (i, !i); b }).collect();
        let chunks: Vec<ObjectRef> = payloads.iter().map(|b| w1.put_bytes(b).unwrap()).collect();
        let tensors = chunks.iter().enumerate().map(|(i, c)| Tensor {
            key: format!("b.{i}.w"), dtype: Dtype::U8, shape: vec![c.length], body: Body::Data(Location { chunk: i as u64, offset: 0, length: c.length }),
        }).collect();
        let hdr = Header::new(chunks.clone(), None, vec![Component { name: "model".into(), class: ClassRef::new("f", "1", "G"), config: Default::default(), tensors, assets: BTreeMap::new(), config_file: None }], BTreeMap::new()).unwrap();
        let href = w1.publish_header(&hdr.to_cbor().unwrap()).unwrap();
        let group: Vec<ObjectRef> = std::iter::once(href.clone()).chain(chunks).collect();
        w1.used(&href.sha256, &group).unwrap();

        let (unleased, dead) = (w1.put_bytes(&vec![0xAA; 1 << 20]).unwrap(), w1.put_bytes(&vec![0xBB; 1 << 20]).unwrap());
        w1.used(&unleased.sha256, [&unleased]).unwrap();
        w1.used(&dead.sha256, [&dead]).unwrap();
        let orphan_tmp = w1.root().join("tmp").join("put-orphan-9999");
        fs::write(&orphan_tmp, vec![0xCC; 64 << 10]).unwrap();

        let digests: Vec<String> = group.iter().map(|o| o.sha256.clone()).collect();
        let (l1, l2, ldead) = (w1.acquire_lease(digests.clone(), "w1").unwrap(), w1.acquire_lease(digests, "w2").unwrap(), w1.acquire_lease([dead.sha256.clone()], "dead").unwrap());
        let (ck1, ck2) = (ReadOnlyStore::open(dir.path()).unwrap().checkpoint(&href).unwrap(), ReadOnlyStore::open(dir.path()).unwrap().checkpoint(&href).unwrap());
        let mut win = vec![0u8; 4096];
        ck1.chunk(0).unwrap().read_exact(&mut win).unwrap(); assert_eq!(win, payloads[0][..4096]);
        ck2.chunk(1).unwrap().read_exact(&mut win).unwrap(); assert_eq!(win, payloads[1][..4096]);

        drop(w1); // Restart -> Reconciling blocks ALL GC/orphan sweeps.
        let mut w2 = StoreWriter::open_exclusive(dir.path()).unwrap();
        assert_eq!((w2.state(), w2.active_lease_ids()), (WriterState::Reconciling, BTreeSet::from([l1.clone(), l2.clone(), ldead.clone()])));
        backdate_uses(dir.path());
        assert!(matches!(w2.gc(u64::MAX, Duration::ZERO), Err(Error::Reconciling { .. })));
        assert!(matches!(w2.make_room(128 << 20), Err(Error::Reconciling { .. })));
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

        let m = w.put_bytes(&vec![1u8; 64 << 10]).unwrap();
        let p = ObjectRef::of(&vec![2u8; 32 << 10]);
        let _partial = w.partial(&p).unwrap();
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
            assert!(matches!(w.publish_header(&bad), Err(Error::Format(_))) && !w.store().holds(&ObjectRef::of(&bad)));
        }
    }
}
