//! Option B per-GPU pure-executor worker state (`cl-1443`, `cl-1444`, `cl-1445`, Owner decision D2).
//!
//! Replaces the deleted `node_daemon.rs` (1,973 LOC) and `te_placement.rs` (2,979 LOC):
//! - ZERO `GpuLaneScheduler`, ZERO `PendingGang`, ZERO `TePlacementRouter`, ZERO `OpenLane`!
//! - All scheduling, placement, preemption, host-memory credit issuance, and communicator
//!   membership decisions live exclusively in the single zero-CUDA `Engine::NodeScheduler`.
//! - This worker process owns ONE GPU context plus:
//!   - On-first-use per-gang NCCL communicator cache (`nccl_comms`, keyed by `comm_generation`),
//!     where rank-0 mints `ncclUniqueId` on `Command::MintNcclUniqueId` and every rank initializes
//!     via `Command::InitNcclComm` or aborts via `Command::AbortNcclComm`.
//!   - Dynamic `host_ram_credit_bytes` granted by `Engine::NodeScheduler` (never static `RAM/N`!).
//!   - Local `GpuMemoryAuthority`, `SharedLlmClientCache`, `PreEncodeCache`, `StageMemoCache`,
//!     `shared_flux2_vae`, poison tracking, and project-scope forget hooks.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

#[cfg(all(feature = "cuda", target_os = "linux"))]
use base64::Engine as _;
use executor_api::PhysicalGpuId;
use platform::shm::SharedSlabRo;
use strassen::weights::{SharedHostWeightMapping, SharedWeightProvider};

use crate::llm_client::SharedLlmClientCache;
use crate::pre_encode::PreEncodeCache;
use crate::stage_memo::StageMemoCache;
use crate::gpu_residency::NodeGpuResidency as GpuMemoryAuthority;

/// Cached per-gang NCCL communicator entry held by [`NcclCommTable`] (`cl-1444`).
pub struct NcclCommEntry {
    pub comm_id: u64, pub gang_gpus: Vec<PhysicalGpuId>, pub comm_generation: u64,
    pub rank: usize, pub world_size: usize, pub ordered_physical_ranks: Vec<u32>,
    pub comm_vram_bytes: u64, pub aborted: bool,
    pub process_group: Option<Arc<strassen::engine::ProcessGroup>>,
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    pub handle: Option<Arc<strassen::internal::nccl_ffi::NcclProcessRankComm>>,
}
pub type CachedGangComm = NcclCommEntry;

/// Per-worker table managing cross-process Option B NCCL communicators (`cl-1444`, `var-047`).
#[derive(Default)]
pub struct NcclCommTable { entries: Mutex<HashMap<u64, NcclCommEntry>> }

impl NcclCommTable {
    pub fn new() -> Self { Self::default() }
    #[inline] fn key(comm_id: u64, comm_generation: u64) -> u64 { if comm_id != 0 { comm_id } else { comm_generation } }
    fn find_entry(map: &HashMap<u64, NcclCommEntry>, comm_id_or_gen: u64) -> Option<&NcclCommEntry> {
        map.get(&comm_id_or_gen)
            .or_else(|| (comm_id_or_gen != 0).then(|| map.values().find(|e| e.comm_generation == comm_id_or_gen)).flatten())
    }
    fn teardown_entry(mut entry: NcclCommEntry, reason: &str) {
        entry.aborted = true;
        tracing::info!(comm_id = entry.comm_id, comm_generation = entry.comm_generation, reason, "aborting Option B NCCL comm");
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        if let Some(comm) = entry.handle.take() { comm.revoke(); comm.abort(); }
        if let Some(pg) = entry.process_group.take() { pg.clear_workspaces(); }
    }
    pub fn mint_unique_id(&self, _comm_id: u64) -> Result<String, String> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let lib = strassen::internal::nccl_ffi::NcclLib::load().map_err(|e| format!("libnccl load failed: {e}"))?;
            let uid = lib.get_unique_id().map_err(|e| format!("ncclGetUniqueId failed: {e}"))?;
            Ok(base64::engine::general_purpose::STANDARD.encode(uid.internal))
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        { Err("Unsupported: NCCL unique ID minting requires a Linux CUDA build with libnccl.so.2".into()) }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn init_comm(&self, comm_id: u64, comm_generation: u64, gang_gpus: Vec<PhysicalGpuId>, rank: usize, world_size: usize, ordered_physical_ranks: Vec<u32>, unique_id_b64: &str) -> Result<u64, String> {
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (comm_id, comm_generation, gang_gpus, rank, world_size, ordered_physical_ranks, unique_id_b64);
            Err("Unsupported: NCCL communicator initialization requires a Linux CUDA build with libnccl.so.2".into())
        }
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let raw: [u8; 128] = base64::engine::general_purpose::STANDARD.decode(unique_id_b64)
                .map_err(|e| format!("invalid base64 ncclUniqueId: {e}"))?
                .try_into().map_err(|v: Vec<u8>| format!("invalid ncclUniqueId byte length: expected 128, got {}", v.len()))?;
            let phys = if ordered_physical_ranks.is_empty() { (0..world_size as u32).collect() } else { ordered_physical_ranks };
            let comm = Arc::new(strassen::internal::nccl_ffi::NcclProcessRankComm::init_rank_with_physical_ranks(
                comm_generation, world_size, rank, 0, phys.clone(), strassen::internal::nccl_ffi::NcclUniqueId { internal: raw },
            ).map_err(|e| format!("ncclCommInitRank(rank={rank}, world={world_size}) failed: {e}"))?);
            let pg = strassen::engine::ProcessGroup::from_rank_comm(Arc::clone(&comm))
                .map_err(|e| { comm.abort(); format!("ProcessGroup::from_rank_comm failed: {e}") })?;
            let comm_vram_bytes = comm.debit_external_vram().or_else(|_| comm.mem_stats_bytes()).unwrap_or_else(|_| comm.estimated_vram_bytes());
            let key = Self::key(comm_id, comm_generation);
            let old = self.entries.lock().unwrap_or_else(|e| e.into_inner()).insert(key, NcclCommEntry {
                comm_id: key, gang_gpus, comm_generation, rank, world_size, ordered_physical_ranks: phys,
                comm_vram_bytes, aborted: false, process_group: Some(pg), handle: Some(comm),
            });
            if let Some(old) = old { Self::teardown_entry(old, "replaced_by_new_comm"); }
            Ok(comm_vram_bytes)
        }
    }
    pub fn process_group_for_comm(&self, comm_id_or_gen: u64) -> strassen::Result<Arc<strassen::engine::ProcessGroup>> {
        let map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let e = Self::find_entry(&map, comm_id_or_gen)
            .ok_or_else(|| strassen::Error::Config(format!("unknown NCCL comm_id={comm_id_or_gen}")))?;
        if e.aborted { return Err(strassen::Error::Cancelled); }
        let pg = if let Some(ref pg) = e.process_group {
            Arc::clone(pg)
        } else {
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            if let Some(ref handle) = e.handle { return strassen::engine::ProcessGroup::from_rank_comm(Arc::clone(handle)); }
            strassen::engine::ProcessGroup::simulated_cpu_with_ranks(e.world_size, e.rank, e.comm_generation, e.ordered_physical_ranks.clone())?
        };
        if pg.is_poisoned() { return Err(strassen::Error::Cancelled); }
        Ok(pg)
    }
    pub fn process_group_for(&self, comm_id_or_gen: u64) -> Option<Arc<strassen::engine::ProcessGroup>> {
        self.process_group_for_comm(comm_id_or_gen).ok()
    }
    pub fn nccl_version_for(&self, comm_id_or_gen: u64) -> Option<i32> {
        self.process_group_for(comm_id_or_gen).and_then(|pg| pg.nccl_version())
    }
    pub fn clear_workspaces(&self, comm_id_or_gen: u64) {
        if let Some(pg) = self.process_group_for(comm_id_or_gen) {
            pg.clear_workspaces();
        }
    }
    pub fn abort_comm(&self, comm_id: u64, comm_generation: u64, reason: &str) -> bool {
        let key = Self::key(comm_id, comm_generation);
        let removed = {
            let mut map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            let target_key = if map.contains_key(&key) {
                Some(key)
            } else if comm_generation != 0 {
                map.iter().find(|(_, e)| e.comm_generation == comm_generation).map(|(&k, _)| k)
            } else {
                None
            };
            target_key
                .filter(|k| map.get(k).is_some_and(|e| comm_generation == 0 || e.comm_generation == comm_generation))
                .and_then(|k| map.remove(&k))
        };
        let Some(entry) = removed else { return false; };
        Self::teardown_entry(entry, reason);
        true
    }
    pub fn abort_all(&self, reason: &str) -> usize {
        let drained: Vec<NcclCommEntry> = {
            let mut map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            map.drain().map(|(_, v)| v).collect()
        };
        let count = drained.len();
        for entry in drained { Self::teardown_entry(entry, reason); }
        count
    }
    pub fn has_comm(&self, comm_id: u64) -> bool {
        self.entries.lock().unwrap_or_else(|e| e.into_inner())
            .get(&comm_id)
            .is_some_and(|e| !e.aborted && !e.process_group.as_ref().is_some_and(|pg| pg.is_poisoned()))
    }
    pub fn live_count(&self) -> usize { self.entries.lock().unwrap_or_else(|e| e.into_inner()).values().filter(|e| !e.aborted).count() }
    pub fn total_vram_bytes(&self) -> u64 { self.entries.lock().unwrap_or_else(|e| e.into_inner()).values().filter(|e| !e.aborted).map(|e| e.comm_vram_bytes).fold(0, u64::saturating_add) }
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn insert_stub_for_test(&self, comm_id: u64, comm_generation: u64, gang_gpus: Vec<PhysicalGpuId>, rank: usize, world_size: usize, ordered_physical_ranks: Vec<u32>, comm_vram_bytes: u64) {
        let key = Self::key(comm_id, comm_generation);
        let phys = if ordered_physical_ranks.is_empty() { (0..world_size as u32).collect() } else { ordered_physical_ranks };
        let pg = strassen::engine::ProcessGroup::simulated_cpu_with_ranks(world_size, rank, comm_generation, phys.clone()).ok();
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).insert(key, NcclCommEntry {
            comm_id: key, gang_gpus, comm_generation, rank, world_size, ordered_physical_ranks: phys, comm_vram_bytes, aborted: false,
            process_group: pg,
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            handle: None,
        });
    }
}

struct AttachedSharedSlab { digest: String, slab: Arc<SharedSlabRo>, mapping: Arc<SharedHostWeightMapping> }
/// Per-worker table mapping received read-only [`SharedSlabRo`] slabs (`tfs-316`) with RAII CUDA registration.
#[derive(Default)]
pub struct WorkerSharedSlabTable { inner: Mutex<(HashMap<String, AttachedSharedSlab>, HashMap<String, String>)> }
impl WorkerSharedSlabTable {
    pub fn new() -> Self { Self::default() }
    pub fn attach_slab(&self, slab_id: String, digest: String, slab: SharedSlabRo) -> Arc<SharedHostWeightMapping> {
        let slab = Arc::new(slab);
        let (backing, cuda_reg): (Arc<dyn AsRef<[u8]> + Send + Sync>, bool) = {
            #[cfg(feature = "cuda")]
            {
                let drv = strassen::internal::cuda_ffi::CudaDriver::load().ok().map(Arc::new);
                let reg = Arc::new(strassen::internal::cuda_ffi::RegisteredHostSlab::register_or_fallback(drv, Arc::clone(&slab) as Arc<dyn AsRef<[u8]> + Send + Sync>));
                let is_reg = reg.is_cuda_registered();
                (reg, is_reg)
            }
            #[cfg(not(feature = "cuda"))]
            { (Arc::clone(&slab) as Arc<dyn AsRef<[u8]> + Send + Sync>, false) }
        };
        let mapping = Arc::new(SharedHostWeightMapping::new(&slab_id, &digest, backing, cuda_reg));
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !digest.is_empty() { g.1.insert(digest.clone(), slab_id.clone()); }
        g.0.insert(slab_id, AttachedSharedSlab { digest, slab, mapping: Arc::clone(&mapping) });
        mapping
    }
    pub fn attach_slab_from_stream(&self, slab_id: String, digest: String, expected_len: u64, stream: &platform::ipc::LocalStream) -> Result<Arc<SharedHostWeightMapping>, String> {
        let slab = platform::shm::recv_slab_fd(stream).map_err(|e| format!("recv_slab_fd failed: {e}"))?;
        if expected_len != 0 && slab.len() as u64 != expected_len { return Err(format!("slab {slab_id:?} len {} != {expected_len}", slab.len())); }
        Ok(self.attach_slab(slab_id, digest, slab))
    }
    pub fn detach_slab(&self, slab_id: &str) -> bool {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(rem) = g.0.remove(slab_id) else { return false; };
        if !rem.digest.is_empty() && g.1.get(&rem.digest).is_some_and(|id| id == slab_id) { g.1.remove(&rem.digest); }
        true
    }
    pub fn get_slab(&self, slab_id: &str) -> Option<Arc<SharedSlabRo>> { self.inner.lock().unwrap_or_else(|e| e.into_inner()).0.get(slab_id).map(|e| Arc::clone(&e.slab)) }
    pub fn get_slab_by_digest(&self, digest: &str) -> Option<Arc<SharedSlabRo>> { let g = self.inner.lock().unwrap_or_else(|e| e.into_inner()); g.0.get(g.1.get(digest)?).map(|e| Arc::clone(&e.slab)) }
    pub fn get_mapping(&self, key: &str) -> Option<Arc<SharedHostWeightMapping>> { let g = self.inner.lock().unwrap_or_else(|e| e.into_inner()); g.0.get(key).or_else(|| g.0.get(g.1.get(key)?)).map(|e| Arc::clone(&e.mapping)) }
    pub fn len(&self) -> usize { self.inner.lock().unwrap_or_else(|e| e.into_inner()).0.len() }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    pub fn total_mapped_bytes(&self) -> u64 { self.inner.lock().unwrap_or_else(|e| e.into_inner()).0.values().map(|e| e.slab.len() as u64).fold(0, u64::saturating_add) }
}
impl SharedWeightProvider for WorkerSharedSlabTable {
    fn resolve_shared_weight(&self, key: &str) -> Option<Arc<SharedHostWeightMapping>> { self.get_mapping(key) }
}

/// Callback registered by `ExecutorSession` so `Command::ForgetProject` clears session caches.
pub type ForgetProjectHook = Arc<dyn Fn(&str) -> usize + Send + Sync>;

/// Process-wide worker incarnation configured via `--worker-incarnation <u64>` before IPC startup.
static PROCESS_WORKER_INCARNATION: AtomicU64 = AtomicU64::new(0);

/// Record the CLI-supplied `--worker-incarnation` (`>= 1`) for subsequently constructed
/// [`WorkerState`] instances in this process.
pub fn set_process_worker_incarnation(incarnation: u64) {
    if incarnation > 0 {
        PROCESS_WORKER_INCARNATION.store(incarnation, Ordering::Release);
    }
}

/// Resolve the initial worker incarnation from the CLI override, falling back to `1`.
pub fn initial_worker_incarnation() -> u64 {
    let cli_inc = PROCESS_WORKER_INCARNATION.load(Ordering::Acquire);
    if cli_inc > 0 {
        cli_inc
    } else {
        1
    }
}

#[cfg(test)]
pub(crate) struct ProcessWorkerIncarnationTestGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl Drop for ProcessWorkerIncarnationTestGuard {
    fn drop(&mut self) {
        PROCESS_WORKER_INCARNATION.store(0, Ordering::Release);
    }
}

#[cfg(test)]
pub(crate) fn lock_process_worker_incarnation_for_test() -> ProcessWorkerIncarnationTestGuard {
    static TEST_LOCK: std::sync::OnceLock<Mutex<()>> = std::sync::OnceLock::new();
    let lock = TEST_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    PROCESS_WORKER_INCARNATION.store(0, Ordering::Release);
    ProcessWorkerIncarnationTestGuard { _lock: lock }
}

#[cfg(test)]
pub(crate) struct GlobalPinnedHostBudgetTestGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    saved_limit: usize,
}

#[cfg(test)]
impl Drop for GlobalPinnedHostBudgetTestGuard {
    fn drop(&mut self) {
        varena::global_pinned_host_budget().set_limit_bytes(self.saved_limit);
    }
}

#[cfg(test)]
pub(crate) fn lock_global_pinned_host_budget_for_test() -> GlobalPinnedHostBudgetTestGuard {
    static TEST_LOCK: std::sync::OnceLock<Mutex<()>> = std::sync::OnceLock::new();
    let _lock = TEST_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|e| e.into_inner());
    GlobalPinnedHostBudgetTestGuard {
        _lock,
        saved_limit: varena::global_pinned_host_budget().limit_bytes(),
    }
}

/// Pure-executor per-GPU worker state (`cl-1443`, Option B).
pub struct WorkerState {
    gpu_uuid: Mutex<PhysicalGpuId>,
    worker_incarnation: AtomicU64,
    vram_authority: Arc<GpuMemoryAuthority>,
    llm_clients: Mutex<BTreeMap<i32, SharedLlmClientCache>>,
    pre_encode_cache: Arc<PreEncodeCache>,
    stage_memo_cache: Arc<StageMemoCache>,
    #[cfg(any(feature = "cuda", feature = "metal"))]
    shared_flux2_vae: crate::warm_cache::SharedFlux2VaeCache,
    nccl_comms: NcclCommTable,
    shared_slabs: Arc<WorkerSharedSlabTable>,
    /// Explicit scheduler-issued host-RAM credit (`None` = absent/legacy no-override;
    /// `Some(0)` = explicit zero-byte ceiling).
    host_ram_credit_bytes: Mutex<Option<u64>>,
    poisoned_devices: Mutex<BTreeMap<i32, String>>,
    process_poisoned: Mutex<Option<String>>,
    touched_projects: Mutex<BTreeSet<String>>,
    forget_hooks: Mutex<Vec<ForgetProjectHook>>,
    /// Store leases held per loaded construction and per active `Invoke` (`tfs-315`).
    construction_leases: Mutex<BTreeMap<String, BTreeSet<String>>>,
    invoke_leases: Mutex<BTreeMap<String, BTreeSet<String>>>,
}

/// RAII guard releasing per-invoke `store_leases` when `on_invoke` exits (`tfs-315`).
pub(crate) struct InvokeLeaseGuard {
    state: Arc<WorkerState>,
    request_id: String,
    active: bool,
}

impl Drop for InvokeLeaseGuard {
    fn drop(&mut self) {
        if self.active {
            self.state.invoke_leases.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.request_id);
        }
    }
}

impl WorkerState {
    pub fn new(device_ids: &[i32]) -> Arc<Self> {
        let authority = Arc::new(GpuMemoryAuthority::new());
        Self::with_authority(authority, device_ids)
    }

    pub fn with_authority(vram_authority: Arc<GpuMemoryAuthority>, device_ids: &[i32]) -> Arc<Self> {
        let gpu_uuid = Self::detect_gpu_uuid(device_ids.first().copied().unwrap_or(0));
        let pre_encode_cache = PreEncodeCache::new();
        let stage_memo_cache = StageMemoCache::new();
        let mut llm_clients = BTreeMap::new();
        for &dev in device_ids {
            let cache = SharedLlmClientCache::new();
            cache.set_pre_encode_cache(Some(Arc::clone(&pre_encode_cache)));
            llm_clients.insert(dev, cache);
        }
        Arc::new(Self {
            gpu_uuid: Mutex::new(gpu_uuid),
            worker_incarnation: AtomicU64::new(initial_worker_incarnation()),
            vram_authority,
            llm_clients: Mutex::new(llm_clients),
            pre_encode_cache,
            stage_memo_cache,
            #[cfg(any(feature = "cuda", feature = "metal"))]
            shared_flux2_vae: crate::warm_cache::SharedFlux2VaeCache::default(),
            nccl_comms: NcclCommTable::new(),
            shared_slabs: Arc::new(WorkerSharedSlabTable::new()),
            host_ram_credit_bytes: Mutex::new(None),
            poisoned_devices: Mutex::new(BTreeMap::new()),
            process_poisoned: Mutex::new(None),
            touched_projects: Mutex::new(BTreeSet::new()),
            forget_hooks: Mutex::new(Vec::new()),
            construction_leases: Mutex::new(BTreeMap::new()),
            invoke_leases: Mutex::new(BTreeMap::new()),
        })
    }

    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    fn query_cuda_driver_uuid(ordinal: i32) -> Option<String> {
        if ordinal < 0 {
            return None;
        }
        strassen::internal::cuda_ffi::CudaDriver::load()
            .ok()
            .and_then(|drv| drv.device_get(ordinal).ok().and_then(|dev| drv.device_uuid(dev).ok()))
            .filter(|uuid| !uuid.is_empty())
    }

    #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
    fn query_cuda_driver_uuid(_ordinal: i32) -> Option<String> {
        None
    }

    fn visible_uuid_token(ordinal: i32, cuda_visible_devices: Option<&str>) -> Option<String> {
        let trimmed = cuda_visible_devices?.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("NoDevFiles") || trimmed == "-1" {
            return None;
        }
        let idx = usize::try_from(ordinal).ok()?;
        let tok = trimmed
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .nth(idx)?;
        (tok.starts_with("GPU-") || tok.starts_with("MIG-")).then(|| tok.to_owned())
    }

    fn resolve_gpu_uuid(
        ordinal: i32,
        cuda_visible_devices: Option<&str>,
        driver_uuid: Option<String>,
    ) -> PhysicalGpuId {
        if let Some(tok) = Self::visible_uuid_token(ordinal, cuda_visible_devices) {
            return PhysicalGpuId(tok);
        }
        if let Some(uuid) = driver_uuid
            && (uuid.starts_with("GPU-") || uuid.starts_with("MIG-"))
        {
            return PhysicalGpuId(uuid);
        }
        PhysicalGpuId(format!("cuda:{ordinal}"))
    }

    fn detect_gpu_uuid(ordinal: i32) -> PhysicalGpuId {
        let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
        let explicit_hidden = visible.as_deref().is_some_and(|v| {
            let t = v.trim();
            t.is_empty() || t.eq_ignore_ascii_case("NoDevFiles") || t == "-1"
        });
        let driver_uuid = if explicit_hidden
            || Self::visible_uuid_token(ordinal, visible.as_deref()).is_some()
        {
            None
        } else {
            Self::query_cuda_driver_uuid(ordinal)
        };
        Self::resolve_gpu_uuid(ordinal, visible.as_deref(), driver_uuid)
    }

    pub fn gpu_uuid(&self) -> PhysicalGpuId {
        self.gpu_uuid
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn set_gpu_uuid(&self, uuid: PhysicalGpuId) {
        if !uuid.0.is_empty() {
            *self.gpu_uuid.lock().unwrap_or_else(|e| e.into_inner()) = uuid;
        }
    }

    pub fn worker_incarnation(&self) -> u64 {
        self.worker_incarnation.load(Ordering::Acquire)
    }

    pub fn set_worker_incarnation(&self, incarnation: u64) {
        if incarnation > 0 {
            self.worker_incarnation.store(incarnation, Ordering::Release);
        }
    }

    /// Clamp an Engine scheduler `host_ram_credit_bytes` grant against the safe physical
    /// host-RAM ceiling (`min(70% RAM, RAM - os_floor)`).
    pub fn clamp_host_ram_credit_bytes(credit_bytes: u64, physical_ceiling_bytes: usize) -> usize {
        usize::try_from(credit_bytes)
            .unwrap_or(usize::MAX)
            .min(physical_ceiling_bytes)
    }

    pub fn set_host_ram_credit_bytes(&self, bytes: u64) {
        let physical_ceiling = varena::compute_host_cache_limit_bytes(
            varena::detect_total_host_ram_bytes(),
            None,
        );
        self.set_host_ram_credit_bytes_with_ceiling(bytes, physical_ceiling);
    }

    pub(crate) fn set_host_ram_credit_bytes_with_ceiling(
        &self,
        bytes: u64,
        physical_ceiling_bytes: usize,
    ) {
        *self
            .host_ram_credit_bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(bytes);
        // Honor EVERY explicit scheduler grant — including `0` — so a warm worker receiving
        // `Some(0)` drops its previous host-RAM ceiling immediately instead of retaining it (`S2`).
        let clamped = Self::clamp_host_ram_credit_bytes(bytes, physical_ceiling_bytes);
        varena::global_pinned_host_budget().set_limit_bytes(clamped);
        self.vram_authority
            .set_host_ram_budget_bytes(clamped as u64);
    }

    pub fn host_ram_credit_bytes(&self) -> Option<u64> {
        *self
            .host_ram_credit_bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub fn vram_authority(&self) -> Arc<GpuMemoryAuthority> {
        Arc::clone(&self.vram_authority)
    }

    pub fn pre_encode_cache(&self) -> Arc<PreEncodeCache> {
        Arc::clone(&self.pre_encode_cache)
    }

    pub fn stage_memo_cache(&self) -> Arc<StageMemoCache> {
        Arc::clone(&self.stage_memo_cache)
    }

    pub fn discover_and_register_visible_gpus(&self) {
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        {
            if let Ok(rt) = strassen::internal::cuda_ffi::CudaBlockGraphRuntime::new_on_device_scoped(0, 0)
                && let Ok((_, total)) = rt.mem_info()
            {
                self.vram_authority.get_or_create_device(0, total as u64);
            }
        }
    }

    pub fn nccl_version_int(&self) -> i32 {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            strassen::internal::nccl_ffi::probe_nccl()
                .version
                .unwrap_or(0)
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            0
        }
    }

    #[cfg(any(feature = "cuda", feature = "metal"))]
    pub(crate) fn shared_flux2_vae(&self) -> crate::warm_cache::SharedFlux2VaeCache {
        self.shared_flux2_vae.clone()
    }

    pub fn llm_client_for_gpu(&self, device_id: i32) -> SharedLlmClientCache {
        let mut map = self.llm_clients.lock().unwrap_or_else(|e| e.into_inner());
        map.entry(device_id)
            .or_insert_with(|| {
                let cache = SharedLlmClientCache::new();
                cache.set_pre_encode_cache(Some(Arc::clone(&self.pre_encode_cache)));
                cache
            })
            .clone()
    }

    pub fn shutdown_all_llm_clients(&self) {
        let clients: Vec<SharedLlmClientCache> = self
            .llm_clients
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        for c in clients {
            c.shutdown_and_terminate();
        }
    }

    pub fn register_forget_hook(&self, hook: ForgetProjectHook) {
        self.forget_hooks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(hook);
    }

    pub fn record_project_scope(&self, scope: &str) {
        if !scope.is_empty() {
            self.touched_projects
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(scope.to_owned());
        }
    }

    pub fn forget_project(&self, project: &str) -> (usize, usize, usize) {
        if project.is_empty() {
            return (0, 0, 0);
        }
        let stage_memo_dropped = self.stage_memo_cache.forget_project(project);
        let pre_encode_dropped = self.pre_encode_cache.forget_project(project);
        self.touched_projects
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(project);
        let hooks: Vec<ForgetProjectHook> = self
            .forget_hooks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut prepared_dropped = 0usize;
        for hook in hooks {
            prepared_dropped = prepared_dropped.saturating_add(hook(project));
        }
        (stage_memo_dropped, pre_encode_dropped, prepared_dropped)
    }

    pub fn cuda_poisoned_reason_for(&self, devices: &[i32]) -> Option<String> {
        if let Some(reason) = self
            .process_poisoned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            return Some(reason);
        }
        let map = self.poisoned_devices.lock().unwrap_or_else(|e| e.into_inner());
        for &d in devices {
            if let Some(r) = map.get(&d) {
                return Some(r.clone());
            }
        }
        None
    }

    pub fn is_cuda_poisoned(&self) -> bool {
        self.is_process_cuda_poisoned()
            || !self
                .poisoned_devices
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
    }

    pub fn is_process_cuda_poisoned(&self) -> bool {
        self.process_poisoned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn any_device_cuda_poisoned(&self, devices: &[i32]) -> bool {
        if self.is_process_cuda_poisoned() {
            return true;
        }
        let map = self.poisoned_devices.lock().unwrap_or_else(|e| e.into_inner());
        devices.iter().any(|d| map.contains_key(d))
    }

    pub fn mark_devices_cuda_poisoned(&self, devices: &[i32], reason: &str) {
        if devices.is_empty() {
            let mut proc = self.process_poisoned.lock().unwrap_or_else(|e| e.into_inner());
            if proc.is_none() {
                *proc = Some(reason.to_owned());
            }
            return;
        }
        let mut map = self.poisoned_devices.lock().unwrap_or_else(|e| e.into_inner());
        for &d in devices {
            map.entry(d).or_insert_with(|| reason.to_owned());
        }
    }

    // ----------------------------------------------------------------------- On-first-use per-gang NCCL (cl-1444, D2)

    pub fn nccl_comm_table(&self) -> &NcclCommTable { &self.nccl_comms }
    pub fn shared_slabs(&self) -> Arc<WorkerSharedSlabTable> { Arc::clone(&self.shared_slabs) }
    pub fn mint_nccl_unique_id(&self, comm_id: u64) -> Result<String, String> { self.nccl_comms.mint_unique_id(comm_id) }
    pub fn init_nccl_comm(&self, gang_gpus: Vec<PhysicalGpuId>, comm_generation: u64, rank: u32, world_size: u32, unique_id_b64: &str) -> Result<u64, String> {
        self.nccl_comms.init_comm(0, comm_generation, gang_gpus, rank as usize, world_size as usize, Vec::new(), unique_id_b64)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn init_nccl_comm_with_ranks(&self, comm_id: u64, comm_generation: u64, gang_gpus: Vec<PhysicalGpuId>, rank: usize, world_size: usize, ordered_physical_ranks: Vec<u32>, unique_id_b64: &str) -> Result<u64, String> {
        self.nccl_comms.init_comm(comm_id, comm_generation, gang_gpus, rank, world_size, ordered_physical_ranks, unique_id_b64)
    }
    pub fn process_group_for_comm(&self, comm_id: u64) -> strassen::Result<Arc<strassen::engine::ProcessGroup>> { self.nccl_comms.process_group_for_comm(comm_id) }
    pub fn process_group_for(&self, comm_id_or_gen: u64) -> Option<Arc<strassen::engine::ProcessGroup>> { self.nccl_comms.process_group_for(comm_id_or_gen) }
    pub fn nccl_version_for(&self, comm_id_or_gen: u64) -> Option<i32> { self.nccl_comms.nccl_version_for(comm_id_or_gen) }
    pub fn clear_nccl_workspaces(&self, comm_id_or_gen: u64) { self.nccl_comms.clear_workspaces(comm_id_or_gen); }
    pub fn abort_nccl_comm(&self, comm_generation: u64, reason: &str) -> bool { self.nccl_comms.abort_comm(0, comm_generation, reason) }
    pub fn abort_nccl_comm_by_id(&self, comm_id: u64, comm_generation: u64, reason: &str) -> bool { self.nccl_comms.abort_comm(comm_id, comm_generation, reason) }
    pub fn abort_all_nccl_comms(&self, reason: &str) -> usize { self.nccl_comms.abort_all(reason) }
    pub fn total_nccl_comm_bytes(&self) -> u64 { self.nccl_comms.total_vram_bytes() }
    pub fn has_nccl_comm(&self, comm_id: u64) -> bool { self.nccl_comms.has_comm(comm_id) }
    pub fn live_nccl_comm_count(&self) -> usize { self.nccl_comms.live_count() }

    /// Record Engine-issued TensorFS `store_leases` for a loaded construction (`tfs-315`).
    pub fn record_construction_leases(&self, construction: &str, leases: &[String]) {
        let mut map = self.construction_leases.lock().unwrap_or_else(|e| e.into_inner());
        let entry = map.entry(construction.to_owned()).or_default();
        entry.extend(leases.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).map(str::to_owned));
        if entry.is_empty() {
            map.remove(construction);
        }
    }

    /// Release all TensorFS `store_leases` bound to `construction` (`Command::Release`, `tfs-315`).
    pub fn release_construction_leases(&self, construction: &str) {
        self.construction_leases.lock().unwrap_or_else(|e| e.into_inner()).remove(construction);
    }

    /// Acquire Engine-issued TensorFS `store_leases` for the duration of an `Invoke` (`tfs-315`).
    pub(crate) fn acquire_invoke_leases(self: &Arc<Self>, request_id: &str, leases: &[String]) -> InvokeLeaseGuard {
        let cleaned: BTreeSet<String> = leases.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).map(str::to_owned).collect();
        let active = !cleaned.is_empty();
        if active {
            self.invoke_leases.lock().unwrap_or_else(|e| e.into_inner()).insert(request_id.to_owned(), cleaned);
        }
        InvokeLeaseGuard { state: Arc::clone(self), request_id: request_id.to_owned(), active }
    }

    /// Sorted, deduplicated active TensorFS store leases echoed in `Hello::active_leases` (`tfs-315`).
    pub fn active_leases(&self) -> Vec<String> {
        let mut out = BTreeSet::new();
        for map in [&self.construction_leases, &self.invoke_leases] {
            for leases in map.lock().unwrap_or_else(|e| e.into_inner()).values() {
                out.extend(leases.iter().cloned());
            }
        }
        out.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_gpu_uuid_prefers_real_driver_and_visible_uuid_over_placeholder() {
        let real_uuid = "GPU-01234567-89ab-cdef-0123-456789abcdef";
        // Numeric CUDA_VISIBLE_DEVICES="0" (Engine Seal default) must use real cuDeviceGetUuid,
        // never hardcoding "cuda:0"!
        assert_eq!(
            WorkerState::resolve_gpu_uuid(0, Some("0"), Some(real_uuid.to_owned())),
            PhysicalGpuId(real_uuid.to_owned())
        );
        assert_eq!(
            WorkerState::resolve_gpu_uuid(0, None, Some(real_uuid.to_owned())),
            PhysicalGpuId(real_uuid.to_owned())
        );

        // Multi-entry CUDA_VISIBLE_DEVICES with UUIDs selects the matching ordinal.
        assert_eq!(
            WorkerState::resolve_gpu_uuid(1, Some("GPU-aaaa,GPU-bbbb"), None),
            PhysicalGpuId("GPU-bbbb".to_owned())
        );

        // Explicit MIG UUID preserves the MIG- prefix even when driver returns a GPU- UUID.
        assert_eq!(
            WorkerState::resolve_gpu_uuid(
                0,
                Some("MIG-fedcba98-7654-3210-fedc-ba9876543210"),
                Some(real_uuid.to_owned()),
            ),
            PhysicalGpuId("MIG-fedcba98-7654-3210-fedc-ba9876543210".to_owned())
        );

        // Only falls back to placeholder when neither visible UUID nor CUDA driver UUID exists.
        assert_eq!(
            WorkerState::resolve_gpu_uuid(0, Some(""), None),
            PhysicalGpuId("cuda:0".to_owned())
        );

        // When a real CUDA GPU is visible on this host, WorkerState::new(&[0]) must resolve the
        // real hardware `GPU-xxxxxxxx-...` UUID via `cuDeviceGetUuid`, never `"cuda:0"`.
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        if let Some(driver_uuid) = WorkerState::query_cuda_driver_uuid(0) {
            let live_uuid = WorkerState::new(&[0]).gpu_uuid();
            assert!(
                live_uuid.0.starts_with("GPU-") || live_uuid.0.starts_with("MIG-"),
                "expected real GPU/MIG UUID from cuDeviceGetUuid, got {live_uuid:?}"
            );
            assert_eq!(live_uuid.0, driver_uuid);
        }
    }

    #[test]
    fn worker_state_respects_process_worker_incarnation_override() {
        let _guard = lock_process_worker_incarnation_for_test();
        assert_eq!(WorkerState::new(&[0]).worker_incarnation(), 1);

        set_process_worker_incarnation(42);
        assert_eq!(WorkerState::new(&[0]).worker_incarnation(), 42);

        // Zero is ignored and must not clobber a valid incarnation.
        set_process_worker_incarnation(0);
        assert_eq!(WorkerState::new(&[0]).worker_incarnation(), 42);
    }

    #[test]
    fn set_host_ram_credit_bytes_enforces_and_clamps_global_pinned_host_budget() {
        let _guard = lock_global_pinned_host_budget_for_test();
        let state = WorkerState::new(&[0]);
        let mib = 1024 * 1024;
        assert_eq!(state.host_ram_credit_bytes(), None);

        // Credit below physical ceiling updates WorkerState, authority, and global pinned budget.
        state.set_host_ram_credit_bytes_with_ceiling((16 * mib) as u64, 64 * mib);
        assert_eq!(state.host_ram_credit_bytes(), Some((16 * mib) as u64));
        assert_eq!(varena::global_pinned_host_budget().limit_bytes(), 16 * mib);
        assert_eq!(state.vram_authority().host_ram_budget_bytes(), (16 * mib) as u64);
        assert!(varena::global_pinned_host_budget().try_reserve(16 * mib + 1).is_none());
        assert!(varena::global_pinned_host_budget().try_reserve(16 * mib).is_some());

        // Oversized credit clamps to the physical ceiling.
        state.set_host_ram_credit_bytes_with_ceiling((128 * mib) as u64, 64 * mib);
        assert_eq!(state.host_ram_credit_bytes(), Some((128 * mib) as u64));
        assert_eq!(varena::global_pinned_host_budget().limit_bytes(), 64 * mib);

        // Explicit zero credit on a warm worker MUST drop the previous ceiling to 0 immediately (`S2`).
        state.set_host_ram_credit_bytes_with_ceiling(0, 64 * mib);
        assert_eq!(state.host_ram_credit_bytes(), Some(0));
        assert_eq!(varena::global_pinned_host_budget().limit_bytes(), 0);
        assert_eq!(state.vram_authority().host_ram_budget_bytes(), 0);
        assert!(varena::global_pinned_host_budget().try_reserve(1).is_none());

        // Live path clamps against live host physical ceiling regardless of container RAM limit.
        let live_cap =
            varena::compute_host_cache_limit_bytes(varena::detect_total_host_ram_bytes(), None);
        state.set_host_ram_credit_bytes((16 * mib) as u64);
        assert_eq!(
            varena::global_pinned_host_budget().limit_bytes(),
            WorkerState::clamp_host_ram_credit_bytes((16 * mib) as u64, live_cap)
        );
        state.set_host_ram_credit_bytes(0);
        assert_eq!(state.host_ram_credit_bytes(), Some(0));
        assert_eq!(varena::global_pinned_host_budget().limit_bytes(), 0);
        assert_eq!(state.vram_authority().host_ram_budget_bytes(), 0);
    }

    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    #[test]
    fn non_cuda_nccl_mint_and_init_fail_honestly_with_unsupported() {
        let state = WorkerState::new(&[0]);
        let mint_err = state
            .mint_nccl_unique_id(7)
            .expect_err("non-CUDA build must refuse MintNcclUniqueId instead of faking Ok");
        assert!(
            mint_err.contains("Unsupported"),
            "expected Unsupported error, got: {mint_err}"
        );

        let dummy_b64 = "A".repeat(172);
        let init_err = state
            .init_nccl_comm(
                vec![PhysicalGpuId("GPU-a".into()), PhysicalGpuId("GPU-b".into())],
                7,
                0,
                2,
                &dummy_b64,
            )
            .expect_err("non-CUDA build must refuse InitNcclComm instead of faking Ok");
        assert!(
            init_err.contains("Unsupported"),
            "expected Unsupported error, got: {init_err}"
        );
        assert_eq!(state.live_nccl_comm_count(), 0);
        assert_eq!(state.total_nccl_comm_bytes(), 0);
    }

    #[test]
    fn abort_nccl_comm_removes_only_target_and_preserves_disjoint_clique() {
        let state = WorkerState::new(&[0]);
        let (id_a, id_b) = (101u64, 202u64);
        state.nccl_comm_table().insert_stub_for_test(id_a, 7, vec![PhysicalGpuId("GPU-a0".into()), PhysicalGpuId("GPU-a1".into())], 0, 2, vec![0, 1], 24 << 20);
        state.nccl_comm_table().insert_stub_for_test(id_b, 9, vec![PhysicalGpuId("GPU-b0".into()), PhysicalGpuId("GPU-b1".into()), PhysicalGpuId("GPU-b2".into()), PhysicalGpuId("GPU-b3".into())], 1, 4, vec![2, 3, 5, 7], 64 << 20);
        assert_eq!(state.live_nccl_comm_count(), 2);
        let pg_b = state.process_group_for_comm(id_b).expect("pg_b");
        assert_eq!((pg_b.rank(), pg_b.world_size(), pg_b.comm_generation(), pg_b.ordered_physical_ranks()), (1, 4, 9, &[2, 3, 5, 7][..]));
        assert!(!state.abort_nccl_comm_by_id(id_a, 6, "stale gen"));
        assert!(state.abort_nccl_comm_by_id(id_a, 7, "rank 1 fault"));
        assert!(!state.has_nccl_comm(id_a) && state.process_group_for_comm(id_a).is_err());
        assert!(state.has_nccl_comm(id_b) && state.process_group_for_comm(id_b).is_ok());
        assert_eq!((state.live_nccl_comm_count(), state.total_nccl_comm_bytes()), (1, 64 << 20));
        assert!(!state.abort_nccl_comm_by_id(id_a, 7, "duplicate abort"));
        // Cached Arc<ProcessGroup> is reused by both comm_id and comm_generation, and abort_all_nccl_comms drains cleanly.
        let pg_b_by_gen = state.process_group_for(9).expect("lookup by comm_generation");
        assert!(Arc::ptr_eq(&pg_b, &pg_b_by_gen));
        state.clear_nccl_workspaces(id_b);
        assert_eq!(state.abort_all_nccl_comms("session_shutdown"), 1);
        assert_eq!(state.live_nccl_comm_count(), 0);
        assert!(state.process_group_for(id_b).is_none());
    }

    #[test]
    fn worker_shared_slab_table_maps_ipc_slab_zero_copy_and_detaches_cleanly() {
        let mut slab = platform::shm::SharedSlab::create("cozy-worker-slab", 4096).unwrap();
        slab.as_mut_slice().fill(0xA5);
        let ro = slab.seal().unwrap();
        let (tx, rx) = platform::ipc::pair().unwrap();
        platform::shm::send_slab_fd(&tx, &ro).unwrap();
        let table = WorkerState::new(&[0]).shared_slabs();
        let mapping = table.attach_slab_from_stream("slab-0".into(), "sha256:cafe".into(), 4096, &rx).unwrap();
        assert_eq!((table.len(), table.total_mapped_bytes()), (1, 4096));
        assert_eq!(mapping.backing_addr(), table.get_slab_by_digest("sha256:cafe").unwrap().as_ptr() as usize);
        assert_eq!(table.resolve_shared_weight("sha256:cafe").unwrap().as_slice()[0], 0xA5);
        assert!(table.detach_slab("slab-0") && !table.detach_slab("slab-0") && table.is_empty());
        assert!(table.get_slab_by_digest("sha256:cafe").is_none());
        assert_eq!(mapping.as_slice()[4095], 0xA5);
    }
}
