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
//!     `UlyssesRuntime`, `shared_flux2_vae`, poison tracking, and project-scope forget hooks.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

#[cfg(all(feature = "cuda", target_os = "linux"))]
use base64::Engine as _;
use executor_api::PhysicalGpuId;

use crate::llm_client::SharedLlmClientCache;
use crate::pre_encode::PreEncodeCache;
use crate::stage_memo::StageMemoCache;
use crate::ulysses_runtime::UlyssesRuntime;
use crate::gpu_residency::NodeGpuResidency as GpuMemoryAuthority;

/// Cached per-gang NCCL communicator entry held by this per-GPU pure-executor worker (`cl-1444`).
pub struct CachedGangComm {
    pub gang_gpus: Vec<PhysicalGpuId>,
    pub comm_generation: u64,
    pub rank: u32,
    pub world_size: u32,
    pub comm_vram_bytes: u64,
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    pub handle: Option<strassen::internal::nccl_ffi::NcclProcessRankComm>,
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
    ulysses_runtime: Arc<UlyssesRuntime>,
    #[cfg(any(feature = "cuda", feature = "metal"))]
    shared_flux2_vae: crate::warm_cache::SharedFlux2VaeCache,
    nccl_comms: Mutex<BTreeMap<u64, CachedGangComm>>,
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
        let ulysses_runtime = Arc::new(UlyssesRuntime::new());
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
            ulysses_runtime,
            #[cfg(any(feature = "cuda", feature = "metal"))]
            shared_flux2_vae: crate::warm_cache::SharedFlux2VaeCache::default(),
            nccl_comms: Mutex::new(BTreeMap::new()),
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

    pub fn ulysses_runtime(&self) -> Arc<UlyssesRuntime> {
        Arc::clone(&self.ulysses_runtime)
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

    /// Rank-0 pure-executor handler for `Command::MintNcclUniqueId`: mints a 128-byte
    /// `ncclUniqueId` via `libnccl` (keeping `Engine::NodeScheduler` 100% zero-CUDA!).
    pub fn mint_nccl_unique_id(&self, comm_generation: u64) -> Result<String, String> {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let lib = strassen::internal::nccl_ffi::NcclLib::load()
                .map_err(|e| format!("failed to load libnccl for MintNcclUniqueId: {e}"))?;
            let uid = lib
                .get_unique_id()
                .map_err(|e| format!("ncclGetUniqueId failed: {e}"))?;
            let _ = comm_generation;
            Ok(base64::engine::general_purpose::STANDARD.encode(uid.internal))
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = comm_generation;
            Err(
                "Unsupported: NCCL unique ID minting requires a Linux CUDA build with libnccl.so.2"
                    .to_owned(),
            )
        }
    }

    /// Per-rank pure-executor handler for `Command::InitNcclComm`: initializes and caches the
    /// gang's NCCL communicator keyed by `comm_generation`, returning debited `comm_vram_bytes`.
    pub fn init_nccl_comm(
        &self,
        gang_gpus: Vec<PhysicalGpuId>,
        comm_generation: u64,
        rank: u32,
        world_size: u32,
        unique_id_b64: &str,
    ) -> Result<u64, String> {
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        {
            let _ = (gang_gpus, comm_generation, rank, world_size, unique_id_b64);
            Err(
                "Unsupported: NCCL communicator initialization requires a Linux CUDA build with libnccl.so.2"
                    .to_owned(),
            )
        }

        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(unique_id_b64)
                .map_err(|e| format!("invalid base64 ncclUniqueId: {e}"))?;
            if decoded.len() != 128 {
                return Err(format!(
                    "invalid ncclUniqueId byte length: expected 128, got {}",
                    decoded.len()
                ));
            }
            let mut raw = [0u8; 128];
            raw.copy_from_slice(&decoded);

            let uid = strassen::internal::nccl_ffi::NcclUniqueId { internal: raw };
            let comm = strassen::internal::nccl_ffi::NcclProcessRankComm::init_rank(
                comm_generation,
                world_size as usize,
                rank as usize,
                uid,
            )
            .map_err(|e| format!("ncclCommInitRank(rank={rank}, world={world_size}) failed: {e}"))?;
            let comm_vram_bytes = comm.estimated_vram_bytes();

            let mut comms = self.nccl_comms.lock().unwrap_or_else(|e| e.into_inner());
            comms.insert(
                comm_generation,
                CachedGangComm {
                    gang_gpus,
                    comm_generation,
                    rank,
                    world_size,
                    comm_vram_bytes,
                    handle: Some(comm),
                },
            );
            Ok(comm_vram_bytes)
        }
    }

    /// Per-rank pure-executor handler for `Command::AbortNcclComm`: aborts only the targeted
    /// `comm_generation` communicator without disturbing unrelated healthy disjoint cliques
    /// (`cl-1444`).
    pub fn abort_nccl_comm(&self, comm_generation: u64, reason: &str) -> bool {
        let removed = self
            .nccl_comms
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&comm_generation);
        let Some(entry) = removed else {
            return false;
        };
        tracing::info!(
            comm_generation,
            rank = entry.rank,
            world_size = entry.world_size,
            reason,
            "aborting Option B per-gang NCCL communicator"
        );
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        if let Some(comm) = entry.handle {
            comm.abort();
        }
        true
    }

    /// Total estimated VRAM debited across all live per-gang NCCL communicators on this worker
    /// (`var-047`).
    pub fn total_nccl_comm_bytes(&self) -> u64 {
        self.nccl_comms
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|c| c.comm_vram_bytes)
            .fold(0u64, u64::saturating_add)
    }

    pub fn has_nccl_comm(&self, comm_generation: u64) -> bool {
        self.nccl_comms
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&comm_generation)
    }

    pub fn live_nccl_comm_count(&self) -> usize {
        self.nccl_comms
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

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
        let id_a = 101u64;
        let id_b = 202u64;
        {
            let mut comms = state.nccl_comms.lock().unwrap();
            comms.insert(
                id_a,
                CachedGangComm {
                    gang_gpus: vec![PhysicalGpuId("GPU-a0".into()), PhysicalGpuId("GPU-a1".into())],
                    comm_generation: id_a,
                    rank: 0,
                    world_size: 2,
                    comm_vram_bytes: 24 << 20,
                    #[cfg(all(feature = "cuda", target_os = "linux"))]
                    handle: None,
                },
            );
            comms.insert(
                id_b,
                CachedGangComm {
                    gang_gpus: vec![
                        PhysicalGpuId("GPU-b0".into()),
                        PhysicalGpuId("GPU-b1".into()),
                        PhysicalGpuId("GPU-b2".into()),
                        PhysicalGpuId("GPU-b3".into()),
                    ],
                    comm_generation: id_b,
                    rank: 0,
                    world_size: 4,
                    comm_vram_bytes: 64 << 20,
                    #[cfg(all(feature = "cuda", target_os = "linux"))]
                    handle: None,
                },
            );
        }

        assert_eq!(state.live_nccl_comm_count(), 2);
        assert!(state.has_nccl_comm(id_a));
        assert!(state.has_nccl_comm(id_b));

        assert!(state.abort_nccl_comm(id_a, "rank 1 fault"));
        assert!(!state.has_nccl_comm(id_a), "aborted comm_id must be removed");
        assert!(
            state.has_nccl_comm(id_b),
            "abort_nccl_comm(id_a) must preserve disjoint healthy clique id_b"
        );
        assert_eq!(state.live_nccl_comm_count(), 1);
        assert_eq!(state.total_nccl_comm_bytes(), 64 << 20);

        // Idempotent second abort returns false and still preserves id_b.
        assert!(!state.abort_nccl_comm(id_a, "duplicate abort"));
        assert!(state.has_nccl_comm(id_b));
        assert_eq!(state.live_nccl_comm_count(), 1);
    }
}
