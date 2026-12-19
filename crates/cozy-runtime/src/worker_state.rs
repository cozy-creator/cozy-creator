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
    host_ram_credit_bytes: AtomicU64,
    poisoned_devices: Mutex<BTreeMap<i32, String>>,
    process_poisoned: Mutex<Option<String>>,
    touched_projects: Mutex<BTreeSet<String>>,
    forget_hooks: Mutex<Vec<ForgetProjectHook>>,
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
            worker_incarnation: AtomicU64::new(1),
            vram_authority,
            llm_clients: Mutex::new(llm_clients),
            pre_encode_cache,
            stage_memo_cache,
            ulysses_runtime,
            #[cfg(any(feature = "cuda", feature = "metal"))]
            shared_flux2_vae: crate::warm_cache::SharedFlux2VaeCache::default(),
            nccl_comms: Mutex::new(BTreeMap::new()),
            host_ram_credit_bytes: AtomicU64::new(0),
            poisoned_devices: Mutex::new(BTreeMap::new()),
            process_poisoned: Mutex::new(None),
            touched_projects: Mutex::new(BTreeSet::new()),
            forget_hooks: Mutex::new(Vec::new()),
        })
    }

    fn detect_gpu_uuid(ordinal: i32) -> PhysicalGpuId {
        if let Ok(visible) = std::env::var("CUDA_VISIBLE_DEVICES") {
            let first = visible
                .split(',')
                .map(str::trim)
                .find(|s| !s.is_empty());
            if let Some(tok) = first {
                if tok.starts_with("GPU-") || tok.starts_with("MIG-") {
                    return PhysicalGpuId(tok.to_owned());
                }
            }
        }
        PhysicalGpuId(format!("cuda:{ordinal}"))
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

    pub fn set_host_ram_credit_bytes(&self, bytes: u64) {
        self.host_ram_credit_bytes.store(bytes, Ordering::Release);
    }

    pub fn host_ram_credit_bytes(&self) -> u64 {
        self.host_ram_credit_bytes.load(Ordering::Acquire)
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
            // CPU-only test / non-CUDA build: return a deterministic 128-byte placeholder ID.
            let mut buf = [0u8; 128];
            buf[..8].copy_from_slice(&comm_generation.to_le_bytes());
            Ok(base64::engine::general_purpose::STANDARD.encode(buf))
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

        #[cfg(all(feature = "cuda", target_os = "linux"))]
        let (handle, comm_vram_bytes) = {
            let uid = strassen::internal::nccl_ffi::NcclUniqueId { internal: raw };
            let comm = strassen::internal::nccl_ffi::NcclProcessRankComm::init_rank(
                comm_generation,
                world_size as usize,
                rank as usize,
                uid,
            )
            .map_err(|e| format!("ncclCommInitRank(rank={rank}, world={world_size}) failed: {e}"))?;
            let vram = comm.estimated_vram_bytes();
            (Some(comm), vram)
        };

        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        let comm_vram_bytes = match world_size {
            0 | 1 => 0,
            2 => 24 << 20,
            3..=4 => 64 << 20,
            _ => 144 << 20,
        };

        let mut comms = self.nccl_comms.lock().unwrap_or_else(|e| e.into_inner());
        comms.insert(
            comm_generation,
            CachedGangComm {
                gang_gpus,
                comm_generation,
                rank,
                world_size,
                comm_vram_bytes,
                #[cfg(all(feature = "cuda", target_os = "linux"))]
                handle,
            },
        );
        Ok(comm_vram_bytes)
    }

    /// Per-rank pure-executor handler for `Command::AbortNcclComm`: aborts the dead/evicted gang
    /// communicator and invalidates any captured collective CUDA graphs without touching disjoint
    /// communicators (`cl-1444`).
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
        // Invalidate captured collective graphs tied to the aborted communicator.
        self.ulysses_runtime.clear_all();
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
}
