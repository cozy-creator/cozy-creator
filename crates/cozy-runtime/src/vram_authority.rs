//! Single-authority per-GPU VRAM & residency coordinator (`cozy-creator#4346`, Phase 2).
//!
//! Owner decision (2026-12-12): Shape A greenfield VRAM architecture — Calcifer stays the
//! CUDA-free job/lane scheduler while `cozy-runtime` owns GPU memory authority.
//!
//! Design highlights:
//! - One [`GpuDeviceContext`] per physical GPU ordinal (`0..N-1`), collected inside
//!   [`GpuMemoryAuthority`] (designed so Phase 3's single node-wide `cozy-runtime` daemon simply
//!   holds `Vec<Arc<GpuDeviceContext>>` across every GPU on the machine).
//! - Tracks live VRAM reservations and residency across:
//!   1. Model weight pools (`varena::Region` handles / `Engine::vmm_weight_vram_bytes`),
//!   2. Registered ephemeral & cache pools (`VmmScratchPoolHandle`, `SharedFlux2VaePool`,
//!      `CudnnAndGraphPool`, runner ephemera),
//!   3. 1:1 `cozy-llama` sidecar residency from authoritative RPC [`LlmMemorySnapshot`]s (zero
//!      Docker PID-namespace NVML guessing).
//! - Deterministic, continuous admission & LRU eviction planner
//!   ([`GpuMemoryAuthority::plan_admission`]) with **zero** GPU-size magic cliffs (`<= 40 GiB`
//!   removed):
//!   - **Tier 1:** Idle ephemeral scratch / CUDA-graph mempool (`cuDeviceGraphMemTrim`) / cuDNN
//!     scratch (`strassen_cudnn_release_scratch`) / shared VAE caches on the target GPU.
//!   - **Tier 2:** Idle `cozy-llama` sidecar VRAM (`Map(Level::Ram)` via RPC, respecting active
//!     checkouts).
//!   - **Tier 3:** LRU idle sibling model weights (demoted to the Phase 1 global pinned host-RAM
//!     budget before evicting to NVMe; active/protected models are never evicted).
//!   - **Tier 4:** Fail loudly with a typed, actionable [`InsufficientVram`] error if a single
//!     request's verified peak truly exceeds physical GPU capacity.
//! - Multi-GPU gang reservation ([`GpuMemoryAuthority::reserve_gang`]) acquires physical GPUs in
//!   strictly ascending ordinal order with atomic RAII rollback on partial failure (for 2/4/8-GPU
//!   Ulysses SP).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

use crate::llm_client::LlmMemorySnapshot;

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
use crate::warm_cache::SharedFlux2VaeCache;

/// Default CUDA driver / primary-context reserve subtracted from raw physical VRAM capacity.
pub const DEFAULT_DRIVER_OVERHEAD_BYTES: u64 = 1024 * 1024 * 1024;

/// Conservative fallback VRAM estimate per cached `SharedFlux2VaeEntry` when the engine reports
/// `0` VMM weight bytes (before first residency sample).
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
const DEFAULT_SHARED_FLUX2_VAE_ENTRY_BYTES: u64 = 640 * 1024 * 1024;

/// Compute total resident VRAM bytes for one `SharedFlux2VaeEntry`:
/// when `vmm_weight_bytes == 0`, always counts
/// `DEFAULT_SHARED_FLUX2_VAE_ENTRY_BYTES` PLUS any live `ephemeral_bytes` so non-zero scratch
/// never masks the ~640 MiB VAE weight footprint.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn shared_flux2_vae_entry_vram_bytes(
    vmm_weight_bytes: u64,
    ephemeral_bytes: u64,
) -> u64 {
    let weight_bytes = if vmm_weight_bytes > 0 {
        vmm_weight_bytes
    } else {
        DEFAULT_SHARED_FLUX2_VAE_ENTRY_BYTES
    };
    weight_bytes.saturating_add(ephemeral_bytes)
}

/// Compute actual VRAM bytes released when `SharedFlux2VaePool::trim()` pops and drops one entry:
/// non-VMM weights (`DEFAULT_SHARED_FLUX2_VAE_ENTRY_BYTES`) are only credited when the cache held
/// the sole remaining `Arc<Flux2Vae>` reference (`sole_owner == true`), preventing false freed-VRAM
/// accounting if an active/warm runner still pins a strong `Arc`.
#[cfg(any(test, all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn shared_flux2_vae_trim_freed_bytes(
    sole_owner: bool,
    vmm_reclaimed_bytes: u64,
    ephemeral_freed_bytes: u64,
) -> u64 {
    let non_vmm_weights_freed = if sole_owner && vmm_reclaimed_bytes == 0 {
        DEFAULT_SHARED_FLUX2_VAE_ENTRY_BYTES
    } else {
        0
    };
    ephemeral_freed_bytes
        .saturating_add(vmm_reclaimed_bytes)
        .saturating_add(non_vmm_weights_freed)
}

/// Category of an ephemeral or shared GPU cache pool registered with [`GpuDeviceContext`].
///
/// Variant ordering defines deterministic Tier-1 trim priority: zero-cost cuDNN / CUDA-graph
/// mempools and VMM scratch slabs are trimmed **before** evicting shared VAE caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EphemeralPoolKind {
    /// Persistent `strassen_cudnn.cu` workspace / NHWC scratch (`strassen_cudnn_release_scratch`).
    CudnnScratch,
    /// CUDA driver per-device Graph memory pool (`cuDeviceGraphMemTrim`).
    CudaGraphMemPool,
    /// Stable-VA `VmmScratchSlab` / conv scratch pool (`VmmScratchPool`).
    VmmScratchPool,
    /// Per-runner activation / conv / LoRA ephemera.
    RunnerEphemera,
    /// Process-wide `SharedFlux2VaeCache` entries resident on this GPU.
    SharedFlux2VaeCache,
    /// Caller-registered custom ephemeral GPU pool.
    Custom,
}

impl fmt::Display for EphemeralPoolKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CudnnScratch => write!(f, "cudnn_scratch"),
            Self::CudaGraphMemPool => write!(f, "cuda_graph_mempool"),
            Self::VmmScratchPool => write!(f, "vmm_scratch_pool"),
            Self::RunnerEphemera => write!(f, "runner_ephemera"),
            Self::SharedFlux2VaeCache => write!(f, "shared_flux2_vae_cache"),
            Self::Custom => write!(f, "custom_ephemeral_pool"),
        }
    }
}

/// Pure-safe interface for any GPU ephemeral/scratch/cache pool managed by [`GpuDeviceContext`].
pub trait EphemeralVramPool: Send + Sync {
    /// Unique human-readable pool name within its GPU device context.
    fn name(&self) -> &str;
    /// Pool category governing deterministic Tier-1 trim order.
    fn kind(&self) -> EphemeralPoolKind;
    /// Physical GPU ordinal owning this pool.
    fn gpu_id(&self) -> i32;
    /// Current live VRAM bytes occupied by this pool on `gpu_id()`.
    fn live_vram_bytes(&self) -> u64;
    /// Whether the pool is currently idle and safe to trim.
    fn is_idle(&self) -> bool {
        true
    }
    /// Whether the backing object is still alive (dead weak handles are pruned automatically).
    fn is_alive(&self) -> bool {
        true
    }
    /// Deterministically trim/unmap idle VRAM backing on `gpu_id()`, returning freed bytes.
    fn trim(&self) -> u64;
}

/// Registered [`EphemeralVramPool`] adapter for a `strassen::engine::Engine`'s `VmmScratchSlab`
/// and conv/LoRA ephemeral buffers.
///
/// Holds a `Weak<strassen::engine::Engine>` so dropping a runner automatically unregisters its
/// scratch pool without leaking memory or keeping CUDA contexts alive.
pub struct VmmScratchPoolHandle {
    name: String,
    gpu_id: i32,
    engine: Weak<strassen::engine::Engine>,
    in_use: Arc<AtomicU32>,
}

impl VmmScratchPoolHandle {
    pub fn new(
        name: impl Into<String>,
        gpu_id: i32,
        engine: &Arc<strassen::engine::Engine>,
    ) -> Self {
        Self {
            name: name.into(),
            gpu_id,
            engine: Arc::downgrade(engine),
            in_use: Arc::new(AtomicU32::new(0)),
        }
    }
}

impl EphemeralVramPool for VmmScratchPoolHandle {
    fn name(&self) -> &str {
        &self.name
    }

    fn kind(&self) -> EphemeralPoolKind {
        EphemeralPoolKind::VmmScratchPool
    }

    fn gpu_id(&self) -> i32 {
        self.gpu_id
    }

    fn live_vram_bytes(&self) -> u64 {
        self.engine
            .upgrade()
            .map_or(0, |eng| eng.ephemeral_vram_bytes())
    }

    fn is_idle(&self) -> bool {
        self.in_use.load(Ordering::Acquire) == 0
    }

    fn is_alive(&self) -> bool {
        self.engine.strong_count() > 0
    }

    fn trim(&self) -> u64 {
        if !self.is_idle() {
            return 0;
        }
        let Some(engine) = self.engine.upgrade() else {
            return 0;
        };
        let freed = engine.release_ephemeral_buffers_reporting();
        let _ = engine.trim_device_graph_mempool();
        freed
    }
}

/// Per-GPU pool adapter for persistent cuDNN workspace/NHWC scratch (`strassen_cudnn_release_scratch`)
/// and CUDA Graph mempool trimming (`cuDeviceGraphMemTrim`).
pub struct CudnnAndGraphPool {
    name: String,
    gpu_id: i32,
    estimated_bytes: AtomicU64,
}

impl CudnnAndGraphPool {
    pub fn new(gpu_id: i32) -> Self {
        Self {
            name: format!("gpu{gpu_id}:cudnn_and_graph_mempool"),
            gpu_id,
            estimated_bytes: AtomicU64::new(0),
        }
    }
}

impl EphemeralVramPool for CudnnAndGraphPool {
    fn name(&self) -> &str {
        &self.name
    }

    fn kind(&self) -> EphemeralPoolKind {
        EphemeralPoolKind::CudnnScratch
    }

    fn gpu_id(&self) -> i32 {
        self.gpu_id
    }

    fn live_vram_bytes(&self) -> u64 {
        self.estimated_bytes.load(Ordering::Acquire)
    }

    fn trim(&self) -> u64 {
        #[cfg(feature = "cuda")]
        trim_cuda_cudnn_and_graph_mempool(self.gpu_id);
        self.estimated_bytes.swap(0, Ordering::AcqRel)
    }
}

/// Per-GPU [`EphemeralVramPool`] adapter for [`SharedFlux2VaeCache`].
///
/// Scoped strictly to `gpu_id`: trimming GPU 0's shared Flux2 VAE cache pops entries under the
/// cache mutex via [`SharedFlux2VaeCache::take_device`], releases the lock, and runs CUDA stream
/// sync, ephemeral buffer release, targeted `varena::reclaim_regions`, and drop completely outside
/// the cache mutex — never blocking other GPUs or causing lock-order inversions.
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub(crate) struct SharedFlux2VaePool {
    name: String,
    gpu_id: i32,
    cache: SharedFlux2VaeCache,
    in_use: Arc<AtomicU32>,
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
impl SharedFlux2VaePool {
    pub(crate) fn new(gpu_id: i32, cache: SharedFlux2VaeCache) -> Self {
        Self {
            name: format!("gpu{gpu_id}:shared_flux2_vae"),
            gpu_id,
            cache,
            in_use: Arc::new(AtomicU32::new(0)),
        }
    }

    fn measure_entries(entries: &[crate::warm_cache::SharedFlux2VaeEntry]) -> u64 {
        entries
            .iter()
            .map(|entry| {
                shared_flux2_vae_entry_vram_bytes(
                    entry.engine.vmm_weight_vram_bytes(),
                    entry.engine.ephemeral_vram_bytes(),
                )
            })
            .fold(0u64, u64::saturating_add)
    }
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
impl EphemeralVramPool for SharedFlux2VaePool {
    fn name(&self) -> &str {
        &self.name
    }

    fn kind(&self) -> EphemeralPoolKind {
        EphemeralPoolKind::SharedFlux2VaeCache
    }

    fn gpu_id(&self) -> i32 {
        self.gpu_id
    }

    fn live_vram_bytes(&self) -> u64 {
        // Clone lightweight Arc wrappers under the lock, then measure Engine/varena bytes outside
        // `SharedComponentCache::inner` so the cache mutex is never held across Engine locks.
        let mut entries = Vec::new();
        self.cache.visit_device(self.gpu_id, |entry| {
            entries.push(entry.clone());
        });
        Self::measure_entries(&entries)
    }

    fn is_idle(&self) -> bool {
        self.in_use.load(Ordering::Acquire) == 0
    }

    fn trim(&self) -> u64 {
        if !self.is_idle() {
            return 0;
        }
        // Pop entries under the mutex and release the lock BEFORE running any CUDA stream sync,
        // `release_ephemeral_buffers()`, `varena::reclaim_regions`, or entry drops.
        let entries = self.cache.take_device(self.gpu_id);
        if entries.is_empty() {
            return 0;
        }
        let mut freed = 0u64;
        for entry in entries {
            let ephemeral_freed = entry.engine.release_ephemeral_buffers_reporting();
            let vmm_reclaimed = entry.engine.reclaim_own_vmm_weights() as u64;
            let sole_owner = Arc::strong_count(&entry.vae) == 1;
            drop(entry);
            freed = freed.saturating_add(shared_flux2_vae_trim_freed_bytes(
                sole_owner,
                vmm_reclaimed,
                ephemeral_freed,
            ));
        }
        freed
    }
}

/// Thread-safe, atomic [`EphemeralVramPool`] implementation for custom runtime caches and
/// deterministic unit/stress tests.
pub struct TrackedEphemeralPool {
    name: String,
    kind: EphemeralPoolKind,
    gpu_id: i32,
    live_bytes: AtomicU64,
    idle: AtomicBool,
    trim_count: AtomicU64,
}

impl TrackedEphemeralPool {
    pub fn new(
        name: impl Into<String>,
        kind: EphemeralPoolKind,
        gpu_id: i32,
        initial_bytes: u64,
    ) -> Self {
        Self {
            name: name.into(),
            kind,
            gpu_id,
            live_bytes: AtomicU64::new(initial_bytes),
            idle: AtomicBool::new(true),
            trim_count: AtomicU64::new(0),
        }
    }

    pub fn set_idle(&self, idle: bool) {
        self.idle.store(idle, Ordering::Release);
    }

    pub fn trim_count(&self) -> u64 {
        self.trim_count.load(Ordering::Acquire)
    }
}

impl EphemeralVramPool for TrackedEphemeralPool {
    fn name(&self) -> &str {
        &self.name
    }

    fn kind(&self) -> EphemeralPoolKind {
        self.kind
    }

    fn gpu_id(&self) -> i32 {
        self.gpu_id
    }

    fn live_vram_bytes(&self) -> u64 {
        self.live_bytes.load(Ordering::Acquire)
    }

    fn is_idle(&self) -> bool {
        self.idle.load(Ordering::Acquire)
    }

    fn trim(&self) -> u64 {
        if !self.is_idle() {
            return 0;
        }
        let current = self.live_bytes.load(Ordering::Acquire);
        self.trim_count.fetch_add(1, Ordering::AcqRel);
        self.live_bytes.store(0, Ordering::Release);
        current
    }
}

/// Residency tier of a tracked model construction on a [`GpuDeviceContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelResidencyTier {
    /// Weight pages currently mapped in GPU VRAM (`varena::Region` / GPU runner).
    Gpu,
    /// Weight pages demoted to warm Host RAM (`Map(Level::Ram)`), occupying 0 GPU VRAM.
    HostRam,
    /// Cold / evicted to NVMe (TensorFS backing only).
    Cold,
}

/// Per-model VRAM and host-RAM residency record owned by a [`GpuDeviceContext`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelVramRecord {
    pub name: String,
    pub residency: ModelResidencyTier,
    /// Live GPU weight VRAM bytes (`0` when `HostRam` or `Cold`).
    pub weight_vram_bytes: u64,
    /// Verified peak VRAM bytes required to execute this model (weights + activations + VAE).
    pub verified_peak_vram_bytes: u64,
    /// Pre-packed host-RAM backing bytes retained when resident on GPU or demoted to `HostRam`.
    pub host_ram_bytes: u64,
    /// Monotonic LRU sequence number (smaller = older = evicted first).
    pub last_used_seq: u64,
    /// Active in-flight invoke / pin lease count (`> 0` prevents eviction).
    pub active_leases: u32,
}

/// Provenance of the tracked `cozy-llama` sidecar memory accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LlmMemorySource {
    #[default]
    None,
    /// Authoritative 1:1 RPC snapshot from `cozy-llama`'s `AllocatorBridge::snapshot()`.
    RpcSnapshot,
    /// Fallback from `Load.facts` (`allocator_bytes` / `filled_bytes`).
    LoadFacts,
    /// Legacy NVML fallback.
    NvmlFallback,
}

/// Authoritative per-GPU residency state of the owned `cozy-llama` sidecar.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LlmSidecarResidency {
    pub vram_bytes: u64,
    pub host_ram_bytes: u64,
    pub active_allocations: u64,
    pub loaded_constructions: u64,
    pub in_flight: bool,
    pub source: LlmMemorySource,
}

/// Point-in-time VRAM & host-RAM residency breakdown for one physical GPU.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GpuResidencySnapshot {
    pub gpu_id: i32,
    pub total_vram_bytes: u64,
    pub software_cap_bytes: Option<u64>,
    pub effective_capacity_bytes: u64,
    pub driver_overhead_bytes: u64,
    pub usable_capacity_bytes: u64,
    pub model_weight_vram_bytes: u64,
    pub ephemeral_pool_vram_bytes: u64,
    pub llm_sidecar_vram_bytes: u64,
    pub llm_sidecar_host_ram_bytes: u64,
    pub reserved_vram_bytes: u64,
    pub accounted_used_vram_bytes: u64,
    pub accounted_free_vram_bytes: u64,
    pub host_ram_models_bytes: u64,
    pub gpu_model_count: usize,
    pub host_ram_model_count: usize,
}

/// Deterministic reclamation action planned by [`GpuMemoryAuthority::plan_admission`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdmissionAction {
    /// Tier 1a: Release persistent cuDNN scratch (`strassen_cudnn_release_scratch`) and trim the
    /// CUDA Graph mempool (`cuDeviceGraphMemTrim`) on `gpu_id`.
    TrimCudnnAndGraphMemPool { gpu_id: i32 },
    /// Tier 1b: Trim/unmap an idle registered ephemeral or shared cache pool on `gpu_id`.
    TrimEphemeralPool {
        gpu_id: i32,
        pool_name: String,
        kind: EphemeralPoolKind,
        estimated_bytes: u64,
    },
    /// Tier 2: Reclaim idle `cozy-llama` sidecar VRAM via `Map(Level::Ram)` RPC (verified via
    /// authoritative `AllocatorBridge::snapshot()`).
    ReclaimIdleLlmSidecar { gpu_id: i32, estimated_bytes: u64 },
    /// Tier 3a: Demote an LRU idle sibling model from GPU VRAM to warm Host RAM (within the
    /// Phase 1 global pinned/pageable host-RAM budget) via targeted `reclaim_own_vmm_weights()`.
    DemoteModelToHostRam {
        gpu_id: i32,
        model: String,
        estimated_vram_bytes: u64,
        host_ram_bytes: u64,
    },
    /// Tier 3b: Evict an LRU idle sibling model completely to NVMe when demoting to Host RAM would
    /// exceed the global host-RAM budget.
    EvictModelToNvme {
        gpu_id: i32,
        model: String,
        estimated_vram_bytes: u64,
    },
}

/// Reclaim tier-order and sidecar preservation policy for [`GpuMemoryAuthority::plan_admission_with_policy`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AdmissionPolicy {
    /// Demote idle GPU-resident sibling models (Tier 3) BEFORE reclaiming idle `cozy-llama` TE
    /// VRAM (Tier 2). Enabled for cold model switches so stale sibling DiTs (e.g. 71 GiB MOSS)
    /// yield before evicting reusable TEs or causing downstream VAE OOMs.
    pub demote_siblings_before_llm: bool,
    /// Skip Tier 2 `cozy-llama` eviction and exclude idle LLM VRAM from `projected_free_bytes`
    /// when a matching TE is intentionally kept resident for immediate prompt encoding.
    pub preserve_llm_sidecar: bool,
    /// Active reservation owner (e.g. current `request_id`) whose own reservation must NOT be
    /// subtracted a second time from `observed_free_bytes` / `accounted_free_vram_bytes`.
    pub exclude_reservation_owner: Option<String>,
}

/// Deterministic admission and reclamation plan produced for a target GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmissionPlan {
    pub gpu_id: i32,
    pub needed_bytes: u64,
    pub current_free_bytes: u64,
    pub projected_free_bytes: u64,
    pub actions: Vec<AdmissionAction>,
}

/// Typed, actionable Tier-4 refusal returned when a request's verified VRAM requirement cannot fit
/// on `gpu_id` even after exhausting Tiers 1–3 (ephemeral pools, idle `cozy-llama`, and all
/// unprotected LRU sibling models).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InsufficientVram {
    pub gpu_id: i32,
    pub needed_bytes: u64,
    pub total_vram_bytes: u64,
    pub usable_capacity_bytes: u64,
    pub current_free_bytes: u64,
    pub reclaimable_bytes: u64,
    pub shortfall_bytes: u64,
    pub protected_models: Vec<String>,
    pub snapshot: GpuResidencySnapshot,
}

impl fmt::Display for InsufficientVram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mib = |b: u64| b / (1024 * 1024);
        write!(
            f,
            "insufficient VRAM on GPU {}: need {} MiB, usable capacity {} MiB (total {} MiB, driver overhead {} MiB), current free {} MiB, reclaimable {} MiB, shortfall {} MiB (models={} MiB, ephemera={} MiB, llm={} MiB, reserved={} MiB, protected={:?})",
            self.gpu_id,
            mib(self.needed_bytes),
            mib(self.usable_capacity_bytes),
            mib(self.total_vram_bytes),
            mib(self.snapshot.driver_overhead_bytes),
            mib(self.current_free_bytes),
            mib(self.reclaimable_bytes),
            mib(self.shortfall_bytes),
            mib(self.snapshot.model_weight_vram_bytes),
            mib(self.snapshot.ephemeral_pool_vram_bytes),
            mib(self.snapshot.llm_sidecar_vram_bytes),
            mib(self.snapshot.reserved_vram_bytes),
            self.protected_models,
        )
    }
}

impl std::error::Error for InsufficientVram {}

#[derive(Debug, Clone)]
struct ActiveReservation {
    owner: String,
    bytes: u64,
}

struct DeviceState {
    total_vram_bytes: u64,
    software_cap_bytes: Option<u64>,
    driver_overhead_bytes: u64,
    models: BTreeMap<String, ModelVramRecord>,
    ephemeral_pools: Vec<Arc<dyn EphemeralVramPool>>,
    llm: LlmSidecarResidency,
    next_reservation_id: u64,
    reservations: BTreeMap<u64, ActiveReservation>,
}

impl DeviceState {
    fn prune_dead_pools(&mut self) {
        self.ephemeral_pools.retain(|p| p.is_alive());
    }

    fn effective_capacity_bytes(&self) -> u64 {
        match self.software_cap_bytes.filter(|&cap| cap > 0) {
            Some(cap) if self.total_vram_bytes > 0 => self.total_vram_bytes.min(cap),
            Some(cap) => cap,
            None => self.total_vram_bytes,
        }
    }

    fn snapshot(&self, gpu_id: i32) -> GpuResidencySnapshot {
        let effective_capacity_bytes = self.effective_capacity_bytes();
        let usable_capacity_bytes = effective_capacity_bytes
            .saturating_sub(self.driver_overhead_bytes);
        let mut model_weight_vram_bytes = 0u64;
        let mut host_ram_models_bytes = 0u64;
        let mut gpu_model_count = 0usize;
        let mut host_ram_model_count = 0usize;
        for m in self.models.values() {
            match m.residency {
                ModelResidencyTier::Gpu => {
                    model_weight_vram_bytes =
                        model_weight_vram_bytes.saturating_add(m.weight_vram_bytes);
                    host_ram_models_bytes = host_ram_models_bytes.saturating_add(m.host_ram_bytes);
                    gpu_model_count += 1;
                }
                ModelResidencyTier::HostRam => {
                    host_ram_models_bytes = host_ram_models_bytes.saturating_add(m.host_ram_bytes);
                    host_ram_model_count += 1;
                }
                ModelResidencyTier::Cold => {}
            }
        }
        let ephemeral_pool_vram_bytes = self
            .ephemeral_pools
            .iter()
            .filter(|p| p.is_alive())
            .map(|p| p.live_vram_bytes())
            .fold(0u64, u64::saturating_add);
        let llm_sidecar_vram_bytes = self.llm.vram_bytes;
        let reserved_vram_bytes = self
            .reservations
            .values()
            .map(|r| r.bytes)
            .fold(0u64, u64::saturating_add);
        let accounted_used_vram_bytes = model_weight_vram_bytes
            .saturating_add(ephemeral_pool_vram_bytes)
            .saturating_add(llm_sidecar_vram_bytes)
            .saturating_add(reserved_vram_bytes);
        let accounted_free_vram_bytes =
            usable_capacity_bytes.saturating_sub(accounted_used_vram_bytes);

        GpuResidencySnapshot {
            gpu_id,
            total_vram_bytes: self.total_vram_bytes,
            software_cap_bytes: self.software_cap_bytes,
            effective_capacity_bytes,
            driver_overhead_bytes: self.driver_overhead_bytes,
            usable_capacity_bytes,
            model_weight_vram_bytes,
            ephemeral_pool_vram_bytes,
            llm_sidecar_vram_bytes,
            llm_sidecar_host_ram_bytes: self.llm.host_ram_bytes,
            reserved_vram_bytes,
            accounted_used_vram_bytes,
            accounted_free_vram_bytes,
            host_ram_models_bytes,
            gpu_model_count,
            host_ram_model_count,
        }
    }
}

/// Single authoritative per-GPU memory context for physical GPU `gpu_id`.
///
/// Designed so Phase 3's node-wide `cozy-runtime` daemon simply holds `Vec<Arc<GpuDeviceContext>>`
/// (one context per physical GPU `0..N-1`), with strict per-GPU isolation for single-GPU jobs and
/// atomic gang reservation for multi-GPU Ulysses SP jobs.
pub struct GpuDeviceContext {
    gpu_id: i32,
    state: Mutex<DeviceState>,
}

impl GpuDeviceContext {
    /// Create a new per-GPU context with default driver overhead (`1 GiB`).
    pub fn new(gpu_id: i32, total_vram_bytes: u64) -> Self {
        Self::with_driver_overhead(gpu_id, total_vram_bytes, DEFAULT_DRIVER_OVERHEAD_BYTES)
    }

    /// Create a new per-GPU context with an explicit driver overhead reserve.
    pub fn with_driver_overhead(
        gpu_id: i32,
        total_vram_bytes: u64,
        driver_overhead_bytes: u64,
    ) -> Self {
        Self {
            gpu_id,
            state: Mutex::new(DeviceState {
                total_vram_bytes,
                software_cap_bytes: None,
                driver_overhead_bytes,
                models: BTreeMap::new(),
                ephemeral_pools: Vec::new(),
                llm: LlmSidecarResidency::default(),
                next_reservation_id: 1,
                reservations: BTreeMap::new(),
            }),
        }
    }

    /// Physical GPU ordinal owned by this context.
    pub fn gpu_id(&self) -> i32 {
        self.gpu_id
    }

    /// Immutable physical VRAM capacity recorded for this GPU ordinal.
    pub fn total_vram_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_vram_bytes
    }

    /// Initialize physical VRAM capacity once when previously unknown (`0`).
    ///
    /// Physical VRAM is immutable once discovered from this GPU ordinal so multi-GPU mixed-card
    /// hosts (e.g. 48 GiB GPU 0 + 16 GiB GPU 1) or software `--vram-gib` caps can never overwrite
    /// another GPU's true physical capacity.
    pub fn init_physical_total_vram_bytes(&self, total_vram_bytes: u64) {
        if total_vram_bytes == 0 {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.total_vram_bytes == 0 {
            st.total_vram_bytes = total_vram_bytes;
        }
    }

    /// Current optional software VRAM cap (`--vram-gib` / `gpu_memory_limit` / `display_limit`)
    /// applied on top of this GPU's immutable physical capacity.
    pub fn software_vram_cap(&self) -> Option<u64> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .software_cap_bytes
    }

    /// Update the optional software VRAM cap for this GPU without mutating its physical capacity.
    pub fn set_software_vram_cap(&self, cap_bytes: Option<u64>) {
        let normalized = cap_bytes.filter(|&c| c > 0);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.software_cap_bytes = normalized;
    }

    /// Effective planning capacity on this GPU (`min(physical_total, software_cap)` when capped).
    pub fn effective_capacity_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .effective_capacity_bytes()
    }

    /// Register an ephemeral or shared GPU cache pool on this GPU.
    ///
    /// Replaces any existing pool with the same `name()` and prunes dead weak handles.
    pub fn register_ephemeral_pool(&self, pool: Arc<dyn EphemeralVramPool>) {
        debug_assert_eq!(
            pool.gpu_id(),
            self.gpu_id,
            "ephemeral pool gpu_id mismatch on registration"
        );
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.prune_dead_pools();
        let name = pool.name().to_owned();
        st.ephemeral_pools.retain(|p| p.name() != name);
        st.ephemeral_pools.push(pool);
    }

    /// Trim a specific registered ephemeral pool by name outside the device lock, returning freed
    /// bytes.
    pub fn trim_ephemeral_pool(&self, name: &str) -> u64 {
        let target = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.prune_dead_pools();
            st.ephemeral_pools
                .iter()
                .find(|p| p.name() == name)
                .cloned()
        };
        match target {
            Some(pool) if pool.is_idle() => pool.trim(),
            _ => 0,
        }
    }

    /// Trim all currently idle registered ephemeral pools on this GPU in deterministic
    /// [`EphemeralPoolKind`] priority order outside the device lock.
    pub fn trim_all_idle_ephemeral_pools(&self) -> u64 {
        let mut pools: Vec<Arc<dyn EphemeralVramPool>> = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.prune_dead_pools();
            st.ephemeral_pools
                .iter()
                .filter(|p| p.is_idle())
                .cloned()
                .collect()
        };
        pools.sort_by(|a, b| (a.kind(), a.name()).cmp(&(b.kind(), b.name())));
        pools
            .into_iter()
            .map(|p| p.trim())
            .fold(0u64, u64::saturating_add)
    }

    /// Insert or update a model's VRAM & host-RAM residency record on this GPU.
    pub fn upsert_model(&self, record: ModelVramRecord) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let prev_leases = st
            .models
            .get(&record.name)
            .map_or(0, |existing| existing.active_leases);
        let mut next = record;
        if next.active_leases == 0 {
            next.active_leases = prev_leases;
        }
        st.models.insert(next.name.clone(), next);
    }

    /// Update a tracked model's residency tier and byte footprints in-place (inserting if absent).
    pub fn set_model_residency(
        &self,
        name: &str,
        residency: ModelResidencyTier,
        weight_vram_bytes: u64,
        verified_peak_vram_bytes: u64,
        host_ram_bytes: u64,
        last_used_seq: u64,
    ) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let effective_vram = match residency {
            ModelResidencyTier::Gpu => weight_vram_bytes,
            ModelResidencyTier::HostRam | ModelResidencyTier::Cold => 0,
        };
        let effective_host = match residency {
            ModelResidencyTier::Gpu | ModelResidencyTier::HostRam => host_ram_bytes,
            ModelResidencyTier::Cold => 0,
        };
        if let Some(rec) = st.models.get_mut(name) {
            rec.residency = residency;
            rec.weight_vram_bytes = effective_vram;
            if verified_peak_vram_bytes > 0 {
                rec.verified_peak_vram_bytes = verified_peak_vram_bytes;
            }
            rec.host_ram_bytes = effective_host;
            if last_used_seq > 0 {
                rec.last_used_seq = last_used_seq;
            }
        } else {
            st.models.insert(
                name.to_owned(),
                ModelVramRecord {
                    name: name.to_owned(),
                    residency,
                    weight_vram_bytes: effective_vram,
                    verified_peak_vram_bytes,
                    host_ram_bytes: effective_host,
                    last_used_seq,
                    active_leases: 0,
                },
            );
        }
    }

    /// Remove a model from this GPU's residency ledger (e.g. on `Command::Release`).
    pub fn remove_model(&self, name: &str) -> Option<ModelVramRecord> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .models
            .remove(name)
    }

    /// Fetch a snapshot of a single tracked model record.
    pub fn model(&self, name: &str) -> Option<ModelVramRecord> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .models
            .get(name)
            .cloned()
    }

    /// Snapshot all tracked model residency records on this GPU in deterministic name order.
    pub fn models(&self) -> Vec<ModelVramRecord> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .models
            .values()
            .cloned()
            .collect()
    }

    /// Returns `true` when any tracked model on this GPU currently holds an active execution lease.
    pub fn has_active_model_leases(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .models
            .values()
            .any(|m| m.active_leases > 0)
    }

    /// Acquire an RAII active-use lease on `name`, guaranteeing the planner will never evict
    /// `name` until the returned [`ModelLeaseGuard`] drops.
    pub fn acquire_model_lease(self: &Arc<Self>, name: &str) -> ModelLeaseGuard {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = st
            .models
            .entry(name.to_owned())
            .or_insert_with(|| ModelVramRecord {
                name: name.to_owned(),
                residency: ModelResidencyTier::Gpu,
                weight_vram_bytes: 0,
                verified_peak_vram_bytes: 0,
                host_ram_bytes: 0,
                last_used_seq: 0,
                active_leases: 0,
            });
        entry.active_leases = entry.active_leases.saturating_add(1);
        drop(st);
        ModelLeaseGuard {
            ctx: Arc::clone(self),
            model: name.to_owned(),
        }
    }

    /// Update `cozy-llama` sidecar residency from an authoritative 1:1 RPC [`LlmMemorySnapshot`].
    pub fn update_llm_from_rpc_snapshot(&self, snapshot: &LlmMemorySnapshot, in_flight: bool) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.llm = LlmSidecarResidency {
            vram_bytes: snapshot.authoritative_vram_bytes().unwrap_or(0),
            host_ram_bytes: snapshot.authoritative_host_ram_bytes(),
            active_allocations: snapshot.active_allocations(),
            loaded_constructions: snapshot.loaded_constructions,
            in_flight,
            source: LlmMemorySource::RpcSnapshot,
        };
    }

    /// Update `cozy-llama` sidecar residency directly.
    pub fn update_llm_residency(&self, residency: LlmSidecarResidency) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .llm = residency;
    }

    /// Read the current `cozy-llama` sidecar residency state on this GPU.
    pub fn llm_residency(&self) -> LlmSidecarResidency {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .llm
            .clone()
    }

    /// Point-in-time VRAM & host-RAM residency snapshot for this GPU.
    pub fn snapshot(&self) -> GpuResidencySnapshot {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.prune_dead_pools();
        st.snapshot(self.gpu_id)
    }

    /// Compute a deterministic admission & LRU eviction plan for `needed_bytes` on this GPU.
    ///
    /// Reclaim order:
    /// - **Tier 1:** Idle ephemeral pools (`CudnnScratch` -> `CudaGraphMemPool` ->
    ///   `VmmScratchPool` -> `RunnerEphemera` -> `SharedFlux2VaeCache` -> `Custom`), always
    ///   emitting `TrimCudnnAndGraphMemPool` first when pressure exists.
    /// - **Tier 2:** Idle `cozy-llama` sidecar VRAM (skipped when `in_flight == true`).
    /// - **Tier 3:** LRU idle sibling GPU models (strictly oldest `last_used_seq` first, skipping
    ///   `protected_models` and any model with `active_leases > 0`). Siblings that fit within
    ///   `host_ram_budget_bytes` demote to Host RAM (`DemoteModelToHostRam`); siblings that would
    ///   exceed the host-RAM budget evict to NVMe (`EvictModelToNvme`).
    /// - **Tier 4:** Return `Err(InsufficientVram)` loudly if `needed_bytes` exceeds physical
    ///   usable capacity or remains unsatisfied after exhausting Tiers 1–3.
    pub fn plan_admission(
        &self,
        needed_bytes: u64,
        protected_models: &BTreeSet<String>,
        host_ram_budget_bytes: u64,
    ) -> std::result::Result<AdmissionPlan, InsufficientVram> {
        self.plan_admission_with_observed_free(
            needed_bytes,
            None,
            protected_models,
            host_ram_budget_bytes,
        )
    }

    /// Total host-RAM bytes currently held by `ModelResidencyTier::HostRam` (demoted) models on
    /// this GPU context, used to enforce the process-wide global host-RAM budget across all GPUs.
    pub fn demoted_host_ram_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .models
            .values()
            .filter(|m| m.residency == ModelResidencyTier::HostRam)
            .map(|m| m.host_ram_bytes)
            .fold(0u64, u64::saturating_add)
    }

    /// Same as [`Self::plan_admission`], incorporating an optional live driver free-VRAM reading
    /// (`cuMemGetInfo_v2`) so unaccounted external/driver fragmentation is accounted conservatively.
    pub fn plan_admission_with_observed_free(
        &self,
        needed_bytes: u64,
        observed_free_bytes: Option<u64>,
        protected_models: &BTreeSet<String>,
        host_ram_budget_bytes: u64,
    ) -> std::result::Result<AdmissionPlan, InsufficientVram> {
        self.plan_admission_with_policy_and_peer_host_ram(
            needed_bytes,
            observed_free_bytes,
            protected_models,
            host_ram_budget_bytes,
            0,
            AdmissionPolicy::default(),
        )
    }

    fn plan_admission_with_policy_and_peer_host_ram(
        &self,
        needed_bytes: u64,
        observed_free_bytes: Option<u64>,
        protected_models: &BTreeSet<String>,
        host_ram_budget_bytes: u64,
        peer_host_ram_bytes: u64,
        policy: AdmissionPolicy,
    ) -> std::result::Result<AdmissionPlan, InsufficientVram> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.prune_dead_pools();
        let snap = st.snapshot(self.gpu_id);

        let own_reserved_bytes: u64 = policy
            .exclude_reservation_owner
            .as_deref()
            .map(|owner| {
                st.reservations
                    .values()
                    .filter(|r| r.owner == owner)
                    .map(|r| r.bytes)
                    .fold(0u64, u64::saturating_add)
            })
            .unwrap_or(0);
        let other_reserved_bytes = snap.reserved_vram_bytes.saturating_sub(own_reserved_bytes);
        let current_free = match observed_free_bytes {
            Some(obs) => obs.saturating_sub(other_reserved_bytes),
            None => snap
                .usable_capacity_bytes
                .saturating_sub(snap.accounted_used_vram_bytes.saturating_sub(own_reserved_bytes)),
        };

        // Hard capacity check: a single request exceeding usable GPU capacity can never fit.
        if snap.effective_capacity_bytes > 0 && needed_bytes > snap.usable_capacity_bytes {
            let mut protected: Vec<String> = protected_models.iter().cloned().collect();
            for m in st.models.values().filter(|m| m.active_leases > 0) {
                if !protected.contains(&m.name) {
                    protected.push(m.name.clone());
                }
            }
            protected.sort();
            return Err(InsufficientVram {
                gpu_id: self.gpu_id,
                needed_bytes,
                total_vram_bytes: snap.total_vram_bytes,
                usable_capacity_bytes: snap.usable_capacity_bytes,
                current_free_bytes: current_free,
                reclaimable_bytes: 0,
                shortfall_bytes: needed_bytes.saturating_sub(snap.usable_capacity_bytes),
                protected_models: protected,
                snapshot: snap,
            });
        }

        if current_free >= needed_bytes {
            return Ok(AdmissionPlan {
                gpu_id: self.gpu_id,
                needed_bytes,
                current_free_bytes: current_free,
                projected_free_bytes: current_free,
                actions: Vec::new(),
            });
        }

        let mut projected_free = current_free;
        let mut reclaimable_bytes = 0u64;
        let mut actions = Vec::new();

        // Tier 1a: Always trim persistent cuDNN workspace / NHWC scratch & CUDA Graph mempool first.
        actions.push(AdmissionAction::TrimCudnnAndGraphMemPool {
            gpu_id: self.gpu_id,
        });

        // Tier 1b: Idle registered ephemeral / cache pools in deterministic priority order.
        let mut idle_pools: Vec<(EphemeralPoolKind, String, u64)> = st
            .ephemeral_pools
            .iter()
            .filter(|p| p.is_alive() && p.is_idle())
            .map(|p| (p.kind(), p.name().to_owned(), p.live_vram_bytes()))
            .filter(|(_, _, bytes)| *bytes > 0)
            .collect();
        idle_pools.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));

        for (kind, pool_name, bytes) in idle_pools {
            if projected_free >= needed_bytes {
                break;
            }
            actions.push(AdmissionAction::TrimEphemeralPool {
                gpu_id: self.gpu_id,
                pool_name,
                kind,
                estimated_bytes: bytes,
            });
            projected_free = projected_free.saturating_add(bytes);
            reclaimable_bytes = reclaimable_bytes.saturating_add(bytes);
        }

        let push_llm_reclaim = |actions: &mut Vec<AdmissionAction>,
                                projected_free: &mut u64,
                                reclaimable_bytes: &mut u64| {
            if !policy.preserve_llm_sidecar
                && *projected_free < needed_bytes
                && !st.llm.in_flight
                && st.llm.vram_bytes > 0
            {
                let llm_bytes = st.llm.vram_bytes;
                actions.push(AdmissionAction::ReclaimIdleLlmSidecar {
                    gpu_id: self.gpu_id,
                    estimated_bytes: llm_bytes,
                });
                *projected_free = projected_free.saturating_add(llm_bytes);
                *reclaimable_bytes = reclaimable_bytes.saturating_add(llm_bytes);
            }
        };

        let push_sibling_demotions = |actions: &mut Vec<AdmissionAction>,
                                      projected_free: &mut u64,
                                      reclaimable_bytes: &mut u64| {
            if *projected_free >= needed_bytes {
                return;
            }
            let mut candidates: Vec<&ModelVramRecord> = st
                .models
                .values()
                .filter(|m| {
                    m.residency == ModelResidencyTier::Gpu
                        && m.active_leases == 0
                        && !protected_models.contains(&m.name)
                })
                .collect();
            candidates.sort_by(|a, b| (a.last_used_seq, &a.name).cmp(&(b.last_used_seq, &b.name)));

            // Track projected warm Host-RAM occupancy across THIS GPU plus all sibling GPUs
            // (`peer_host_ram_bytes`) against Phase 1's process-wide host-RAM budget so demoting
            // across multiple GPUs never double-commits pinned host RAM.
            let mut projected_host_ram: u64 = peer_host_ram_bytes.saturating_add(
                st.models
                    .values()
                    .filter(|m| m.residency == ModelResidencyTier::HostRam)
                    .map(|m| m.host_ram_bytes)
                    .fold(0u64, u64::saturating_add),
            );

            for m in candidates {
                if *projected_free >= needed_bytes {
                    break;
                }
                let vram_bytes = m.weight_vram_bytes;
                let host_bytes = if m.host_ram_bytes > 0 {
                    m.host_ram_bytes
                } else {
                    vram_bytes
                };
                if host_ram_budget_bytes > 0
                    && projected_host_ram.saturating_add(host_bytes) <= host_ram_budget_bytes
                {
                    actions.push(AdmissionAction::DemoteModelToHostRam {
                        gpu_id: self.gpu_id,
                        model: m.name.clone(),
                        estimated_vram_bytes: vram_bytes,
                        host_ram_bytes: host_bytes,
                    });
                    projected_host_ram = projected_host_ram.saturating_add(host_bytes);
                } else {
                    actions.push(AdmissionAction::EvictModelToNvme {
                        gpu_id: self.gpu_id,
                        model: m.name.clone(),
                        estimated_vram_bytes: vram_bytes,
                    });
                }
                *projected_free = projected_free.saturating_add(vram_bytes);
                *reclaimable_bytes = reclaimable_bytes.saturating_add(vram_bytes);
            }
        };

        // On cold model switches (or when keeping a matching `cozy-llama` TE resident), demote idle
        // sibling DiT models (Tier 3) BEFORE reclaiming idle LLM TEs (Tier 2) so stale sibling
        // weights (e.g. 71 GiB MOSS) never stay pinned on GPU while evicting reusable TEs or causing
        // downstream VAE OOMs.
        if policy.demote_siblings_before_llm || policy.preserve_llm_sidecar {
            push_sibling_demotions(&mut actions, &mut projected_free, &mut reclaimable_bytes);
            push_llm_reclaim(&mut actions, &mut projected_free, &mut reclaimable_bytes);
        } else {
            push_llm_reclaim(&mut actions, &mut projected_free, &mut reclaimable_bytes);
            push_sibling_demotions(&mut actions, &mut projected_free, &mut reclaimable_bytes);
        }

        // Tier 4: Fail loudly with a typed, actionable `InsufficientVram` report if still short.
        if projected_free < needed_bytes {
            let mut protected: Vec<String> = protected_models.iter().cloned().collect();
            for m in st.models.values().filter(|m| m.active_leases > 0) {
                if !protected.contains(&m.name) {
                    protected.push(m.name.clone());
                }
            }
            protected.sort();
            return Err(InsufficientVram {
                gpu_id: self.gpu_id,
                needed_bytes,
                total_vram_bytes: snap.total_vram_bytes,
                usable_capacity_bytes: snap.usable_capacity_bytes,
                current_free_bytes: current_free,
                reclaimable_bytes,
                shortfall_bytes: needed_bytes.saturating_sub(projected_free),
                protected_models: protected,
                snapshot: snap,
            });
        }

        Ok(AdmissionPlan {
            gpu_id: self.gpu_id,
            needed_bytes,
            current_free_bytes: current_free,
            projected_free_bytes: projected_free,
            actions,
        })
    }

    /// Reserve `bytes` of VRAM on this GPU if currently available (without evicting), returning an
    /// RAII [`VramReservationGuard`] that releases the reservation on drop.
    pub fn try_reserve(
        self: &Arc<Self>,
        bytes: u64,
        owner: impl Into<String>,
        protected_models: &BTreeSet<String>,
    ) -> std::result::Result<VramReservationGuard, InsufficientVram> {
        self.try_reserve_inner(bytes, owner, protected_models, false)
    }

    /// Reserve a non-evictable minimum VRAM floor `bytes` on this GPU for an invoke whose
    /// `protected_models` have VMM-streamable/evictable resident weights (e.g. Run 2 warm same-model
    /// multi-GPU Ulysses).
    ///
    /// Idle resident weights belonging to `protected_models` (`active_leases == 0`) can stream out
    /// through VMM on demand and therefore do NOT block non-evictable floor admission. Active
    /// leases (`active_leases > 0`), other reservations, ephemeral pools, LLM sidecars, and
    /// unprotected sibling models still count against usable capacity.
    pub fn try_reserve_floor(
        self: &Arc<Self>,
        bytes: u64,
        owner: impl Into<String>,
        protected_models: &BTreeSet<String>,
    ) -> std::result::Result<VramReservationGuard, InsufficientVram> {
        self.try_reserve_inner(bytes, owner, protected_models, true)
    }

    fn try_reserve_inner(
        self: &Arc<Self>,
        bytes: u64,
        owner: impl Into<String>,
        protected_models: &BTreeSet<String>,
        evictable_protected_weights: bool,
    ) -> std::result::Result<VramReservationGuard, InsufficientVram> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.prune_dead_pools();
        let snap = st.snapshot(self.gpu_id);
        let available_bytes = if evictable_protected_weights {
            let non_evictable_model_weight_bytes = st
                .models
                .values()
                .filter(|m| {
                    m.residency == ModelResidencyTier::Gpu
                        && !(protected_models.contains(&m.name) && m.active_leases == 0)
                })
                .map(|m| m.weight_vram_bytes)
                .fold(0u64, u64::saturating_add);
            let floor_occupied_bytes = non_evictable_model_weight_bytes
                .saturating_add(snap.ephemeral_pool_vram_bytes)
                .saturating_add(snap.llm_sidecar_vram_bytes)
                .saturating_add(snap.reserved_vram_bytes);
            snap.usable_capacity_bytes
                .saturating_sub(floor_occupied_bytes)
        } else {
            snap.accounted_free_vram_bytes
        };
        if available_bytes < bytes {
            let mut protected: Vec<String> = protected_models.iter().cloned().collect();
            for m in st.models.values().filter(|m| m.active_leases > 0) {
                if !protected.contains(&m.name) {
                    protected.push(m.name.clone());
                }
            }
            protected.sort();
            let reclaimable_bytes = available_bytes.saturating_sub(snap.accounted_free_vram_bytes);
            return Err(InsufficientVram {
                gpu_id: self.gpu_id,
                needed_bytes: bytes,
                total_vram_bytes: snap.total_vram_bytes,
                usable_capacity_bytes: snap.usable_capacity_bytes,
                current_free_bytes: snap.accounted_free_vram_bytes,
                reclaimable_bytes,
                shortfall_bytes: bytes.saturating_sub(available_bytes),
                protected_models: protected,
                snapshot: snap,
            });
        }
        let id = st.next_reservation_id;
        st.next_reservation_id = st.next_reservation_id.saturating_add(1);
        st.reservations.insert(
            id,
            ActiveReservation {
                owner: owner.into(),
                bytes,
            },
        );
        drop(st);
        Ok(VramReservationGuard {
            ctx: Arc::clone(self),
            reservation_id: id,
            bytes,
        })
    }

    fn release_reservation(&self, reservation_id: u64) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reservations
            .remove(&reservation_id);
    }

    fn release_model_lease(&self, model: &str) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = st.models.get_mut(model) {
            rec.active_leases = rec.active_leases.saturating_sub(1);
        }
    }
}

/// RAII active-use lease preventing eviction of a resident model while an invoke is running.
pub struct ModelLeaseGuard {
    ctx: Arc<GpuDeviceContext>,
    model: String,
}

impl ModelLeaseGuard {
    pub fn gpu_id(&self) -> i32 {
        self.ctx.gpu_id()
    }

    pub fn model(&self) -> &str {
        &self.model
    }
}

impl Drop for ModelLeaseGuard {
    fn drop(&mut self) {
        self.ctx.release_model_lease(&self.model);
    }
}

/// RAII single-GPU VRAM reservation guard; automatically returns reserved bytes on drop.
pub struct VramReservationGuard {
    ctx: Arc<GpuDeviceContext>,
    reservation_id: u64,
    bytes: u64,
}

impl VramReservationGuard {
    pub fn gpu_id(&self) -> i32 {
        self.ctx.gpu_id()
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn owner(&self) -> Option<String> {
        self.ctx
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reservations
            .get(&self.reservation_id)
            .map(|r| r.owner.clone())
    }
}

impl Drop for VramReservationGuard {
    fn drop(&mut self) {
        self.ctx.release_reservation(self.reservation_id);
    }
}

/// Atomic multi-GPU gang VRAM reservation (e.g. 2/4/8-GPU Ulysses SP).
///
/// Acquired in strictly ascending `gpu_id` order; if any rank fails admission, all previously
/// acquired ranks roll back immediately via RAII drop.
pub struct GangVramReservation {
    guards: Vec<VramReservationGuard>,
}

impl GangVramReservation {
    /// Physical GPU ordinals held by this gang reservation (sorted ascending).
    pub fn gpu_ids(&self) -> Vec<i32> {
        self.guards.iter().map(VramReservationGuard::gpu_id).collect()
    }

    /// Total reserved bytes summed across all GPUs in the gang.
    pub fn total_bytes(&self) -> u64 {
        self.guards
            .iter()
            .map(VramReservationGuard::bytes)
            .fold(0u64, u64::saturating_add)
    }

    /// Individual per-GPU reservation guards.
    pub fn guards(&self) -> &[VramReservationGuard] {
        &self.guards
    }
}

/// Process/node-wide GPU memory authority coordinating per-GPU [`GpuDeviceContext`] instances
/// (`0..N-1`) and the shared global Host-RAM budget.
pub struct GpuMemoryAuthority {
    devices: RwLock<BTreeMap<i32, Arc<GpuDeviceContext>>>,
    host_ram_budget_bytes: AtomicU64,
    driver_overhead_bytes: AtomicU64,
}

impl Default for GpuMemoryAuthority {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuMemoryAuthority {
    /// Create a new [`GpuMemoryAuthority`] initialized with Phase 1's global pinned host-RAM
    /// budget (`strassen::weights::global_pinned_host_budget()`).
    pub fn new() -> Self {
        let default_host_budget = strassen::internal::weights::global_pinned_host_budget().limit_bytes() as u64;
        Self::with_host_ram_budget_bytes(default_host_budget)
    }

    /// Create a new [`GpuMemoryAuthority`] with an explicit global host-RAM budget (bytes).
    pub fn with_host_ram_budget_bytes(host_ram_budget_bytes: u64) -> Self {
        Self {
            devices: RwLock::new(BTreeMap::new()),
            host_ram_budget_bytes: AtomicU64::new(host_ram_budget_bytes),
            driver_overhead_bytes: AtomicU64::new(DEFAULT_DRIVER_OVERHEAD_BYTES),
        }
    }

    /// Current global host-RAM budget used by Tier-3 demotion vs. NVMe eviction planning.
    pub fn host_ram_budget_bytes(&self) -> u64 {
        self.host_ram_budget_bytes.load(Ordering::Acquire)
    }

    /// Update the global host-RAM budget (bytes).
    pub fn set_host_ram_budget_bytes(&self, bytes: u64) {
        self.host_ram_budget_bytes.store(bytes, Ordering::Release);
    }

    /// Return the [`GpuDeviceContext`] for `gpu_id`, creating and registering it if absent.
    ///
    /// Physical `total_vram_bytes` is immutable once initialized to a non-zero value for that GPU
    /// ordinal; use [`Self::set_device_software_vram_cap`] for software caps (`--vram-gib` /
    /// `gpu_memory_limit` / `display_limit`).
    pub fn get_or_create_device(&self, gpu_id: i32, total_vram_bytes: u64) -> Arc<GpuDeviceContext> {
        if let Some(existing) = self
            .devices
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&gpu_id)
            .cloned()
        {
            if total_vram_bytes > 0 && existing.total_vram_bytes() == 0 {
                existing.init_physical_total_vram_bytes(total_vram_bytes);
            }
            return existing;
        }
        let mut map = self.devices.write().unwrap_or_else(|e| e.into_inner());
        let overhead = self.driver_overhead_bytes.load(Ordering::Acquire);
        let ctx = map
            .entry(gpu_id)
            .or_insert_with(|| {
                Arc::new(GpuDeviceContext::with_driver_overhead(
                    gpu_id,
                    total_vram_bytes,
                    overhead,
                ))
            });
        if total_vram_bytes > 0 && ctx.total_vram_bytes() == 0 {
            ctx.init_physical_total_vram_bytes(total_vram_bytes);
        }
        Arc::clone(ctx)
    }

    /// Update the optional software VRAM cap on `gpu_id` without altering its physical capacity.
    pub fn set_device_software_vram_cap(&self, gpu_id: i32, cap_bytes: Option<u64>) {
        if let Some(ctx) = self.device(gpu_id) {
            ctx.set_software_vram_cap(cap_bytes);
        }
    }

    /// Look up an already-registered [`GpuDeviceContext`] by physical GPU ordinal.
    pub fn device(&self, gpu_id: i32) -> Option<Arc<GpuDeviceContext>> {
        self.devices
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&gpu_id)
            .cloned()
    }

    /// Return all registered per-GPU contexts ordered by physical GPU index (`0..N-1`).
    ///
    /// Directly supports Phase 3's single node-wide `cozy-runtime` daemon layout.
    pub fn device_contexts(&self) -> Vec<Arc<GpuDeviceContext>> {
        self.devices
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect()
    }

    /// Plan admission for `needed_bytes` on physical GPU `gpu_id`, respecting `protected_models`
    /// and the global host-RAM budget.
    pub fn plan_admission(
        &self,
        gpu_id: i32,
        needed_bytes: u64,
        protected_models: &BTreeSet<String>,
    ) -> std::result::Result<AdmissionPlan, InsufficientVram> {
        self.plan_admission_with_observed_free(gpu_id, needed_bytes, None, protected_models)
    }

    /// Plan admission for `needed_bytes` on physical GPU `gpu_id`, incorporating an optional live
    /// driver free-VRAM measurement (`cuMemGetInfo_v2`).
    pub fn plan_admission_with_observed_free(
        &self,
        gpu_id: i32,
        needed_bytes: u64,
        observed_free_bytes: Option<u64>,
        protected_models: &BTreeSet<String>,
    ) -> std::result::Result<AdmissionPlan, InsufficientVram> {
        self.plan_admission_with_policy(
            gpu_id,
            needed_bytes,
            observed_free_bytes,
            protected_models,
            AdmissionPolicy::default(),
        )
    }

    /// Policy-controlled admission planner allowing callers (e.g. cold model switches in
    /// `server.rs`) to demote stale idle DiT siblings (Tier 3) before reclaiming reusable LLM TEs
    /// (Tier 2), and to exclude preserved matching TEs from projected reclaim credit.
    pub fn plan_admission_with_policy(
        &self,
        gpu_id: i32,
        needed_bytes: u64,
        observed_free_bytes: Option<u64>,
        protected_models: &BTreeSet<String>,
        policy: AdmissionPolicy,
    ) -> std::result::Result<AdmissionPlan, InsufficientVram> {
        let ctx = self.get_or_create_device(gpu_id, 0);
        let host_budget = self.host_ram_budget_bytes();
        // Aggregate demoted `HostRam` bytes across every OTHER physical GPU on the machine so
        // Phase 1's process-wide global host-RAM budget is never exceeded by multi-GPU demotions.
        let peer_host_ram_bytes = self
            .device_contexts()
            .into_iter()
            .filter(|peer| peer.gpu_id() != gpu_id)
            .map(|peer| peer.demoted_host_ram_bytes())
            .fold(0u64, u64::saturating_add);
        ctx.plan_admission_with_policy_and_peer_host_ram(
            needed_bytes,
            observed_free_bytes,
            protected_models,
            host_budget,
            peer_host_ram_bytes,
            policy,
        )
    }

    /// Reserve `bytes` on a single physical GPU `gpu_id`.
    pub fn try_reserve(
        &self,
        gpu_id: i32,
        bytes: u64,
        owner: impl Into<String>,
        protected_models: &BTreeSet<String>,
    ) -> std::result::Result<VramReservationGuard, InsufficientVram> {
        let ctx = self.get_or_create_device(gpu_id, 0);
        ctx.try_reserve(bytes, owner, protected_models)
    }

    /// Reserve a non-evictable minimum VRAM floor `bytes` on `gpu_id`, treating idle resident
    /// weights of `protected_models` as VMM-evictable/streamable headroom.
    pub fn try_reserve_floor(
        &self,
        gpu_id: i32,
        bytes: u64,
        owner: impl Into<String>,
        protected_models: &BTreeSet<String>,
    ) -> std::result::Result<VramReservationGuard, InsufficientVram> {
        let ctx = self.get_or_create_device(gpu_id, 0);
        ctx.try_reserve_floor(bytes, owner, protected_models)
    }

    /// Atomically acquire a multi-GPU gang reservation across `gpu_ids` (e.g. 2/4/8-GPU Ulysses
    /// SP) with uniform per-GPU byte requirements.
    ///
    /// Deduplicates and sorts `gpu_ids` in ascending physical order for deadlock freedom. If ANY
    /// GPU cannot satisfy `bytes_per_gpu`, all previously acquired reservations roll back
    /// immediately before returning `Err(InsufficientVram)`.
    pub fn reserve_gang(
        &self,
        gpu_ids: &[i32],
        bytes_per_gpu: u64,
        owner: impl Into<String>,
        protected_models: &BTreeSet<String>,
    ) -> std::result::Result<GangVramReservation, InsufficientVram> {
        let reqs: Vec<(i32, u64)> = gpu_ids.iter().map(|&id| (id, bytes_per_gpu)).collect();
        self.reserve_gang_per_gpu(&reqs, owner, protected_models)
    }

    /// Atomically acquire a multi-GPU gang reservation with per-GPU byte requirements (e.g. rank 0
    /// primary decode floor + sharded activations + Ulysses communication workspace vs. follower
    /// ranks).
    ///
    /// Deduplicates and sorts by ascending physical `gpu_id` (taking the max bytes on duplicate
    /// ordinals) for deadlock freedom. If ANY GPU cannot satisfy its requirement, all previously
    /// acquired reservations roll back immediately via RAII drop before returning
    /// `Err(InsufficientVram)` naming the short GPU ordinal.
    pub fn reserve_gang_per_gpu(
        &self,
        gpu_requirements: &[(i32, u64)],
        owner: impl Into<String>,
        protected_models: &BTreeSet<String>,
    ) -> std::result::Result<GangVramReservation, InsufficientVram> {
        self.reserve_gang_per_gpu_inner(gpu_requirements, owner, protected_models, false)
    }

    /// Atomically acquire a multi-GPU non-evictable gang floor reservation with per-GPU byte
    /// requirements, treating idle VMM-streamable resident weights of `protected_models` as
    /// reclaimable/streamable headroom so warm Run 2 of the same multi-GPU model does not self-OOM
    /// while active leases, other reservations, and unprotected siblings are still enforced.
    pub fn reserve_gang_floor_per_gpu(
        &self,
        gpu_requirements: &[(i32, u64)],
        owner: impl Into<String>,
        protected_models: &BTreeSet<String>,
    ) -> std::result::Result<GangVramReservation, InsufficientVram> {
        self.reserve_gang_per_gpu_inner(gpu_requirements, owner, protected_models, true)
    }

    fn reserve_gang_per_gpu_inner(
        &self,
        gpu_requirements: &[(i32, u64)],
        owner: impl Into<String>,
        protected_models: &BTreeSet<String>,
        evictable_protected_weights: bool,
    ) -> std::result::Result<GangVramReservation, InsufficientVram> {
        let mut by_gpu: BTreeMap<i32, u64> = BTreeMap::new();
        for &(gpu_id, bytes) in gpu_requirements {
            by_gpu
                .entry(gpu_id)
                .and_modify(|existing| *existing = (*existing).max(bytes))
                .or_insert(bytes);
        }
        let owner_str = owner.into();
        let mut guards = Vec::with_capacity(by_gpu.len());
        for (gpu_id, bytes) in by_gpu {
            let res = if evictable_protected_weights {
                self.try_reserve_floor(gpu_id, bytes, owner_str.clone(), protected_models)
            } else {
                self.try_reserve(gpu_id, bytes, owner_str.clone(), protected_models)
            };
            match res {
                Ok(guard) => guards.push(guard),
                Err(err) => {
                    // Explicit rollback: dropping `guards` immediately releases every earlier GPU.
                    drop(guards);
                    return Err(err);
                }
            }
        }
        Ok(GangVramReservation { guards })
    }
}

/// Compute cap-aware effective free VRAM (`RS-6`) so software caps (`--vram-gib` /
/// `gpu_memory_limit` / `display_limit`) on a larger physical GPU exercise the exact same
/// admission and eviction path as a real smaller GPU.
pub(crate) fn effective_free_vram_bytes(
    physical_free: u64,
    physical_total: u64,
    software_cap_bytes: Option<u64>,
    fallback_used_bytes: u64,
) -> u64 {
    let Some(cap) = software_cap_bytes.filter(|&c| c > 0) else {
        return physical_free;
    };
    let used_on_device = if physical_total > 0 {
        physical_total.saturating_sub(physical_free)
    } else {
        fallback_used_bytes
    };
    physical_free.min(cap.saturating_sub(used_on_device))
}

/// Release persistent cuDNN workspace/NHWC scratch and trim the CUDA driver per-device Graph
/// memory pool on `gpu_id`.
#[cfg(feature = "cuda")]
pub(crate) fn trim_cuda_cudnn_and_graph_mempool(gpu_id: i32) {
    strassen::internal::cuda_ffi::release_loaded_cudnn_scratch(gpu_id);
    if let Ok(rt) =
        strassen::internal::cuda_ffi::CudaBlockGraphRuntime::new_on_device_scoped(gpu_id, 0)
    {
        let _ = rt.driver_arc().device_graph_mem_trim(gpu_id);
    }
}

/// Per-GPU CUDA/cuDNN VRAM probe and Tier-1/Tier-4 reclaimer owned by `vram_authority` so
/// `llm_client` never reaches directly into `strassen::internal::{cuda_ffi, alloc, weights}`.
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub(crate) struct CudaDeviceVramReclaimer {
    gpu_id: i32,
    runtime: Option<strassen::internal::cuda_ffi::CudaBlockGraphRuntime>,
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
impl CudaDeviceVramReclaimer {
    pub(crate) fn new(gpu_id: i32) -> Self {
        let runtime =
            strassen::internal::cuda_ffi::CudaBlockGraphRuntime::new_on_device_scoped(gpu_id, 0)
                .ok();
        Self { gpu_id, runtime }
    }

    /// Query live free GPU VRAM bytes on `gpu_id`, preferring `cuMemGetInfo` on the bound
    /// runtime context and falling back to `varena::device_free_bytes`.
    pub(crate) fn query_free_bytes(&self) -> Option<u64> {
        if let Some(ref rt) = self.runtime
            && let Ok((free, _)) = rt.mem_info()
        {
            return Some(free as u64);
        }
        varena::device_free_bytes(self.gpu_id)
    }

    /// Reclaim Tier-1 CUDA/cuDNN ephemera before a `cozy-llama` load on `gpu_id`:
    /// per-engine ephemeral buffers + graph mempool + cuDNN scratch, process-wide cuDNN
    /// scratch + device graph mempool trim, and any registered host ephemeral pools.
    pub(crate) fn reclaim_cuda_ephemera_for_llm_load(
        &self,
        incoming_engines: &[Arc<strassen::engine::Engine>],
        vram_host: Option<&Arc<dyn crate::llm_client::PreLlmVramHost>>,
    ) -> u64 {
        let mut freed = 0u64;
        for eng in incoming_engines {
            freed = freed.saturating_add(eng.release_ephemeral_buffers_reporting());
            let _ = eng.trim_device_graph_mempool();
            let _ = eng.release_cudnn_scratch();
        }
        strassen::internal::cuda_ffi::release_loaded_cudnn_scratch(self.gpu_id);
        if let Some(ref rt) = self.runtime {
            let _ = rt.driver_arc().device_graph_mem_trim(self.gpu_id);
        }
        if let Some(host) = vram_host {
            freed = freed.saturating_add(host.trim_ephemeral_pools(self.gpu_id));
        }
        freed
    }

    /// Tier-4 device-wide idle `varena` working slab sweep on `gpu_id`.
    pub(crate) fn reclaim_device_idle_bytes(&self) -> u64 {
        varena::reclaim_idle(self.gpu_id, true).unwrap_or(0) as u64
    }
}

/// Minimum live free VRAM headroom required after evicting a stale warm runner before skipping
/// a full device-wide idle VMM sweep (`4 GiB`).
#[cfg(feature = "cuda")]
const EVICTION_RECLAIM_HEADROOM_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Query live free GPU VRAM bytes on `gpu_id`, preferring `varena::device_free_bytes` (NVML)
/// and falling back to a bound CUDA driver `cuMemGetInfo` probe when NVML is unavailable.
#[cfg(feature = "cuda")]
pub(crate) fn query_cuda_free_vram_bytes(gpu_id: i32) -> Option<u64> {
    if gpu_id < 0 {
        return None;
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if let Some(free) = varena::device_free_bytes(gpu_id) {
        return Some(free);
    }
    strassen::internal::cuda_ffi::CudaBlockGraphRuntime::new_on_device_scoped(gpu_id, 0)
        .ok()
        .and_then(|rt| rt.mem_info().ok())
        .map(|(free, _)| free as u64)
}

/// Pure headroom-checked reclaim decision helper: always trims non-weight working slabs first,
/// and invokes `reclaim_idle_fn` ONLY when `min_free_bytes == 0`, live free VRAM cannot be
/// queried, or live free VRAM remains strictly below `min_free_bytes`.
#[cfg(any(test, feature = "cuda"))]
fn ensure_free_vram_with(
    min_free_bytes: u64,
    mut trim_working_fn: impl FnMut() -> u64,
    query_free_fn: impl Fn() -> Option<u64>,
    mut reclaim_idle_fn: impl FnMut() -> u64,
) -> u64 {
    let freed = trim_working_fn();
    if min_free_bytes > 0
        && let Some(free) = query_free_fn()
        && free >= min_free_bytes
    {
        return freed;
    }
    freed.saturating_add(reclaim_idle_fn())
}

/// Trim ONLY completed/idle `varena` working slabs, retired/contentless regions, and idle graph
/// pools on `gpu_id` — NEVER evicting resident model weight regions.
pub(crate) fn trim_working_slabs(gpu_id: i32) -> u64 {
    #[cfg(feature = "cuda")]
    {
        if gpu_id < 0 {
            return 0;
        }
        varena::trim_working(gpu_id).unwrap_or(0) as u64
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = gpu_id;
        0
    }
}

/// Ensure at least `min_free_bytes` of free GPU VRAM on `gpu_id` by first trimming non-weight
/// working slabs and ONLY sweeping idle VMM weight pages when live free VRAM remains strictly
/// below `min_free_bytes`.
///
/// Owner decision (2026-12-17): all idle VMM reclamation in `cozy-runtime` routes exclusively
/// through `vram_authority` and checks live free VRAM so warm model weights are NEVER wiped
/// unconditionally when ample headroom is already free.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn ensure_free_vram(gpu_id: i32, min_free_bytes: u64) -> u64 {
    #[cfg(feature = "cuda")]
    {
        if gpu_id < 0 {
            return 0;
        }
        ensure_free_vram_with(
            min_free_bytes,
            || trim_working_slabs(gpu_id),
            || query_cuda_free_vram_bytes(gpu_id),
            || varena::reclaim_idle(gpu_id, true).unwrap_or(0) as u64,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (gpu_id, min_free_bytes);
        0
    }
}

/// Reclaim working slabs and retired regions after a warm runner was actually evicted or demoted
/// on `gpu_id`, sweeping remaining idle VMM weight pages ONLY when live free VRAM is still below
/// [`EVICTION_RECLAIM_HEADROOM_BYTES`].
#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
pub(crate) fn reclaim_after_eviction(gpu_id: i32) -> u64 {
    #[cfg(feature = "cuda")]
    {
        ensure_free_vram(gpu_id, EVICTION_RECLAIM_HEADROOM_BYTES)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = gpu_id;
        0
    }
}

/// Force a full device-wide idle `varena` VMM reclamation on `gpu_id` (only for explicit
/// OOM-retry paths or `GpuMemoryAuthority` hard-eviction actions that already verified free
/// VRAM is insufficient).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn reclaim_device_vram(gpu_id: i32) -> u64 {
    #[cfg(feature = "cuda")]
    {
        if gpu_id < 0 {
            return 0;
        }
        varena::reclaim_idle(gpu_id, true).unwrap_or(0) as u64
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = gpu_id;
        0
    }
}

/// Release process-wide cuDNN scratch and sweep idle `varena` VMM pages on `gpu_id` (only for
/// explicit server-level teardown, hard eviction, or OOM recovery).
#[cfg(feature = "cuda")]
pub(crate) fn reclaim_device_vram_with_cudnn(gpu_id: i32) -> u64 {
    if gpu_id < 0 {
        return 0;
    }
    strassen::internal::cuda_ffi::release_loaded_cudnn_scratch(gpu_id);
    varena::reclaim_idle(gpu_id, true).unwrap_or(0) as u64
}

/// Check whether host pinned-memory admission has room to hold demoted VMM weights.
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub(crate) fn pinned_host_backing_available_for_vmm(
    total_vmm_bytes: u64,
    unpinned_vmm_bytes: u64,
) -> bool {
    unpinned_vmm_bytes == 0
        || (usize::try_from(unpinned_vmm_bytes)
            .is_ok_and(strassen::internal::weights::live_host_admission_allows_pin)
            && usize::try_from(total_vmm_bytes).is_ok_and(|total| {
                strassen::internal::weights::global_pinned_host_budget().limit_bytes() >= total
            }))
}

/// Query total physical VRAM bytes for CUDA ordinal `gpu_id` via the CUDA driver (`0` if unavailable).
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub(crate) fn cuda_device_total_vram_bytes(gpu_id: i32) -> u64 {
    strassen::internal::cuda_ffi::CudaDriver::load()
        .ok()
        .and_then(|drv| {
            drv.device_get(gpu_id)
                .ok()
                .and_then(|d| drv.device_total_mem(d).ok())
        })
        .unwrap_or(0)
}

/// Ensure this process holds a `varena` ledger row on `gpu_id` and ask idle peer executors to
/// release the headroom needed before spawning a `cozy-llama` sidecar.
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub(crate) fn ensure_cuda_peer_headroom_for_llm_spawn(
    gpu_id: i32,
    compute_headroom: impl FnOnce(u64) -> u64,
) {
    let total_vram = cuda_device_total_vram_bytes(gpu_id);
    let headroom = compute_headroom(total_vram);
    let _ = varena::activate(gpu_id, strassen::engine::default_shared_gpu());
    let _ = varena::ensure_free_from_idle_peers(gpu_id, headroom);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm_client::LlmAllocatorSnapshot;

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    fn gpu_model(
        name: &str,
        weight_vram_bytes: u64,
        verified_peak_vram_bytes: u64,
        last_used_seq: u64,
    ) -> ModelVramRecord {
        ModelVramRecord {
            name: name.to_owned(),
            residency: ModelResidencyTier::Gpu,
            weight_vram_bytes,
            verified_peak_vram_bytes,
            host_ram_bytes: weight_vram_bytes,
            last_used_seq,
            active_leases: 0,
        }
    }

    #[test]
    fn h100_80gb_luluka_stress_repro_deterministic_lru_demotion_zero_oom() {
        // Reproduces Paul's `luluka` 80 GB H100 multi-model OOM scenario:
        // 4 heavy models accumulated on GPU 0 + idle VMM scratch + SharedFlux2VaeCache +
        // idle cozy-llama sidecar, followed by a 4 MP `minimax-h3-image` invoke + VAE decode.
        let authority = GpuMemoryAuthority::with_host_ram_budget_bytes(32 * GIB);
        let gpu0 = authority.get_or_create_device(0, 80 * GIB); // 79 GiB usable

        // 4 heavy models resident on GPU 0 (total 64 GiB weights):
        gpu0.upsert_model(gpu_model("sdxl", 8 * GIB, 10 * GIB, 10));
        gpu0.upsert_model(gpu_model("flux2-dev", 22 * GIB, 26 * GIB, 20));
        gpu0.upsert_model(gpu_model("qwen-image-2", 18 * GIB, 22 * GIB, 30));
        gpu0.upsert_model(gpu_model("minimax-h3-image", 16 * GIB, 24 * GIB, 40));

        // Registered ephemeral pools on GPU 0:
        let vmm_scratch = Arc::new(TrackedEphemeralPool::new(
            "gpu0:vmm_scratch",
            EphemeralPoolKind::VmmScratchPool,
            0,
            2 * GIB,
        ));
        let shared_vae = Arc::new(TrackedEphemeralPool::new(
            "gpu0:shared_flux2_vae",
            EphemeralPoolKind::SharedFlux2VaeCache,
            0,
            1 * GIB,
        ));
        gpu0.register_ephemeral_pool(vmm_scratch.clone());
        gpu0.register_ephemeral_pool(shared_vae.clone());

        // Authoritative RPC snapshot from `cozy-llama`: 8 GiB idle TE on GPU 0.
        gpu0.update_llm_from_rpc_snapshot(
            &LlmMemorySnapshot {
                allocator: Some(LlmAllocatorSnapshot {
                    live_bytes: 8 * GIB,
                    active_allocations: 12,
                    ..Default::default()
                }),
                vram_live_bytes: Some(8 * GIB),
                resident_weight_bytes: 8 * GIB,
                loaded_constructions: 1,
                host_rss_bytes: Some(2 * GIB),
                device: Some(0),
                ..Default::default()
            },
            false,
        );

        // Total accounted VRAM = 64 + 2 + 1 + 8 = 75 GiB -> only 4 GiB free on 79 GiB usable H100!
        let snap = gpu0.snapshot();
        assert_eq!(snap.accounted_used_vram_bytes, 75 * GIB);
        assert_eq!(snap.accounted_free_vram_bytes, 4 * GIB);

        // Now `minimax-h3-image` enters its 4 MP VAE decode phase needing 14 GiB of headroom
        // while `minimax-h3-image` itself is protected (active lease)!
        let _active_lease = gpu0.acquire_model_lease("minimax-h3-image");
        let protected = BTreeSet::from(["minimax-h3-image".to_owned()]);
        let plan = authority
            .plan_admission(0, 14 * GIB, &protected)
            .expect("80 GB H100 must plan clean admission for 4 MP VAE decode without OOM");

        // Must reclaim in strict deterministic tier order:
        // Tier 1: cuDNN/graph mempool -> VmmScratchPool (+2 GiB = 6) -> SharedFlux2VaeCache (+1 GiB = 7)
        // Tier 2: Idle cozy-llama (+8 GiB = 15 >= 14 GiB -> STOPS BEFORE demoting any sibling weights!)
        assert_eq!(
            plan.actions,
            vec![
                AdmissionAction::TrimCudnnAndGraphMemPool { gpu_id: 0 },
                AdmissionAction::TrimEphemeralPool {
                    gpu_id: 0,
                    pool_name: "gpu0:vmm_scratch".into(),
                    kind: EphemeralPoolKind::VmmScratchPool,
                    estimated_bytes: 2 * GIB,
                },
                AdmissionAction::TrimEphemeralPool {
                    gpu_id: 0,
                    pool_name: "gpu0:shared_flux2_vae".into(),
                    kind: EphemeralPoolKind::SharedFlux2VaeCache,
                    estimated_bytes: 1 * GIB,
                },
                AdmissionAction::ReclaimIdleLlmSidecar {
                    gpu_id: 0,
                    estimated_bytes: 8 * GIB,
                },
            ]
        );
        assert!(plan.projected_free_bytes >= 14 * GIB);

        // Execute Tier 1 & Tier 2 and verify live accounting updates cleanly:
        assert_eq!(gpu0.trim_ephemeral_pool("gpu0:vmm_scratch"), 2 * GIB);
        assert_eq!(gpu0.trim_ephemeral_pool("gpu0:shared_flux2_vae"), 1 * GIB);
        gpu0.update_llm_from_rpc_snapshot(
            &LlmMemorySnapshot {
                allocator: Some(LlmAllocatorSnapshot::default()),
                vram_live_bytes: Some(0),
                loaded_constructions: 0,
                device: Some(0),
                ..Default::default()
            },
            false,
        );
        // Reserve 14 GiB for the 4 MP VAE decode — succeeds with ZERO OOM!
        let decode_guard = authority
            .try_reserve(0, 14 * GIB, "minimax-h3-image:vae-4mp", &protected)
            .expect("4 MP VAE decode reservation succeeds after Tier 1+2 reclaim");
        assert_eq!(decode_guard.bytes(), 14 * GIB);
        drop(decode_guard);
        drop(_active_lease);

        // Now a 5th heavy model (`kandinsky-6`, 36 GiB peak) arrives on GPU 0 (currently 15 GiB free):
        // Must demote LRU siblings oldest-first (`sdxl` 8 GiB -> HostRam, `flux2-dev` 22 GiB -> HostRam;
        // 15 + 8 + 22 = 45 >= 36 -> stops BEFORE touching `qwen-image-2` or `minimax-h3-image`!).
        let plan_5th = authority
            .plan_admission(0, 36 * GIB, &BTreeSet::new())
            .expect("5th heavy model must admit cleanly via LRU sibling demotion");
        assert_eq!(
            plan_5th.actions,
            vec![
                AdmissionAction::TrimCudnnAndGraphMemPool { gpu_id: 0 },
                AdmissionAction::DemoteModelToHostRam {
                    gpu_id: 0,
                    model: "sdxl".into(),
                    estimated_vram_bytes: 8 * GIB,
                    host_ram_bytes: 8 * GIB,
                },
                AdmissionAction::DemoteModelToHostRam {
                    gpu_id: 0,
                    model: "flux2-dev".into(),
                    estimated_vram_bytes: 22 * GIB,
                    host_ram_bytes: 22 * GIB,
                },
            ]
        );

        // Apply those demotions (total host-RAM = 30 GiB <= 32 GiB budget), then test a 6th huge
        // 50 GiB model: host-RAM budget (32 GiB) only has 2 GiB left, so `qwen-image-2` (18 GiB)
        // MUST escalate cleanly to `EvictModelToNvme` instead of overflowing global pinned host RAM!
        gpu0.set_model_residency("sdxl", ModelResidencyTier::HostRam, 0, 10 * GIB, 8 * GIB, 10);
        gpu0.set_model_residency(
            "flux2-dev",
            ModelResidencyTier::HostRam,
            0,
            26 * GIB,
            22 * GIB,
            20,
        );
        let plan_6th = authority
            .plan_admission(0, 50 * GIB, &BTreeSet::new())
            .expect("6th model spills host-RAM overflow cleanly to NVMe");
        assert_eq!(
            plan_6th.actions,
            vec![
                AdmissionAction::TrimCudnnAndGraphMemPool { gpu_id: 0 },
                AdmissionAction::EvictModelToNvme {
                    gpu_id: 0,
                    model: "qwen-image-2".into(),
                    estimated_vram_bytes: 18 * GIB,
                },
            ]
        );
    }

    #[test]
    fn multi_gpu_2x_h100_isolation_and_atomic_ulysses_gang_reservation() {
        let authority = GpuMemoryAuthority::with_host_ram_budget_bytes(64 * GIB);
        let gpu0 = authority.get_or_create_device(0, 80 * GIB);
        let gpu1 = authority.get_or_create_device(1, 80 * GIB);

        // Phase 3 node-wide daemon compatibility: ordered Vec<Arc<GpuDeviceContext>> 0..N-1.
        let contexts = authority.device_contexts();
        assert_eq!(contexts.len(), 2);
        assert_eq!(contexts[0].gpu_id(), 0);
        assert_eq!(contexts[1].gpu_id(), 1);

        // Load models independently on GPU 0 and GPU 1:
        // GPU 0 holds 24 GiB (55 GiB free on 79 GiB usable); GPU 1 holds 40 GiB active (39 GiB free).
        gpu0.upsert_model(gpu_model("gpu0-flux2", 16 * GIB, 20 * GIB, 10));
        gpu0.upsert_model(gpu_model("gpu0-sdxl", 8 * GIB, 10 * GIB, 20));
        gpu1.upsert_model(gpu_model("gpu1-active-ltx", 40 * GIB, 44 * GIB, 5));
        let _gpu1_active = gpu1.acquire_model_lease("gpu1-active-ltx");

        // Eviction planning on GPU 0 MUST NEVER touch GPU 1's active model!
        let plan_gpu0 = authority
            .plan_admission(0, 65 * GIB, &BTreeSet::new())
            .expect("GPU 0 admits 65 GiB by demoting its own LRU siblings");
        assert!(plan_gpu0.actions.iter().all(|a| match a {
            AdmissionAction::TrimCudnnAndGraphMemPool { gpu_id }
            | AdmissionAction::TrimEphemeralPool { gpu_id, .. }
            | AdmissionAction::ReclaimIdleLlmSidecar { gpu_id, .. }
            | AdmissionAction::DemoteModelToHostRam { gpu_id, .. }
            | AdmissionAction::EvictModelToNvme { gpu_id, .. } => *gpu_id == 0,
        }));
        assert_eq!(
            gpu1.model("gpu1-active-ltx").unwrap().residency,
            ModelResidencyTier::Gpu,
            "GPU 1 active model must remain 100% untouched by GPU 0 pressure"
        );

        // Gang reservation for 2-GPU Ulysses SP requesting 50 GiB/GPU fails atomically because
        // GPU 1 only has 39 GiB free (79 - 40 = 39), AND must roll back GPU 0's reservation!
        let gang_err = authority
            .reserve_gang(&[1, 0], 50 * GIB, "ulysses-sp-fail", &BTreeSet::new())
            .err()
            .expect("gang must fail when GPU 1 lacks headroom");
        assert_eq!(gang_err.gpu_id, 1);
        assert_eq!(
            gpu0.snapshot().reserved_vram_bytes,
            0,
            "failed gang reservation must roll back GPU 0 cleanly"
        );
        assert_eq!(gpu1.snapshot().reserved_vram_bytes, 0);

        // Gang reservation requesting 30 GiB/GPU succeeds cleanly across GPU 0 + GPU 1 (sorted
        // order `[0, 1]`), and releases both GPUs automatically on drop!
        {
            let gang = authority
                .reserve_gang(&[1, 0], 30 * GIB, "ulysses-sp-2gpu", &BTreeSet::new())
                .expect("2-GPU Ulysses gang reservation must succeed");
            assert_eq!(gang.gpu_ids(), vec![0, 1]);
            assert_eq!(gang.total_bytes(), 60 * GIB);
            assert_eq!(gpu0.snapshot().reserved_vram_bytes, 30 * GIB);
            assert_eq!(gpu1.snapshot().reserved_vram_bytes, 30 * GIB);
        }
        assert_eq!(gpu0.snapshot().reserved_vram_bytes, 0);
        assert_eq!(gpu1.snapshot().reserved_vram_bytes, 0);
    }

    #[test]
    fn reclaim_tier_order_trims_ephemera_before_llm_before_siblings_and_protects_active_models() {
        let authority = GpuMemoryAuthority::with_host_ram_budget_bytes(64 * GIB);
        let gpu0 = authority.get_or_create_device(0, 24 * GIB); // 23 GiB usable

        // Register pools intentionally out of order to verify deterministic priority sorting:
        // SharedFlux2VaeCache (priority 4) registered before VmmScratchPool (priority 2)!
        let shared_vae = Arc::new(TrackedEphemeralPool::new(
            "shared_flux2_vae",
            EphemeralPoolKind::SharedFlux2VaeCache,
            0,
            1 * GIB,
        ));
        let busy_scratch = Arc::new(TrackedEphemeralPool::new(
            "busy_scratch",
            EphemeralPoolKind::VmmScratchPool,
            0,
            1 * GIB,
        ));
        busy_scratch.set_idle(false); // busy pool MUST be skipped!
        let idle_scratch = Arc::new(TrackedEphemeralPool::new(
            "idle_vmm_scratch",
            EphemeralPoolKind::VmmScratchPool,
            0,
            2 * GIB,
        ));
        gpu0.register_ephemeral_pool(shared_vae);
        gpu0.register_ephemeral_pool(busy_scratch);
        gpu0.register_ephemeral_pool(idle_scratch);

        // Resident models: one active/protected (6 GiB), two idle siblings (older 5 GiB, newer 4 GiB).
        gpu0.upsert_model(gpu_model("protected-active", 6 * GIB, 8 * GIB, 1));
        gpu0.upsert_model(gpu_model("sibling-older", 5 * GIB, 6 * GIB, 2));
        gpu0.upsert_model(gpu_model("sibling-newer", 4 * GIB, 5 * GIB, 3));
        let _lease = gpu0.acquire_model_lease("protected-active");

        // Idle cozy-llama holding 3 GiB.
        gpu0.update_llm_residency(LlmSidecarResidency {
            vram_bytes: 3 * GIB,
            host_ram_bytes: 512 * MIB,
            active_allocations: 4,
            loaded_constructions: 1,
            in_flight: false,
            source: LlmMemorySource::RpcSnapshot,
        });

        // Accounted used = 1 (vae) + 1 (busy) + 2 (idle scratch) + 15 (models) + 3 (llm) = 22 GiB -> 1 GiB free.
        // Request 11 GiB -> needs +10 GiB:
        // Tier 1: cuDNN/graph, idle_vmm_scratch (+2 -> 3), shared_flux2_vae (+1 -> 4) [busy_scratch skipped!]
        // Tier 2: ReclaimIdleLlmSidecar (+3 -> 7)
        // Tier 3: DemoteModelToHostRam("sibling-older", +5 -> 12 >= 11) [protected-active skipped! sibling-newer spared!]
        let plan = authority
            .plan_admission(0, 11 * GIB, &BTreeSet::new())
            .expect("reclaim plan succeeds across Tiers 1 -> 2 -> 3");
        assert_eq!(
            plan.actions,
            vec![
                AdmissionAction::TrimCudnnAndGraphMemPool { gpu_id: 0 },
                AdmissionAction::TrimEphemeralPool {
                    gpu_id: 0,
                    pool_name: "idle_vmm_scratch".into(),
                    kind: EphemeralPoolKind::VmmScratchPool,
                    estimated_bytes: 2 * GIB,
                },
                AdmissionAction::TrimEphemeralPool {
                    gpu_id: 0,
                    pool_name: "shared_flux2_vae".into(),
                    kind: EphemeralPoolKind::SharedFlux2VaeCache,
                    estimated_bytes: 1 * GIB,
                },
                AdmissionAction::ReclaimIdleLlmSidecar {
                    gpu_id: 0,
                    estimated_bytes: 3 * GIB,
                },
                AdmissionAction::DemoteModelToHostRam {
                    gpu_id: 0,
                    model: "sibling-older".into(),
                    estimated_vram_bytes: 5 * GIB,
                    host_ram_bytes: 5 * GIB,
                },
            ]
        );

        // When cozy-llama is IN-FLIGHT (active checkout), Tier 2 MUST NOT touch it!
        gpu0.update_llm_residency(LlmSidecarResidency {
            vram_bytes: 3 * GIB,
            in_flight: true,
            source: LlmMemorySource::RpcSnapshot,
            ..Default::default()
        });
        let plan_busy_llm = authority
            .plan_admission(0, 11 * GIB, &BTreeSet::new())
            .expect("plan skips in-flight LLM and demotes both idle siblings instead");
        assert!(
            !plan_busy_llm
                .actions
                .iter()
                .any(|a| matches!(a, AdmissionAction::ReclaimIdleLlmSidecar { .. })),
            "in-flight cozy-llama checkout must NEVER be reclaimed"
        );
        assert!(
            !plan_busy_llm.actions.iter().any(|a| matches!(
                a,
                AdmissionAction::DemoteModelToHostRam { model, .. }
                | AdmissionAction::EvictModelToNvme { model, .. }
                if model == "protected-active"
            )),
            "active leased model must NEVER be evicted"
        );

        // Tier 4: Request exceeding physical GPU capacity fails loudly with actionable `InsufficientVram`!
        let err = authority
            .plan_admission(0, 30 * GIB, &BTreeSet::from(["protected-active".to_owned()]))
            .expect_err("30 GiB request on 24 GiB GPU must fail loudly with InsufficientVram");
        assert_eq!(err.gpu_id, 0);
        assert_eq!(err.needed_bytes, 30 * GIB);
        assert_eq!(err.usable_capacity_bytes, 23 * GIB);
        assert_eq!(err.shortfall_bytes, 7 * GIB);
        assert!(err.to_string().contains("insufficient VRAM on GPU 0"));

        // Tier 4 also triggers when protected models leave too little reclaimable room (< 23 GiB usable):
        let err_protected = authority
            .plan_admission(0, 20 * GIB, &BTreeSet::new())
            .expect_err("20 GiB request cannot fit alongside 6 GiB active + 3 GiB in-flight LLM + 1 GiB busy scratch");
        assert_eq!(err_protected.gpu_id, 0);
        assert!(err_protected.shortfall_bytes > 0);
        assert!(
            err_protected
                .protected_models
                .contains(&"protected-active".to_owned())
        );
    }

    #[test]
    fn cross_gpu_aggregate_host_ram_budget_and_capacity_realignment() {
        // Finding #9: Phase 1's global pinned host-RAM budget is process-wide across all GPUs.
        // Budget = 32 GiB; GPU 1 already holds 24 GiB demoted in HostRam -> only 8 GiB remains
        // globally, so GPU 0's 16 GiB idle sibling MUST spill to `EvictModelToNvme`!
        let authority = GpuMemoryAuthority::with_host_ram_budget_bytes(32 * GIB);
        let gpu0 = authority.get_or_create_device(0, 80 * GIB);
        let gpu1 = authority.get_or_create_device(1, 80 * GIB);

        gpu1.set_model_residency("gpu1-demoted", ModelResidencyTier::HostRam, 0, 26 * GIB, 24 * GIB, 5);
        gpu0.upsert_model(gpu_model("gpu0-small", 6 * GIB, 8 * GIB, 10));
        gpu0.upsert_model(gpu_model("gpu0-large", 16 * GIB, 20 * GIB, 20));
        gpu0.upsert_model(gpu_model("gpu0-pinned", 45 * GIB, 48 * GIB, 30));
        let _pin = gpu0.acquire_model_lease("gpu0-pinned");

        // GPU 0 used = 6 + 16 + 45 = 67 GiB on 79 GiB usable -> 12 GiB free; request 30 GiB (+18 GiB):
        // - `gpu0-small` (6 GiB): 24 + 6 = 30 <= 32 GiB global host-RAM budget -> `DemoteModelToHostRam`!
        // - `gpu0-large` (16 GiB): 30 + 16 = 46 > 32 GiB global host-RAM budget -> `EvictModelToNvme`!
        let plan = authority
            .plan_admission(0, 30 * GIB, &BTreeSet::new())
            .expect("GPU 0 admits 30 GiB while respecting cross-GPU host-RAM budget");
        assert_eq!(
            plan.actions,
            vec![
                AdmissionAction::TrimCudnnAndGraphMemPool { gpu_id: 0 },
                AdmissionAction::DemoteModelToHostRam {
                    gpu_id: 0,
                    model: "gpu0-small".into(),
                    estimated_vram_bytes: 6 * GIB,
                    host_ram_bytes: 6 * GIB,
                },
                AdmissionAction::EvictModelToNvme {
                    gpu_id: 0,
                    model: "gpu0-large".into(),
                    estimated_vram_bytes: 16 * GIB,
                },
            ]
        );

        // Physical capacity is immutable once discovered; software caps update effective/usable
        // capacity separately without clobbering physical VRAM on mixed-GPU hosts.
        let untouched = authority.get_or_create_device(0, 24 * GIB);
        assert_eq!(untouched.total_vram_bytes(), 80 * GIB);
        authority.set_device_software_vram_cap(0, Some(24 * GIB));
        assert_eq!(untouched.total_vram_bytes(), 80 * GIB);
        assert_eq!(untouched.effective_capacity_bytes(), 24 * GIB);
        assert_eq!(untouched.snapshot().usable_capacity_bytes, 23 * GIB);
    }

    #[test]
    fn cold_model_switch_demotes_idle_moss_sibling_before_evicting_reusable_llm_te() {
        let authority = GpuMemoryAuthority::with_host_ram_budget_bytes(128 * GIB);
        let gpu0 = authority.get_or_create_device(0, 80 * GIB); // 79 GiB usable H100

        // Resident MOSS DiT (45 GiB) + idle LLM TE (16 GiB) + idle Qwen3.5/previous warm (10 GiB)
        // leaving 8 GiB free (`71 GiB` occupied).
        gpu0.upsert_model(gpu_model("moss-image", 55 * GIB, 60 * GIB, 10));
        gpu0.update_llm_residency(LlmSidecarResidency {
            vram_bytes: 16 * GIB,
            host_ram_bytes: 16 * GIB,
            active_allocations: 4,
            loaded_constructions: 1,
            in_flight: false,
            source: LlmMemorySource::RpcSnapshot,
        });

        // Cold switch to Qwen-Image 2.1 (needs 50 GiB):
        // With `demote_siblings_before_llm: true` and `preserve_llm_sidecar: false`, stale
        // `moss-image` MUST be demoted BEFORE evicting reusable `cozy-llama` TE (and MOSS + 8 GiB
        // = 63 GiB >= 50 GiB stops without touching `cozy-llama`!).
        let plan_cold = authority
            .plan_admission_with_policy(
                0,
                50 * GIB,
                Some(8 * GIB),
                &BTreeSet::new(),
                AdmissionPolicy {
                    demote_siblings_before_llm: true,
                    preserve_llm_sidecar: false,
                    exclude_reservation_owner: None,
                },
            )
            .expect("cold switch demotes idle moss-image before touching cozy-llama");
        assert_eq!(
            plan_cold.actions,
            vec![
                AdmissionAction::TrimCudnnAndGraphMemPool { gpu_id: 0 },
                AdmissionAction::DemoteModelToHostRam {
                    gpu_id: 0,
                    model: "moss-image".into(),
                    estimated_vram_bytes: 55 * GIB,
                    host_ram_bytes: 55 * GIB,
                },
            ]
        );

        // When `preserve_llm_sidecar: true`, matching TE MUST NOT be credited in `projected_free`
        // (even if 55 GiB needed > 55 + 8? No, suppose MOSS was 30 GiB + 8 GiB free = 38 GiB, and
        // incoming needed 50 GiB -> cannot credit preserved 16 GiB LLM, so returns InsufficientVram
        // instead of silently keeping 30 GiB MOSS pinned and hitting VAE OOM!).
        gpu0.upsert_model(gpu_model("moss-image", 30 * GIB, 34 * GIB, 10));
        let err_preserved = authority
            .plan_admission_with_policy(
                0,
                50 * GIB,
                Some(8 * GIB),
                &BTreeSet::new(),
                AdmissionPolicy {
                    demote_siblings_before_llm: true,
                    preserve_llm_sidecar: true,
                    exclude_reservation_owner: None,
                },
            )
            .expect_err("must not count preserved LLM VRAM as reclaimable headroom");
        assert_eq!(err_preserved.reclaimable_bytes, 30 * GIB);
    }

    #[test]
    fn shared_flux2_vae_entry_vram_accounting_and_sole_owner_trim() {
        let mib = 1024u64 * 1024;
        // Non-VMM entry (`vmm_weight_bytes == 0`) with 64 MiB live scratch MUST include both the
        // 640 MiB non-VMM VAE weights AND the 64 MiB scratch (never hide weights behind scratch).
        assert_eq!(
            shared_flux2_vae_entry_vram_bytes(0, 0),
            DEFAULT_SHARED_FLUX2_VAE_ENTRY_BYTES
        );
        assert_eq!(
            shared_flux2_vae_entry_vram_bytes(0, 64 * mib),
            DEFAULT_SHARED_FLUX2_VAE_ENTRY_BYTES + 64 * mib
        );
        // VMM-backed entry reports exact VMM weights + scratch.
        assert_eq!(
            shared_flux2_vae_entry_vram_bytes(677 * mib, 64 * mib),
            (677 + 64) * mib
        );

        // Trim only credits non-VMM weight bytes when `Arc::strong_count == 1` (sole owner);
        // when a runner still retains a strong `Arc`, only reclaimed ephemeral/VMM bytes count.
        assert_eq!(
            shared_flux2_vae_trim_freed_bytes(true, 0, 64 * mib),
            DEFAULT_SHARED_FLUX2_VAE_ENTRY_BYTES + 64 * mib
        );
        assert_eq!(
            shared_flux2_vae_trim_freed_bytes(false, 0, 64 * mib),
            64 * mib
        );
        assert_eq!(shared_flux2_vae_trim_freed_bytes(false, 0, 0), 0);
    }

    #[test]
    fn ensure_free_vram_with_skips_idle_weight_sweep_when_headroom_suffices() {
        // B200-class GPU with 100 GiB free and 4 GiB headroom target: trims working slabs ONLY
        // and never runs device-wide `reclaim_idle`.
        let mut trimmed = 0u32;
        let mut swept = 0u32;
        let freed = ensure_free_vram_with(
            4 * GIB,
            || {
                trimmed += 1;
                256 * MIB
            },
            || Some(100 * GIB),
            || {
                swept += 1;
                166 * GIB
            },
        );
        assert_eq!(trimmed, 1);
        assert_eq!(swept, 0);
        assert_eq!(freed, 256 * MIB);

        // Tight GPU with 1 GiB free and 4 GiB headroom target: escalates to idle sweep.
        let mut trimmed = 0u32;
        let mut swept = 0u32;
        let freed = ensure_free_vram_with(
            4 * GIB,
            || {
                trimmed += 1;
                128 * MIB
            },
            || Some(GIB),
            || {
                swept += 1;
                8 * GIB
            },
        );
        assert_eq!(trimmed, 1);
        assert_eq!(swept, 1);
        assert_eq!(freed, 128 * MIB + 8 * GIB);

        // Unknown free VRAM (`None`): conservatively runs idle sweep.
        let mut swept = 0u32;
        let freed = ensure_free_vram_with(
            4 * GIB,
            || 0,
            || None,
            || {
                swept += 1;
                2 * GIB
            },
        );
        assert_eq!(swept, 1);
        assert_eq!(freed, 2 * GIB);
    }

    #[test]
    fn reserve_gang_floor_allows_warm_same_model_vmm_weights_while_blocking_real_shortfalls() {
        // 1. Warm Run 2 of same VMM-streamed model on 2x 24 GiB GPUs (usable 23 GiB each):
        //    20 GiB warm weights + 5 GiB non-evictable floor > 23 GiB usable capacity.
        //    Strict `reserve_gang_per_gpu` fails, while `reserve_gang_floor_per_gpu` succeeds
        //    because the idle protected model's VMM weights stream on demand.
        let authority = GpuMemoryAuthority::with_host_ram_budget_bytes(128 * GIB);
        let gpu0 = authority.get_or_create_device(0, 24 * GIB);
        let gpu1 = authority.get_or_create_device(1, 24 * GIB);
        gpu0.upsert_model(gpu_model("ulysses-vid", 20 * GIB, 28 * GIB, 1));
        gpu1.upsert_model(gpu_model("ulysses-vid", 20 * GIB, 28 * GIB, 1));
        let protected = BTreeSet::from(["ulysses-vid".to_owned()]);
        let floors = [(0, 5 * GIB), (1, 4 * GIB)];

        assert!(
            authority
                .reserve_gang_per_gpu(&floors, "strict-check", &protected)
                .is_err(),
            "strict reserve_gang_per_gpu counts protected weights as occupied"
        );
        let guard = authority
            .reserve_gang_floor_per_gpu(&floors, "run2-warm", &protected)
            .expect("warm same-model Run 2 must not self-OOM on VMM-evictable own weights");
        assert_eq!(guard.gpu_ids(), vec![0, 1]);
        assert_eq!(guard.total_bytes(), 9 * GIB);
        drop(guard);

        // 2. Warm 75 GiB model on 2x 80 GiB GPUs (usable 79 GiB) with 6 GiB floor -> succeeds.
        let big = GpuMemoryAuthority::with_host_ram_budget_bytes(256 * GIB);
        let b0 = big.get_or_create_device(0, 80 * GIB);
        let b1 = big.get_or_create_device(1, 80 * GIB);
        b0.upsert_model(gpu_model("moss-75g", 75 * GIB, 84 * GIB, 1));
        b1.upsert_model(gpu_model("moss-75g", 75 * GIB, 84 * GIB, 1));
        let big_prot = BTreeSet::from(["moss-75g".to_owned()]);
        let big_guard = big
            .reserve_gang_floor_per_gpu(&[(0, 6 * GIB), (1, 6 * GIB)], "moss-run2", &big_prot)
            .expect("warm 75 GiB model on 80 GiB cards must admit 6 GiB floor");
        drop(big_guard);

        // 3. Impossible floor (24 GiB floor on 16 GiB GPU, usable 15 GiB) -> MUST fail loudly
        //    and atomically roll back earlier ranks (e.g. 48 GiB GPU 0).
        let mixed = GpuMemoryAuthority::with_host_ram_budget_bytes(128 * GIB);
        let m0 = mixed.get_or_create_device(0, 48 * GIB);
        let m1 = mixed.get_or_create_device(1, 16 * GIB);
        m0.upsert_model(gpu_model("ulysses-vid", 20 * GIB, 60 * GIB, 1));
        m1.upsert_model(gpu_model("ulysses-vid", 12 * GIB, 60 * GIB, 1));
        let err = mixed
            .reserve_gang_floor_per_gpu(&[(0, 24 * GIB), (1, 24 * GIB)], "impossible", &protected)
            .err()
            .expect("24 GiB floor on 16 GiB GPU must still return InsufficientVram");
        assert_eq!(err.gpu_id, 1);
        assert_eq!(err.shortfall_bytes, 9 * GIB);
        assert_eq!(
            m0.snapshot().reserved_vram_bytes,
            0,
            "GPU 0 reservation must roll back atomically when GPU 1 rejects the floor"
        );

        // 4. Active lease on another model holding 12 GiB on 16 GiB GPU (leaving 3 GiB < 4 GiB
        //    floor) -> MUST fail loudly.
        let leased_auth = GpuMemoryAuthority::with_host_ram_budget_bytes(128 * GIB);
        let l0 = leased_auth.get_or_create_device(0, 16 * GIB);
        let l1 = leased_auth.get_or_create_device(1, 16 * GIB);
        l0.upsert_model(gpu_model("ulysses-vid", 10 * GIB, 18 * GIB, 1));
        l1.upsert_model(gpu_model("other-active", 12 * GIB, 14 * GIB, 2));
        let _active_other = l1.acquire_model_lease("other-active");
        let err_leased = leased_auth
            .reserve_gang_floor_per_gpu(&[(0, 4 * GIB), (1, 4 * GIB)], "blocked-lease", &protected)
            .err()
            .expect("active sibling lease holding 12 GiB on 16 GiB GPU must block 4 GiB floor");
        assert_eq!(err_leased.gpu_id, 1);
        assert_eq!(err_leased.shortfall_bytes, 1 * GIB);
        assert_eq!(l0.snapshot().reserved_vram_bytes, 0);

        // 5. Active reservation holding 12 GiB on 16 GiB GPU EVEN when protected warm model has
        //    10 GiB resident (testing no saturating_sub overcount!) -> MUST fail loudly.
        let res_auth = GpuMemoryAuthority::with_host_ram_budget_bytes(128 * GIB);
        let r0 = res_auth.get_or_create_device(0, 16 * GIB);
        r0.upsert_model(gpu_model("ulysses-vid", 10 * GIB, 18 * GIB, 1));
        let _other_res = r0
            .try_reserve_floor(12 * GIB, "other-req", &protected)
            .expect("first 12 GiB reservation fits on 15 GiB usable");
        let err_res = res_auth
            .reserve_gang_floor_per_gpu(&[(0, 4 * GIB)], "second-req", &protected)
            .err()
            .expect("12 GiB active reservation leaves only 3 GiB < 4 GiB floor");
        assert_eq!(err_res.shortfall_bytes, 1 * GIB);
        drop(_other_res);

        // 6. Unprotected idle sibling holding 12 GiB on 16 GiB GPU -> MUST fail before quiesce
        //    so caller triggers sibling quiescing, then succeed once demoted to HostRam.
        let sib_auth = GpuMemoryAuthority::with_host_ram_budget_bytes(128 * GIB);
        let s0 = sib_auth.get_or_create_device(0, 16 * GIB);
        s0.upsert_model(gpu_model("idle-sibling", 12 * GIB, 14 * GIB, 1));
        assert!(
            sib_auth
                .reserve_gang_floor_per_gpu(&[(0, 4 * GIB)], "needs-quiesce", &protected)
                .is_err(),
            "unprotected un-quiesced sibling must count against floor until quiesced"
        );
        s0.set_model_residency(
            "idle-sibling",
            ModelResidencyTier::HostRam,
            0,
            14 * GIB,
            12 * GIB,
            1,
        );
        sib_auth
            .reserve_gang_floor_per_gpu(&[(0, 4 * GIB)], "after-quiesce", &protected)
            .expect("floor succeeds after unprotected sibling is quiesced to HostRam");
    }
}
