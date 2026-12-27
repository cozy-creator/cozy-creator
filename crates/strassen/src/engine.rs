//! Safe execution engine & multi-GPU Ulysses [`ProcessGroup`] (`strassen::engine`).
//!
//! Encapsulates 100% of CUDA primary-context ownership, `cuBLASLt`, precompiled sidecar kernel
//! handles (`StrassenKernelOps` + `StrassenConvVaeOps`), and `varena` VMM device/upload plumbing
//! behind a `#![forbid(unsafe_code)]` API. [`Engine::cpu`] needs no GPU; graphs run on it through
//! the CPU reference kernels in [`crate::exec`].

#![forbid(unsafe_code)]

#[cfg(feature = "cuda")]
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

#[cfg(feature = "cuda")]
use crate::dist::UlyssesCrossPlan;
use crate::dist::UlyssesPlan;
use crate::exec::signs::Signs;
use crate::kernels::SmArch;
use crate::{Error, Result};

#[cfg(feature = "cuda")]
use crate::cuda_ffi::map_varena_err;
#[cfg(feature = "cuda")]
use crate::cuda_ffi::{
    CapturedBlockGraph, ContextHandle, CuDevice, CuDevicePtr, CublasLt, CudaBlockGraphRuntime,
    CudaDriver, DeviceBuf, GraphReader, OwnedStream, PinnedHostBuf, StrassenConvVaeOps,
    StrassenKernelOps, StreamHandle, SyncEvent,
};
#[cfg(feature = "cuda")]
use crate::graph_nodes::{Launch, Node};
#[cfg(feature = "cuda")]
use crate::dist::gpu::UlyssesRankWorkspace;
#[cfg(feature = "cuda")]
use crate::nccl_ffi::{NcclDataType, NcclRankComm};
#[cfg(feature = "cuda")]
pub use crate::nccl_ffi::{NcclProcessRankComm, NcclUniqueId};
#[cfg(feature = "metal")]
use crate::metal_ffi::{MetalContext, map_metal_err};
#[cfg(feature = "metal")]
use varena::metal::MetalBufferPool;

/// VRAM budget of an engine opened without one and without a device to ask (6 GiB).
pub const DEFAULT_VRAM_BUDGET_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// Default cuBLASLt workspace size (32 MiB — matches Ada/Hopper/Blackwell Tensor Core optimal tiles).
pub const DEFAULT_CUBLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;

/// Default maximum per-block/phase `CUgraphExec` slots managed by an [`Engine`].
pub const DEFAULT_MAX_GRAPH_SLOTS: usize = 1024;

/// Process-wide default for `varena::activate(device, shared)` populated from `Start.shared`
/// so shared desktop GPUs properly yield idle VRAM to foreign programs (display/games/browsers)
/// across all model engines initialized in this process.
static DEFAULT_SHARED_GPU: AtomicBool = AtomicBool::new(false);

/// Configure the process-wide default `shared` flag passed to `varena::activate(device, shared)`.
pub fn set_default_shared_gpu(shared: bool) {
    DEFAULT_SHARED_GPU.store(shared, Ordering::Release);
}

/// Query the process-wide default `shared` flag for `varena::activate(device, shared)`.
#[inline]
pub fn default_shared_gpu() -> bool {
    DEFAULT_SHARED_GPU.load(Ordering::Acquire)
}

static DEFAULT_CUDNN_CACHE_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);
/// Configure the persistent on-disk cuDNN execution plan cache directory (`--kernel-cache`, `P1.6`).
pub fn set_default_cudnn_cache_dir(dir: Option<PathBuf>) { *DEFAULT_CUDNN_CACHE_DIR.lock().unwrap_or_else(|e| e.into_inner()) = dir; }
/// Query the configured persistent on-disk cuDNN execution plan cache directory (`P1.6`).
pub fn default_cudnn_cache_dir() -> Option<PathBuf> { DEFAULT_CUDNN_CACHE_DIR.lock().unwrap_or_else(|e| e.into_inner()).clone() }

/// Configuration for initializing a live CUDA [`Engine`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct EngineConfig {
    pub device: i32,
    pub arch_override: Option<SmArch>,
    pub sidecar_path: Option<PathBuf>,
    pub vram_budget_bytes: Option<u64>,
    pub shared_gpu: bool,
    /// Opt-in GPU memory sanitization on free/reclaim (`var-052`).
    /// Also enabled when `COZY_ZERO_VRAM_ON_FREE=1|true` is set in the environment.
    pub zero_vram_on_free: bool,
    pub cublas_workspace_bytes: usize,
    pub max_graph_slots: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            device: 0,
            arch_override: None,
            sidecar_path: None,
            vram_budget_bytes: None,
            shared_gpu: false,
            zero_vram_on_free: false,
            cublas_workspace_bytes: DEFAULT_CUBLAS_WORKSPACE_BYTES,
            max_graph_slots: DEFAULT_MAX_GRAPH_SLOTS,
        }
    }
}

impl EngineConfig {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_device(mut self, device: i32) -> Self {
        self.device = device;
        self
    }

    pub fn with_arch_override(mut self, arch: SmArch) -> Self {
        self.arch_override = Some(arch);
        self
    }

    pub fn with_sidecar_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.sidecar_path = Some(path.into());
        self
    }

    pub fn with_vram_budget_bytes(mut self, bytes: u64) -> Self {
        self.vram_budget_bytes = Some(bytes);
        self
    }

    /// Set an optional hard VRAM cap in bytes (`None` leaves `varena` uncapped and queries the
    /// live GPU's actual total memory for planning budgets).
    pub fn with_optional_vram_budget_bytes(mut self, bytes: Option<u64>) -> Self {
        self.vram_budget_bytes = bytes;
        self
    }

    /// Mark the target GPU as shared with foreign programs (`varena::activate(device, true)`),
    /// yielding idle VRAM on shared desktop GPUs.
    pub fn with_shared_gpu(mut self, shared: bool) -> Self {
        self.shared_gpu = shared;
        self
    }

    /// Opt into asynchronous zero-on-free GPU memory sanitization (`var-052`).
    pub fn with_zero_vram_on_free(mut self, enabled: bool) -> Self {
        self.zero_vram_on_free = enabled;
        self
    }

    pub fn with_cublas_workspace_bytes(mut self, bytes: usize) -> Self {
        self.cublas_workspace_bytes = bytes;
        self
    }

    pub fn with_max_graph_slots(mut self, slots: usize) -> Self {
        self.max_graph_slots = slots;
        self
    }
}

/// Structural engine-level CUDA graph slot key `(slot_namespace, block_id, phase_id, seg_idx, structural_fp)`.
pub(crate) type GraphSlotKey = (u16, usize, u16, u16, u64);

/// Generation-stamped lease of one physical `CUgraphExec` slot in [`GraphSlotTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GraphSlotLease { pub(crate) slot_idx: usize, pub(crate) slot_gen: u64 }

#[derive(Debug)]
struct GraphSlotEntry { slot_idx: usize, slot_gen: u64, owner: Weak<()>, last_used_tick: u64 }

/// Bounded-LRU `CUgraphExec` slot table with O(1) free-list recycling, dead-owner reclamation,
/// generation-stamped leases, and live-owner collision detection (`cr-416`).
#[derive(Debug)]
pub(crate) struct GraphSlotTable {
    capacity: usize, tick: u64, next_gen: u64,
    free_slots: Vec<usize>, slot_gens: Vec<u64>, entries: HashMap<GraphSlotKey, GraphSlotEntry>,
    lru_evictions: u64, dead_reclaimed: u64,
}

#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
impl GraphSlotTable {
    pub(crate) fn new(max_slots: usize) -> Self {
        let cap = max_slots;
        Self { capacity: cap, tick: 0, next_gen: 1, free_slots: (0..cap).rev().collect(), slot_gens: vec![0; cap], entries: HashMap::with_capacity(cap), lru_evictions: 0, dead_reclaimed: 0 }
    }

    #[inline]
    fn alloc_gen(&mut self, slot_idx: usize) -> u64 {
        let g = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        self.slot_gens[slot_idx] = g;
        g
    }

    fn reclaim_dead_owners(&mut self) -> Vec<usize> {
        let dead: Vec<GraphSlotKey> = self.entries.iter().filter(|(_, e)| e.owner.upgrade().is_none()).map(|(k, _)| *k).collect();
        let mut reclaimed = Vec::with_capacity(dead.len());
        for k in dead {
            if let Some(e) = self.entries.remove(&k) { self.alloc_gen(e.slot_idx); self.dead_reclaimed += 1; reclaimed.push(e.slot_idx); }
        }
        reclaimed.sort_unstable();
        for &slot in reclaimed.iter().rev() { if !self.free_slots.contains(&slot) { self.free_slots.push(slot); } }
        reclaimed
    }

    /// Resolve or allocate a bounded-LRU slot lease for `key`, returning `(lease, evicted_slots)`
    /// whose `CUgraphExec` handles must be destroyed (`cuGraphExecDestroy`) before reuse.
    ///
    /// `hard_protected` slots (e.g. earlier segments of the currently-capturing block) are NEVER
    /// evicted. `preferred_protected` slots (e.g. other live captured segments belonging to the
    /// caller) are spared whenever any unprotected slot exists in the table.
    pub(crate) fn resolve_with_evictions(
        &mut self,
        key: GraphSlotKey,
        caller_owner: &Weak<()>,
        hard_protected: &[usize],
        preferred_protected: &[usize],
    ) -> Result<(GraphSlotLease, Vec<usize>)> {
        let (ns, block_id, phase_id, seg_idx, _) = key;
        if let Some(existing) = self.entries.get_mut(&key) {
            if existing.owner.upgrade().is_some() {
                if !Weak::ptr_eq(&existing.owner, caller_owner) {
                    return Err(Error::Schedule(format!(
                        "graph slot collision: two live graphs share (slot_namespace={ns}, block_id={block_id}, phase_id={phase_id}, seg_idx={seg_idx}); give each graph its own slot namespace"
                    )));
                }
                self.tick = self.tick.wrapping_add(1);
                existing.last_used_tick = self.tick;
                return Ok((GraphSlotLease { slot_idx: existing.slot_idx, slot_gen: existing.slot_gen }, Vec::new()));
            }
            let slot_idx = existing.slot_idx;
            let slot_gen = self.next_gen;
            self.next_gen = self.next_gen.wrapping_add(1).max(1);
            self.slot_gens[slot_idx] = slot_gen;
            self.tick = self.tick.wrapping_add(1);
            self.dead_reclaimed += 1;
            *existing = GraphSlotEntry { slot_idx, slot_gen, owner: Weak::clone(caller_owner), last_used_tick: self.tick };
            return Ok((GraphSlotLease { slot_idx, slot_gen }, vec![slot_idx]));
        }

        let mut evicted = if self.free_slots.is_empty() { self.reclaim_dead_owners() } else { Vec::new() };
        let slot_idx = if let Some(slot) = self.free_slots.pop() { slot } else {
            let lru_key = self
                .entries
                .iter()
                .filter(|(_, e)| !hard_protected.contains(&e.slot_idx) && !preferred_protected.contains(&e.slot_idx))
                .min_by_key(|(_, e)| e.last_used_tick)
                .or_else(|| {
                    self.entries
                        .iter()
                        .filter(|(_, e)| !hard_protected.contains(&e.slot_idx))
                        .min_by_key(|(_, e)| e.last_used_tick)
                })
                .map(|(k, _)| *k)
                .ok_or_else(|| Error::Schedule(format!("captured graphs exceeded Engine max_graph_slots ({}) with all slots pinned", self.capacity)))?;
            let victim = self.entries.remove(&lru_key).expect("lru victim");
            self.lru_evictions += 1;
            evicted.push(victim.slot_idx);
            victim.slot_idx
        };
        let slot_gen = self.alloc_gen(slot_idx);
        self.tick = self.tick.wrapping_add(1);
        self.entries.insert(key, GraphSlotEntry { slot_idx, slot_gen, owner: Weak::clone(caller_owner), last_used_tick: self.tick });
        Ok((GraphSlotLease { slot_idx, slot_gen }, evicted))
    }

    pub(crate) fn touch(&mut self, slot_idx: usize) {
        if let Some(e) = self.entries.values_mut().find(|e| e.slot_idx == slot_idx) { self.tick = self.tick.wrapping_add(1); e.last_used_tick = self.tick; }
    }
    #[inline] pub(crate) fn is_lease_live(&self, lease: GraphSlotLease) -> bool { self.slot_gens.get(lease.slot_idx).copied() == Some(lease.slot_gen) }

    /// Detach ONLY slots whose `(slot_idx, slot_gen)` lease still matches the active generation,
    /// bumping their generation immediately without returning them to `free_slots` yet so callers
    /// can synchronize and destroy `CUgraphExec` handles before recycling (`cr-416` N8).
    ///
    /// Stale leases (whose slot was evicted and reassigned to another live graph) are
    /// ignored cleanly and NEVER disturb the new owner's entry or generation.
    pub(crate) fn detach_matching_leases(&mut self, leases: &[GraphSlotLease]) -> Vec<usize> {
        let mut detached = Vec::new();
        for &lease in leases {
            if lease.slot_idx >= self.capacity || !self.is_lease_live(lease) { continue; }
            if let Some(k) = self
                .entries
                .iter()
                .find(|(_, e)| e.slot_idx == lease.slot_idx && e.slot_gen == lease.slot_gen)
                .map(|(k, _)| *k)
            {
                self.entries.remove(&k);
            }
            self.alloc_gen(lease.slot_idx);
            detached.push(lease.slot_idx);
        }
        detached
    }

    pub(crate) fn recycle_detached_slots(&mut self, slots: &[usize]) {
        for &slot_idx in slots {
            if slot_idx < self.capacity && !self.free_slots.contains(&slot_idx) {
                self.free_slots.push(slot_idx);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn release_leases(&mut self, leases: &[GraphSlotLease]) -> Vec<usize> {
        let detached = self.detach_matching_leases(leases);
        self.recycle_detached_slots(&detached);
        detached
    }

    #[cfg(test)] pub(crate) fn active_slots(&self) -> usize { self.entries.len() }
    #[cfg(test)] pub(crate) fn free_slots(&self) -> usize { self.free_slots.len() }
    #[cfg(test)] pub(crate) fn lru_evictions(&self) -> u64 { self.lru_evictions }
    #[cfg(test)] pub(crate) fn dead_reclaimed(&self) -> u64 { self.dead_reclaimed }

}

/// Classified failure from starting, ending, instantiating, or launching a CUDA graph capture
/// segment.
#[derive(Debug)]
pub(crate) enum CaptureSegmentError {
    /// `cuStreamBeginCapture_v2`, `cuStreamEndCapture`, or `cuGraphInstantiate*` failed with a
    /// non-sticky driver error BEFORE any kernels in this segment executed on GPU.
    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    RecoverableCapture(Error),
    /// Fatal or post-execution error (sticky GPU fault, `cuGraphLaunch` failure, slot collision,
    /// nested capture, scratch leak, or failure after an earlier `no_graph` segment already ran).
    Fatal(Error),
}

/// Live CUDA backend owned by [`Engine`] under `--features cuda`.
///
/// Field declaration order enforces exact safe Rust teardown order:
/// 1. `Drop::drop` explicitly destroys all `CUgraphExec` handles on `runtime` FIRST while
///    sidecar fatbins (`ops`, `conv_vae_ops`) and `cublas` are still loaded.
/// 2. `cublas_workspace` drops, then `cublas`, `ops` and `conv_vae_ops`.
/// 3. `runtime` (retaining the CUDA primary context) drops LAST.
#[cfg(feature = "cuda")]
pub(crate) struct CudaEngineInner {
    cublas_workspace: DeviceBuf,
    capturing: AtomicBool,
    graph_slots: Mutex<GraphSlotTable>,
    max_graph_slots: usize,
    graph_bytes: Mutex<GraphBytes>,
    cublas: CublasLt,
    ops: StrassenKernelOps,
    /// True iff the loaded sidecar's `strassen_argmax_f32` passed live startup NaN/Inf/tie
    /// self-probing across both single-block (`stage1`) and multi-block (`stage1 + stage2`)
    /// reductions (`cr-445` Codex review item #2). Pre-fix ABI v4 sidecars automatically report
    /// `false` so GPU argmax stays disabled and falls back to host-validated logits.
    argmax_f32_nan_safe: bool,
    conv_vae_ops: Option<StrassenConvVaeOps>,
    varena_owner: varena::OwnerHandle,
    varena_device: Arc<varena::GpuMemoryManager>,
    _reclaim_hooks: Vec<varena::HookGuard>,
    device: CuDevice,
    context: ContextHandle,
    compute_stream: StreamHandle,
    copy_stream: StreamHandle,
    /// Serializes individual graph-step executions and stream-ordered tensor allocations across
    /// concurrent `CudaExecBackend` sessions sharing this `Engine` (`compute_stream` +
    /// `cublas_workspace` + `StreamAllocWitness`), while allowing concurrent sessions to hold
    /// their persistent weights/KV caches resident simultaneously (`cr-445` / Codex P4.5).
    exec_stream_lock: Mutex<()>,
    driver: Arc<CudaDriver>,
    runtime: Mutex<CudaBlockGraphRuntime>,
}

#[cfg(feature = "cuda")]
impl Drop for CudaEngineInner {
    fn drop(&mut self) {
        // Destroy all captured `CUgraphExec` handles BEFORE `ops` / `conv_vae_ops` / `cublas`
        // unload their dynamically loaded fatbins!
        if let Ok(mut rt) = self.runtime.lock() {
            rt.destroy_block_graphs();
        }
        for kind in [varena::ExternalVramKind::GraphExec, varena::ExternalVramKind::ModuleCode] {
            self.varena_device.credit_external_vram(kind, self.varena_owner.id());
        }
    }
}

/// What an engine's captured graphs take on the card, and the code of kernels that were launched first while capturing: what
/// was free before and after. varena is told both.
#[cfg(feature = "cuda")]
#[derive(Default)]
struct GraphBytes {
    of_slot: BTreeMap<usize, u64>,
    code: u64,
    /// What the graph before took, as the next is likely to take as much.
    last: Option<u64>,
    free_at_begin: Option<usize>,
}

/// Another program may take memory between two readings, and that looks like ours. So a reading counts for no more than this, and
/// all code together for no more than that: a kernel of MiniMax H3's took 2 MiB, one of its graphs 4.
#[cfg(feature = "cuda")]
const CODE_AT_ONCE: u64 = 8 << 20;
#[cfg(feature = "cuda")]
const CODE_IN_ALL: u64 = 32 << 20;

#[cfg(feature = "cuda")]
impl fmt::Debug for CudaEngineInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaEngineInner")
            .field("device", &self.device)
            .field("max_graph_slots", &self.max_graph_slots)
            .finish()
    }
}

/// Live Apple Silicon Metal backend owned by [`Engine`] under `--features metal`.
///
/// Dropping it waits for any pending command buffer.
#[cfg(feature = "metal")]
pub(crate) struct MetalEngineInner {
    ctx: Arc<MetalContext>,
}

#[cfg(feature = "metal")]
impl Drop for MetalEngineInner {
    fn drop(&mut self) {
        let _ = self.ctx.sync();
    }
}

#[cfg(feature = "metal")]
impl fmt::Debug for MetalEngineInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalEngineInner")
            .field("ctx", &self.ctx)
            .finish()
    }
}

#[derive(Debug)]
pub(crate) enum EngineBackend {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda(Arc<CudaEngineInner>),
    #[cfg(feature = "metal")]
    Metal(Box<MetalEngineInner>),
}

/// RAII guard unregistering a `HookPriority::WarmCache` reclaim hook registered via
/// [`Engine::register_warm_cache_reclaim_hook`].
pub struct WarmCacheReclaimGuard {
    #[cfg(feature = "cuda")]
    _guard: Option<varena::HookGuard>,
}

impl std::fmt::Debug for WarmCacheReclaimGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WarmCacheReclaimGuard").finish()
    }
}

/// Unified safe execution engine wrapping either a live CUDA runtime (`--features cuda`) or a
/// deterministic CPU reference/dry-run backend ([`Engine::cpu`]).
#[derive(Debug)]
pub struct Engine {
    arch: SmArch,
    device_ordinal: i32,
    sm_count: i32,
    vram_budget_bytes: u64,
    /// Never freed: a graph recorded on the card points to it.
    signs: &'static Signs,
    pub(crate) backend: EngineBackend,
}

impl Engine {
    fn new_host_backend(arch: SmArch, vram_budget_bytes: u64, backend: EngineBackend) -> Arc<Self> {
        Arc::new(Self {
            arch,
            device_ordinal: -1,
            sm_count: 1,
            vram_budget_bytes,
            signs: Box::leak(Box::default()),
            backend,
        })
    }

    /// Construct a deterministic CPU reference execution engine targeting `arch`.
    pub fn cpu(arch: SmArch) -> Arc<Self> {
        Self::new_host_backend(arch, DEFAULT_VRAM_BUDGET_BYTES, EngineBackend::Cpu)
    }

    /// Construct a CPU engine with an explicit VRAM budget override (useful for testing
    /// 6 GiB streaming & chunking heuristics offline).
    pub fn cpu_with_vram_budget(arch: SmArch, vram_budget_bytes: u64) -> Arc<Self> {
        Self::new_host_backend(arch, vram_budget_bytes, EngineBackend::Cpu)
    }

    /// Initialize a live CUDA execution engine with primary context, `cuBLASLt`, precompiled
    /// per-SM kernel sidecars, and optional `varena` VMM residency management.
    #[cfg(feature = "cuda")]
    pub fn cuda(config: EngineConfig) -> Result<Arc<Self>> {
        // Query SM compute capability BEFORE `varena::activate` so no primary context is retained early.
        let arch = match config.arch_override {
            Some(a) => a,
            None => {
                let sm_code = CudaBlockGraphRuntime::query_device_sm_code(config.device)?;
                SmArch::from_sm_code(sm_code).ok_or_else(|| {
                    Error::UnsupportedArchitecture(format!(
                        "unsupported CUDA compute capability sm_{sm_code} on device {}",
                        config.device
                    ))
                })?
            }
        };

        let shared = config.shared_gpu || default_shared_gpu();
        let zero_vram_on_free = config.zero_vram_on_free || varena::zero_vram_on_free_from_env();
        let limit = match config.vram_budget_bytes {
            Some(limit) => Some(usize::try_from(limit).map_err(|_| {
                Error::Config(format!("vram_budget_bytes {limit} exceeds usize"))
            })?),
            None => None,
        };
        let varena_device = varena::GpuMemoryManager::open_with_config(
            config.device,
            varena::MemoryManagerConfig::default().with_zero_vram_on_free(zero_vram_on_free),
        )
        .map_err(map_varena_err)?;
        varena_device.set_shared(shared);
        varena_device.set_vram_cap(limit);
        let varena_owner = varena_device.register_owner("strassen-engine");

        let runtime =
            CudaBlockGraphRuntime::new_on_device(config.device, config.max_graph_slots)?;
        let sm_count = runtime.sm_count()?;
        let device = runtime.device();
        let context = runtime.context_handle();
        let compute_stream = runtime.compute_stream_handle();
        let copy_stream = runtime.copy_stream_handle();
        let driver = runtime.driver_arc();

        let sidecar_dir = config
            .sidecar_path
            .as_deref()
            .and_then(|p| if p.is_dir() { Some(p) } else { p.parent() });
        let cublas = CublasLt::load_with_sidecar_dir(sidecar_dir)?;
        let sidecar = Arc::new(match &config.sidecar_path {
            Some(path) => crate::kernels::abi::KernelSidecarBundle::load_for_arch(path, Some(arch))?,
            None => crate::kernels::abi::KernelSidecarBundle::discover_and_load(arch)?,
        });
        let ops = StrassenKernelOps::from_bundle(Arc::clone(&sidecar))?;
        if let Some(cache_dir) = default_cudnn_cache_dir() {
            let _ = ops.set_cudnn_cache_dir(&cache_dir);
        }
        let conv_vae_ops = StrassenConvVaeOps::from_bundle(sidecar).ok();

        // Measure and record actual CUDA/cuBLAS/cuDNN/sidecar baseline overhead once after eager
        // library init (replaces the fallback 384 MiB reserve with measured baseline + 192 MiB
        // slack in `varena::GpuMemoryManager`, `var-048`).
        if !varena_device.is_baseline_measured() {
            let _ = varena_device.measure_baseline_overhead();
        }

        // CUTLASS 2.x LeanStreamK 128x256 INT8 GEMM (`gemm_sm80.cu` config 5) needs
        // `~2 * sm_count * 128 KiB` of partial-reduction + barrier scratch (~44 MiB on
        // 170-SM RTX 5090, ~49 MiB on 188-SM RTX PRO 6000). Size the shared GEMM workspace
        // to cover `sm_count` so high-SM sm_120/sm_121 GPUs never hit null workspace.
        let streamk_min_bytes = (sm_count.max(1) as usize)
            .saturating_mul(256 * 1024)
            .saturating_add(8 * 1024 * 1024)
            .next_multiple_of(8 * 1024 * 1024);
        let cublas_workspace = DeviceBuf::alloc_on_stream(
            Arc::clone(&driver),
            device,
            config
                .cublas_workspace_bytes
                .max(streamk_min_bytes)
                .max(1024 * 1024),
            compute_stream,
        )?;
        let physical_total_vram_bytes = runtime
            .mem_info()
            .map(|(_, total)| total as u64)
            .unwrap_or(DEFAULT_VRAM_BUDGET_BYTES);
        let vram_budget_bytes = config.vram_budget_bytes.unwrap_or(physical_total_vram_bytes);

        let argmax_f32_nan_safe =
            probe_argmax_f32_nan_safe(&driver, device, compute_stream, &ops);
        let signs: &'static Signs = Box::leak(Box::new(Signs::on_card(&driver)?));

        let eng = Arc::new_cyclic(|weak_eng: &Weak<Self>| {
            let weak_for_hook = weak_eng.clone();
            let hook_name = format!("gpu{}:strassen_engine_trim", config.device);
            let trim_guard = varena_device.register_hook(Arc::new(
                varena::FnReclaimHook::new(hook_name, varena::HookPriority::WarmCache, move |_| {
                    if let Some(e) = weak_for_hook.upgrade()
                        && !e.cuda_inner().is_ok_and(|c| c.capturing.load(Ordering::Acquire))
                    {
                        e.trim_vram();
                    }
                    // varena counts the freed slabs itself.
                    0
                })
                .with_owner_id(varena_owner.id()),
            ));
            Self {
                arch,
                device_ordinal: config.device,
                sm_count,
                vram_budget_bytes,
                signs,
                backend: EngineBackend::Cuda(Arc::new(CudaEngineInner {
                    cublas_workspace,
                    capturing: AtomicBool::new(false),
                    graph_slots: Mutex::new(GraphSlotTable::new(config.max_graph_slots)),
                    max_graph_slots: config.max_graph_slots,
                    graph_bytes: Mutex::default(),
                    cublas,
                    ops,
                    argmax_f32_nan_safe,
                    conv_vae_ops,
                    varena_owner,
                    varena_device: Arc::clone(&varena_device),
                    _reclaim_hooks: vec![trim_guard],
                    device,
                    context,
                    compute_stream,
                    copy_stream,
                    exec_stream_lock: Mutex::new(()),
                    driver,
                    runtime: Mutex::new(runtime),
                })),
            }
        });
        Ok(eng)
    }

    /// Initialize a live Apple Silicon Metal / MPS execution engine backed by unified memory
    /// (`MTLResourceStorageModeShared`, 0 PCIe H2D copies) and `varena::metal::MetalBufferPool`.
    #[cfg(feature = "metal")]
    pub fn metal(config: EngineConfig) -> Result<Arc<Self>> {
        let budget_override = match config.vram_budget_bytes {
            Some(lim) => Some(usize::try_from(lim).map_err(|_| {
                Error::Config(format!("vram_budget_bytes {lim} exceeds usize"))
            })?),
            None => None,
        };
        let ctx = Arc::new(MetalContext::new(
            budget_override,
            config.sidecar_path.as_deref(),
        )?);
        let vram_budget_bytes = ctx.pool().budget_bytes() as u64;
        let arch = config.arch_override.unwrap_or(SmArch::Sm89);
        Ok(Arc::new(Self {
            arch,
            device_ordinal: 0,
            sm_count: 1,
            vram_budget_bytes,
            signs: Box::leak(Box::default()),
            backend: EngineBackend::Metal(Box::new(MetalEngineInner { ctx })),
        }))
    }

    #[inline]
    pub fn arch(&self) -> SmArch {
        self.arch
    }

    #[inline]
    pub fn device_ordinal(&self) -> i32 {
        self.device_ordinal
    }

    #[inline]
    pub fn sm_count(&self) -> i32 {
        self.sm_count
    }

    /// Clone the loaded CUDA sidecar handle owned by this engine, if any (`P1.6`).
    #[cfg(feature = "cuda")]
    pub fn sidecar_bundle(&self) -> Option<Arc<crate::kernels::abi::KernelSidecarBundle>> {
        match &self.backend { EngineBackend::Cuda(cuda) => Some(Arc::clone(cuda.ops.bundle())), _ => None }
    }

    #[inline]
    pub fn vram_budget_bytes(&self) -> u64 {
        self.vram_budget_bytes
    }

    /// Tells while a run computes that it goes on.
    pub fn signs(&self) -> &'static Signs {
        self.signs
    }

    #[inline]
    pub fn is_cuda(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            matches!(self.backend, EngineBackend::Cuda(_))
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    #[inline]
    pub fn is_metal(&self) -> bool {
        #[cfg(feature = "metal")]
        {
            matches!(self.backend, EngineBackend::Metal(_))
        }
        #[cfg(not(feature = "metal"))]
        {
            false
        }
    }

    #[inline]
    pub fn is_cpu(&self) -> bool {
        matches!(self.backend, EngineBackend::Cpu)
    }

    /// Returns `true` when CUDA demand-paged VMM streaming is enabled on this engine
    /// (unconditionally `true` for every CUDA engine).
    #[inline]
    pub fn use_vmm_streaming(&self) -> bool {
        self.is_cuda()
    }

    /// Register a `HookPriority::WarmCache` reclaim hook owned by this engine's `varena` owner
    /// (`cr-449`, `b80b5f5984`): protects engines belonging to the incoming construction during
    /// pre-invoke relief while allowing pressure reclaim across idle sessions.
    pub fn register_warm_cache_reclaim_hook<R, F>(
        &self,
        name: impl Into<String>,
        reclaimable_fn: R,
        reclaim_fn: F,
    ) -> WarmCacheReclaimGuard
    where
        R: Fn() -> usize + Send + Sync + 'static,
        F: Fn(usize) -> usize + Send + Sync + 'static,
    {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(c) = &self.backend {
            let hook = varena::FnReclaimHook::new(name, varena::HookPriority::WarmCache, reclaim_fn)
                .with_reclaimable(reclaimable_fn)
                // Pre-invoke relief protects engines belonging to the incoming
                // construction. Its idle session is about to be used again.
                .with_owner_id(c.varena_owner.id());
            let guard = c.varena_device.register_hook(Arc::new(hook));
            return WarmCacheReclaimGuard {
                _guard: Some(guard),
            };
        }
        let _ = (name, reclaimable_fn, reclaim_fn);
        WarmCacheReclaimGuard {
            #[cfg(feature = "cuda")]
            _guard: None,
        }
    }

    /// Wait on any pending stream-fenced `varena::PersistentPool` retirements and run zero-sync
    /// `trim_fast()` so freshly dropped `DeviceBuf` slabs are immediately returned to the CUDA
    /// driver (`cuMemGetInfo` reflects reclaimed headroom immediately). Safe no-op on CPU/Metal.
    pub fn flush_pending_persistent_vram(&self) -> u64 {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(c) = &self.backend {
            let mut freed = c.varena_device.trim_fast().unwrap_or(0) as u64;
            if c.varena_device.persistent_stats().pending_fence_bytes > 0 {
                freed = freed.saturating_add(
                    c.varena_device
                        .sync_pending_persistent_fences()
                        .unwrap_or(0) as u64,
                );
                freed = freed.saturating_add(c.varena_device.trim_fast().unwrap_or(0) as u64);
            }
            return freed;
        }
        0
    }

    /// Query `(used_bytes, total_bytes)` of GPU device memory (`None` on CPU).
    pub fn mem_info(&self) -> Option<(u64, u64)> {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(c) = &self.backend {
            // A sampler must never contend with launch_graph's runtime.try_lock().
            // The device backend binds its own context for the same cuMemGetInfo call.
            let (free, total) = c.varena_device.raw_mem_info().ok()?;
            return Some((total.saturating_sub(free) as u64, total as u64));
        }
        #[cfg(feature = "metal")]
        if let EngineBackend::Metal(m) = &self.backend {
            let pool = m.ctx.pool();
            return Some((pool.used_bytes() as u64, pool.budget_bytes() as u64));
        }
        None
    }

    /// What models and what they keep could have of this GPU at most, whatever holds it now. `None`: not a CUDA one.
    pub fn model_ceiling_bytes(&self) -> Option<u64> {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(c) = &self.backend {
            return Some(c.varena_device.model_ceiling_bytes() as u64);
        }
        None
    }

    /// Measured fixed CUDA runtime/cuBLAS workspace bytes owned by this engine (`0` on CPU).
    pub fn cuda_workspace_overhead_bytes(&self) -> u64 {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(c) = &self.backend {
            return c.cublas_workspace.bytes() as u64;
        }
        0
    }

    /// Whether this engine loaded the ggml kernels.
    pub fn has_ggml_kernels(&self) -> bool {
        match &self.backend {
            EngineBackend::Cpu => false,
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => cuda.ops.has_ggml(),
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => metal.ctx.has_ggml_kernels(),
        }
    }

    /// Trim unused physical VRAM trapped in the CUDA driver's per-device Graph mempool
    /// (`cuDeviceGraphMemTrim`). Safe no-op on CPU/Metal or older CUDA drivers.
    pub fn trim_device_graph_mempool(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            let _ctx = cuda.driver.push_context(cuda.context).ok();
            return cuda.driver.device_graph_mem_trim(cuda.device).is_ok();
        }
        false
    }

    /// Wait for both streams, then hand the driver back what nothing uses: free blocks in the graph
    /// memory pool and the allocator's empty slabs.
    pub fn trim_vram(&self) {
        match &self.backend {
            EngineBackend::Cpu => {}
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => {
                let _ctx = cuda.driver.push_context(cuda.context).ok();
                let _ = cuda.sync_compute_stream();
                let _ = cuda.driver.synchronize_stream(cuda.copy_stream);
                let _ = self.trim_device_graph_mempool();
                // varena refuses this inside a reclaim hook, where it frees the slabs itself.
                let _ = cuda
                    .varena_device
                    .trim_fast_on_stream(cuda.compute_stream.as_u64());
            }
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => {
                let _ = metal.ctx.sync();
            }
        }
    }

    /// Returns `true` if opt-in GPU memory zero-on-free sanitization is active on this engine's
    /// device (`var-052`). Always `false` on CPU and Metal engines.
    #[inline]
    pub fn is_zero_vram_on_free(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            return cuda.varena_device.is_zero_vram_on_free();
        }
        false
    }

    /// Returns `true` if this engine is currently capturing a CUDA Graph on its compute stream.
    #[cfg(feature = "cuda")]
    #[inline]
    pub(crate) fn is_capturing(&self) -> bool {
        matches!(&self.backend, EngineBackend::Cuda(cuda) if cuda.capturing.load(Ordering::Acquire))
    }

    /// Zero-fill and release all cached free/reclaimable VRAM on this engine's device (`var-052`):
    /// zeroes the shared cuBLAS workspace after synchronizing streams, then delegates to
    /// [`varena::GpuMemoryManager::scrub_free_vram`] to zero and unmap idle scratch arenas,
    /// cached pool blocks, pending retirements, and unpinned weight slabs.
    ///
    /// Safe no-op returning zero [`varena::ScrubStats`] on CPU and Metal engines.
    pub fn scrub_free_vram(&self) -> Result<varena::ScrubStats> {
        match &self.backend {
            EngineBackend::Cpu => Ok(varena::ScrubStats::default()),
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => {
                if cuda.capturing.load(Ordering::Acquire)
                    || cuda.varena_device.is_any_stream_capturing_or_pending()
                {
                    return Err(map_varena_err(varena::Error::CaptureMap {
                        requested_bytes: 0,
                    }));
                }
                let ws_bytes = {
                    let _exec = cuda.lock_exec_stream();
                    // Re-check capture state after acquiring `exec_stream_lock` to close any
                    // capture-start race before touching `compute_stream` (`var-052` P1-8).
                    if cuda.capturing.load(Ordering::Acquire)
                        || cuda.varena_device.is_any_stream_capturing_or_pending()
                    {
                        return Err(map_varena_err(varena::Error::CaptureMap {
                            requested_bytes: 0,
                        }));
                    }
                    let _ctx = cuda.driver.push_context(cuda.context)?;
                    cuda.sync_compute_stream()?;
                    cuda.driver.synchronize_stream(cuda.copy_stream)?;
                    let bytes = cuda.cublas_workspace.bytes();
                    if bytes > 0 {
                        cuda.cublas_workspace.zero_async(cuda.compute_stream)?;
                        cuda.sync_compute_stream()?;
                    }
                    bytes
                };
                let mut stats = cuda
                    .varena_device
                    .scrub_free_vram()
                    .map_err(map_varena_err)?;
                if ws_bytes > 0 {
                    stats.bytes_zeroed = stats.bytes_zeroed.saturating_add(ws_bytes);
                    stats.ranges_zeroed = stats.ranges_zeroed.saturating_add(1);
                }
                Ok(stats)
            }
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => {
                let _ = metal.ctx.sync();
                Ok(varena::ScrubStats::default())
            }
        }
    }

    /// Destroy ONLY instantiated `CUgraphExec` slots whose `(slot_idx, slot_gen)` lease still
    /// matches [`GraphSlotTable`] and recycle them cleanly (`cr-416` N8).
    ///
    /// Stale leases (e.g., slots already LRU-evicted and reassigned to another live graph)
    /// are skipped without synchronizing or destroying the new owner's graph.
    pub(crate) fn destroy_graph_slots(&self, #[allow(unused_variables)] leases: &[GraphSlotLease]) {
        #[cfg(feature = "cuda")]
        if !leases.is_empty() && let EngineBackend::Cuda(cuda) = &self.backend {
            let to_destroy = cuda
                .graph_slots
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .detach_matching_leases(leases);
            if !to_destroy.is_empty() {
                let _ = cuda.sync_compute_stream();
                if let Ok(mut rt) = cuda.runtime.lock() { rt.destroy_block_graph_slots(&to_destroy); }
                cuda.graphs_are_gone(&to_destroy);
                cuda.graph_slots
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .recycle_detached_slots(&to_destroy);
            }
        }
    }

    #[inline]
    pub(crate) fn is_graph_slot_live(&self, #[allow(unused_variables)] lease: GraphSlotLease) -> bool {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            return cuda.graph_slots.lock().unwrap_or_else(|e| e.into_inner()).is_lease_live(lease);
        }
        true
    }

    /// Return this `Engine`'s `varena::OwnerHandle::id()` on CUDA (`None` on CPU / Metal) so
    /// callers can exclude its `WarmCache` reclaim hook via `varena::ReclaimProtect`.
    pub fn varena_owner_id(&self) -> Option<u64> {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            return Some(cuda.varena_owner.id());
        }
        None
    }

    /// Bind this engine's CUDA primary context as current on the calling thread (no-op on CPU/Metal).
    ///
    /// Lock-free, idempotent, and fast (~5-10 ns when already current). Call before entering any
    /// Strassen kernel, cuDNN, cuBLASLt, or `varena` path on a multi-lane worker thread that may
    /// be reusing a warm cached [`Engine`] created on another OS thread.
    #[inline]
    pub fn bind_current_thread_context(&self) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(c) = &self.backend {
            c.driver.set_context(c.context)?;
        }
        Ok(())
    }

    /// Bind this engine's CUDA primary context as current on the calling thread (no-op on CPU/Metal).
    ///
    /// Alias for [`Self::bind_current_thread_context`].
    #[inline]
    pub fn make_current(&self) -> Result<()> {
        self.bind_current_thread_context()
    }

    /// Synchronize the compute stream (no-op on CPU).
    pub fn sync_compute(&self) -> Result<()> {
        match &self.backend {
            EngineBackend::Cpu => Ok(()),
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(c) => c.sync_compute_stream(),
            #[cfg(feature = "metal")]
            EngineBackend::Metal(m) => m.ctx.sync(),
        }
    }

    /// Synchronize the async H2D copy stream (no-op on CPU).
    pub fn sync_copy(&self) -> Result<()> {
        match &self.backend {
            EngineBackend::Cpu => Ok(()),
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(c) => c.driver.synchronize_stream(c.copy_stream),
            #[cfg(feature = "metal")]
            EngineBackend::Metal(m) => m.ctx.sync(),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn cuda_inner(&self) -> Result<&Arc<CudaEngineInner>> {
        match &self.backend {
            EngineBackend::Cuda(c) => Ok(c),
            _ => Err(Error::CudaUnavailable(
                "operation requires a CUDA Engine".into(),
            )),
        }
    }

    /// True iff this engine is live CUDA and the loaded kernel sidecar's `strassen_argmax_f32`
    /// passed startup NaN/Inf/tie verification across single- and multi-block reductions.
    pub(crate) fn has_nan_safe_argmax_f32(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            matches!(&self.backend, EngineBackend::Cuda(c) if c.has_nan_safe_argmax_f32())
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }
}

#[cfg(feature = "metal")]
impl MetalEngineInner {
    #[inline]
    pub(crate) fn ctx(&self) -> &MetalContext {
        &self.ctx
    }

    #[inline]
    pub(crate) fn ctx_arc(&self) -> Arc<MetalContext> {
        Arc::clone(&self.ctx)
    }

    #[inline]
    pub(crate) fn pool(&self) -> &MetalBufferPool {
        self.ctx.pool()
    }
}

#[cfg(feature = "cuda")]
fn probe_argmax_f32_nan_safe(
    driver: &Arc<CudaDriver>,
    device: CuDevice,
    stream: StreamHandle,
    ops: &StrassenKernelOps,
) -> bool {
    if !ops.has_argmax_f32() {
        return false;
    }
    const MULTI_N: usize = 4096;
    const LOGITS_BYTES: usize = MULTI_N * 4;
    const SCRATCH_PART: usize = 256;
    const TOTAL_BYTES: usize = LOGITS_BYTES + SCRATCH_PART * 3;
    let Ok(buf) = DeviceBuf::alloc_on_stream(Arc::clone(driver), device, TOTAL_BYTES, stream)
    else {
        return false;
    };
    let logits_ptr = buf.ptr();
    let scratch_vals_ptr = logits_ptr + LOGITS_BYTES as u64;
    let scratch_idxs_ptr = scratch_vals_ptr + SCRATCH_PART as u64;
    let dst_off = LOGITS_BYTES + SCRATCH_PART * 2;
    let dst_ptr = logits_ptr + dst_off as u64;

    let run_case = |vals: &[f32]| -> Option<i32> {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        buf.upload_at_sync(0, &raw, stream).ok()?;
        let n = vals.len() as i32;
        let max_blocks = vals.len().div_ceil(2048).clamp(1, 64) as i32;
        ops.argmax_f32(
            logits_ptr,
            n,
            dst_ptr,
            Some(scratch_vals_ptr),
            Some(scratch_idxs_ptr),
            max_blocks,
            stream,
        )
        .ok()?;
        let mut out = [0u8; 4];
        buf.download_at_sync(dst_off, &mut out, stream).ok()?;
        Some(i32::from_le_bytes(out))
    };

    let mut multi_nan = vec![0.0_f32; MULTI_N];
    multi_nan[10] = 5.0;
    multi_nan[3000] = f32::NAN;

    let mut multi_inf_tie = vec![-1.0_f32; MULTI_N];
    multi_inf_tie[0] = f32::INFINITY;
    multi_inf_tie[10] = 5.0;
    multi_inf_tie[3000] = 5.0;
    multi_inf_tie[4095] = f32::NEG_INFINITY;

    let cases: [(&[f32], i32, &str); 7] = [
        (&[1.0, f32::NAN, 2.0, 0.0], -2, "single_block_mixed_nan"),
        (&[f32::NAN; 4], -2, "single_block_all_nan"),
        (
            &[
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ],
            -1,
            "single_block_all_inf",
        ),
        (
            &[f32::INFINITY, 3.0, 3.0, f32::NEG_INFINITY],
            1,
            "single_block_inf_and_finite_tie",
        ),
        (
            &[
                f32::NEG_INFINITY,
                -f32::MAX,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
            ],
            1,
            "single_block_neg_flt_max",
        ),
        (&multi_nan, -2, "multi_block_mixed_nan"),
        (&multi_inf_tie, 10, "multi_block_inf_and_finite_tie"),
    ];
    for (vals, expected, label) in cases {
        match run_case(vals) {
            Some(got) if got == expected => {}
            other => {
                tracing::warn!(
                    case = label,
                    expected,
                    got = ?other,
                    "strassen_argmax_f32 failed NaN/Inf/tie self-probe; disabling GPU argmax fast path until kernel sidecar is rebuilt"
                );
                return false;
            }
        }
    }
    true
}

#[cfg(feature = "cuda")]
impl CudaEngineInner {
    #[inline]
    pub(crate) fn device(&self) -> CuDevice {
        self.device
    }

    #[inline]
    pub(crate) fn driver_arc(&self) -> Arc<CudaDriver> {
        Arc::clone(&self.driver)
    }

    #[inline]
    pub(crate) fn context_handle(&self) -> ContextHandle {
        self.context
    }

    #[inline]
    pub(crate) fn compute_stream(&self) -> StreamHandle {
        self.compute_stream
    }

    #[inline]
    pub(crate) fn copy_stream(&self) -> StreamHandle {
        self.copy_stream
    }

    #[inline]
    pub(crate) fn lock_exec_stream(&self) -> std::sync::MutexGuard<'_, ()> {
        self.exec_stream_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Ensure this engine's retained primary CUDA context is current on the calling OS thread
    /// (`cuCtxGetCurrent` fast-path no-op when already bound). Required when multiple worker
    /// threads share one `Engine` across concurrent `LiveExecBackend` sessions (`cr-445` P4.5).
    #[inline]
    pub(crate) fn bind_thread_context(&self) -> Result<()> {
        self.driver.set_context(self.context)
    }

    #[inline]
    pub(crate) fn cublas(&self) -> &CublasLt {
        &self.cublas
    }

    #[inline]
    pub(crate) fn ops(&self) -> &StrassenKernelOps {
        &self.ops
    }

    #[inline]
    pub(crate) fn has_nan_safe_argmax_f32(&self) -> bool {
        self.argmax_f32_nan_safe
    }

    #[inline]
    pub(crate) fn conv_vae_ops(&self) -> Option<&StrassenConvVaeOps> {
        self.conv_vae_ops.as_ref()
    }

    #[inline]
    pub(crate) fn cublas_workspace(&self) -> &DeviceBuf {
        &self.cublas_workspace
    }

    /// Lock-free async D2D copy on `compute_stream` (safe during CUDA Graph capture!).
    pub(crate) fn dtod_async(&self, dst: CuDevicePtr, src: CuDevicePtr, bytes: usize) -> Result<()> {
        self.driver
            .dtod_on_stream(dst, src, bytes, self.compute_stream)
    }

    /// Lock-free strided 2D async D2D copy on `compute_stream` (safe during CUDA Graph capture!).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn memcpy_2d_dtod_async(
        &self,
        dst: CuDevicePtr,
        dst_pitch: usize,
        dst_x_bytes: usize,
        src: CuDevicePtr,
        src_pitch: usize,
        src_x_bytes: usize,
        width_bytes: usize,
        height: usize,
    ) -> Result<()> {
        self.driver.memcpy_2d_dtod_on_stream(
            dst,
            dst_pitch,
            dst_x_bytes,
            src,
            src_pitch,
            src_x_bytes,
            width_bytes,
            height,
            self.compute_stream,
        )
    }

    /// Synchronize `compute_stream` directly through `CudaDriver` (no runtime mutex needed).
    pub(crate) fn sync_compute_stream(&self) -> Result<()> {
        self.driver.synchronize_stream(self.compute_stream)
    }

    /// Assign or retrieve a bounded-LRU `CUgraphExec` slot lease for
    /// `(slot_namespace, block_id, phase_id, seg_idx, structural_fp)`, tearing down any
    /// dead-owner or LRU-evicted `CUgraphExec` handles cleanly on GPU before reuse.
    ///
    /// Classifies clean pre-launch slot-table exhaustion as `RecoverableCapture`, while slot
    /// collisions, `sync_compute_stream()` failures, sticky device faults, and cancellation are
    /// always `Fatal` (`cr-444` P0-5, `review-5400-exec` S7).
    pub(crate) fn graph_slot_for(
        &self,
        key: GraphSlotKey,
        caller_owner: &Weak<()>,
        hard_protected: &[usize],
        preferred_protected: &[usize],
    ) -> std::result::Result<GraphSlotLease, CaptureSegmentError> {
        let (lease, evicted) = {
            let mut slots = self.graph_slots.lock().unwrap_or_else(|e| e.into_inner());
            slots
                .resolve_with_evictions(key, caller_owner, hard_protected, preferred_protected)
                .map_err(|err| {
                    let recoverable = matches!(
                        &err,
                        Error::Schedule(msg) if msg.contains("exceeded Engine max_graph_slots")
                    );
                    if recoverable {
                        CaptureSegmentError::RecoverableCapture(err)
                    } else {
                        CaptureSegmentError::Fatal(err)
                    }
                })?
        };
        if !evicted.is_empty() {
            self.sync_compute_stream()
                .map_err(CaptureSegmentError::Fatal)?;
            self.runtime.lock().unwrap_or_else(|e| e.into_inner()).destroy_block_graph_slots(&evicted);
            self.graphs_are_gone(&evicted);
        }
        Ok(lease)
    }

    fn free_now(&self) -> Option<usize> {
        self.varena_device.raw_mem_info().ok().map(|(free, _)| free)
    }

    /// Tells varena what the graphs in `slots` no longer take.
    fn graphs_are_gone(&self, slots: &[usize]) {
        let mut bytes = self.graph_bytes.lock().unwrap_or_else(|e| e.into_inner());
        if slots.iter().filter(|slot| bytes.of_slot.remove(slot).is_some()).count() > 0 {
            let all = bytes.of_slot.values().sum();
            self.varena_device.debit_external_vram(varena::ExternalVramKind::GraphExec, self.varena_owner.id(), all);
        }
    }

    /// Whether another graph, as large as the one before, leaves the driver what it needs for a kernel's first launch
    /// (`varena::DRIVER_ROOM_BYTES`). For a graph that is worth it, idle things leave the card first.
    fn has_room_for_a_graph(&self, worth_room: bool) -> bool {
        // Of the first nothing is known yet.
        let last = self.graph_bytes.lock().unwrap_or_else(|e| e.into_inner()).last;
        let needs = last.map_or(varena::DRIVER_ROOM_BYTES / 4, |bytes| bytes as usize);
        let fits = || self.varena_device.room_for_graphs() >= needs;
        fits() || worth_room
            && self
                .varena_device
                .acquire_with_reclaim(needs + varena::DRIVER_ROOM_BYTES, || {
                    if fits() { Ok(()) } else { Err(varena::Error::OutOfMemory { requested_bytes: needs }) }
                })
                .is_ok()
    }

    /// Begin capturing a graph segment into `slot` without retaining `self.runtime`'s mutex across
    /// user recording code (enables breakable CUDA graphs).
    ///
    /// Synchronizes `compute_stream` before overwriting an existing `CUgraphExec` handle so no
    /// in-flight replay of the old graph is destroyed while still executing on GPU.
    ///
    /// Declines if the card has no room for another graph; with `worth_room` idle things leave it first.
    pub(crate) fn begin_capture_segment(
        &self,
        slot: usize,
        worth_room: bool,
    ) -> std::result::Result<Option<varena::CaptureGuard>, CaptureSegmentError> {
        if !self.has_room_for_a_graph(worth_room) {
            return Err(CaptureSegmentError::RecoverableCapture(Error::OutOfMemory(crate::OutOfMemory::gpu(
                "no room for another captured graph beside what the driver needs",
            ))));
        }
        self.graph_bytes.lock().unwrap_or_else(|e| e.into_inner()).free_at_begin = self.free_now();
        let has_prior = {
            let rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
            rt.block_graph(slot).is_some()
        };
        if has_prior {
            self.sync_compute_stream()
                .map_err(CaptureSegmentError::Fatal)?;
        }
        self.begin_capture()
    }

    /// Captures what is launched from here on, until [`Self::end_and_launch_capture_segment`] or
    /// [`Self::abort_capture_segment`]. What runs already isn't waited for.
    pub(crate) fn begin_capture(
        &self,
    ) -> std::result::Result<Option<varena::CaptureGuard>, CaptureSegmentError> {
        let cap_guard = Some(
            self.varena_device
                .enter_capture(self.compute_stream.as_u64())
                .map_err(|e| CaptureSegmentError::Fatal(map_varena_err(e)))?,
        );
        let res = {
            let rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
            rt.begin_stream_capture_classified()
        };
        if let Err((err, recoverable)) = res {
            drop(cap_guard);
            return Err(
                if recoverable && !err.is_device_fault() && !matches!(err, Error::Cancelled) {
                    CaptureSegmentError::RecoverableCapture(err)
                } else {
                    CaptureSegmentError::Fatal(err)
                },
            );
        }
        self.capturing.store(true, Ordering::Release);
        Ok(cap_guard)
    }

    /// End the currently open capture segment, drop `cap_guard` so `varena` leaves capture mode,
    /// instantiate the captured `CUgraph` (routing `CUDA_ERROR_OUT_OF_MEMORY` through
    /// `GpuMemoryManager::acquire_with_reclaim` so idle working slabs / stable-VA weight blocks are evicted
    /// instead of disabling CUDA graphs on tight VRAM cards), store its `CUgraphExec` in `slot`,
    /// and immediately launch the segment under `enter_replay`. Returns the captured graph.
    pub(crate) fn end_and_launch_capture_segment(
        &self,
        slot: usize,
        cap_guard: Option<varena::CaptureGuard>,
    ) -> std::result::Result<CapturedBlockGraph, CaptureSegmentError> {
        self.capturing.store(false, Ordering::Release);
        let graph_res = {
            let rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
            rt.end_stream_capture_graph_classified(slot)
        };
        // Stream capture is now closed: release `varena::CaptureGuard` BEFORE calling
        // `cuGraphInstantiateWithParams` so `acquire_with_reclaim` can evict idle
        // stable-VA weight blocks if graph instantiation hits transient VRAM pressure.
        drop(cap_guard);
        let classify = |(err, recoverable): (Error, bool)| {
            if recoverable && !err.is_device_fault() && !matches!(err, Error::Cancelled) {
                CaptureSegmentError::RecoverableCapture(err)
            } else {
                CaptureSegmentError::Fatal(err)
            }
        };
        let graph = graph_res.map_err(classify)?;
        let before = self.free_now();
        let exec = graph.instantiate_with_reclaim().map_err(classify)?;
        if let (Some(before), Some(after)) = (before, self.free_now()) {
            let mut bytes = self.graph_bytes.lock().unwrap_or_else(|e| e.into_inner());
            let code = bytes.free_at_begin.take().map_or(0, |begin| begin.saturating_sub(before)) as u64;
            let took = (before.saturating_sub(after) as u64).min(varena::DRIVER_ROOM_BYTES as u64);
            bytes.code = (bytes.code + code.min(CODE_AT_ONCE)).min(CODE_IN_ALL);
            bytes.last = Some(took);
            bytes.of_slot.insert(slot, took);
            let owner = self.varena_owner.id();
            self.varena_device.debit_external_vram(varena::ExternalVramKind::GraphExec, owner, bytes.of_slot.values().sum());
            if code > 0 {
                tracing::debug!(kib = code >> 10, "kernels' code was loaded while capturing");
                self.varena_device.debit_external_vram(varena::ExternalVramKind::ModuleCode, owner, bytes.code);
            }
        }
        let runtime = || self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        runtime().store_block_graph_exec(slot, exec);
        let _replay_guard = self
            .varena_device
            .enter_replay(self.compute_stream.as_u64())
            .map_err(|e| CaptureSegmentError::Fatal(map_varena_err(e)))?;
        runtime().launch_block_graph(slot).map_err(CaptureSegmentError::Fatal)?;
        Ok(graph)
    }

    /// Reads the nodes of what is captured on this engine's streams, if the driver can say.
    pub(crate) fn graph_reader(&self) -> Option<GraphReader> {
        self.runtime.lock().unwrap_or_else(|e| e.into_inner()).graph_reader()
    }

    /// Lets nodes of the graph in `slot` launch something else from the next replay on. With `both`
    /// the graph it was made from says so too when it is read.
    pub(crate) fn set_launches<'a>(
        &self,
        slot: usize,
        nodes: impl Iterator<Item = (Node, &'a Launch)>,
        both: bool,
    ) -> Result<()> {
        self.runtime.lock().unwrap_or_else(|e| e.into_inner()).set_launches(slot, nodes, both)
    }

    /// Abort an actively open capture segment (called strictly when `segment_open == true`)
    /// and release `cap_guard`.
    pub(crate) fn abort_capture_segment(&self, cap_guard: Option<varena::CaptureGuard>) {
        self.capturing.store(false, Ordering::Release);
        let rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        rt.abort_stream_capture();
        drop(rt);
        drop(cap_guard);
    }

    /// Replay a previously captured `CUgraphExec` slot on the compute stream under
    /// `enter_replay` so concurrent graph capture waits for replay to finish.
    pub(crate) fn launch_graph(&self, slot: usize) -> Result<()> {
        let _replay_guard = self
            .varena_device
            .enter_replay(self.compute_stream.as_u64())
            .map_err(map_varena_err)?;
        let rt = self.runtime.try_lock().map_err(|_| {
            Error::Schedule("cannot launch CUDA graph while capture holds runtime lock".into())
        })?;
        rt.launch_block_graph(slot)?;
        self.graph_slots.lock().unwrap_or_else(|e| e.into_inner()).touch(slot);
        Ok(())
    }
}

// ============================================================================
// ProcessGroup (Transparent 1x..8x Ulysses Sequence Parallelism)
// ============================================================================

#[cfg(feature = "cuda")]
type UlyssesWorkspaceKey = (usize, usize, usize, usize, usize);
#[cfg(feature = "cuda")]
type RankWorkspaceCache = Vec<(UlyssesWorkspaceKey, UlyssesRankWorkspace)>;
/// Maximum number of Ulysses `(seq_q, seq_kv, num_heads, head_dim, elem_bytes)` workspaces kept
/// resident per rank (LRU-evicted) during active multi-GPU requests.
#[cfg(feature = "cuda")]
const MAX_CACHED_ULYSSES_WORKSPACES: usize = 8;

/// Upper bound (`64 MiB`) on per-chunk persistent device & pinned-host staging buffers reused by
/// [`ProcessGroup`] P2P / ragged host-byte transfers (`cr-469`). Bounds peak VRAM and host RAM
/// while eliminating per-chunk `varena` VMM `cuMemCreate`/`cuMemUnmap` thrashing.
#[cfg(any(feature = "cuda", test))]
pub const HOST_TRANSFER_SCRATCH_CAP_BYTES: usize = 64 * 1024 * 1024;

/// Threshold above which [`HostTransferScratch`] rounds its reusable buffer up to
/// [`HOST_TRANSFER_SCRATCH_CAP_BYTES`] when device VRAM headroom allows, avoiding repeated
/// realloc/trim cycles across slightly varying multi-MiB chunks (e.g. 59 MiB -> 62 MiB).
#[cfg(feature = "cuda")]
const HOST_TRANSFER_SCRATCH_PREALLOC_THRESHOLD: usize = 4 * 1024 * 1024;

/// Minimum cap-aware free VRAM required (`4 GiB`) before rounding a `> 4 MiB` host-transfer
/// scratch allocation up to `64 MiB` (keeps `--gpu-memory-limit 6GiB` tight without eager
/// pre-allocation).
#[cfg(feature = "cuda")]
const HOST_TRANSFER_SCRATCH_PREALLOC_MIN_FREE: u64 = 4 * 1024 * 1024 * 1024;

/// RAII guard ensuring `compute_stream` completes before returning or unwinding after an async
/// H2D upload from a [`PinnedHostBuf`] (`cr-469`), preventing GPU DMA use-after-free on cancel
/// or peer-fault error paths.
#[cfg(feature = "cuda")]
struct StreamSyncOnDrop<'a> {
    driver: &'a CudaDriver,
    stream: StreamHandle,
    armed: bool,
}

#[cfg(feature = "cuda")]
impl<'a> StreamSyncOnDrop<'a> {
    #[inline]
    fn arm(driver: &'a CudaDriver, stream: StreamHandle) -> Self {
        Self {
            driver,
            stream,
            armed: true,
        }
    }

    #[inline]
    fn sync_now(mut self) -> Result<()> {
        self.armed = false;
        self.driver.synchronize_stream(self.stream)
    }
}

#[cfg(feature = "cuda")]
impl Drop for StreamSyncOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.driver.synchronize_stream(self.stream);
        }
    }
}

/// Reusable per-rank device + page-locked host staging buffers for [`ProcessGroup`] P2P and
/// ragged host-byte transfers (`cr-469`).
#[cfg(feature = "cuda")]
#[derive(Default)]
struct HostTransferScratch {
    device_buf: Option<DeviceBuf>,
    pinned_buf: Option<PinnedHostBuf>,
}

#[cfg(feature = "cuda")]
impl HostTransferScratch {
    #[inline]
    fn device_bytes(&self) -> usize {
        self.device_buf.as_ref().map_or(0, DeviceBuf::bytes)
    }

    fn clear(&mut self) {
        self.device_buf = None;
        self.pinned_buf = None;
    }

    fn ensure(
        &mut self,
        cuda: &CudaEngineInner,
        comm_stream: StreamHandle,
        need_bytes: usize,
    ) -> Result<()> {
        debug_assert!(need_bytes > 0 && need_bytes <= HOST_TRANSFER_SCRATCH_CAP_BYTES);
        // Use cap-aware `varena::device_free_bytes` so `--gpu-memory-limit 6GiB` never eagerly
        // pre-allocates 64 MiB + 64 MiB staging on a >4 MiB transfer.
        let free_vram = varena::device_free_bytes(cuda.device).unwrap_or(0);
        let target_bytes = if need_bytes > HOST_TRANSFER_SCRATCH_PREALLOC_THRESHOLD
            && free_vram >= HOST_TRANSFER_SCRATCH_PREALLOC_MIN_FREE
        {
            HOST_TRANSFER_SCRATCH_CAP_BYTES
        } else {
            need_bytes.max(256)
        };
        if self
            .device_buf
            .as_ref()
            .is_none_or(|b| b.bytes() < need_bytes)
        {
            self.device_buf = None;
            let buf = DeviceBuf::alloc_on_stream(
                Arc::clone(&cuda.driver),
                cuda.device,
                target_bytes,
                cuda.compute_stream,
            )?;
            buf.record_stream(comm_stream)?;
            self.device_buf = Some(buf);
        }
        if self
            .pinned_buf
            .as_ref()
            .is_none_or(|b| b.len() < need_bytes)
        {
            if self.pinned_buf.is_some() {
                let _ = cuda.driver.synchronize_stream(cuda.compute_stream);
                self.pinned_buf = None;
            }
            let budget = varena::global_pinned_host_budget();
            if let Ok(Some(pinned)) = PinnedHostBuf::try_alloc_zeroed_budgeted(
                Arc::clone(&cuda.driver),
                target_bytes,
                budget,
            ) {
                self.pinned_buf = Some(pinned);
            }
        }
        Ok(())
    }
}

/// One dedicated normal-priority CUDA stream per rank shared across ALL `UlyssesRankWorkspace`
/// instances and collective gather calls on this clique's `ncclComm_t`, so NCCL never sees
/// unsynchronized cross-stream collectives on the same communicator.
#[cfg(feature = "cuda")]
struct RankCommStream {
    stream: OwnedStream,
    inputs_ready: SyncEvent,
    all_done: SyncEvent,
}

/// Per-rank CUDA resources protected by a single mutex to prevent lock-order inversions and
/// guarantee that `workspaces` and `host_transfer_scratch` never outlive `comm_stream`, and none
/// of them outlive `engine`.
///
/// Field declaration order enforces safe drop order:
/// 1. `workspaces` drops FIRST (freeing `DeviceBuf`s while `comm_stream` and `engine` live).
/// 2. `host_transfer_scratch` drops SECOND (freeing staging `DeviceBuf` + `PinnedHostBuf`).
/// 3. `comm_stream` drops THIRD (sealing/retiring/destroying the stream while `engine` lives).
/// 4. `engine` drops LAST (releasing the retained CUDA primary context).
#[cfg(feature = "cuda")]
#[derive(Default)]
struct RankState {
    workspaces: RankWorkspaceCache,
    host_transfer_scratch: HostTransferScratch,
    comm_stream: Option<RankCommStream>,
    engine: Option<Arc<Engine>>,
}

#[cfg(feature = "cuda")]
impl RankState {
    fn total_device_bytes(&self) -> usize {
        self.workspaces
            .iter()
            .map(|(_, ws)| ws.device_bytes())
            .fold(self.host_transfer_scratch.device_bytes(), usize::saturating_add)
    }

    fn clear_cuda_resources(&mut self) -> Option<(CuDevice, u64)> {
        let cuda_opt = self.engine.as_ref().and_then(|e| e.cuda_inner().ok());
        let _ctx = cuda_opt.and_then(|cuda| cuda.driver.push_context(cuda.context).ok());
        let had_bufs = !self.workspaces.is_empty() || self.host_transfer_scratch.device_bytes() > 0;
        // Always ensure any in-flight H2D/D2H DMA referencing `pinned_buf` on `compute_stream`
        // has completed before `PinnedHostBuf::drop` calls `cuMemFreeHost`.
        if self.host_transfer_scratch.pinned_buf.is_some()
            && let Some(cuda) = cuda_opt
        {
            let _ = cuda.driver.synchronize_stream(cuda.compute_stream);
        }
        self.workspaces.clear();
        self.host_transfer_scratch.clear();
        self.comm_stream = None;
        if had_bufs {
            cuda_opt.map(|cuda| (cuda.device, cuda.compute_stream.as_u64()))
        } else {
            None
        }
    }

    /// Non-blocking Rung 3 VRAM-only reclaim: frees ONLY stream-fenced `DeviceBuf`s (`workspaces`
    /// and `host_transfer_scratch.device_buf`) without touching `OwnedStream` (`comm_stream`) or
    /// calling `cuStreamSynchronize` / `cuMemFreeHost`.
    fn clear_idle_device_buffers_nonblocking(&mut self) -> usize {
        let cuda_opt = self.engine.as_ref().and_then(|e| e.cuda_inner().ok());
        let _ctx = cuda_opt.and_then(|cuda| cuda.driver.push_context(cuda.context).ok());
        let before = self.total_device_bytes();
        self.workspaces.clear();
        self.host_transfer_scratch.device_buf = None;
        before
    }
}

/// Per-rank Option B NCCL clique state owned by a [`ProcessGroup`] handle (`cl-1444`).
///
/// Field declaration order enforces exact safe Rust teardown when the FINAL `Arc<NcclCliqueState>`
/// drops:
/// 1. `reclaim_guard` drops FIRST — unregistering the `varena` WarmCache hook before teardown.
/// 2. `comm` drops SECOND — releasing this rank's [`NcclProcessRankComm`] while its
///    `UlyssesRankWorkspace` `DeviceBuf`s, `comm_stream`, and CUDA primary context are still live.
/// 3. `rank_state` drops THIRD in order: `workspaces` → `host_transfer_scratch` → `comm_stream` →
///    `engine`, with the retained CUDA primary context pushed onto the calling thread.
///
/// Lock ordering invariant: ALWAYS acquire `rank_state` BEFORE `reclaim_guard` (never reverse).
#[cfg(feature = "cuda")]
struct NcclCliqueState {
    reclaim_guard: Mutex<Option<WarmCacheReclaimGuard>>,
    comm: Option<Arc<NcclProcessRankComm>>,
    rank_state: Mutex<RankState>,
    workspace_bytes: AtomicUsize,
    active_invokes: AtomicUsize,
    poisoned: AtomicBool,
}

#[cfg(feature = "cuda")]
impl NcclCliqueState {
    #[inline]
    fn is_cancelled(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
            || self.comm.as_ref().is_none_or(|c| !c.is_live())
    }

    fn clear_workspaces_full(&self) {
        // Uniform lock ordering (`rank_state -> reclaim_guard`): detach the WarmCache hook while
        // holding `rank_state`, then drop the hook guard off-lock so concurrent
        // `bind_engine_and_hook_locked` cannot race a fresh hook onto a cleared clique.
        let mut rank = self.rank_state.lock().unwrap_or_else(|e| e.into_inner());
        let old_guard = self.reclaim_guard.lock().ok().and_then(|mut s| s.take());
        let trim_dev = rank.clear_cuda_resources();
        rank.engine = None;
        self.workspace_bytes.store(0, Ordering::Release);
        drop(rank);
        drop(old_guard);
        if let Some((dev, stream)) = trim_dev
            && let Some(mgr) = varena::GpuMemoryManager::get(dev)
        {
            let _ = mgr.trim_fast_on_stream(stream);
        }
    }

    fn reclaim_idle_device_buffers_rung3(&self) -> usize {
        if self.active_invokes.load(Ordering::Acquire) > 0 {
            return 0;
        }
        let Ok(mut rank) = self.rank_state.try_lock() else {
            return 0;
        };
        if self.active_invokes.load(Ordering::Acquire) > 0 {
            return 0;
        }
        let _ = rank.clear_idle_device_buffers_nonblocking();
        self.workspace_bytes
            .store(rank.total_device_bytes(), Ordering::Release);
        // DeviceBuf drops enqueue stream-fenced PersistentPool retirements; varena credits actual
        // slabs once their retirement fences complete without blocking in Rung 3.
        0
    }

    fn bind_engine_and_hook_locked(
        self: &Arc<Self>,
        engine: &Arc<Engine>,
        rank_state: &mut RankState,
    ) {
        let engine_changed = rank_state
            .engine
            .as_ref()
            .is_none_or(|prev| !Arc::ptr_eq(prev, engine));
        if !engine_changed {
            return;
        }
        if rank_state.engine.is_some() {
            let _ = rank_state.clear_cuda_resources();
            self.workspace_bytes.store(0, Ordering::Release);
        }
        rank_state.engine = Some(Arc::clone(engine));
        let weak = Arc::downgrade(self);
        let weak_reclaim = Arc::downgrade(self);
        let dev = engine.device_ordinal();
        let guard = engine.register_warm_cache_reclaim_hook(
            format!("gpu{dev}:nccl_process_group_workspaces"),
            move || {
                weak.upgrade().map_or(0, |c| {
                    if c.active_invokes.load(Ordering::Acquire) > 0 {
                        0
                    } else {
                        c.workspace_bytes.load(Ordering::Acquire)
                    }
                })
            },
            move |_target_bytes| {
                weak_reclaim
                    .upgrade()
                    .map_or(0, |c| c.reclaim_idle_device_buffers_rung3())
            },
        );
        let prev = self
            .reclaim_guard
            .lock()
            .ok()
            .and_then(|mut slot| slot.replace(guard));
        drop(prev);
    }
}

#[cfg(feature = "cuda")]
impl Drop for NcclCliqueState {
    fn drop(&mut self) {
        // 1. Unregister varena WarmCache hook FIRST before tearing down CUDA state.
        if let Ok(mut slot) = self.reclaim_guard.lock() {
            *slot = None;
        }
        // 2. Release this rank's NCCL communicator while all workspace buffers, stream &
        //    context remain live.
        drop(self.comm.take());
        // 3. Drop workspaces & host-transfer scratch BEFORE destroying `comm_stream`, and
        //    release `engine` LAST, with the retained CUDA primary context pushed onto thread.
        let mut rank = self.rank_state.lock().unwrap_or_else(|e| e.into_inner());
        let _ = rank.clear_cuda_resources();
        rank.engine = None;
        self.workspace_bytes.store(0, Ordering::Release);
    }
}

/// RAII lease marking a [`ProcessGroup`] as actively executing an invoke so its Rung 3 `varena`
/// `WarmCache` reclaim hook never tears down live Ulysses workspaces mid-invoke (`cr-469`).
pub struct ProcessGroupInvokeGuard {
    active_invokes: Arc<AtomicUsize>,
    #[cfg(feature = "cuda")]
    clique: Option<Arc<NcclCliqueState>>,
}

impl Drop for ProcessGroupInvokeGuard {
    fn drop(&mut self) {
        self.active_invokes.fetch_sub(1, Ordering::AcqRel);
        #[cfg(feature = "cuda")]
        if let Some(ref clique) = self.clique {
            clique.active_invokes.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Multi-GPU process group behind 1×–8× Ulysses sequence parallelism ([`crate::exec::ulysses`]).
pub struct ProcessGroup {
    world_size: usize,
    rank: usize,
    comm_generation: u64,
    ordered_physical_ranks: Vec<u32>,
    active_invokes: Arc<AtomicUsize>,
    #[cfg(feature = "cuda")]
    clique: Option<Arc<NcclCliqueState>>,
}

impl fmt::Debug for ProcessGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProcessGroup")
            .field("world_size", &self.world_size)
            .field("rank", &self.rank)
            .field("comm_generation", &self.comm_generation)
            .field("ordered_physical_ranks", &self.ordered_physical_ranks)
            .finish()
    }
}

impl ProcessGroup {
    /// Single-rank (1× GPU or CPU) no-op process group.
    pub fn single() -> Arc<Self> {
        Arc::new(Self {
            world_size: 1,
            rank: 0,
            comm_generation: 0,
            ordered_physical_ranks: vec![0],
            active_invokes: Arc::new(AtomicUsize::new(0)),
            #[cfg(feature = "cuda")]
            clique: None,
        })
    }

    /// Simulated multi-rank process group for offline CPU Ulysses sharding/planning tests.
    pub fn simulated_cpu(world_size: usize, rank: usize) -> Result<Arc<Self>> {
        let ranks = (0..world_size).map(|r| u32::try_from(r).map_err(|_| Error::Config("world_size overflows u32".into()))).collect::<Result<Vec<_>>>()?;
        Self::simulated_cpu_with_ranks(world_size, rank, 0, ranks)
    }

    /// Simulated multi-rank process group with explicit `comm_generation` and canonical `ordered_physical_ranks`.
    pub fn simulated_cpu_with_ranks(world_size: usize, rank: usize, comm_generation: u64, ordered_physical_ranks: Vec<u32>) -> Result<Arc<Self>> {
        if world_size == 0 || rank >= world_size {
            return Err(Error::Config(format!("invalid ProcessGroup rank={rank} for world_size={world_size}")));
        }
        if ordered_physical_ranks.len() != world_size {
            return Err(Error::Config(format!("ProcessGroup ordered_physical_ranks len {} != world_size {world_size}", ordered_physical_ranks.len())));
        }
        for (i, &r) in ordered_physical_ranks.iter().enumerate() {
            if ordered_physical_ranks[..i].contains(&r) {
                return Err(Error::Config(format!("ProcessGroup duplicate physical rank {r} in {ordered_physical_ranks:?}")));
            }
        }
        Ok(Arc::new(Self { world_size, rank, comm_generation, ordered_physical_ranks, active_invokes: Arc::new(AtomicUsize::new(0)), #[cfg(feature = "cuda")] clique: None }))
    }

    /// Live cross-process Option B NCCL process group backed by [`NcclProcessRankComm`] (`cl-1444`).
    #[cfg(feature = "cuda")]
    pub fn from_rank_comm(comm: Arc<NcclProcessRankComm>) -> Result<Arc<Self>> {
        let (world_size, rank) = (comm.world_size(), comm.rank());
        if world_size == 0 || rank >= world_size || comm.ordered_physical_ranks().len() != world_size {
            return Err(Error::Config(format!("invalid NcclProcessRankComm rank={rank}, world_size={world_size}, phys={:?}", comm.ordered_physical_ranks())));
        }
        if !comm.is_live() { return Err(Error::Cancelled); }
        let (comm_generation, ordered_physical_ranks) = (comm.comm_generation(), comm.ordered_physical_ranks().to_vec());
        let clique = Arc::new(NcclCliqueState {
            reclaim_guard: Mutex::new(None),
            comm: Some(comm),
            rank_state: Mutex::new(RankState::default()),
            workspace_bytes: AtomicUsize::new(0),
            active_invokes: AtomicUsize::new(0),
            poisoned: AtomicBool::new(false),
        });
        Ok(Arc::new(Self { world_size, rank, comm_generation, ordered_physical_ranks, active_invokes: Arc::new(AtomicUsize::new(0)), clique: Some(clique) }))
    }

    /// Acquire an RAII invoke lease pinning cached Ulysses workspaces against Rung 3 `varena`
    /// `WarmCache` reclamation while an invoke is actively executing on this [`ProcessGroup`].
    pub fn enter_invoke(&self) -> ProcessGroupInvokeGuard {
        self.active_invokes.fetch_add(1, Ordering::AcqRel);
        #[cfg(feature = "cuda")]
        let clique = self.clique.as_ref().map(|c| {
            c.active_invokes.fetch_add(1, Ordering::AcqRel);
            Arc::clone(c)
        });
        ProcessGroupInvokeGuard {
            active_invokes: Arc::clone(&self.active_invokes),
            #[cfg(feature = "cuda")]
            clique,
        }
    }

    /// Current active invoke lease count held against this [`ProcessGroup`].
    #[inline]
    pub fn active_invoke_count(&self) -> usize {
        self.active_invokes.load(Ordering::Acquire)
    }

    /// Current cached device bytes held by this rank's Ulysses workspaces & host-transfer scratch.
    pub fn workspace_bytes(&self) -> usize {
        #[cfg(feature = "cuda")]
        if let Some(ref clique) = self.clique {
            return clique.workspace_bytes.load(Ordering::Acquire);
        }
        0
    }

    /// Release all cached Ulysses All-to-All workspaces, host-transfer staging buffers, and
    /// retained `Engine` references for this rank so cached NCCL cliques never retain workspace
    /// VRAM or stale `Engine` instances on release, error, or VRAM pressure.
    pub fn clear_workspaces(&self) {
        #[cfg(feature = "cuda")]
        if let Some(ref clique) = self.clique {
            clique.clear_workspaces_full();
        }
    }

    /// Returns `true` once this clique has been poisoned/revoked or this rank's communicator has
    /// been aborted. Always `false` on single-GPU or CPU process groups.
    pub fn is_poisoned(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let Some(ref clique) = self.clique {
            if clique.poisoned.load(Ordering::Acquire) {
                return true;
            }
            if let Some(ref comm) = clique.comm {
                return !comm.is_live();
            }
        }
        false
    }

    /// Poison this clique and revoke this rank's [`NcclProcessRankComm`] (`ncclCommRevoke`) so
    /// in-flight collectives unblock cleanly without page faults / Xid errors.
    ///
    /// Safe to invoke from **any** thread (cancel watcher, failing rank, or shutdown path). Each
    /// rank thread must call [`Self::abort_own_rank`] on its own error/unwind path (or let final
    /// [`NcclProcessRankComm`] `Drop` destroy/abort once the rank exits). No-op on single-GPU or CPU.
    pub fn revoke_on_cancel(&self, #[allow(unused_variables)] timeout: Duration) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(ref clique) = self.clique {
            clique.poisoned.store(true, Ordering::Release);
            if let Some(ref comm) = clique.comm {
                comm.revoke();
            }
        }
        Ok(())
    }

    /// Abort **this rank's own** NCCL communicator (`ncclCommAbort`) if revocation marked it as
    /// revoked.
    ///
    /// Must only be called from the thread owning `self.rank` on its error/unwind path (after
    /// returning from any in-flight NCCL collective). Acquires the per-rank write lock so it can
    /// never race a live collective or double-abort. No-op if the communicator was not revoked,
    /// was already aborted, or on single-GPU / CPU process groups.
    pub fn abort_own_rank(&self) {
        #[cfg(feature = "cuda")]
        if let Some(ref clique) = self.clique
            && let Some(ref comm) = clique.comm
            && comm.is_revoked()
        {
            comm.abort();
        }
    }

    /// Validate that this process group has a live, non-poisoned Option B NCCL communicator and
    /// return both the clique state and this rank's borrowed communicator handle.
    #[cfg(feature = "cuda")]
    fn live_clique_and_comm(&self) -> Result<(&Arc<NcclCliqueState>, NcclRankComm<'_>)> {
        let clique = self.clique.as_ref().ok_or_else(|| {
            Error::Config(
                "ProcessGroup has world_size > 1 without an active NcclProcessRankComm communicator"
                    .into(),
            )
        })?;
        if clique.poisoned.load(Ordering::Acquire) {
            return Err(Error::Cancelled);
        }
        let comm = clique
            .comm
            .as_ref()
            .ok_or_else(|| Error::Config("NcclCliqueState communicator already closed".into()))?;
        if !comm.is_live() {
            return Err(Error::Cancelled);
        }
        if self.rank != comm.rank() {
            return Err(Error::Config(format!(
                "ProcessGroup rank {} != NcclProcessRankComm rank {}",
                self.rank,
                comm.rank()
            )));
        }
        let rank_comm = comm.as_rank_comm()?;
        Ok((clique, rank_comm))
    }

    /// Linked NCCL library version integer when backed by a live NCCL clique (`None` on single-GPU/CPU).
    pub fn nccl_version(&self) -> Option<i32> {
        #[cfg(feature = "cuda")]
        if let Some(ref clique) = self.clique {
            return clique.comm.as_ref().map(|c| c.version());
        }
        None
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Monotonic communicator generation (`0` for single-GPU/unversioned CPU).
    #[inline] pub fn comm_generation(&self) -> u64 { self.comm_generation }
    /// Canonical ordered physical GPU ordinals participating in this process group.
    #[inline] pub fn ordered_physical_ranks(&self) -> &[u32] { &self.ordered_physical_ranks }

    #[inline]
    pub fn is_distributed(&self) -> bool {
        self.world_size > 1
    }

    /// Build a validated [`UlyssesPlan`] for global sequence length `seq_len`, total attention
    /// heads `num_heads`, and `head_dim`.
    pub fn ulysses_plan(
        &self,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<UlyssesPlan> {
        UlyssesPlan::new(self.world_size, seq_len, num_heads, head_dim)
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn ensure_ulysses_workspace_locked(
        &self,
        clique: &Arc<NcclCliqueState>,
        engine: &Arc<Engine>,
        cuda: &CudaEngineInner,
        rt: &CudaBlockGraphRuntime,
        rank_state: &mut RankState,
        global_seq_q: usize,
        global_seq_kv: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<usize> {
        let key = (global_seq_q, global_seq_kv, num_heads, head_dim, 2usize);
        clique.bind_engine_and_hook_locked(engine, rank_state);
        if rank_state.comm_stream.is_none() {
            rank_state.comm_stream = Some(RankCommStream {
                stream: rt.create_non_blocking_stream()?,
                inputs_ready: rt.create_sync_event()?,
                all_done: rt.create_sync_event()?,
            });
        }
        let comm_stream_handle = rank_state.comm_stream.as_ref().expect("initialized above").stream.handle();
        if let Some(pos) = rank_state.workspaces.iter().position(|(k, _)| *k == key) {
            if pos + 1 < rank_state.workspaces.len() {
                let entry = rank_state.workspaces.remove(pos);
                rank_state.workspaces.push(entry);
            }
            return Ok(rank_state.workspaces.len() - 1);
        }
        if rank_state.workspaces.len() >= MAX_CACHED_ULYSSES_WORKSPACES {
            rank_state.workspaces.remove(0);
        }
        let cross_plan = UlyssesCrossPlan::new(self.world_size, global_seq_q, global_seq_kv, num_heads, head_dim)?;
        let ws = UlyssesRankWorkspace::new_cross_with_comm_stream(rt, cross_plan, self.rank, 2, Some(comm_stream_handle))?;
        cuda.driver.synchronize_stream(comm_stream_handle)?;
        ws.prepare_cudnn_sdpa_bf16(cuda.ops());
        rank_state.workspaces.push((key, ws));
        clique
            .workspace_bytes
            .store(rank_state.total_device_bytes(), Ordering::Release);
        Ok(rank_state.workspaces.len() - 1)
    }

    /// Pre-allocate and cache the NCCL All-to-All [`UlyssesRankWorkspace`] during `prepare()`
    /// so `strassen::exec::LiveExecBackend` allocates 0 device bytes after `Ready`.
    #[cfg(feature = "cuda")]
    pub(crate) fn prepare_ulysses_workspace(
        &self,
        engine: &Arc<Engine>,
        global_seq_q: usize,
        global_seq_kv: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        if !self.is_distributed() {
            return Ok(());
        }
        let cuda = engine.cuda_inner()?;
        let _ctx_guard = cuda.driver.push_context(cuda.context)?;
        let _protect = cuda.varena_owner.protect_reclaim();
        let (clique, _comm) = self.live_clique_and_comm()?;
        let rt = cuda.runtime.try_lock().map_err(|_| {
            Error::Schedule("cannot prepare Ulysses NCCL workspace while CUDA graph capture holds runtime lock".into())
        })?;
        let mut rank_state = clique.rank_state.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.ensure_ulysses_workspace_locked(clique, engine, cuda, &rt, &mut rank_state, global_seq_q, global_seq_kv, num_heads, head_dim)?;
        Ok(())
    }

    /// Execute transparent 1×–8× equal or unequal-length (`seq_q != seq_kv`) Ulysses attention on
    /// CUDA with a caller-supplied per-head local SDPA callback (`BlockSparseInt8Mma`,
    /// `BlockSparseInt8Fp8Wgmma`, `BlockSparseFp8Tcgen05`, `Int8Mma`, `Int8Fp8Wgmma`, `Fp8Tcgen05`,
    /// `Cudnn`, `FlashAttention`, `Fp16Accum`), automatically
    /// activating `>= 4`-stage head-group pipelining when the exchange is bandwidth-bound.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ulysses_cross_sdpa_with_local<F>(
        &self,
        engine: &Arc<Engine>,
        q_seq_va: CuDevicePtr,
        k_seq_va: CuDevicePtr,
        v_seq_va: CuDevicePtr,
        o_seq_va: CuDevicePtr,
        global_seq_q: usize,
        global_seq_kv: usize,
        num_heads: usize,
        head_dim: usize,
        local_sdpa: F,
    ) -> Result<()>
    where
        F: FnMut(CuDevicePtr, CuDevicePtr, CuDevicePtr, CuDevicePtr, usize) -> Result<()>,
    {
        let cuda = engine.cuda_inner()?;
        let _ctx_guard = cuda.driver.push_context(cuda.context)?;
        let (clique, comm) = self.live_clique_and_comm()?;
        let rt = cuda.runtime.try_lock().map_err(|_| {
            Error::Schedule(
                "cannot execute Ulysses NCCL All-to-All while CUDA graph capture holds runtime lock"
                    .into(),
            )
        })?;
        let mut rank_state = clique.rank_state.lock().unwrap_or_else(|e| e.into_inner());
        let ws_idx = self.ensure_ulysses_workspace_locked(
            clique, engine, cuda, &rt, &mut rank_state, global_seq_q, global_seq_kv, num_heads, head_dim,
        )?;
        let (_, ref ws) = rank_state.workspaces[ws_idx];
        let t0 = (self.rank == 0).then(std::time::Instant::now);
        let res = ws.ulysses_execute_with_local_sdpa_with_ops(
            &rt,
            Some(&comm),
            Some(cuda.ops()),
            q_seq_va,
            k_seq_va,
            v_seq_va,
            o_seq_va,
            local_sdpa,
        );
        if let Some(t0) = t0 {
            crate::telemetry::record_ulysses_exchange_us(t0.elapsed().as_micros() as u64);
        }
        res
    }

    /// Run `f(comm_stream)` on this rank's single clique-wide NCCL stream, strictly ordered with
    /// `compute_stream` via `inputs_ready` / `all_done` sync events.
    #[cfg(feature = "cuda")]
    fn run_on_rank_comm_stream<F>(
        &self,
        clique: &Arc<NcclCliqueState>,
        engine: &Arc<Engine>,
        cuda: &CudaEngineInner,
        f: F,
    ) -> Result<()>
    where
        F: FnOnce(StreamHandle) -> Result<()>,
    {
        let mut rank_state = clique
            .rank_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        clique.bind_engine_and_hook_locked(engine, &mut rank_state);
        if rank_state.comm_stream.is_none() {
            let rt = cuda.runtime.try_lock().map_err(|_| {
                Error::Schedule(
                    "cannot initialize NCCL comm_stream while CUDA graph capture holds runtime lock"
                        .into(),
                )
            })?;
            rank_state.comm_stream = Some(RankCommStream {
                stream: rt.create_non_blocking_stream()?,
                inputs_ready: rt.create_sync_event()?,
                all_done: rt.create_sync_event()?,
            });
        }
        let rcs = rank_state.comm_stream.as_ref().expect("initialized above");
        let compute_stream = cuda.compute_stream();
        let comm_stream = rcs.stream.handle();
        rcs.inputs_ready.record(compute_stream)?;
        rcs.inputs_ready.wait_on(comm_stream)?;
        let res = f(comm_stream);
        let rec_res = rcs.all_done.record(comm_stream);
        let wait_res = rcs.all_done.wait_on(compute_stream);
        res?;
        rec_res?;
        wait_res
    }

    /// All-gather arbitrary uneven (including zero-byte) per-rank sequence shards across every
    /// rank on CUDA using grouped P2P `ncclSend`/`ncclRecv` + local D2D copy.
    #[cfg(feature = "cuda")]
    pub(crate) fn all_gather_bytes_ragged(
        &self,
        engine: &Arc<Engine>,
        send_va: Option<CuDevicePtr>,
        send_bytes: usize,
        rank_byte_counts: &[usize],
        recv_va: CuDevicePtr,
    ) -> Result<()> {
        if rank_byte_counts.len() != self.world_size {
            return Err(Error::Config(format!(
                "all_gather_bytes_ragged rank_byte_counts len ({}) != world_size ({})",
                rank_byte_counts.len(),
                self.world_size
            )));
        }
        if rank_byte_counts[self.rank] != send_bytes {
            return Err(Error::Config(format!(
                "all_gather_bytes_ragged rank {} send_bytes ({send_bytes}) != rank_byte_counts[{}] ({})",
                self.rank, self.rank, rank_byte_counts[self.rank]
            )));
        }
        let mut offsets = Vec::with_capacity(self.world_size);
        let mut cursor = 0usize;
        for &bytes in rank_byte_counts {
            offsets.push(cursor);
            cursor = cursor.checked_add(bytes).ok_or_else(|| {
                Error::Config("all_gather_bytes_ragged total byte overflow".into())
            })?;
        }
        if cursor == 0 {
            return Ok(());
        }
        let cuda = engine.cuda_inner()?;
        let _ctx_guard = cuda.driver.push_context(cuda.context)?;
        let (clique, comm) = self.live_clique_and_comm()?;

        if send_bytes > 0 {
            let src_base = send_va.ok_or_else(|| {
                Error::Config("all_gather_bytes_ragged missing send buffer".into())
            })?;
            cuda.dtod_async(recv_va + offsets[self.rank] as u64, src_base, send_bytes)?;
        }
        let any_p2p = send_bytes > 0
            || rank_byte_counts
                .iter()
                .enumerate()
                .any(|(peer, &b)| peer != self.rank && b > 0);
        if any_p2p {
            self.run_on_rank_comm_stream(clique, engine, cuda, |stream| {
                comm.group(|c| {
                    for (peer, &peer_bytes) in rank_byte_counts.iter().enumerate() {
                        if peer == self.rank {
                            continue;
                        }
                        if send_bytes > 0 {
                            let src_base = send_va.ok_or_else(|| {
                                Error::Config("all_gather_bytes_ragged missing send buffer".into())
                            })?;
                            c.send(src_base, send_bytes, NcclDataType::Uint8, peer, stream)?;
                        }
                        if peer_bytes > 0 {
                            c.recv(
                                recv_va + offsets[peer] as u64,
                                peer_bytes,
                                NcclDataType::Uint8,
                                peer,
                                stream,
                            )?;
                        }
                    }
                    Ok(())
                })
            })?;
        }
        Ok(())
    }

    /// Broadcast `byte_len` contiguous bytes in-place from `root` to every rank on CUDA via
    /// `ncclBroadcast` dispatched on this rank's clique-wide `comm_stream`.
    #[cfg(feature = "cuda")]
    pub(crate) fn broadcast_bytes(
        &self,
        engine: &Arc<Engine>,
        buf_va: CuDevicePtr,
        byte_len: usize,
        root: usize,
    ) -> Result<()> {
        if root >= self.world_size {
            return Err(Error::Config(format!(
                "broadcast_bytes root ({root}) >= world_size ({})",
                self.world_size
            )));
        }
        if byte_len == 0 || self.world_size == 1 {
            return Ok(());
        }
        let cuda = engine.cuda_inner()?;
        let _ctx_guard = cuda.driver.push_context(cuda.context)?;
        let (clique, comm) = self.live_clique_and_comm()?;
        self.run_on_rank_comm_stream(clique, engine, cuda, |stream| {
            comm.broadcast(buf_va, buf_va, byte_len, NcclDataType::Uint8, root, stream)
        })
    }

    /// Broadcast a variable-length host byte packet from `root` to all ranks via 2-phase NCCL
    /// broadcast (8-byte LE `u64` length -> `len`-byte payload over a temporary GPU scratch buffer).
    ///
    /// - Zero-cost clone when `world_size == 1`.
    /// - Returns [`Error::Unsupported`] when `world_size > 1` on non-CUDA builds or non-CUDA engines.
    pub fn broadcast_host_bytes(
        &self,
        engine: &Arc<Engine>,
        payload: Option<&[u8]>,
        root: usize,
    ) -> Result<Vec<u8>> {
        if root >= self.world_size {
            return Err(Error::Config(format!(
                "broadcast_host_bytes root ({root}) >= world_size ({})",
                self.world_size
            )));
        }
        let root_payload = if self.rank == root {
            Some(payload.ok_or_else(|| {
                Error::Config(format!(
                    "broadcast_host_bytes root rank {root} requires Some(payload)"
                ))
            })?)
        } else {
            None
        };
        if self.world_size == 1 {
            return Ok(root_payload.expect("validated above").to_vec());
        }
        #[cfg(feature = "cuda")]
        {
            let Ok(cuda) = engine.cuda_inner() else {
                return Err(Error::Unsupported(
                    "ProcessGroup::broadcast_host_bytes with world_size > 1 requires a CUDA Engine"
                        .into(),
                ));
            };
            let _ctx_guard = cuda.driver.push_context(cuda.context)?;
            let _protect = cuda.varena_owner.protect_reclaim();
            // Phase 1: 8-byte LE payload byte length.
            let len_buf = DeviceBuf::alloc_on_stream(
                Arc::clone(&cuda.driver),
                cuda.device,
                256,
                cuda.compute_stream,
            )?;
            if let Some(src) = root_payload {
                len_buf.upload_sync(&(src.len() as u64).to_le_bytes(), cuda.compute_stream)?;
            }
            self.broadcast_bytes(engine, len_buf.ptr(), 8, root)?;
            let payload_len = if let Some(src) = root_payload {
                cuda.driver.synchronize_stream(cuda.compute_stream)?;
                src.len()
            } else {
                let mut hdr = [0u8; 8];
                len_buf.download_sync(&mut hdr, cuda.compute_stream)?;
                usize::try_from(u64::from_le_bytes(hdr)).map_err(|_| {
                    Error::Config("broadcast_host_bytes payload length overflows usize".into())
                })?
            };
            drop(len_buf);
            if payload_len == 0 {
                return Ok(Vec::new());
            }
            // Phase 2: `payload_len`-byte body.
            let body_buf = DeviceBuf::alloc_on_stream(
                Arc::clone(&cuda.driver),
                cuda.device,
                payload_len.max(256),
                cuda.compute_stream,
            )?;
            if let Some(src) = root_payload {
                body_buf.upload_sync(src, cuda.compute_stream)?;
            }
            self.broadcast_bytes(engine, body_buf.ptr(), payload_len, root)?;
            if let Some(src) = root_payload {
                cuda.driver.synchronize_stream(cuda.compute_stream)?;
                Ok(src.to_vec())
            } else {
                let mut out = vec![0u8; payload_len];
                body_buf.download_sync(&mut out, cuda.compute_stream)?;
                Ok(out)
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (engine, root_payload);
            Err(Error::Unsupported(format!(
                "ProcessGroup::broadcast_host_bytes with world_size={} requires --features cuda",
                self.world_size
            )))
        }
    }

    /// Send `data` directly to `dst_rank` over point-to-point `ncclSend` (`cr-469`), chunking
    /// transparently at `<= 64 MiB` through this rank's reusable device + pinned-host staging
    /// scratch (zero per-chunk `varena` VMM alloc/trim thrashing, zero non-participating rank sync).
    pub fn p2p_send_host_bytes(
        &self,
        engine: &Arc<Engine>,
        dst_rank: usize,
        data: &[u8],
    ) -> Result<()> {
        if dst_rank >= self.world_size || dst_rank == self.rank {
            return Err(Error::Config(format!(
                "p2p_send_host_bytes invalid dst_rank={dst_rank} for rank={}/world_size={}",
                self.rank, self.world_size
            )));
        }
        if data.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        {
            let Ok(cuda) = engine.cuda_inner() else {
                return Err(Error::Unsupported(format!(
                    "ProcessGroup::p2p_send_host_bytes with world_size={} requires a CUDA Engine",
                    self.world_size
                )));
            };
            let _ctx_guard = cuda.driver.push_context(cuda.context)?;
            let _protect = cuda.varena_owner.protect_reclaim();
            let (clique, comm) = self.live_clique_and_comm()?;
            let compute_stream = cuda.compute_stream();

            let mut off = 0usize;
            while off < data.len() {
                if clique.is_cancelled() {
                    return Err(Error::Cancelled);
                }
                let chunk_len = (data.len() - off).min(HOST_TRANSFER_SCRATCH_CAP_BYTES);
                let chunk = &data[off..off + chunk_len];
                let mut rank_state = clique
                    .rank_state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                clique.bind_engine_and_hook_locked(engine, &mut rank_state);
                if rank_state.comm_stream.is_none() {
                    let rt = cuda.runtime.try_lock().map_err(|_| {
                        Error::Schedule(
                            "cannot initialize NCCL comm_stream while CUDA graph capture holds runtime lock"
                                .into(),
                        )
                    })?;
                    rank_state.comm_stream = Some(RankCommStream {
                        stream: rt.create_non_blocking_stream()?,
                        inputs_ready: rt.create_sync_event()?,
                        all_done: rt.create_sync_event()?,
                    });
                }
                let comm_stream = rank_state
                    .comm_stream
                    .as_ref()
                    .expect("initialized above")
                    .stream
                    .handle();
                rank_state
                    .host_transfer_scratch
                    .ensure(cuda, comm_stream, chunk_len)?;
                clique
                    .workspace_bytes
                    .store(rank_state.total_device_bytes(), Ordering::Release);
                let (dev_va, pinned_sync) = {
                    let scratch = &mut rank_state.host_transfer_scratch;
                    let dev_buf = scratch.device_buf.as_ref().expect("ensured above");
                    let guard = if let Some(pinned) = scratch.pinned_buf.as_mut() {
                        pinned.as_mut_slice()[..chunk_len].copy_from_slice(chunk);
                        dev_buf.upload_at_from_pinned_async(
                            0,
                            pinned,
                            0,
                            chunk_len,
                            compute_stream,
                        )?;
                        Some(StreamSyncOnDrop::arm(&cuda.driver, compute_stream))
                    } else {
                        dev_buf.upload_sync(chunk, compute_stream)?;
                        None
                    };
                    (dev_buf.ptr(), guard)
                };
                let rcs = rank_state.comm_stream.as_ref().expect("initialized above");
                rcs.inputs_ready.record(compute_stream)?;
                rcs.inputs_ready.wait_on(comm_stream)?;
                let send_res = comm.group(|c| {
                    c.send(dev_va, chunk_len, NcclDataType::Uint8, dst_rank, comm_stream)
                });
                let rec_res = rcs.all_done.record(comm_stream);
                let wait_res = rcs.all_done.wait_on(compute_stream);
                send_res?;
                rec_res?;
                wait_res?;
                if let Some(guard) = pinned_sync {
                    guard.sync_now()?;
                } else {
                    cuda.driver.synchronize_stream(compute_stream)?;
                }
                off += chunk_len;
            }
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = engine;
            Err(Error::Unsupported(format!(
                "ProcessGroup::p2p_send_host_bytes with world_size={} requires --features cuda",
                self.world_size
            )))
        }
    }

    /// Receive `byte_len` bytes directly from `src_rank` over point-to-point `ncclRecv`
    /// (`cr-469`), chunking transparently at `<= 64 MiB` through this rank's reusable device +
    /// pinned-host staging scratch (zero per-chunk `varena` VMM alloc/trim thrashing).
    pub fn p2p_recv_host_bytes(
        &self,
        engine: &Arc<Engine>,
        src_rank: usize,
        byte_len: usize,
    ) -> Result<Vec<u8>> {
        if src_rank >= self.world_size || src_rank == self.rank {
            return Err(Error::Config(format!(
                "p2p_recv_host_bytes invalid src_rank={src_rank} for rank={}/world_size={}",
                self.rank, self.world_size
            )));
        }
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        #[cfg(feature = "cuda")]
        {
            let Ok(cuda) = engine.cuda_inner() else {
                return Err(Error::Unsupported(format!(
                    "ProcessGroup::p2p_recv_host_bytes with world_size={} requires a CUDA Engine",
                    self.world_size
                )));
            };
            let _ctx_guard = cuda.driver.push_context(cuda.context)?;
            let _protect = cuda.varena_owner.protect_reclaim();
            let (clique, comm) = self.live_clique_and_comm()?;
            let compute_stream = cuda.compute_stream();

            let mut out = Vec::with_capacity(byte_len);
            let mut recvd = 0usize;
            while recvd < byte_len {
                if clique.is_cancelled() {
                    return Err(Error::Cancelled);
                }
                let chunk_len = (byte_len - recvd).min(HOST_TRANSFER_SCRATCH_CAP_BYTES);
                let mut rank_state = clique
                    .rank_state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                clique.bind_engine_and_hook_locked(engine, &mut rank_state);
                if rank_state.comm_stream.is_none() {
                    let rt = cuda.runtime.try_lock().map_err(|_| {
                        Error::Schedule(
                            "cannot initialize NCCL comm_stream while CUDA graph capture holds runtime lock"
                                .into(),
                        )
                    })?;
                    rank_state.comm_stream = Some(RankCommStream {
                        stream: rt.create_non_blocking_stream()?,
                        inputs_ready: rt.create_sync_event()?,
                        all_done: rt.create_sync_event()?,
                    });
                }
                let comm_stream = rank_state
                    .comm_stream
                    .as_ref()
                    .expect("initialized above")
                    .stream
                    .handle();
                rank_state
                    .host_transfer_scratch
                    .ensure(cuda, comm_stream, chunk_len)?;
                clique
                    .workspace_bytes
                    .store(rank_state.total_device_bytes(), Ordering::Release);
                let dev_va = rank_state
                    .host_transfer_scratch
                    .device_buf
                    .as_ref()
                    .expect("ensured above")
                    .ptr();
                {
                    let rcs = rank_state.comm_stream.as_ref().expect("initialized above");
                    rcs.inputs_ready.record(compute_stream)?;
                    rcs.inputs_ready.wait_on(comm_stream)?;
                    let recv_res = comm.group(|c| {
                        c.recv(dev_va, chunk_len, NcclDataType::Uint8, src_rank, comm_stream)
                    });
                    let rec_res = rcs.all_done.record(comm_stream);
                    let wait_res = rcs.all_done.wait_on(compute_stream);
                    recv_res?;
                    rec_res?;
                    wait_res?;
                }
                let scratch = &mut rank_state.host_transfer_scratch;
                let dev_buf = scratch.device_buf.as_ref().expect("ensured above");
                if let Some(pinned) = scratch.pinned_buf.as_mut() {
                    dev_buf.download_at_to_pinned_sync(0, pinned, chunk_len, compute_stream)?;
                    out.extend_from_slice(&pinned.as_slice()[..chunk_len]);
                } else {
                    let start = out.len();
                    out.resize(start + chunk_len, 0);
                    dev_buf.download_sync(&mut out[start..start + chunk_len], compute_stream)?;
                }
                recvd += chunk_len;
            }
            Ok(out)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = engine;
            Err(Error::Unsupported(format!(
                "ProcessGroup::p2p_recv_host_bytes with world_size={} requires --features cuda",
                self.world_size
            )))
        }
    }

    /// Gather uneven (possibly zero-length) host byte shards from every rank onto `root` via
    /// grouped P2P `ncclSend`/`ncclRecv` backed by reusable device + pinned-host staging scratch,
    /// returning `Ok(Some(concatenated))` on `root` and `Ok(None)` on follower ranks. Zero-cost
    /// clone when `world_size == 1`.
    pub fn gather_host_bytes_ragged(
        &self,
        engine: &Arc<Engine>,
        local_bytes: &[u8],
        rank_byte_counts: &[usize],
        root: usize,
    ) -> Result<Option<Vec<u8>>> {
        if rank_byte_counts.len() != self.world_size {
            return Err(Error::Config(format!(
                "gather_host_bytes_ragged rank_byte_counts len ({}) != world_size ({})",
                rank_byte_counts.len(),
                self.world_size
            )));
        }
        if root >= self.world_size {
            return Err(Error::Config(format!(
                "gather_host_bytes_ragged root ({root}) >= world_size ({})",
                self.world_size
            )));
        }
        if rank_byte_counts[self.rank] != local_bytes.len() {
            return Err(Error::Config(format!(
                "gather_host_bytes_ragged rank {} local_bytes ({}) != rank_byte_counts[{}] ({})",
                self.rank,
                local_bytes.len(),
                self.rank,
                rank_byte_counts[self.rank]
            )));
        }
        if self.world_size == 1 {
            return Ok(Some(local_bytes.to_vec()));
        }
        #[cfg(feature = "cuda")]
        {
            let Ok(cuda) = engine.cuda_inner() else {
                return Err(Error::Unsupported(
                    "ProcessGroup::gather_host_bytes_ragged with world_size > 1 requires a CUDA Engine"
                        .into(),
                ));
            };
            let _ctx_guard = cuda.driver.push_context(cuda.context)?;
            let _protect = cuda.varena_owner.protect_reclaim();
            let total_bytes: usize = rank_byte_counts
                .iter()
                .try_fold(0usize, |acc, &b| acc.checked_add(b))
                .ok_or_else(|| Error::Config("gather_host_bytes_ragged total byte overflow".into()))?;
            if total_bytes == 0 {
                return Ok((self.rank == root).then(Vec::new));
            }
            let (clique, comm) = self.live_clique_and_comm()?;
            let compute_stream = cuda.compute_stream();

            if self.rank == root {
                let remote_bytes = total_bytes.saturating_sub(local_bytes.len());
                if remote_bytes == 0 {
                    return Ok(Some(local_bytes.to_vec()));
                }
                let mut remote_offsets = vec![0usize; self.world_size];
                let mut cursor = 0usize;
                for (peer, &bytes) in rank_byte_counts.iter().enumerate() {
                    if peer != root {
                        remote_offsets[peer] = cursor;
                        cursor += bytes;
                    }
                }
                let mut rank_state = clique
                    .rank_state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                clique.bind_engine_and_hook_locked(engine, &mut rank_state);
                if rank_state.comm_stream.is_none() {
                    let rt = cuda.runtime.try_lock().map_err(|_| {
                        Error::Schedule(
                            "cannot initialize NCCL comm_stream while CUDA graph capture holds runtime lock"
                                .into(),
                        )
                    })?;
                    rank_state.comm_stream = Some(RankCommStream {
                        stream: rt.create_non_blocking_stream()?,
                        inputs_ready: rt.create_sync_event()?,
                        all_done: rt.create_sync_event()?,
                    });
                }
                let comm_stream = rank_state
                    .comm_stream
                    .as_ref()
                    .expect("initialized above")
                    .stream
                    .handle();
                let transient_recv = if remote_bytes <= HOST_TRANSFER_SCRATCH_CAP_BYTES {
                    rank_state
                        .host_transfer_scratch
                        .ensure(cuda, comm_stream, remote_bytes)?;
                    clique
                        .workspace_bytes
                        .store(rank_state.total_device_bytes(), Ordering::Release);
                    None
                } else {
                    let buf = DeviceBuf::alloc_on_stream(
                        Arc::clone(&cuda.driver),
                        cuda.device,
                        remote_bytes.max(256),
                        compute_stream,
                    )?;
                    buf.record_stream(comm_stream)?;
                    Some(buf)
                };
                let dst_base = transient_recv
                    .as_ref()
                    .or(rank_state.host_transfer_scratch.device_buf.as_ref())
                    .expect("recv buffer allocated")
                    .ptr();
                {
                    let rcs = rank_state.comm_stream.as_ref().expect("initialized above");
                    rcs.inputs_ready.record(compute_stream)?;
                    rcs.inputs_ready.wait_on(comm_stream)?;
                    let recv_res = comm.group(|c| {
                        for (peer, &bytes) in rank_byte_counts.iter().enumerate() {
                            if peer == root || bytes == 0 {
                                continue;
                            }
                            c.recv(
                                dst_base + remote_offsets[peer] as u64,
                                bytes,
                                NcclDataType::Uint8,
                                peer,
                                comm_stream,
                            )?;
                        }
                        Ok(())
                    });
                    let rec_res = rcs.all_done.record(comm_stream);
                    let wait_res = rcs.all_done.wait_on(compute_stream);
                    recv_res?;
                    rec_res?;
                    wait_res?;
                }
                let mut out = Vec::with_capacity(total_bytes);
                let scratch = &mut rank_state.host_transfer_scratch;
                if transient_recv.is_none()
                    && let Some(pinned) = scratch.pinned_buf.as_mut()
                {
                    let dev_buf = scratch.device_buf.as_ref().expect("ensured above");
                    dev_buf.download_at_to_pinned_sync(0, pinned, remote_bytes, compute_stream)?;
                    let remote_slice = &pinned.as_slice()[..remote_bytes];
                    for (peer, &bytes) in rank_byte_counts.iter().enumerate() {
                        if peer == root {
                            out.extend_from_slice(local_bytes);
                        } else if bytes > 0 {
                            let lo = remote_offsets[peer];
                            out.extend_from_slice(&remote_slice[lo..lo + bytes]);
                        }
                    }
                } else {
                    let dev_buf = transient_recv
                        .as_ref()
                        .or(scratch.device_buf.as_ref())
                        .expect("recv buffer allocated");
                    let mut remote_host = vec![0u8; remote_bytes];
                    dev_buf.download_sync(&mut remote_host, compute_stream)?;
                    for (peer, &bytes) in rank_byte_counts.iter().enumerate() {
                        if peer == root {
                            out.extend_from_slice(local_bytes);
                        } else if bytes > 0 {
                            let lo = remote_offsets[peer];
                            out.extend_from_slice(&remote_host[lo..lo + bytes]);
                        }
                    }
                }
                Ok(Some(out))
            } else if local_bytes.is_empty() {
                Ok(None)
            } else {
                let mut rank_state = clique
                    .rank_state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                clique.bind_engine_and_hook_locked(engine, &mut rank_state);
                if rank_state.comm_stream.is_none() {
                    let rt = cuda.runtime.try_lock().map_err(|_| {
                        Error::Schedule(
                            "cannot initialize NCCL comm_stream while CUDA graph capture holds runtime lock"
                                .into(),
                        )
                    })?;
                    rank_state.comm_stream = Some(RankCommStream {
                        stream: rt.create_non_blocking_stream()?,
                        inputs_ready: rt.create_sync_event()?,
                        all_done: rt.create_sync_event()?,
                    });
                }
                let comm_stream = rank_state
                    .comm_stream
                    .as_ref()
                    .expect("initialized above")
                    .stream
                    .handle();
                let transient_send = if local_bytes.len() <= HOST_TRANSFER_SCRATCH_CAP_BYTES {
                    rank_state
                        .host_transfer_scratch
                        .ensure(cuda, comm_stream, local_bytes.len())?;
                    clique
                        .workspace_bytes
                        .store(rank_state.total_device_bytes(), Ordering::Release);
                    None
                } else {
                    let buf = DeviceBuf::alloc_on_stream(
                        Arc::clone(&cuda.driver),
                        cuda.device,
                        local_bytes.len().max(256),
                        compute_stream,
                    )?;
                    buf.record_stream(comm_stream)?;
                    Some(buf)
                };
                let (src_base, pinned_sync) = if let Some(ref buf) = transient_send {
                    buf.upload_sync(local_bytes, compute_stream)?;
                    (buf.ptr(), None)
                } else {
                    let scratch = &mut rank_state.host_transfer_scratch;
                    let dev_buf = scratch.device_buf.as_ref().expect("ensured above");
                    let guard = if let Some(pinned) = scratch.pinned_buf.as_mut() {
                        pinned.as_mut_slice()[..local_bytes.len()].copy_from_slice(local_bytes);
                        dev_buf.upload_at_from_pinned_async(
                            0,
                            pinned,
                            0,
                            local_bytes.len(),
                            compute_stream,
                        )?;
                        Some(StreamSyncOnDrop::arm(&cuda.driver, compute_stream))
                    } else {
                        dev_buf.upload_sync(local_bytes, compute_stream)?;
                        None
                    };
                    (dev_buf.ptr(), guard)
                };
                {
                    let rcs = rank_state.comm_stream.as_ref().expect("initialized above");
                    rcs.inputs_ready.record(compute_stream)?;
                    rcs.inputs_ready.wait_on(comm_stream)?;
                    let send_res = comm.group(|c| {
                        c.send(
                            src_base,
                            local_bytes.len(),
                            NcclDataType::Uint8,
                            root,
                            comm_stream,
                        )
                    });
                    let rec_res = rcs.all_done.record(comm_stream);
                    let wait_res = rcs.all_done.wait_on(compute_stream);
                    send_res?;
                    rec_res?;
                    wait_res?;
                }
                if let Some(guard) = pinned_sync {
                    guard.sync_now()?;
                } else {
                    cuda.driver.synchronize_stream(compute_stream)?;
                }
                Ok(None)
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = engine;
            Err(Error::Unsupported(format!(
                "ProcessGroup::gather_host_bytes_ragged with world_size={} requires --features cuda",
                self.world_size
            )))
        }
    }

    /// Reference pure-Rust uneven ragged sequence gather (handles uneven row counts and zero-row
    /// ranks identically to the CUDA P2P `gather_bytes_ragged` implementation).
    pub fn gather_bytes_ragged_cpu(
        shards: &[&[u8]],
        row_counts: &[usize],
        row_bytes: usize,
    ) -> Result<Vec<u8>> {
        if shards.len() != row_counts.len() {
            return Err(Error::Config(format!(
                "gather_bytes_ragged_cpu shard count ({}) != row_counts len ({})",
                shards.len(),
                row_counts.len()
            )));
        }
        let total_rows: usize = row_counts
            .iter()
            .try_fold(0usize, |acc, &r| acc.checked_add(r))
            .ok_or_else(|| Error::Config("gather_bytes_ragged_cpu row count overflow".into()))?;
        let total_bytes = total_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::Config("gather_bytes_ragged_cpu byte size overflow".into()))?;
        let mut out = Vec::with_capacity(total_bytes);
        for (rank, (&shard, &rows)) in shards.iter().zip(row_counts.iter()).enumerate() {
            let expected = rows.checked_mul(row_bytes).ok_or_else(|| {
                Error::Config(format!(
                    "gather_bytes_ragged_cpu rank {rank} byte size overflow"
                ))
            })?;
            if shard.len() != expected {
                return Err(Error::Config(format!(
                    "gather_bytes_ragged_cpu rank {rank} len ({}) != expected ({expected})",
                    shard.len()
                )));
            }
            out.extend_from_slice(shard);
        }
        Ok(out)
    }
}

// ============================================================================
// CPU Byte / Dtype / Strided Access Helpers
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_engine_and_process_group_basics() {
        let engine = Engine::cpu(SmArch::Sm89);
        assert!(engine.is_cpu());
        assert!(!engine.is_cuda());
        assert!(!engine.is_metal());
        assert_eq!(engine.arch(), SmArch::Sm89);
        assert!(engine.sync_compute().is_ok());
        assert!(engine.sync_copy().is_ok());

        let pg1 = ProcessGroup::single();
        assert_eq!(pg1.world_size(), 1);
        assert_eq!(pg1.rank(), 0);
        assert!(!pg1.is_distributed());

        let pg4 = ProcessGroup::simulated_cpu(4, 2).unwrap();
        assert_eq!(pg4.world_size(), 4);
        assert_eq!(pg4.rank(), 2);
        assert!(pg4.is_distributed());
        let plan = pg4.ulysses_plan(128, 16, 64).unwrap();
        assert_eq!(plan.seq_count(2), 32);
        assert_eq!(plan.head_count(2), 4);
        assert!(ProcessGroup::simulated_cpu(4, 4).is_err());
        assert!(ProcessGroup::simulated_cpu(0, 0).is_err());

        let single = ProcessGroup::single();
        assert_eq!(single.world_size(), 1);
        assert_eq!(single.rank(), 0);
        assert_eq!(single.nccl_version(), None);
        assert!(single.revoke_on_cancel(Duration::from_millis(10)).is_ok());

        // Uneven & zero-row ragged gather across P in {2, 3, 4, 7, 8}
        let cases: &[&[usize]] = &[
            &[13, 12],
            &[659, 659, 658],
            &[0, 17, 17, 16],
            &[1, 0, 0, 0],
            &[0, 0, 0],
            &[5, 5, 5, 4, 4, 4, 4],
            &[0, 3, 3, 3, 3, 3, 2, 2],
        ];
        for &counts in cases {
            let row_bytes = 6usize;
            let total_rows: usize = counts.iter().sum();
            let expected: Vec<u8> = (0..total_rows * row_bytes)
                .map(|i| (i % 251) as u8)
                .collect();
            let mut shards: Vec<&[u8]> = Vec::with_capacity(counts.len());
            let mut off = 0usize;
            for &r in counts {
                let len = r * row_bytes;
                shards.push(&expected[off..off + len]);
                off += len;
            }
            let gathered =
                ProcessGroup::gather_bytes_ragged_cpu(&shards, counts, row_bytes).unwrap();
            assert_eq!(gathered, expected, "ragged gather mismatch for {counts:?}");
        }
        assert!(ProcessGroup::gather_bytes_ragged_cpu(&[&[1, 2]], &[1, 0], 2).is_err());
        assert!(ProcessGroup::gather_bytes_ragged_cpu(&[&[1]], &[1], 2).is_err());

        // EngineConfig::with_shared_gpu + with_zero_vram_on_free + process-wide default_shared_gpu
        let cfg = EngineConfig::new().with_shared_gpu(true);
        assert!(cfg.shared_gpu);
        assert!(!cfg.zero_vram_on_free);
        assert!(cfg.with_zero_vram_on_free(true).zero_vram_on_free);
        let cpu_eng = Engine::cpu(SmArch::Sm120);
        assert!(!cpu_eng.is_zero_vram_on_free());
        assert_eq!(cpu_eng.scrub_free_vram().unwrap(), varena::ScrubStats::default());
        assert!(!default_shared_gpu());
        set_default_shared_gpu(true);
        assert!(default_shared_gpu());
        set_default_shared_gpu(false);
        assert!(!default_shared_gpu());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn bounded_lru_graph_slot_table_recycles_discarded_and_evicts_lru_owners() {
        let owner = || Arc::new(());
        let resolve = |t: &mut GraphSlotTable, owner: &Arc<()>, ns: u16, block: usize, hard: &[usize], preferred: &[usize]| {
            t.resolve_with_evictions((ns, block, 0, 0, u64::from(ns)), &Arc::downgrade(owner), hard, preferred)
        };
        let mut table = GraphSlotTable::new(2);
        {
            let (o1, o2) = (owner(), owner());
            let (l1, e1) = resolve(&mut table, &o1, 10, 0, &[], &[]).unwrap();
            let (l2, e2) = resolve(&mut table, &o2, 11, 0, &[], &[]).unwrap();
            assert_eq!((l1.slot_idx, l2.slot_idx, e1.len(), e2.len(), table.active_slots(), table.free_slots()), (0, 1, 0, 0, 2, 0));
        }
        // Slots of dropped owners are reclaimed when the table is full.
        let (o3, o4, o5) = (owner(), owner(), owner());
        let (l3, evicted_dead) = resolve(&mut table, &o3, 12, 0, &[], &[]).unwrap();
        assert_eq!((evicted_dead, l3.slot_idx, table.dead_reclaimed(), table.active_slots(), table.free_slots()), (vec![0, 1], 0, 2, 1, 1));
        // A third live owner evicts the least recently used one and ends its lease.
        let (l4, _) = resolve(&mut table, &o4, 13, 0, &[], &[]).unwrap();
        table.touch(l4.slot_idx);
        let (l5, evicted_lru) = resolve(&mut table, &o5, 14, 0, &[], &[]).unwrap();
        assert_eq!((evicted_lru, l5.slot_idx, table.lru_evictions()), (vec![l3.slot_idx], l3.slot_idx, 1));
        assert!(!table.is_lease_live(l3) && table.is_lease_live(l4) && table.is_lease_live(l5));
        // The stale lease shares a slot with the live one and must not release it.
        assert!(table.release_leases(&[l3]).is_empty());
        assert!(table.is_lease_live(l5));
        assert_eq!((table.active_slots(), table.free_slots()), (2, 0));
        // Release frees the slot.
        assert_eq!(table.release_leases(&[l4]), vec![l4.slot_idx]);
        assert_eq!((table.is_lease_live(l4), table.active_slots(), table.free_slots()), (false, 1, 1));

        // `preferred` spares the caller's other slots while another owner has one, then falls back to LRU.
        let mut table = GraphSlotTable::new(2);
        let (a, b) = (owner(), owner());
        let (a0, _) = resolve(&mut table, &a, 20, 0, &[], &[]).unwrap();
        let (b0, _) = resolve(&mut table, &b, 21, 0, &[], &[]).unwrap();
        table.touch(b0.slot_idx);
        let (a1, evicted) = resolve(&mut table, &a, 20, 1, &[], &[a0.slot_idx]).unwrap();
        assert_eq!(evicted, vec![b0.slot_idx]);
        assert!(table.is_lease_live(a0) && table.is_lease_live(a1) && !table.is_lease_live(b0));
        let (a2, evicted) = resolve(&mut table, &a, 20, 2, &[], &[a0.slot_idx, a1.slot_idx]).unwrap();
        assert_eq!(evicted, vec![a0.slot_idx]);
        assert!(!table.is_lease_live(a0) && table.is_lease_live(a1) && table.is_lease_live(a2));
        // `hard` slots, an in-flight capture's own, are never evicted.
        assert!(resolve(&mut table, &a, 20, 3, &[a1.slot_idx, a2.slot_idx], &[]).is_err());
    }

    #[test]
    fn process_group_comm_generation_and_ordered_physical_ranks() {
        let single = ProcessGroup::single();
        assert_eq!((single.world_size(), single.rank(), single.comm_generation(), single.ordered_physical_ranks()), (1, 0, 0, &[0][..]));
        let sim = ProcessGroup::simulated_cpu(4, 2).unwrap();
        assert_eq!((sim.comm_generation(), sim.ordered_physical_ranks()), (0, &[0, 1, 2, 3][..]));

        let pg_a = ProcessGroup::simulated_cpu_with_ranks(4, 1, 41, vec![2, 3, 5, 7]).unwrap();
        assert_eq!((pg_a.comm_generation(), pg_a.ordered_physical_ranks()), (41, &[2, 3, 5, 7][..]));
        assert!(ProcessGroup::simulated_cpu_with_ranks(2, 0, 1, vec![0]).is_err());
        assert!(ProcessGroup::simulated_cpu_with_ranks(2, 0, 1, vec![3, 3]).is_err());
        assert!(ProcessGroup::simulated_cpu_with_ranks(2, 2, 1, vec![0, 1]).is_err());
        #[cfg(feature = "cuda")]
        {
            let _ctor: fn(Arc<NcclProcessRankComm>) -> Result<Arc<ProcessGroup>> = ProcessGroup::from_rank_comm;
        }
    }

    #[test]
    fn process_group_broadcast_host_bytes_single_rank_and_non_cuda_errors() {
        let engine = Engine::cpu(SmArch::Sm89);
        let single = ProcessGroup::single();
        assert_eq!(single.broadcast_host_bytes(&engine, Some(b"hello"), 0).unwrap(), b"hello");
        assert!(matches!(single.broadcast_host_bytes(&engine, None, 0), Err(Error::Config(_))));
        assert!(matches!(single.broadcast_host_bytes(&engine, Some(b"x"), 1), Err(Error::Config(_))));

        let sim = ProcessGroup::simulated_cpu(2, 0).unwrap();
        assert!(matches!(sim.broadcast_host_bytes(&engine, Some(b"hello"), 0), Err(Error::Unsupported(_))));
        let sim_f = ProcessGroup::simulated_cpu(2, 1).unwrap();
        assert!(matches!(sim_f.broadcast_host_bytes(&engine, None, 0), Err(Error::Unsupported(_))));
    }

    #[test]
    fn process_group_p2p_host_bytes_validates_ranks_zero_len_and_non_cuda() {
        let engine = Engine::cpu(SmArch::Sm90);
        let single = ProcessGroup::single();
        assert!(matches!(single.p2p_send_host_bytes(&engine, 0, b"hi"), Err(Error::Config(_))));
        assert!(matches!(single.p2p_recv_host_bytes(&engine, 0, 2), Err(Error::Config(_))));

        let r0 = ProcessGroup::simulated_cpu(8, 0).unwrap();
        let r3 = ProcessGroup::simulated_cpu(8, 3).unwrap();
        // Self-transfer and out-of-bounds peers fail loudly even for 0-byte transfers.
        assert!(matches!(r0.p2p_send_host_bytes(&engine, 0, &[]), Err(Error::Config(_))));
        assert!(matches!(r0.p2p_send_host_bytes(&engine, 8, &[]), Err(Error::Config(_))));
        assert!(matches!(r3.p2p_recv_host_bytes(&engine, 3, 0), Err(Error::Config(_))));
        assert!(matches!(r3.p2p_recv_host_bytes(&engine, 8, 0), Err(Error::Config(_))));
        // Valid peer 0-byte transfers are clean no-ops.
        assert!(r3.p2p_send_host_bytes(&engine, 0, &[]).is_ok());
        assert!(r0.p2p_recv_host_bytes(&engine, 3, 0).unwrap().is_empty());
        // Non-empty transfers refuse cleanly on non-CUDA engine.
        assert!(matches!(r3.p2p_send_host_bytes(&engine, 0, b"abcd"), Err(Error::Unsupported(_))));
        assert!(matches!(r0.p2p_recv_host_bytes(&engine, 3, 4), Err(Error::Unsupported(_))));
        assert_eq!(r0.workspace_bytes(), 0);

        // Invoke leases track nested active invokes and release cleanly on drop.
        assert_eq!(r0.active_invoke_count(), 0);
        {
            let _g1 = r0.enter_invoke();
            assert_eq!(r0.active_invoke_count(), 1);
            {
                let _g2 = r0.enter_invoke();
                assert_eq!(r0.active_invoke_count(), 2);
            }
            assert_eq!(r0.active_invoke_count(), 1);
        }
        assert_eq!(r0.active_invoke_count(), 0);
    }
}
