//! Safe execution engine & multi-GPU Ulysses [`ProcessGroup`] (`strassen::engine`).
//!
//! Encapsulates 100% of CUDA primary-context ownership, `cuBLASLt`, precompiled sidecar kernel
//! handles (`StrassenKernelOps` + `StrassenConvVaeOps`), `varena` VMM device/upload plumbing,
//! deterministic scratch slabs, and persistent device allocations behind a `#![forbid(unsafe_code)]`
//! API.
//!
//! On CPU-only builds (or whenever [`Engine::cpu`] is selected for offline testing), provides an
//! in-memory byte-slab execution backend so every `strassen::nn` module, scratch rewind invariant,
//! and numerical parity check runs deterministically without a GPU.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::dist::{UlyssesCrossPlan, UlyssesPlan};
use crate::kernels::{QuantLane, SmArch};
#[cfg(any(feature = "cuda", test))]
use crate::models::BlockGroupKind;
use crate::raw_weights::BlockRegionLayout;
use crate::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use crate::adapter::{
    LoraExecutionMode, LoraSet, QuantBakeSupport, QuantPolicy, canonicalize_module_key,
    choose_lora_execution_mode, f16_bits_to_f32, f32_to_f16_bits,
};
use crate::v1::ctx::DEFAULT_VRAM_BUDGET_BYTES;
use crate::shape::DimVec;
use crate::v1::tensor::{DType, PersistentBacking, StorageRef, Tensor};
use crate::v1::weights::WeightTensor;
use crate::{Error, Result};

#[cfg(feature = "cuda")]
use std::collections::{BTreeMap, HashSet};
#[cfg(feature = "cuda")]
use crate::cuda_ffi::varena_bridge::{
    VarenaUploadContext, commit_completed, map_varena_err, prefetch_region_on, release_pin_fenced,
    use_region_on,
};
#[cfg(feature = "cuda")]
use crate::cuda_ffi::{
    ContextHandle, CuDevice, CuDevicePtr, CublasLt, CudaBlockGraphRuntime, CudaDriver,
    CudaScratchSlab, DeviceBuf, LoraBakeDeltaArgs, OwnedStream, PinnedDtoHBatch, PinnedHostBuf,
    StagedF32Upload, StrassenConvVaeOps, StrassenKernelOps, StreamHandle, SyncEvent,
    VmmScratchSlab,
};
#[cfg(feature = "cuda")]
use crate::adapter::{QuantBakeGrid, QuantBakeRounding};
#[cfg(feature = "cuda")]
use crate::dist::gpu::UlyssesRankWorkspace;
#[cfg(feature = "cuda")]
use crate::nccl_ffi::{NcclDataType, NcclRankComm};
#[cfg(feature = "cuda")]
pub use crate::nccl_ffi::{NcclProcessRankComm, NcclUniqueId};
#[cfg(feature = "cuda")]
use crate::raw_weights::varena_bind::{ActiveRegionPin, BoundBlockRegion};
#[cfg(feature = "metal")]
use crate::metal_ffi::{MetalContext, map_metal_err};
#[cfg(feature = "metal")]
use varena::metal::{MetalBufferHandle, MetalBufferPool};

/// Default cuBLASLt workspace size (32 MiB — matches Ada/Hopper/Blackwell Tensor Core optimal tiles).
pub const DEFAULT_CUBLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;

/// Default maximum per-block/phase `CUgraphExec` slots managed by an [`Engine`].
pub const DEFAULT_MAX_GRAPH_SLOTS: usize = 1024;

/// Minimum virtual address reservation floor per stable-VA CUDA VMM scratch slab (16 GiB).
///
/// Virtual address reservations via `cuMemAddressReserve` cost 0 bytes of physical VRAM;
/// physical pages are mapped on demand in VMM granularity chunks (typically 2 MiB) and unmapped
/// on `Map(Level::Ram)` while preserving the exact base virtual address. Live CUDA engines size
/// their reservation via [`vmm_scratch_reserve_bytes`] (`max(16 GiB, total_gpu_vram)` rounded up
/// to VMM granularity) so 24–192 GiB GPUs never hit a 16 GiB fallback cliff.
pub const DEFAULT_VMM_SCRATCH_RESERVE_BYTES: usize = 16 * 1024 * 1024 * 1024;

/// Compute the virtual address reservation size for a stable-VA CUDA VMM scratch slab:
/// `max(DEFAULT_VMM_SCRATCH_RESERVE_BYTES, total_vram_bytes)` rounded up to `granularity`
/// (minimum 2 MiB), eliminating any 16 GiB fallback cliff on 24–192 GiB GPUs while virtual
/// reservations still consume 0 bytes of physical VRAM.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) fn vmm_scratch_reserve_bytes(total_vram_bytes: u64, granularity: usize) -> usize {
    let gran = granularity.max(crate::v1::ctx::SCRATCH_VMM_GRANULARITY_BYTES);
    let vram_usize = usize::try_from(total_vram_bytes).unwrap_or(usize::MAX);
    let raw = vram_usize.max(DEFAULT_VMM_SCRATCH_RESERVE_BYTES);
    vmm_round_up(raw, gran).unwrap_or(raw)
}

/// Checked round-up of `bytes` to a multiple of `granularity` (`granularity > 0`).
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
#[inline]
pub(crate) fn vmm_round_up(bytes: usize, granularity: usize) -> Option<usize> {
    if granularity == 0 {
        return None;
    }
    let rem = bytes % granularity;
    if rem == 0 {
        Some(bytes)
    } else {
        bytes.checked_add(granularity - rem)
    }
}

/// Maximum physical bytes targeted per deficit-eviction batch before re-checking live free VRAM
/// (`2 GiB`). Amortizes batched D2H pinned capture into one `stream_synchronize` per batch while
/// stopping as soon as the caller's live headroom shortfall is satisfied.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
const VMM_DEFICIT_EVICT_BATCH_MAX_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Eviction candidate metadata for deficit-sized per-engine VMM weight reclamation.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VmmEvictCandidate {
    pub index: usize,
    pub region_id: u64,
    pub name: String,
    pub is_pinned_shared: bool,
    pub has_host_backing: bool,
    pub resident_bytes: usize,
}

/// Parse a trailing numeric block index from a region name (e.g. `"blocks.49"` -> `Some(49)`,
/// `"layers.43"` -> `Some(43)`, `"pinned_shared"` -> `None`).
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) fn parse_trailing_block_index(name: &str) -> Option<usize> {
    let tail = name.rsplit(['.', '_', '-', '/']).next()?;
    if tail.is_empty() || !tail.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    tail.parse::<usize>().ok()
}

/// Sort resident VMM weight regions in deficit-eviction priority order (best victim first):
/// 1. `StreamedBlock` before `PinnedShared` (keep shared embedders/final heads resident).
/// 2. Already host-backed (pinned or packed) before unpinned Direct-backed regions (0 D2H / 0 disk).
/// 3. Farthest-next-use / highest trailing block index first (`blocks.49` before `blocks.0`),
///    so early blocks run at full VRAM speed while `varena` prefetches evicted late blocks behind
///    compute.
/// 4. Highest `region_id` (later registered) then descending `name` as deterministic tie-breakers.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) fn sort_vmm_evict_candidates(candidates: &mut [VmmEvictCandidate]) {
    candidates.sort_by(|a, b| {
        a.is_pinned_shared
            .cmp(&b.is_pinned_shared)
            .then_with(|| b.has_host_backing.cmp(&a.has_host_backing))
            .then_with(|| {
                parse_trailing_block_index(&b.name).cmp(&parse_trailing_block_index(&a.name))
            })
            .then_with(|| b.region_id.cmp(&a.region_id))
            .then_with(|| b.name.cmp(&a.name))
    });
}

/// Execute deficit-sized batched eviction over prioritized `candidates`, calling
/// `remaining_shortfall(total_freed)` before every batch (so callers can re-check live free VRAM
/// between batches) and stopping as soon as `remaining_shortfall(total_freed) == 0` or all
/// candidates are exhausted.
///
/// Returning `usize::MAX` from `remaining_shortfall` evicts all remaining candidates in a single
/// batch (preserving single-sync D2H capture for full sibling demotions).
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) fn run_deficit_eviction_batches(
    candidates: &[VmmEvictCandidate],
    mut remaining_shortfall: impl FnMut(usize) -> usize,
    mut evict_batch: impl FnMut(&[VmmEvictCandidate]) -> usize,
) -> usize {
    let mut cursor = 0usize;
    let mut total_freed = 0usize;
    while cursor < candidates.len() {
        let rem = remaining_shortfall(total_freed);
        if rem == 0 {
            break;
        }
        let end = if rem == usize::MAX {
            candidates.len()
        } else {
            let batch_goal = rem.min(VMM_DEFICIT_EVICT_BATCH_MAX_BYTES);
            let mut batch_bytes = 0usize;
            let mut idx = cursor;
            while idx < candidates.len() {
                batch_bytes = batch_bytes.saturating_add(candidates[idx].resident_bytes);
                idx += 1;
                if batch_bytes >= batch_goal {
                    break;
                }
            }
            idx
        };
        let freed = evict_batch(&candidates[cursor..end]);
        total_freed = total_freed.saturating_add(freed);
        cursor = end;
    }
    total_freed
}

/// Low-level VMM page operations for deterministic CPU unit tests (`MockVmmOps`), keeping 100%
/// of the state machine zero-`unsafe`. Live CUDA slabs delegate directly to `varena::StableScratch`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) trait VmmPageOps {
    fn granularity(&self) -> Result<usize>;
    fn reserve(&self, size: usize) -> Result<u64>;
    fn free_address(&self, ptr: u64, size: usize) -> Result<()>;
    fn create(&self, size: usize) -> Result<u64>;
    fn map(&self, ptr: u64, size: usize, handle: u64) -> Result<()>;
    fn set_access_rw(&self, ptr: u64, size: usize) -> Result<()>;
    fn unmap(&self, ptr: u64, size: usize) -> Result<()>;
    fn release(&self, handle: u64) -> Result<()>;
}

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, Copy)]
struct VmmChunk {
    offset: usize,
    bytes: usize,
    handle: u64,
}

/// Pure-Rust, zero-`unsafe` stable-VA VMM scratch slab state machine.
///
/// Guarantees:
/// - `base_ptr` is reserved once and remains bit-identical across growth and
///   `unmap_physical()` -> `ensure_mapped()` / `remap_high_water()` cycles.
/// - Partial `map` / `set_access_rw` errors roll back cleanly without leaking physical handles.
/// - `Drop` unmaps & releases every mapped physical handle and frees the virtual reservation.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug)]
pub(crate) struct VmmSlabMachine<O: VmmPageOps> {
    ops: O,
    base_ptr: u64,
    reserved_bytes: usize,
    granularity: usize,
    mapped_bytes: usize,
    high_water_mapped_bytes: usize,
    chunks: Vec<VmmChunk>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl<O: VmmPageOps> VmmSlabMachine<O> {
    pub(crate) fn reserve(ops: O, reserve_bytes: usize) -> Result<Self> {
        let granularity = ops.granularity()?;
        if granularity == 0 {
            return Err(Error::Unsupported(
                "VMM allocation granularity must be non-zero".into(),
            ));
        }
        let requested = reserve_bytes.max(granularity);
        let reserved_bytes = vmm_round_up(requested, granularity).ok_or_else(|| {
            Error::Config(format!(
                "VMM scratch reservation {requested} B overflows granularity {granularity}"
            ))
        })?;
        let base_ptr = ops.reserve(reserved_bytes)?;
        if base_ptr == 0 {
            return Err(Error::Kernel(
                "VMM address reservation returned null virtual address".into(),
            ));
        }
        Ok(Self {
            ops,
            base_ptr,
            reserved_bytes,
            granularity,
            mapped_bytes: 0,
            high_water_mapped_bytes: 0,
            chunks: Vec::new(),
        })
    }

    /// Ensure `[0 .. round_up(min_bytes, granularity))` has physical backing mapped at `base_ptr`.
    ///
    /// Returns `Ok(true)` when satisfied inside the existing VA reservation, or `Ok(false)` when
    /// `min_bytes` exceeds `reserved_bytes` (signaling a safe raw-allocation fallback).
    pub(crate) fn ensure_mapped(&mut self, min_bytes: usize) -> Result<bool> {
        if min_bytes == 0 || min_bytes <= self.mapped_bytes {
            return Ok(true);
        }
        let Some(target) = vmm_round_up(min_bytes, self.granularity) else {
            return Ok(false);
        };
        if target > self.reserved_bytes {
            return Ok(false);
        }
        let delta = target - self.mapped_bytes;
        let chunk_offset = self.mapped_bytes;
        let chunk_ptr = self.base_ptr.checked_add(chunk_offset as u64).ok_or_else(|| {
            Error::Kernel("VMM chunk virtual address overflow".into())
        })?;
        let handle = self.ops.create(delta)?;
        if let Err(err) = self.ops.map(chunk_ptr, delta, handle) {
            let _ = self.ops.release(handle);
            return Err(err);
        }
        if let Err(err) = self.ops.set_access_rw(chunk_ptr, delta) {
            let _ = self.ops.unmap(chunk_ptr, delta);
            let _ = self.ops.release(handle);
            return Err(err);
        }
        self.chunks.push(VmmChunk {
            offset: chunk_offset,
            bytes: delta,
            handle,
        });
        self.mapped_bytes = target;
        if target > self.high_water_mapped_bytes {
            self.high_water_mapped_bytes = target;
        }
        Ok(true)
    }

    /// Unmap and release all physical chunks while keeping `base_ptr`, `reserved_bytes`, and
    /// `high_water_mapped_bytes` intact. Returns the physical bytes freed.
    pub(crate) fn unmap_physical(&mut self) -> Result<usize> {
        if self.chunks.is_empty() {
            self.mapped_bytes = 0;
            return Ok(0);
        }
        let freed = self.mapped_bytes;
        let mut first_err: Option<Error> = None;
        while let Some(chunk) = self.chunks.pop() {
            let chunk_ptr = self.base_ptr + chunk.offset as u64;
            if let Err(err) = self.ops.unmap(chunk_ptr, chunk.bytes)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
            if let Err(err) = self.ops.release(chunk.handle)
                && first_err.is_none()
            {
                first_err = Some(err);
            }
        }
        self.mapped_bytes = 0;
        if let Some(err) = first_err {
            Err(err)
        } else {
            Ok(freed)
        }
    }

    /// Remap physical pages back up to `high_water_mapped_bytes` at the exact preserved VA.
    pub(crate) fn remap_high_water(&mut self) -> Result<bool> {
        self.ensure_mapped(self.high_water_mapped_bytes)
    }

    #[inline]
    pub(crate) fn ptr(&self) -> u64 {
        self.base_ptr
    }

    #[inline]
    pub(crate) fn mapped_bytes(&self) -> usize {
        self.mapped_bytes
    }

    #[inline]
    pub(crate) fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    #[inline]
    pub(crate) fn high_water_mapped_bytes(&self) -> usize {
        self.high_water_mapped_bytes
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    #[inline]
    pub(crate) fn granularity(&self) -> usize {
        self.granularity
    }

    #[inline]
    pub(crate) fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    #[inline]
    pub(crate) fn ops(&self) -> &O {
        &self.ops
    }
}

impl<O: VmmPageOps> Drop for VmmSlabMachine<O> {
    fn drop(&mut self) {
        let _ = self.unmap_physical();
        if self.base_ptr != 0 && self.reserved_bytes > 0 {
            let _ = self.ops.free_address(self.base_ptr, self.reserved_bytes);
            self.base_ptr = 0;
            self.reserved_bytes = 0;
        }
    }
}

#[cfg(test)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct MockVmmStats {
    pub(crate) live_reservations: usize,
    pub(crate) live_handles: usize,
    pub(crate) live_mapped_ranges: usize,
    pub(crate) live_physical_bytes: usize,
    pub(crate) reserve_calls: u64,
    pub(crate) free_address_calls: u64,
    pub(crate) create_calls: u64,
    pub(crate) map_calls: u64,
    pub(crate) set_access_calls: u64,
    pub(crate) unmap_calls: u64,
    pub(crate) release_calls: u64,
}

#[cfg(test)]
#[derive(Debug)]
struct MockVmmInner {
    granularity: usize,
    next_va: u64,
    next_handle: u64,
    reservations: HashMap<u64, usize>,
    handles: HashMap<u64, usize>,
    mapped: HashMap<u64, (usize, u64)>,
    access_granted: HashMap<u64, usize>,
    fail_next_map: bool,
    fail_next_set_access: bool,
    stats: MockVmmStats,
}

#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct MockVmmOps {
    inner: Arc<Mutex<MockVmmInner>>,
}

#[cfg(test)]
impl MockVmmOps {
    pub(crate) fn new(granularity: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(MockVmmInner {
                granularity,
                next_va: 0x7000_0000_0000,
                next_handle: 1,
                reservations: HashMap::new(),
                handles: HashMap::new(),
                mapped: HashMap::new(),
                access_granted: HashMap::new(),
                fail_next_map: false,
                fail_next_set_access: false,
                stats: MockVmmStats::default(),
            })),
        }
    }

    pub(crate) fn stats(&self) -> MockVmmStats {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        MockVmmStats {
            live_reservations: g.reservations.len(),
            live_handles: g.handles.len(),
            live_mapped_ranges: g.mapped.len(),
            live_physical_bytes: g.handles.values().sum(),
            ..g.stats.clone()
        }
    }

    pub(crate) fn set_fail_next_map(&self, fail: bool) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .fail_next_map = fail;
    }

    pub(crate) fn set_fail_next_set_access(&self, fail: bool) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .fail_next_set_access = fail;
    }
}

#[cfg(test)]
impl VmmPageOps for MockVmmOps {
    fn granularity(&self) -> Result<usize> {
        Ok(self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .granularity)
    }

    fn reserve(&self, size: usize) -> Result<u64> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(size % g.granularity, 0, "reserve size must be granularity-aligned");
        let ptr = g.next_va;
        g.next_va = g
            .next_va
            .checked_add((size as u64).max(1 << 30))
            .expect("mock VA space overflow");
        g.reservations.insert(ptr, size);
        g.stats.reserve_calls += 1;
        Ok(ptr)
    }

    fn free_address(&self, ptr: u64, size: usize) -> Result<()> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let expected = g.reservations.remove(&ptr);
        assert_eq!(expected, Some(size), "free_address mismatch for VA {ptr:#x}");
        // Verify no sub-range remains mapped inside `[ptr .. ptr + size)`.
        for &mapped_ptr in g.mapped.keys() {
            assert!(
                mapped_ptr < ptr || mapped_ptr >= ptr + size as u64,
                "free_address called while sub-range {mapped_ptr:#x} is still mapped"
            );
        }
        g.stats.free_address_calls += 1;
        Ok(())
    }

    fn create(&self, size: usize) -> Result<u64> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(size % g.granularity, 0, "create size must be granularity-aligned");
        let handle = g.next_handle;
        g.next_handle += 1;
        g.handles.insert(handle, size);
        g.stats.create_calls += 1;
        Ok(handle)
    }

    fn map(&self, ptr: u64, size: usize, handle: u64) -> Result<()> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.fail_next_map {
            g.fail_next_map = false;
            return Err(Error::Kernel("injected mock cuMemMap failure".into()));
        }
        assert_eq!(g.handles.get(&handle), Some(&size), "map handle size mismatch");
        assert!(!g.mapped.contains_key(&ptr), "double map at VA {ptr:#x}");
        let within_res = g
            .reservations
            .iter()
            .any(|(&base, &len)| ptr >= base && ptr + size as u64 <= base + len as u64);
        assert!(within_res, "map VA {ptr:#x}+{size} outside any reservation");
        g.mapped.insert(ptr, (size, handle));
        g.stats.map_calls += 1;
        Ok(())
    }

    fn set_access_rw(&self, ptr: u64, size: usize) -> Result<()> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.fail_next_set_access {
            g.fail_next_set_access = false;
            return Err(Error::Kernel("injected mock cuMemSetAccess failure".into()));
        }
        assert_eq!(
            g.mapped.get(&ptr).map(|(sz, _)| *sz),
            Some(size),
            "set_access_rw called on unmapped range {ptr:#x}"
        );
        g.access_granted.insert(ptr, size);
        g.stats.set_access_calls += 1;
        Ok(())
    }

    fn unmap(&self, ptr: u64, size: usize) -> Result<()> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let removed = g.mapped.remove(&ptr);
        assert_eq!(
            removed.map(|(sz, _)| sz),
            Some(size),
            "unmap mismatch for VA {ptr:#x}"
        );
        g.access_granted.remove(&ptr);
        g.stats.unmap_calls += 1;
        Ok(())
    }

    fn release(&self, handle: u64) -> Result<()> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let removed = g.handles.remove(&handle);
        assert!(removed.is_some(), "release on unknown/already-released handle {handle}");
        g.stats.release_calls += 1;
        Ok(())
    }
}

/// Vendor-neutral VMM streaming & DMA telemetry snapshot returned by [`Engine::vmm_telemetry`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct VmmTelemetry {
    pub resident_bytes: u64,
    pub filled_bytes: u64,
    pub evictions: u64,
    pub active_regions: usize,
    pub leaked_pages: u64,
    pub h2d_bytes_moved: u64,
}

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

    pub fn with_cublas_workspace_bytes(mut self, bytes: usize) -> Self {
        self.cublas_workspace_bytes = bytes;
        self
    }

    pub fn with_max_graph_slots(mut self, slots: usize) -> Self {
        self.max_graph_slots = slots;
        self
    }
}

type CpuWeightMap = HashMap<(String, String), Arc<Vec<u8>>>;
type CpuWeightSeedMap = HashMap<(String, String), (u64, DimVec)>;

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
    /// caller `StepGraph`) are spared whenever any unprotected slot exists in the table.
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
                        "StepGraph slot collision: two live StepGraph instances share (slot_namespace={ns}, block_id={block_id}, phase_id={phase_id}, seg_idx={seg_idx}); share one StepGraph or assign distinct StepGraph::with_slot_namespace(...) values"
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
                .ok_or_else(|| Error::Schedule(format!("StepGraph exceeded Engine max_graph_slots ({}) with all slots pinned", self.capacity)))?;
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
    /// Stale leases (whose slot was evicted and reassigned to another live `StepGraph`) are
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

    pub(crate) fn trim_to(&mut self, target_active: usize) -> Vec<usize> {
        let mut evicted = self.reclaim_dead_owners();
        while self.entries.len() > target_active {
            let Some(k) = self.entries.iter().min_by_key(|(_, e)| e.last_used_tick).map(|(k, _)| *k) else { break };
            if let Some(v) = self.entries.remove(&k) {
                self.alloc_gen(v.slot_idx);
                self.lru_evictions += 1;
                if !self.free_slots.contains(&v.slot_idx) { self.free_slots.push(v.slot_idx); }
                evicted.push(v.slot_idx);
            }
        }
        evicted
    }

    #[inline] pub(crate) fn is_empty(&self) -> bool { self.entries.is_empty() }
    #[cfg(test)] pub(crate) fn active_slots(&self) -> usize { self.entries.len() }
    #[cfg(test)] pub(crate) fn free_slots(&self) -> usize { self.free_slots.len() }
    #[cfg(test)] pub(crate) fn lru_evictions(&self) -> u64 { self.lru_evictions }
    #[cfg(test)] pub(crate) fn dead_reclaimed(&self) -> u64 { self.dead_reclaimed }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        for slot in 0..self.capacity { self.alloc_gen(slot); }
        self.free_slots = (0..self.capacity).rev().collect();
    }
}

#[cfg(test)]
#[derive(Debug)]
struct CpuVmmTestState {
    ops: MockVmmOps,
    reserve_bytes: usize,
    slabs: Mutex<HashMap<u64, VmmSlabMachine<MockVmmOps>>>,
    raw_fallback_arenas: Mutex<std::collections::HashSet<u64>>,
}

/// CPU in-memory slab & weight storage backing [`Engine::cpu`].
#[derive(Debug, Default)]
pub(crate) struct CpuEngineInner {
    scratch_slabs: Mutex<HashMap<u64, Vec<u8>>>,
    weight_bufs: Mutex<CpuWeightMap>,
    weight_seeds: Mutex<CpuWeightSeedMap>,
    scratch_generation: AtomicU64,
    #[cfg(test)]
    vmm_test: Option<Box<CpuVmmTestState>>,
}

impl CpuEngineInner {
    pub(crate) fn validate_scratch_span(
        &self,
        arena_id: u64,
        start: usize,
        span_bytes: usize,
    ) -> Result<()> {
        let slabs = self
            .scratch_slabs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let slab = slabs.get(&arena_id).ok_or_else(|| {
            Error::Schedule(format!(
                "scratch arena {arena_id} does not belong to this Engine"
            ))
        })?;
        let end = start
            .checked_add(span_bytes)
            .ok_or_else(|| Error::Schedule("scratch byte span overflow".into()))?;
        if end > slab.len() {
            return Err(Error::Schedule(format!(
                "scratch tensor span [{start}..{end}) exceeds slab capacity {} B",
                slab.len()
            )));
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
type LoraBufCache = HashMap<String, (Arc<DeviceBuf>, Arc<DeviceBuf>)>;

#[cfg(feature = "cuda")]
type ConvOhwiCache = HashMap<(u64, usize, usize, usize, usize), Arc<DeviceBuf>>;

#[cfg(feature = "cuda")]
type BicubicWeightCache = HashMap<(usize, usize, bool), Arc<DeviceBuf>>;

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

impl CaptureSegmentError {
    #[cfg(feature = "cuda")]
    pub(crate) fn into_error(self) -> Error {
        match self {
            Self::RecoverableCapture(err) | Self::Fatal(err) => err,
        }
    }
}

/// Process-local registry of `varena::plan::Plan` instances owned by [`crate::v1::weights::StreamedBlocks`]
/// attached to one CUDA [`Engine`].
///
/// Tracks `Weak<varena::plan::Plan>` alongside the block stream's `Weak<AtomicBool>` activation
/// flag so engine-level deactivation (`release_ephemeral_buffers`, `reclaim_own_vmm_weights`,
/// `DenoisePlanGuard::drop`, or switching between sibling `StreamedBlocks` on the same engine)
/// cleanly clears `device.plan`, prunes dropped plans, and resets `plan_activated` so subsequent
/// warm invokes re-activate transparently.
#[cfg(feature = "cuda")]
#[derive(Default)]
pub(crate) struct VmmPlanRegistry {
    entries: Mutex<Vec<(Weak<varena::LoopPlan>, Weak<AtomicBool>)>>,
}

#[cfg(feature = "cuda")]
impl VmmPlanRegistry {
    pub(crate) fn register(&self, plan: &Arc<varena::LoopPlan>, activated: &Arc<AtomicBool>) {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        entries.retain(|(p, _)| p.strong_count() > 0);
        if !entries
            .iter()
            .any(|(p, _)| p.upgrade().is_some_and(|existing| Arc::ptr_eq(&existing, plan)))
        {
            entries.push((Arc::downgrade(plan), Arc::downgrade(activated)));
        }
    }

    /// Deactivate every live registered plan (except `keep`, if provided), clear each plan's
    /// `plan_activated` flag, and prune dead `Weak` references.
    ///
    /// Releases `self.entries` before invoking `varena::LoopPlan::deactivate` so this mutex
    /// never nests inside `varena`'s manager state lock.
    pub(crate) fn deactivate_all_except(&self, keep: Option<&Arc<varena::LoopPlan>>) -> usize {
        let to_deactivate: Vec<(Arc<varena::LoopPlan>, Option<Arc<AtomicBool>>)> = {
            let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            let mut live = Vec::new();
            entries.retain(|(weak_plan, weak_flag)| {
                let Some(plan) = weak_plan.upgrade() else {
                    return false;
                };
                if keep.is_none_or(|k| !Arc::ptr_eq(&plan, k)) {
                    live.push((plan, weak_flag.upgrade()));
                }
                true
            });
            live
        };
        let mut deactivated = 0usize;
        for (plan, flag) in to_deactivate {
            if plan.is_active() {
                let _ = plan.deactivate();
                deactivated += 1;
            }
            if let Some(flag) = flag {
                flag.store(false, Ordering::Release);
            }
        }
        deactivated
    }
}

/// Canonical active-LoRA fingerprint (`0` reserved strictly for empty `LoraSet`).
#[inline]
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) fn active_lora_overlay_fingerprint(loras: &LoraSet) -> u64 {
    if loras.is_empty() {
        0
    } else {
        let fp = loras.fingerprint();
        if fp == 0 { 1 } else { fp }
    }
}

/// One validated quantizable tensor inside a `BlockRegionLayout` eligible for CoW GPU LoRA baking.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BakedTensorTargetSpec {
    pub key: String,
    pub lora_target: String,
    pub lane: QuantLane,
    pub n: usize,
    pub k: usize,
    pub weight_offset: u64,
    pub scale_offset: u64,
    pub scale2_offset: Option<u64>,
}

/// Fallback denoising step count used by [`choose_lora_execution_mode`] when a caller has not
/// explicitly configured a step count via [`Engine::set_planned_denoise_steps`].
pub const DEFAULT_LORA_EXECUTION_STEPS: usize = 20;

/// Inspect `layout` and select every 2D quantizable tensor eligible for copy-on-write quantized
/// LoRA baking (`Fp8Rowwise`, `Int8ConvRot`, `Nvfp4`) under `(loras, policy, arch, steps, support)`.
///
/// Pure, deterministic validation shared by live CUDA baking and offline unit tests:
/// - Non-linear tensors (RMSNorm/LayerNorm/bias) are skipped here and preserved verbatim via D2D
///   copy into the CoW `varena::Region`.
/// - DoRA deltas, unsupported lanes, or unaligned `k` dimensions are skipped cleanly so those
///   specific tensors fall back to `LiveLowRank` without aborting sibling tensors in the block.
/// - Mismatched adapter shapes or non-finite scales fail loudly with `Error::Weights`.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) fn select_baked_overlay_targets(
    layout: &BlockRegionLayout,
    loras: &LoraSet,
    policy: &QuantPolicy,
    arch: SmArch,
    steps: usize,
    support: QuantBakeSupport,
) -> Result<Vec<BakedTensorTargetSpec>> {
    if loras.is_empty() {
        return Ok(Vec::new());
    }
    let mut targets = Vec::new();
    for t in &layout.tensors {
        if t.logical_shape.len() != 2 {
            continue;
        }
        let n = usize::try_from(t.logical_shape[0]).unwrap_or(0);
        let k = usize::try_from(t.logical_shape[1]).unwrap_or(0);
        if n == 0 || k == 0 {
            continue;
        }
        let effective_lane = policy.resolve_lane(&t.key, t.lane, arch);
        if !support.supports_lane(effective_lane) {
            continue;
        }
        let mode = choose_lora_execution_mode(effective_lane, loras.has_dora(), steps, 1, support);
        if mode != LoraExecutionMode::EagerBake {
            continue;
        }
        match effective_lane {
            QuantLane::Fp8Rowwise => {}
            QuantLane::Int8ConvRot => {
                if !k.is_multiple_of(256) {
                    continue;
                }
            }
            QuantLane::Nvfp4 => {
                if !k.is_multiple_of(16) {
                    continue;
                }
            }
            _ => continue,
        }
        let lora_target = canonicalize_module_key(&t.key);
        let deltas = loras.unbaked_deltas_for(&lora_target);
        if deltas.is_empty() {
            continue;
        }
        let mut has_dora_delta = false;
        for delta in &deltas {
            if delta.dora_magnitude.is_some() {
                has_dora_delta = true;
                break;
            }
            if delta.in_features != k || delta.out_features != n {
                return Err(Error::Weights(format!(
                    "quantized LoRA bake {:?} shape [{}, {}] does not match weight {:?} [{n}, {k}]",
                    delta.adapter_name, delta.out_features, delta.in_features, t.key
                )));
            }
            if !delta.effective_scale.is_finite() {
                return Err(Error::Weights(format!(
                    "quantized LoRA bake {:?} has non-finite effective_scale {}",
                    delta.adapter_name, delta.effective_scale
                )));
            }
        }
        if has_dora_delta {
            continue;
        }
        let Some(weight_part) = t
            .parts
            .iter()
            .find(|p| p.role.is_empty() || p.role == "weight")
            .or_else(|| t.parts.first())
        else {
            continue;
        };
        let Some(scale_part) = t.parts.iter().find(|p| p.role == "scale") else {
            continue;
        };
        let scale2_offset = if effective_lane == QuantLane::Nvfp4 {
            let Some(s2) = t.parts.iter().find(|p| p.role == "scale_2") else {
                continue;
            };
            Some(s2.region_offset)
        } else {
            None
        };
        targets.push(BakedTensorTargetSpec {
            key: t.key.clone(),
            lora_target,
            lane: effective_lane,
            n,
            k,
            weight_offset: weight_part.region_offset,
            scale_offset: scale_part.region_offset,
            scale2_offset,
        });
    }
    Ok(targets)
}

/// Active residency guard for either a base `BoundBlockRegion` or a copy-on-write
/// `BakedBlockOverlay` `varena::Region`, releasing via stream-fenced `release_pin_fenced` on drop.
#[cfg(feature = "cuda")]
pub struct ActiveWeightPin(ActiveWeightPinInner);

#[cfg(feature = "cuda")]
enum ActiveWeightPinInner {
    Base(#[allow(dead_code)] ActiveRegionPin),
    Baked {
        pin: Option<varena::Pin>,
        stream: StreamHandle,
    },
}

#[cfg(feature = "cuda")]
impl ActiveWeightPin {
    #[inline]
    pub(crate) fn from_base(pin: ActiveRegionPin) -> Self {
        Self(ActiveWeightPinInner::Base(pin))
    }

    #[inline]
    pub(crate) fn from_baked_pin(pin: varena::Pin, stream: StreamHandle) -> Self {
        Self(ActiveWeightPinInner::Baked {
            pin: Some(pin),
            stream,
        })
    }
}

#[cfg(feature = "cuda")]
impl Drop for ActiveWeightPin {
    fn drop(&mut self) {
        if let ActiveWeightPinInner::Baked { pin, stream } = &mut self.0
            && let Some(p) = pin.take()
        {
            release_pin_fenced(p, *stream);
        }
    }
}

/// Host-RAM backing for a copy-on-write GPU-baked `varena::Region` overlay, populated lazily
/// strictly before first eviction (0 B host RAM when the model fits in VRAM!).
#[cfg(feature = "cuda")]
#[derive(Clone)]
enum BakedOverlayHostBuf {
    /// Budgeted page-locked host RAM (`GlobalPinnedHostBudget`, ~50 GB/s async `Fill::into_async`).
    Pinned(Arc<PinnedHostBuf>),
    /// Host-admitted pageable fallback (~30-40 GB/s via `VarenaUploadContext` double-buffered staging).
    Pageable(Arc<Vec<u8>>),
}

#[cfg(feature = "cuda")]
struct BakedOverlayHostState {
    host_buf: Mutex<Option<BakedOverlayHostBuf>>,
    has_host_buf: AtomicBool,
    initial_gpu_populate: AtomicBool,
    unbacked_evicted: AtomicBool,
}

#[cfg(feature = "cuda")]
impl BakedOverlayHostState {
    fn new() -> Self {
        Self {
            host_buf: Mutex::new(None),
            has_host_buf: AtomicBool::new(false),
            initial_gpu_populate: AtomicBool::new(true),
            unbacked_evicted: AtomicBool::new(false),
        }
    }

    #[inline]
    fn has_host_buf(&self) -> bool {
        self.has_host_buf.load(Ordering::Acquire)
    }

    #[inline]
    fn is_unbacked_evicted(&self) -> bool {
        self.unbacked_evicted.load(Ordering::Acquire)
    }

    fn set_host_buf(&self, buf: BakedOverlayHostBuf) {
        let mut guard = self.host_buf.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(buf);
        self.has_host_buf.store(true, Ordering::Release);
        self.unbacked_evicted.store(false, Ordering::Release);
    }

    fn get_host_buf(&self) -> Option<BakedOverlayHostBuf> {
        self.host_buf
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn drop_host_buf(&self) -> usize {
        let prev = { let mut g = self.host_buf.lock().unwrap_or_else(|e| e.into_inner()); let p = g.take(); if p.is_some() { self.has_host_buf.store(false, Ordering::Release); } p };
        match prev {
            Some(BakedOverlayHostBuf::Pinned(b)) => Arc::try_unwrap(b).map_or(0, |o| o.len()),
            Some(BakedOverlayHostBuf::Pageable(b)) => Arc::try_unwrap(b).map_or(0, |o| o.len()),
            None => 0,
        }
    }
}

/// `varena::Source` backing a copy-on-write GPU-baked weight block (`BakedBlockOverlay`).
///
/// - On initial populate (`initial_gpu_populate == true`): commits the freshly mapped VMM region
///   immediately so the caller populates it directly on GPU via `dtod_on_stream` +
///   `strassen_lora_bake_*` (0 B host RAM allocated on large VRAM cards).
/// - On first eviction (either via `varena::reclaim` during 12-24 GiB streaming or via
///   `Engine::reclaim_own_vmm_weights_deficit` during DiT<->VAE swaps): lazily D2H-captures the
///   baked bytes into budgeted `PinnedHostBuf` (evicting stale shadowed base slabs first), falling
///   back to host-admitted pageable `Vec<u8>` or clean on-demand re-bake if host RAM is critically
///   tight.
/// - On subsequent refills: streams asynchronously over PCIe H2D DMA (`fill_from_pinned` /
///   `fill_from_pageable`) with full `varena-ahead` overlap and zero re-baking.
#[cfg(feature = "cuda")]
struct BakedOverlaySource {
    upload: Arc<VarenaUploadContext>,
    driver: Arc<CudaDriver>,
    context: ContextHandle,
    copy_stream: StreamHandle,
    state: Arc<BakedOverlayHostState>,
    alloc_len: usize,
}

#[cfg(feature = "cuda")]
impl varena::Source for BakedOverlaySource {
    fn fill(
        &self,
        fill: varena::Fill,
        consumer: Option<u64>,
    ) -> varena::Result<Option<varena::Pin>> {
        if self.state.initial_gpu_populate.swap(false, Ordering::AcqRel) {
            let pin = commit_completed(fill)?;
            return Ok(Some(pin));
        }
        match self.state.get_host_buf() {
            Some(BakedOverlayHostBuf::Pinned(buf)) => {
                self.upload.fill_from_pinned(fill, buf, consumer)
            }
            Some(BakedOverlayHostBuf::Pageable(bytes)) => {
                self.upload.fill_from_pageable(fill, &bytes)
            }
            None => Err(varena::Error::Source {
                status: -1,
                detail: "copy-on-write baked overlay was evicted without host backing".into(),
                bytes: self.alloc_len as u64,
            }),
        }
    }

    fn ahead(&self) -> bool {
        self.upload.is_ahead_enabled() && self.state.has_host_buf()
    }

    fn capture_before_evict(&self, pin: &varena::Pin) -> varena::Result<()> {
        if self.state.has_host_buf() {
            return Ok(());
        }
        let bytes = pin.len();
        if bytes == 0 {
            return Ok(());
        }
        let pinned_budget = crate::raw_weights::global_pinned_host_budget();
        if pinned_budget.remaining_bytes() < bytes {
            let _ = crate::raw_weights::evict_pinned_host_slabs_to_fit_excluding(bytes, None);
        }
        if crate::raw_weights::live_host_admission_allows_pin(bytes) {
            if let Ok(_ctx) = self.driver.push_context(self.context) {
                let mut batch = PinnedDtoHBatch::new(Arc::clone(&self.driver), self.copy_stream);
                if let Ok(true) =
                    batch.alloc_and_enqueue_budgeted(pin.ptr(), bytes, pinned_budget, ())
                    && let Ok(mut captured) = batch.finish()
                    && let Some((buf, ())) = captured.pop()
                {
                    self.state.set_host_buf(BakedOverlayHostBuf::Pinned(Arc::new(buf)));
                    return Ok(());
                }
            }
            // Fallback when GlobalPinnedHostBudget (<=16 GiB) is full but host RAM still has
            // >= 6 GiB free headroom: spill baked block into pageable host RAM (30-40 GB/s via
            // double-buffered staging) so 12-24 GiB streaming never has to re-bake per step.
            let mut pageable = vec![0u8; bytes];
            if pin
                .copy_to_host_on_stream(&mut pageable, self.copy_stream.as_u64())
                .is_ok()
            {
                self.state
                    .set_host_buf(BakedOverlayHostBuf::Pageable(Arc::new(pageable)));
                return Ok(());
            }
        }
        // Extreme low-host-RAM safety floor: allow eviction without host OOM; next access will
        // re-bake cleanly into the same stable VA from immutable base weights.
        self.state.unbacked_evicted.store(true, Ordering::Release);
        Ok(())
    }
}

/// Copy-on-write `varena::Region` overlay shadowing an immutable base `BoundBlockRegion` for one
/// active `LoraSet::fingerprint()`.
///
/// Mirrors the exact `BlockRegionLayout` and byte offsets of the base region (preserving norms,
/// biases, and unbaked tensors verbatim via fast GPU D2D copy while baking all EagerBake-eligible
/// quantized linears in-place inside this private `varena::Region`). Immediately after baking, the
/// shadowed base `varena::Region`'s GPU physical pages are evicted (`1-for-1` swap -> `~0 B` net
/// extra VRAM), while base host/disk backing stays 100% pure for lossless `0 ULP` LoRA detach.
#[cfg(feature = "cuda")]
pub(crate) struct BakedBlockOverlay {
    pub(crate) group: String,
    pub(crate) lora_fingerprint: u64,
    pub(crate) layout: BlockRegionLayout,
    pub(crate) region: Arc<varena::Region>,
    pub(crate) baked_tensors: HashSet<(String, QuantLane)>,
    host_state: Arc<BakedOverlayHostState>,
    tensor_offsets: BTreeMap<String, u64>,
    tensor_part_offsets: BTreeMap<(String, String), u64>,
    tensor_lanes: BTreeMap<String, QuantLane>,
    pub(crate) is_pinned_shared: bool,
    alloc_len: usize,
}

#[cfg(feature = "cuda")]
impl BakedBlockOverlay {
    fn build_maps(
        layout: &BlockRegionLayout,
    ) -> (
        BTreeMap<String, u64>,
        BTreeMap<(String, String), u64>,
        BTreeMap<String, QuantLane>,
    ) {
        let mut primary = BTreeMap::new();
        let mut parts = BTreeMap::new();
        let mut lanes = BTreeMap::new();
        for t in &layout.tensors {
            lanes.insert(t.key.clone(), t.lane);
            for p in &t.parts {
                parts.insert((t.key.clone(), p.role.clone()), p.region_offset);
            }
            if let Some(p) = t
                .parts
                .iter()
                .find(|p| p.role.is_empty() || p.role == "weight")
            {
                primary.insert(t.key.clone(), p.region_offset);
            } else if let Some(p) = t.parts.first() {
                primary.insert(t.key.clone(), p.region_offset);
            }
        }
        (primary, parts, lanes)
    }

    #[inline]
    pub(crate) fn stable_va(&self) -> CuDevicePtr {
        self.region.ptr()
    }

    #[inline]
    pub(crate) fn alloc_len(&self) -> usize {
        self.alloc_len
    }

    #[inline]
    pub(crate) fn is_tensor_baked(&self, key: &str, lane: QuantLane) -> bool {
        self.baked_tensors.contains(&(key.to_owned(), lane))
    }

    #[inline]
    pub(crate) fn has_host_buf(&self) -> bool {
        self.host_state.has_host_buf()
    }

    #[inline]
    pub(crate) fn is_unbacked_evicted(&self) -> bool {
        self.host_state.is_unbacked_evicted()
    }

    #[inline]
    pub(crate) fn is_pinned_ready(&self) -> bool {
        self.region.state() == varena::RegionState::Pinned
    }

    pub(crate) fn needs_pinned_host_capture(&self) -> Option<usize> {
        if self.host_state.has_host_buf() {
            return None;
        }
        if !self.region.holds_contents() {
            return None;
        }
        Some(self.alloc_len)
    }

    pub(crate) fn attach_captured_pinned_buf(&self, buf: PinnedHostBuf) {
        self.host_state
            .set_host_buf(BakedOverlayHostBuf::Pinned(Arc::new(buf)));
        self.region.set_evict_capture_needed(false);
    }

    pub(crate) fn mark_unbacked_evicted(&self) {
        self.host_state.unbacked_evicted.store(true, Ordering::Release);
        self.region.set_evict_capture_needed(false);
    }
    pub(crate) fn drop_host_buf_preserving_invariants(&self) -> usize {
        let freed = self.host_state.drop_host_buf();
        if !self.host_state.has_host_buf() {
            if self.region.holds_contents() { self.region.set_evict_capture_needed(true); } else { self.mark_unbacked_evicted(); }
        }
        freed
    }

    pub(crate) fn tensor_va(&self, key: &str) -> Result<CuDevicePtr> {
        let off = self.tensor_offsets.get(key).copied().ok_or_else(|| {
            Error::Weights(format!(
                "tensor {key:?} not bound in baked overlay {:?}",
                self.group
            ))
        })?;
        Ok(self.stable_va() + off)
    }

    pub(crate) fn tensor_part_va(&self, key: &str, role: &str) -> Result<CuDevicePtr> {
        let off = self
            .tensor_part_offsets
            .get(&(key.to_owned(), role.to_owned()))
            .copied()
            .ok_or_else(|| {
                Error::Weights(format!(
                    "tensor {key:?} part {role:?} not bound in baked overlay {:?}",
                    self.group
                ))
            })?;
        Ok(self.stable_va() + off)
    }

    pub(crate) fn tensor_lane(&self, key: &str) -> Option<QuantLane> {
        self.tensor_lanes.get(key).copied()
    }

    pub(crate) fn tensor_primary_bytes(&self, key: &str) -> Option<u64> {
        let t = self.layout.tensors.iter().find(|t| t.key == key)?;
        t.parts
            .iter()
            .find(|p| p.role.is_empty() || p.role == "weight")
            .or_else(|| t.parts.first())
            .map(|p| p.length)
    }

    pub(crate) fn acquire_pin(&self, stream: StreamHandle) -> Result<ActiveWeightPin> {
        let pin = use_region_on(&self.region, stream)?;
        Ok(ActiveWeightPin::from_baked_pin(pin, stream))
    }

    pub(crate) fn try_prefetch_pin(&self, stream: StreamHandle) -> Result<Option<ActiveWeightPin>> {
        let Some(pin) = prefetch_region_on(&self.region, stream)? else {
            return Ok(None);
        };
        Ok(Some(ActiveWeightPin::from_baked_pin(pin, stream)))
    }
}

/// Live CUDA backend owned by [`Engine`] under `--features cuda`.
///
/// Field declaration order enforces exact safe Rust teardown order:
/// 1. `Drop::drop` explicitly destroys all `CUgraphExec` handles on `runtime` FIRST while
///    sidecar fatbins (`ops`, `conv_vae_ops`) and `cublas` are still loaded.
/// 2. GPU buffers (`lora_cache`, `conv_ohwi_cache`, `bicubic_weights_cache`,
///    `conv_im2col_buf`, `conv_out_buf`, `cublas_workspace`, `scratch_slabs`) and `weight_regions`
///    (`varena::Region` / standalone `DeviceBuf`) drop.
/// 3. `cublas`, `ops`, `conv_vae_ops`, `varena_upload` drop.
/// 4. `runtime` (retaining the CUDA primary context) drops LAST.
#[cfg(feature = "cuda")]
pub(crate) struct CudaEngineInner {
    lora_cache: Mutex<LoraBufCache>,
    conv_ohwi_cache: Mutex<ConvOhwiCache>,
    bicubic_weights_cache: Mutex<BicubicWeightCache>,
    conv_im2col_buf: Mutex<Option<Arc<CudaScratchSlab>>>,
    conv_out_buf: Mutex<Option<Arc<CudaScratchSlab>>>,
    conv_slabs_unmapped: AtomicBool,
    conv_scratch_generation: AtomicU64,
    vram_budget_bytes: u64,
    cublas_workspace: DeviceBuf,
    /// Active-use leases (`varena::ScratchUseGuard`) held for live `StepCtx` scratch arenas and
    /// in-flight conv2d scratch slabs so Rung 1 / `WarmCache` reclaim can NEVER evict live scratch
    /// during active step execution (`var-044`). Declared BEFORE `scratch_slabs` for clean drop.
    active_scratch_leases: Mutex<HashMap<u64, varena::ScratchUseGuard>>,
    active_conv_leases: Mutex<HashMap<u64, varena::ScratchUseGuard>>,
    scratch_slabs: Mutex<HashMap<u64, Arc<CudaScratchSlab>>>,
    /// Centralized step/engine-scoped VMM pins acquired automatically by `resolve_va` /
    /// `resolve_weight_part_va` whenever an unpinned `BoundBlockRegion` (e.g. a `PinnedModule`
    /// that did not explicitly call `.acquire_pin(ctx)`) is accessed after `reclaim_own_vmm_weights`.
    /// Declared strictly BEFORE `baked_block_overlays`, `weight_regions`, and `runtime` for safe
    /// teardown order.
    auto_pinned_regions: Mutex<HashMap<String, ActiveWeightPin>>,
    /// Weight group names whose auto-pins were released by `release_ephemeral_buffers`
    /// or `reclaim_own_vmm_weights` while captured graphs may still exist;
    /// re-pinned automatically by `launch_graph` before `cuGraphLaunch`.
    evicted_auto_pin_groups: Mutex<HashSet<String>>,
    auto_pins_evicted: AtomicBool,
    capturing: AtomicBool,
    /// Active `LoraSet` fingerprint (`0` when no runtime LoRAs are active) governing
    /// `baked_block_overlays`. Checked lock-free via 1 atomic load on `resolve_va` hot path.
    active_baked_fp: AtomicU64,
    /// Planned denoising step count for the active run (`0` = unspecified, falls back to
    /// [`DEFAULT_LORA_EXECUTION_STEPS`]) passed to [`choose_lora_execution_mode`].
    planned_denoise_steps: AtomicUsize,
    /// Copy-on-write `varena::Region` overlays shadowing base `weight_regions` with quantized
    /// LoRAs baked in-place so shadowed base regions evict immediately (`~0 B` net extra VRAM)
    /// and stable VAs survive DiT<->VAE transitions without graph recapture.
    baked_block_overlays: Mutex<HashMap<String, Arc<BakedBlockOverlay>>>,
    /// Negative cache of `(group, lora_fingerprint)` pairs verified to have zero EagerBake targets.
    baked_block_no_targets: Mutex<HashSet<(String, u64)>>,
    weight_regions: Mutex<HashMap<String, Arc<BoundBlockRegion>>>,
    vmm_plans: VmmPlanRegistry,
    graph_slots: Mutex<GraphSlotTable>,
    max_graph_slots: usize,
    cublas: CublasLt,
    ops: StrassenKernelOps,
    /// True iff the loaded sidecar's `strassen_argmax_f32` passed live startup NaN/Inf/tie
    /// self-probing across both single-block (`stage1`) and multi-block (`stage1 + stage2`)
    /// reductions (`cr-445` Codex review item #2). Pre-fix ABI v4 sidecars automatically report
    /// `false` so GPU argmax stays disabled and falls back to host-validated logits.
    argmax_f32_nan_safe: bool,
    conv_vae_ops: Option<StrassenConvVaeOps>,
    varena_upload: Arc<VarenaUploadContext>,
    varena_owner: varena::OwnerHandle,
    varena_device: Arc<varena::GpuMemoryManager>,
    _reclaim_hooks: Vec<varena::HookGuard>,
    device: CuDevice,
    context: ContextHandle,
    vmm_scratch_supported: bool,
    vmm_scratch_reserve_bytes: usize,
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
        self.vmm_plans.deactivate_all_except(None);
        // Destroy all captured `CUgraphExec` handles BEFORE `ops` / `conv_vae_ops` / `cublas`
        // unload their dynamically loaded fatbins!
        if let Ok(mut rt) = self.runtime.lock() {
            rt.destroy_block_graphs();
        }
        self.release_auto_pinned_regions(false);
        if let Ok(mut overlays) = self.baked_block_overlays.lock() {
            for overlay in overlays.values() {
                overlay.region.set_evict_capture_needed(false);
            }
            overlays.clear();
        }
        self.varena_upload.set_ahead_enabled(false);
        let _ = self.varena_upload.sync_copy_stream();
    }
}

#[cfg(feature = "cuda")]
impl fmt::Debug for CudaEngineInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaEngineInner")
            .field("device", &self.device)
            .field("use_vmm_streaming", &true)
            .field("max_graph_slots", &self.max_graph_slots)
            .finish()
    }
}

#[cfg(feature = "metal")]
pub(crate) struct MetalWeightGroup {
    tensors: HashMap<String, (Arc<MetalBufferHandle>, usize, usize)>,
}

/// ABA-safe cache mapping live `Arc<Vec<u8>>` host buffers to unified-memory [`MetalBufferHandle`]s.
///
/// Each entry retains a `Weak<Vec<u8>>` alongside the GPU buffer so recycled heap addresses
/// (after an earlier `Arc<Vec<u8>>` was dropped) can NEVER alias stale GPU bytes, and dead
/// entries are pruned so dropped host tensors never leak `MetalBufferPool` working-set budget.
#[cfg(feature = "metal")]
#[derive(Default)]
struct MetalHostBufCache {
    entries: HashMap<usize, (Weak<Vec<u8>>, Arc<MetalBufferHandle>)>,
}

#[cfg(feature = "metal")]
impl MetalHostBufCache {
    fn get_or_insert(
        &mut self,
        host_vec: &Arc<Vec<u8>>,
        pool: &MetalBufferPool,
    ) -> Result<Arc<MetalBufferHandle>> {
        let key = Arc::as_ptr(host_vec) as usize;
        let target_weak = Arc::downgrade(host_vec);
        if let Some((weak, existing)) = self.entries.get(&key)
            && weak.strong_count() > 0
            && Weak::ptr_eq(weak, &target_weak)
            && existing.len() == host_vec.len()
        {
            return Ok(Arc::clone(existing));
        }
        // Prune dead host buffers before allocating so dropped `StorageRef::Host` tensors
        // immediately return their bytes to `MetalBufferPool` and cannot cause ABA aliasing.
        self.entries.retain(|_, (weak, _)| weak.strong_count() > 0);
        let buf = pool.alloc_with_bytes(host_vec).map_err(map_metal_err)?;
        self.entries.insert(key, (target_weak, Arc::clone(&buf)));
        Ok(buf)
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Live Apple Silicon Metal backend owned by [`Engine`] under `--features metal`.
///
/// Field declaration order guarantees buffers (`scratch_slabs`, `weight_groups`, `host_buf_cache`)
/// drop while `ctx` (`MTLDevice` / `MTLCommandQueue` / `MetalBufferPool`) is still alive, and
/// `Drop::drop` syncs any pending command buffer first.
#[cfg(feature = "metal")]
pub(crate) struct MetalEngineInner {
    scratch_slabs: Mutex<HashMap<u64, Arc<MetalBufferHandle>>>,
    weight_groups: Mutex<HashMap<String, MetalWeightGroup>>,
    host_buf_cache: Mutex<MetalHostBufCache>,
    scratch_generation: AtomicU64,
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
    Cpu(CpuEngineInner),
    #[cfg(feature = "cuda")]
    Cuda(Box<CudaEngineInner>),
    #[cfg(feature = "metal")]
    Metal(Box<MetalEngineInner>),
}

/// Summary of an [`Engine::pin_loop_prefix_for_groups`] residency partition over an ordered
/// sequence of VMM-backed block groups (e.g. MiniMax-H3's 50 DiT blocks).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoopPrefixPinResult {
    pub total_regions: usize,
    pub pinned_count: usize,
    pub streamed_count: usize,
    pub prefix_pinned_bytes: usize,
    pub tail_streamed_bytes: usize,
    pub reserved_stream_window_bytes: usize,
    pub full_resident: bool,
}

/// RAII guard returned by [`Engine::denoise_plan_guard`] that deactivates all active
/// `varena::plan::Plan`s registered on that [`Engine`] on drop (covering normal completion,
/// early cancellation, and error returns).
#[derive(Debug)]
pub struct DenoisePlanGuard {
    engine: Arc<Engine>,
}

impl Drop for DenoisePlanGuard {
    fn drop(&mut self) {
        self.engine.deactivate_vmm_plans();
    }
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

#[cfg(feature = "cuda")]
struct CallbackWarmReclaimHook<R, F>
where
    R: Fn() -> usize + Send + Sync + 'static,
    F: Fn(usize) -> usize + Send + Sync + 'static,
{
    name: String,
    owner_id: u64,
    reclaimable_fn: R,
    reclaim_fn: F,
}

#[cfg(feature = "cuda")]
impl<R, F> varena::ReclaimHook for CallbackWarmReclaimHook<R, F>
where
    R: Fn() -> usize + Send + Sync + 'static,
    F: Fn(usize) -> usize + Send + Sync + 'static,
{
    fn name(&self) -> &str {
        &self.name
    }

    fn priority(&self) -> varena::HookPriority {
        varena::HookPriority::WarmCache
    }

    fn owner_id(&self) -> Option<u64> {
        Some(self.owner_id)
    }

    fn reclaimable_bytes(&self) -> usize {
        (self.reclaimable_fn)()
    }

    fn reclaim(&self, target_bytes: usize) -> usize {
        (self.reclaim_fn)(target_bytes)
    }
}

/// RAII guard returned by [`Engine::idle_run_lease_guard`] that invokes
/// [`Engine::release_all_idle_run_leases`] on drop (covering normal completion, early `?` error,
/// cancellation, and panic/unwind).
#[derive(Debug)]
#[must_use = "dropping IdleRunLeaseGuard immediately releases idle run leases"]
pub struct IdleRunLeaseGuard {
    engine: Arc<Engine>,
}

impl Drop for IdleRunLeaseGuard {
    fn drop(&mut self) {
        let _ = self.engine.release_all_idle_run_leases();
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
    next_weight_group_token: AtomicU64,
    /// Monotonic counter bumped whenever [`Self::release_ephemeral_buffers`] drops `scratch_slabs`,
    /// so live [`crate::v1::ctx::StepCtx`] instances re-materialize their backing slab lazily on
    /// the next `begin_step()` / `alloc()` with a single atomic load on the hot path.
    scratch_slab_epoch: AtomicU64,
    /// Planned denoising step count (`0` = unspecified -> [`DEFAULT_LORA_EXECUTION_STEPS`]) used
    /// by [`choose_lora_execution_mode`] instead of a hardcoded `20`.
    planned_denoise_steps: AtomicUsize,
    weight_group_tokens: Mutex<HashMap<String, u64>>,
    pub(crate) backend: EngineBackend,
}

impl Engine {
    fn new_host_backend(arch: SmArch, vram_budget_bytes: u64, backend: EngineBackend) -> Arc<Self> {
        Arc::new(Self {
            arch,
            device_ordinal: -1,
            sm_count: 1,
            vram_budget_bytes,
            next_weight_group_token: AtomicU64::new(1),
            scratch_slab_epoch: AtomicU64::new(0),
            planned_denoise_steps: AtomicUsize::new(0),
            weight_group_tokens: Mutex::new(HashMap::new()),
            backend,
        })
    }

    /// Construct a deterministic CPU reference execution engine targeting `arch`.
    pub fn cpu(arch: SmArch) -> Arc<Self> {
        Self::new_host_backend(arch, DEFAULT_VRAM_BUDGET_BYTES, EngineBackend::Cpu(CpuEngineInner::default()))
    }

    /// Construct a CPU engine with an explicit VRAM budget override (useful for testing
    /// 6 GiB streaming & chunking heuristics offline).
    pub fn cpu_with_vram_budget(arch: SmArch, vram_budget_bytes: u64) -> Arc<Self> {
        Self::new_host_backend(arch, vram_budget_bytes, EngineBackend::Cpu(CpuEngineInner::default()))
    }

    /// Test-only CPU engine backed by [`VmmSlabMachine<MockVmmOps>`] to deterministically verify
    /// stable-VA scratch unmap/remap, zero CUDA-graph recapture, and raw-fallback invalidation.
    #[cfg(test)]
    pub(crate) fn cpu_with_stable_va_scratch(
        arch: SmArch,
        granularity: usize,
        reserve_bytes: usize,
    ) -> Arc<Self> {
        Self::new_host_backend(
            arch,
            DEFAULT_VRAM_BUDGET_BYTES,
            EngineBackend::Cpu(CpuEngineInner {
                vmm_test: Some(Box::new(CpuVmmTestState {
                    ops: MockVmmOps::new(granularity),
                    reserve_bytes,
                    slabs: Mutex::new(HashMap::new()),
                    raw_fallback_arenas: Mutex::new(std::collections::HashSet::new()),
                })),
                ..CpuEngineInner::default()
            }),
        )
    }

    #[cfg(test)]
    pub(crate) fn cpu_vmm_slab_va(&self, arena_id: u64) -> Option<u64> {
        match &self.backend {
            EngineBackend::Cpu(cpu) => cpu
                .vmm_test
                .as_ref()?
                .slabs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&arena_id)
                .map(VmmSlabMachine::ptr),
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(_) => None,
            #[cfg(feature = "metal")]
            EngineBackend::Metal(_) => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn cpu_vmm_slab_mapped_bytes(&self, arena_id: u64) -> Option<usize> {
        match &self.backend {
            EngineBackend::Cpu(cpu) => cpu
                .vmm_test
                .as_ref()?
                .slabs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&arena_id)
                .map(VmmSlabMachine::mapped_bytes),
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(_) => None,
            #[cfg(feature = "metal")]
            EngineBackend::Metal(_) => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn cpu_vmm_stats(&self) -> Option<MockVmmStats> {
        match &self.backend {
            EngineBackend::Cpu(cpu) => cpu.vmm_test.as_ref().map(|t| t.ops.stats()),
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(_) => None,
            #[cfg(feature = "metal")]
            EngineBackend::Metal(_) => None,
        }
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
        let limit = match config.vram_budget_bytes {
            Some(limit) => Some(usize::try_from(limit).map_err(|_| {
                Error::Config(format!("vram_budget_bytes {limit} exceeds usize"))
            })?),
            None => None,
        };
        let varena_device =
            varena::GpuMemoryManager::open(config.device).map_err(map_varena_err)?;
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
        let vmm_scratch_supported = driver.supports_vmm(device);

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
        let varena_upload = Arc::new(VarenaUploadContext::from_runtime(&runtime)?);

        let physical_total_vram_bytes = runtime
            .mem_info()
            .map(|(_, total)| total as u64)
            .unwrap_or(DEFAULT_VRAM_BUDGET_BYTES);
        let vram_budget_bytes = config.vram_budget_bytes.unwrap_or(physical_total_vram_bytes);
        let vmm_scratch_reserve_bytes = vmm_scratch_reserve_bytes(
            physical_total_vram_bytes.max(vram_budget_bytes),
            crate::v1::ctx::SCRATCH_VMM_GRANULARITY_BYTES,
        );

        let argmax_f32_nan_safe =
            probe_argmax_f32_nan_safe(&driver, device, compute_stream, &ops);

        let eng = Arc::new_cyclic(|weak_eng: &Weak<Self>| {
            let weak_for_hook = weak_eng.clone();
            let hook_name = format!("gpu{}:strassen_engine_ephemera", config.device);
            let ephemera_guard = varena_device.register_hook(Arc::new(
                varena::FnReclaimHook::new(hook_name, varena::HookPriority::WarmCache, move |_| {
                    if let Some(e) = weak_for_hook.upgrade() {
                        return e.release_ephemeral_buffers_from_reclaim_hook() as usize;
                    }
                    0
                })
                .with_owner_id(varena_owner.id()),
            ));
            Self {
                arch,
                device_ordinal: config.device,
                sm_count,
                vram_budget_bytes,
                next_weight_group_token: AtomicU64::new(1),
                scratch_slab_epoch: AtomicU64::new(0),
                planned_denoise_steps: AtomicUsize::new(0),
                weight_group_tokens: Mutex::new(HashMap::new()),
                backend: EngineBackend::Cuda(Box::new(CudaEngineInner {
                    lora_cache: Mutex::new(HashMap::new()),
                    conv_ohwi_cache: Mutex::new(HashMap::new()),
                    bicubic_weights_cache: Mutex::new(HashMap::new()),
                    conv_im2col_buf: Mutex::new(None),
                    conv_out_buf: Mutex::new(None),
                    conv_slabs_unmapped: AtomicBool::new(false),
                    conv_scratch_generation: AtomicU64::new(0),
                    vram_budget_bytes,
                    cublas_workspace,
                    active_scratch_leases: Mutex::new(HashMap::new()),
                    active_conv_leases: Mutex::new(HashMap::new()),
                    scratch_slabs: Mutex::new(HashMap::new()),
                    auto_pinned_regions: Mutex::new(HashMap::new()),
                    evicted_auto_pin_groups: Mutex::new(HashSet::new()),
                    auto_pins_evicted: AtomicBool::new(false),
                    capturing: AtomicBool::new(false),
                    active_baked_fp: AtomicU64::new(0),
                    planned_denoise_steps: AtomicUsize::new(0),
                    baked_block_overlays: Mutex::new(HashMap::new()),
                    baked_block_no_targets: Mutex::new(HashSet::new()),
                    weight_regions: Mutex::new(HashMap::new()),
                    vmm_plans: VmmPlanRegistry::default(),
                    graph_slots: Mutex::new(GraphSlotTable::new(config.max_graph_slots)),
                    max_graph_slots: config.max_graph_slots,
                    cublas,
                    ops,
                    argmax_f32_nan_safe,
                    conv_vae_ops,
                    varena_upload,
                    varena_owner,
                    varena_device: Arc::clone(&varena_device),
                    _reclaim_hooks: vec![ephemera_guard],
                    device,
                    context,
                    vmm_scratch_supported,
                    vmm_scratch_reserve_bytes,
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
            next_weight_group_token: AtomicU64::new(1),
            scratch_slab_epoch: AtomicU64::new(0),
            planned_denoise_steps: AtomicUsize::new(0),
            weight_group_tokens: Mutex::new(HashMap::new()),
            backend: EngineBackend::Metal(Box::new(MetalEngineInner {
                scratch_slabs: Mutex::new(HashMap::new()),
                weight_groups: Mutex::new(HashMap::new()),
                host_buf_cache: Mutex::new(MetalHostBufCache::default()),
                scratch_generation: AtomicU64::new(0),
                ctx,
            })),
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
        matches!(self.backend, EngineBackend::Cpu(_))
    }

    /// Returns `true` when CUDA demand-paged VMM streaming is enabled on this engine
    /// (unconditionally `true` for every CUDA engine).
    #[inline]
    pub fn use_vmm_streaming(&self) -> bool {
        self.is_cuda()
    }

    /// Returns `true` when this engine's loaded CUDA sidecar exports Category B Sol block-sparse
    /// attention (`strassen_attn_sol_workspace_bytes` + `strassen_attn_sol_bf16`).
    #[inline]
    pub fn has_sol_attn(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            matches!(&self.backend, EngineBackend::Cuda(c) if c.ops.has_sol_attn())
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// Deactivate all active `varena::plan::Plan`s registered by [`crate::v1::weights::StreamedBlocks`]
    /// on this engine and drain background lookahead prefetching without dropping host-RAM weights
    /// or VA reservations.
    ///
    /// Safe no-op on CPU / Metal.
    pub fn deactivate_vmm_plans(&self) {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            let _ctx = cuda.driver.push_context(cuda.context).ok();
            cuda.deactivate_vmm_plans();
        }
    }

    /// Return an RAII guard that calls [`Self::deactivate_vmm_plans`] on drop (covering normal
    /// denoise completion, early cancellation, and error paths) so a denoise `varena::plan::Plan`
    /// never leaks into VAE decode or across warm invokes / model switches.
    pub fn denoise_plan_guard(self: &Arc<Self>) -> DenoisePlanGuard {
        DenoisePlanGuard {
            engine: Arc::clone(self),
        }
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
            let guard = c.varena_device.register_hook(Arc::new(CallbackWarmReclaimHook {
                name: name.into(),
                // Pre-invoke relief protects engines belonging to the incoming
                // construction. Its idle session is about to be used again.
                owner_id: c.varena_owner.id(),
                reclaimable_fn,
                reclaim_fn,
            }));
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

    /// Measured fixed CUDA runtime/cuBLAS workspace bytes owned by this engine (`0` on CPU).
    pub fn cuda_workspace_overhead_bytes(&self) -> u64 {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(c) = &self.backend {
            return c.cublas_workspace.bytes() as u64;
        }
        0
    }

    /// Number of cached cuBLASLt matmul plans (`0` on CPU).
    pub fn cublas_cached_plans(&self) -> usize {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(c) = &self.backend {
            return c.cublas.cached_plan_count();
        }
        0
    }

    /// Monotonic epoch bumped whenever [`Self::release_ephemeral_buffers`] clears `scratch_slabs`.
    #[inline]
    pub fn scratch_slab_epoch(&self) -> u64 {
        self.scratch_slab_epoch.load(Ordering::Acquire)
    }

    /// Record the planned denoising step count for the active generation run so
    /// [`choose_lora_execution_mode`] uses the actual step count (e.g., 1–3 steps ->
    /// `LiveLowRank`, 4+ quantized steps -> `EagerBake`) rather than a hardcoded `20`.
    /// Passing `None` resets to [`DEFAULT_LORA_EXECUTION_STEPS`].
    pub fn set_planned_denoise_steps(&self, steps: Option<usize>) {
        let encoded = steps.map_or(0, |s| s.max(1));
        self.planned_denoise_steps.store(encoded, Ordering::Release);
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(ref cuda) = self.backend {
            cuda.set_planned_denoise_steps(encoded);
        }
    }

    /// Effective denoising step count used for [`choose_lora_execution_mode`] decisions
    /// ([`DEFAULT_LORA_EXECUTION_STEPS`] when unspecified).
    #[inline]
    pub fn planned_denoise_steps(&self) -> usize {
        let raw = self.planned_denoise_steps.load(Ordering::Acquire);
        if raw == 0 {
            DEFAULT_LORA_EXECUTION_STEPS
        } else {
            raw
        }
    }

    /// Monotonic scratch-buffer reallocation generation for Engine-owned Conv2d scratch.
    ///
    /// Any increment invalidates captured [`crate::v1::graph::StepGraph`] slots whose
    /// `CUgraphExec` may have baked now-freed scratch device virtual addresses.
    pub fn graph_scratch_generation(&self) -> u64 {
        match &self.backend {
            EngineBackend::Cpu(cpu) => cpu.scratch_generation.load(Ordering::Acquire),
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => cuda.conv_scratch_generation.load(Ordering::Acquire),
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => metal.scratch_generation.load(Ordering::Acquire),
        }
    }

    /// Whether cuDNN scratch cannot silently reallocate behind captured CUDA graphs.
    ///
    /// Since P0.37 removed cuDNN's hidden per-device fallback workspace completely (every cuDNN
    /// op takes explicit caller-owned workspace/scratch), CUDA engines always uphold this invariant.
    pub fn has_cudnn_scratch_generation(&self) -> bool {
        self.is_cuda()
    }

    /// Whether runtime-loaded cuDNN 9 bottom-right causal Flash SDPA is available on this engine.
    pub fn has_cudnn_sdpa_causal(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            let _ = self.bind_current_thread_context();
            return cuda.ops.cudnn_sdpa_causal_available();
        }
        false
    }

    /// Snapshot live CUDA SDPA sidecar capabilities for [`crate::v1::nn::attention::select_cuda_sdpa_kernel`].
    #[cfg(feature = "cuda")]
    pub(crate) fn cuda_sdpa_caps(&self) -> crate::v1::nn::attention::CudaSdpaCaps {
        if let EngineBackend::Cuda(cuda) = &self.backend {
            let _ = self.bind_current_thread_context();
            crate::v1::nn::attention::CudaSdpaCaps::from_ops(&cuda.ops, cuda.conv_vae_ops.is_some())
        } else {
            crate::v1::nn::attention::CudaSdpaCaps::default()
        }
    }

    /// Whether the active CUDA sidecar exports `strassen_row_softmax_bf16`.
    pub fn has_row_softmax_bf16(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            return cuda.ops.has_row_softmax_bf16();
        }
        false
    }

    /// Pre-warm cuDNN 9 NHWC Graph Conv2d plan and persistent NHWC scratch for an NCHW BF16
    /// convolution shape outside CUDA Graph capture (no-op on CPU or if cuDNN Conv2d is unavailable).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_cudnn_conv2d(
        &self,
        n: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        c_out: usize,
        kh: usize,
        kw: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: usize,
        pad_w: usize,
    ) -> bool {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            let _ = self.bind_current_thread_context();
            if cuda.ops.cudnn_conv2d_available() {
                return cuda
                    .ops
                    .cudnn_conv2d_prepare(
                        n as i32,
                        c_in as i32,
                        h_in as i32,
                        w_in as i32,
                        c_out as i32,
                        kh as i32,
                        kw as i32,
                        stride_h as i32,
                        stride_w as i32,
                        pad_h as i32,
                        pad_w as i32,
                        1,
                        1,
                    )
                    .is_ok();
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (
            n, c_in, h_in, w_in, c_out, kh, kw, stride_h, stride_w, pad_h, pad_w,
        );
        false
    }

    #[cfg(test)]
    pub(crate) fn bump_graph_scratch_generation_for_test(&self) {
        match &self.backend {
            EngineBackend::Cpu(cpu) => {
                cpu.scratch_generation.fetch_add(1, Ordering::AcqRel);
            }
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => {
                cuda.conv_scratch_generation.fetch_add(1, Ordering::AcqRel);
            }
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => {
                metal.scratch_generation.fetch_add(1, Ordering::AcqRel);
            }
        }
        self.scratch_slab_epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Snapshot live VMM residency & DMA telemetry (`None` on CPU/Metal).
    pub fn vmm_telemetry(&self) -> Option<VmmTelemetry> {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(c) = &self.backend {
            let st = c.varena_device.stats();
            let gran = c.varena_device.granularity().max(1);
            let h2d = c.varena_upload.h2d_bytes_moved();
            return Some(VmmTelemetry {
                resident_bytes: st.resident_bytes as u64,
                filled_bytes: st.filled_bytes,
                evictions: st.evictions,
                active_regions: st.regions,
                leaked_pages: (st.resident_bytes / gran) as u64,
                h2d_bytes_moved: h2d,
            });
        }
        None
    }

    /// Query VMM device residency telemetry for `device` (useful after dropping a runner to verify
    /// zero leaked regions/pages).
    pub fn vmm_device_telemetry(#[allow(unused_variables)] device: i32) -> Option<VmmTelemetry> {
        #[cfg(feature = "cuda")]
        if let Ok(vdev) = varena::GpuMemoryManager::open(device) {
            let st = vdev.stats();
            let gran = vdev.granularity().max(1);
            return Some(VmmTelemetry {
                resident_bytes: st.resident_bytes as u64,
                filled_bytes: st.filled_bytes,
                evictions: st.evictions,
                active_regions: st.regions,
                leaked_pages: (st.resident_bytes / gran) as u64,
                h2d_bytes_moved: 0,
            });
        }
        None
    }

    /// Execute a splittable GPU operation at the coarsest (fastest) granularity that fits live
    /// VRAM without OOM, stepping down reactively on `Error::OutOfMemory` via `varena::run_adaptive`
    /// on CUDA (suppressing pinned-host spillover while stepping down, caching proven levels per
    /// `room_epoch`, releasing partial ephemeral scratch before each retry, and unlocking
    /// pinned-host spillover at the minimum atomic unit where `step_down(level).is_none()`).
    pub fn run_adaptive<L, T>(
        &self,
        site_key: impl Into<String>,
        max_level: L,
        step_down: impl Fn(L) -> Option<L>,
        mut execute: impl FnMut(L) -> Result<T>,
    ) -> Result<T>
    where
        L: Copy + Eq + Ord + Hash + fmt::Debug + Send + Sync + 'static,
    {
        let site_key = site_key.into();
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            struct EngineAdaptiveAdapter<'a, L, S, F> {
                engine: &'a Engine,
                site_key: String,
                max_level: L,
                step_down: S,
                execute: F,
                last_non_oom_err: Option<Error>,
                last_oom_err: Option<Error>,
            }
            impl<L, T, S, F> varena::AdaptiveOp for EngineAdaptiveAdapter<'_, L, S, F>
            where
                L: Copy + Eq + Ord + Hash + fmt::Debug + Send + Sync + 'static,
                S: Fn(L) -> Option<L>,
                F: FnMut(L) -> Result<T>,
            {
                type Level = L;
                type Output = T;

                fn site_key(&self) -> String {
                    self.site_key.clone()
                }

                fn max_level(&self) -> Self::Level {
                    self.max_level
                }

                fn step_down(&self, current: Self::Level) -> Option<Self::Level> {
                    (self.step_down)(current)
                }

                fn execute(
                    &mut self,
                    level: Self::Level,
                    _scope: &mut varena::WorkingScope<'_>,
                ) -> varena::Result<Self::Output> {
                    match (self.execute)(level) {
                        Ok(out) => Ok(out),
                        Err(err @ Error::OutOfMemory(_)) => {
                            if let Some(next) = (self.step_down)(level) {
                                tracing::warn!(
                                    site = %self.site_key,
                                    failed_level = ?level,
                                    next_level = ?next,
                                    error = %err,
                                    "reactive OOM step-down via varena::run_adaptive; releasing partial scratch and retrying"
                                );
                                self.engine.release_ephemeral_buffers();
                                let _ = self.engine.release_cudnn_scratch();
                            }
                            self.last_oom_err = Some(err);
                            Err(varena::Error::OutOfMemory { requested_bytes: 0 })
                        }
                        Err(
                            err @ Error::ForeignMemoryPressure {
                                requested_bytes,
                                available_driver_bytes,
                                cap_remaining_bytes,
                                foreign_used_bytes,
                            },
                        ) => {
                            self.last_non_oom_err = Some(err);
                            Err(varena::Error::ForeignMemoryPressure {
                                requested_bytes,
                                available_driver_bytes,
                                cap_remaining_bytes,
                                foreign_used_bytes,
                            })
                        }
                        Err(err) => {
                            self.last_non_oom_err = Some(err);
                            Err(varena::Error::Invalid("strassen adaptive op failed"))
                        }
                    }
                }
            }

            let mut adapter = EngineAdaptiveAdapter {
                engine: self,
                site_key,
                max_level,
                step_down,
                execute,
                last_non_oom_err: None,
                last_oom_err: None,
            };
            return match varena::run_adaptive(
                &cuda.varena_owner,
                cuda.compute_stream.raw() as u64,
                &mut adapter,
            ) {
                Ok(out) => Ok(out),
                Err(verr) => {
                    if let Some(err) = adapter.last_non_oom_err.take() {
                        Err(err)
                    } else if let Some(err) = adapter.last_oom_err.take() {
                        Err(err)
                    } else {
                        Err(map_varena_err(verr))
                    }
                }
            };
        }

        let mut level = max_level;
        loop {
            match execute(level) {
                Ok(out) => return Ok(out),
                Err(err @ Error::OutOfMemory(_)) => {
                    let Some(next) = step_down(level) else {
                        return Err(err);
                    };
                    if next >= level {
                        return Err(Error::Config(format!(
                            "adaptive op {site_key:?} step_down must return a strictly smaller level (got {next:?} >= {level:?})"
                        )));
                    }
                    tracing::warn!(
                        site = %site_key,
                        failed_level = ?level,
                        next_level = ?next,
                        error = %err,
                        "reactive OOM step-down; releasing partial scratch and retrying"
                    );
                    self.release_ephemeral_buffers();
                    let _ = self.release_cudnn_scratch();
                    level = next;
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Targeted per-engine VMM weight reclaim: unmaps and releases ONLY the idle, unpinned
    /// `varena::Region` physical VRAM pages owned by this `Engine`'s `weight_regions` while
    /// leaving every sibling model's resident VMM pages untouched.
    ///
    /// Virtual address reservations and pre-packed host-RAM weight backing remain intact so
    /// re-promoting this model reloads over PCIe into identical VAs with zero graph recapture.
    /// Returns exact physical bytes released (`0` on CPU / Metal).
    pub fn reclaim_own_vmm_weights(&self) -> usize {
        self.reclaim_own_vmm_weights_deficit(|_| usize::MAX)
    }

    /// Deficit-sized per-engine VMM weight reclaim stopping once at least `target_bytes` of
    /// physical VRAM have been reclaimed (leaving early / already-resident blocks warm in VRAM).
    ///
    /// Returns exact physical bytes released (`0` on CPU / Metal or when `target_bytes == 0`).
    pub fn reclaim_own_vmm_weights_up_to(&self, target_bytes: usize) -> usize {
        if target_bytes == 0 {
            return 0;
        }
        self.reclaim_own_vmm_weights_deficit(|freed| target_bytes.saturating_sub(freed))
    }

    /// Deficit-sized per-engine VMM weight reclaim driven by a caller-provided
    /// `remaining_shortfall(freed_so_far)` callback (which may re-query live free VRAM between
    /// eviction batches).
    ///
    /// Prioritizes victims in eviction-friendly order:
    /// 1. `StreamedBlock` before `PinnedShared` (preserving shared embedders/norms/final heads),
    /// 2. Already host-backed (pinned or packed) regions before unpinned Direct-backed regions,
    /// 3. Farthest-next-use / highest trailing block index first (e.g. `blocks.49` before
    ///    `blocks.0`) so early blocks run at full VRAM speed while `varena` prefetches late blocks.
    ///
    /// Batched D2H pinned capture (Trigger 2) runs ONLY for the evicted batch, stopping as soon as
    /// `remaining_shortfall(freed_so_far) == 0`. Returning `usize::MAX` performs a full single-batch
    /// reclaim of all regions owned by this engine (identical to [`Self::reclaim_own_vmm_weights`]).
    pub fn reclaim_own_vmm_weights_deficit(&self, mut remaining_shortfall: impl FnMut(usize) -> usize) -> usize {
        let initial_shortfall = remaining_shortfall(0);
        if initial_shortfall == 0 {
            return 0;
        }
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            let _ctx = cuda.driver.push_context(cuda.context).ok();
            cuda.deactivate_vmm_plans();
            let _ = cuda.sync_compute_stream();
            let _ = cuda.driver.synchronize_stream(cuda.copy_stream);
            let _ = cuda.varena_upload.sync_copy_stream();
            cuda.release_auto_pinned_regions(true);
            enum EvictableRegion {
                Base(Arc<BoundBlockRegion>),
                Baked(Arc<BakedBlockOverlay>),
            }

            let mut evictables: Vec<EvictableRegion> = {
                let map = cuda
                    .weight_regions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                map.values().cloned().map(EvictableRegion::Base).collect()
            };
            {
                let overlays = cuda
                    .baked_block_overlays
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                evictables.extend(overlays.values().cloned().map(EvictableRegion::Baked));
            }
            if evictables.is_empty() {
                return 0;
            }

            let full_reclaim = initial_shortfall == usize::MAX;
            let mut candidates: Vec<VmmEvictCandidate> = Vec::with_capacity(evictables.len());
            for (index, item) in evictables.iter().enumerate() {
                match item {
                    EvictableRegion::Base(bound) => {
                        let Some(region) = bound.varena_region() else {
                            continue;
                        };
                        let holds = region.holds_contents();
                        let resident_bytes = if holds {
                            region.rounded_bytes()
                        } else {
                            0
                        };
                        if !full_reclaim && resident_bytes == 0 {
                            continue;
                        }
                        if bound.needs_pinned_host_capture().is_some() {
                            let _ = bound.try_attach_existing_pool_pinned();
                        }
                        candidates.push(VmmEvictCandidate {
                            index,
                            region_id: region.id(),
                            name: bound.layout.name.clone(),
                            is_pinned_shared: bound.layout.kind == BlockGroupKind::PinnedShared,
                            has_host_backing: bound.needs_pinned_host_capture().is_none(),
                            resident_bytes,
                        });
                    }
                    EvictableRegion::Baked(overlay) => {
                        let holds = overlay.region.holds_contents();
                        let resident_bytes = if holds {
                            overlay.region.rounded_bytes()
                        } else {
                            0
                        };
                        if !full_reclaim && resident_bytes == 0 {
                            continue;
                        }
                        candidates.push(VmmEvictCandidate {
                            index,
                            region_id: overlay.region.id(),
                            name: overlay.group.clone(),
                            is_pinned_shared: overlay.is_pinned_shared,
                            has_host_backing: overlay.has_host_buf(),
                            resident_bytes,
                        });
                    }
                }
            }
            if candidates.is_empty() {
                return 0;
            }
            sort_vmm_evict_candidates(&mut candidates);

            let total_candidates = candidates.len();
            let mut evicted_regions = 0usize;
            let pinned_budget = crate::raw_weights::global_pinned_host_budget();
            let mut first_batch = true;
            let total_released = run_deficit_eviction_batches(
                &candidates,
                |freed| {
                    if first_batch {
                        first_batch = false;
                        initial_shortfall
                    } else if full_reclaim {
                        usize::MAX
                    } else {
                        remaining_shortfall(freed)
                    }
                },
                |batch_candidates| {
                    // Trigger 2 (Fast D2H Capture before demotion): for resident Direct-backed or
                    // CoW-baked VMM regions in THIS batch that do not yet hold a cached host slab,
                    // copy them from VRAM -> pinned host RAM via one batched `cuMemcpyDtoHAsync_v2`
                    // pass on `copy_stream` (one `stream_synchronize` per batch), gated strictly by
                    // GlobalPinnedHostBudget AND live `host::admission >= alloc_len + 6 GiB`.
                    let batch_ids: Vec<u64> =
                        batch_candidates.iter().map(|c| c.region_id).collect();
                    let mut batch = PinnedDtoHBatch::new(Arc::clone(&cuda.driver), cuda.copy_stream);
                    for cand in batch_candidates {
                        match &evictables[cand.index] {
                            EvictableRegion::Base(bound) => {
                                let Some(alloc_len) = bound.needs_pinned_host_capture() else {
                                    continue;
                                };
                                if bound.try_attach_existing_pool_pinned() {
                                    continue;
                                }
                                if !crate::raw_weights::live_host_admission_allows_pin(alloc_len) {
                                    let _ = crate::raw_weights::evict_pinned_host_slabs_to_fit_excluding(
                                        alloc_len,
                                        bound.pinned_owner_tag(),
                                    );
                                    if !crate::raw_weights::live_host_admission_allows_pin(alloc_len) {
                                        break;
                                    }
                                }
                                if pinned_budget.remaining_bytes() < alloc_len {
                                    let _ = crate::raw_weights::evict_pinned_host_slabs_to_fit_excluding(
                                        alloc_len,
                                        bound.pinned_owner_tag(),
                                    );
                                }
                                let Some(pin) = bound.begin_d2h_capture_pin(cuda.copy_stream) else {
                                    continue;
                                };
                                match batch.alloc_and_enqueue_budgeted(
                                    bound.stable_va,
                                    alloc_len,
                                    pinned_budget,
                                    (EvictableRegion::Base(Arc::clone(bound)), ActiveWeightPin::from_base(pin)),
                                ) {
                                    Ok(true) => {}
                                    Ok(false) => break,
                                    Err(err) => {
                                        tracing::debug!(
                                            region = %bound.layout.name,
                                            error = %err,
                                            "skipping remaining D2H pinned captures on demotion"
                                        );
                                        break;
                                    }
                                }
                            }
                            EvictableRegion::Baked(overlay) => {
                                let Some(alloc_len) = overlay.needs_pinned_host_capture() else {
                                    continue;
                                };
                                if !crate::raw_weights::live_host_admission_allows_pin(alloc_len) {
                                    let _ = crate::raw_weights::evict_pinned_host_slabs_to_fit_excluding(
                                        alloc_len,
                                        None,
                                    );
                                    if !crate::raw_weights::live_host_admission_allows_pin(alloc_len) {
                                        break;
                                    }
                                }
                                if pinned_budget.remaining_bytes() < alloc_len {
                                    let _ = crate::raw_weights::evict_pinned_host_slabs_to_fit_excluding(
                                        alloc_len,
                                        None,
                                    );
                                }
                                let Some(raw_pin) = overlay.region.try_pin().ok().flatten() else {
                                    continue;
                                };
                                let pin = ActiveWeightPin::from_baked_pin(raw_pin, cuda.copy_stream);
                                match batch.alloc_and_enqueue_budgeted(
                                    overlay.stable_va(),
                                    alloc_len,
                                    pinned_budget,
                                    (EvictableRegion::Baked(Arc::clone(overlay)), pin),
                                ) {
                                    Ok(true) => {}
                                    Ok(false) => break,
                                    Err(err) => {
                                        tracing::debug!(
                                            region = %overlay.group,
                                            error = %err,
                                            "skipping remaining D2H pinned captures on baked overlay demotion"
                                        );
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if !batch.is_empty() {
                        match batch.finish() {
                            Ok(captured) => {
                                let captured_regions = captured.len();
                                let mut captured_bytes = 0usize;
                                for (buf, (item, pin)) in captured {
                                    captured_bytes = captured_bytes.saturating_add(buf.len());
                                    match item {
                                        EvictableRegion::Base(bound) => {
                                            bound.attach_captured_pinned_buf(buf);
                                        }
                                        EvictableRegion::Baked(overlay) => {
                                            overlay.attach_captured_pinned_buf(buf);
                                        }
                                    }
                                    drop(pin);
                                }
                                tracing::debug!(
                                    captured_regions,
                                    captured_mib = captured_bytes / (1024 * 1024),
                                    "captured demoted VMM weight regions into pinned host RAM via batched D2H"
                                );
                            }
                            Err(err) => {
                                tracing::debug!(
                                    error = %err,
                                    "batched D2H pinned capture sync failed; continuing VMM reclaim"
                                );
                            }
                        }
                    }
                    evicted_regions = evicted_regions.saturating_add(batch_ids.len());
                    cuda.varena_device
                        .reclaim_regions_on_stream(&batch_ids, true, cuda.compute_stream.as_u64())
                        .unwrap_or(0)
                },
            );
            if !full_reclaim && evicted_regions > 0 {
                tracing::debug!(
                    evicted_regions,
                    retained_regions = total_candidates.saturating_sub(evicted_regions),
                    total_candidates,
                    reclaimed_mib = total_released >> 20,
                    target_mib = initial_shortfall >> 20,
                    "deficit-sized VMM weight reclaim stopped early after meeting headroom shortfall"
                );
            }
            return total_released;
        }
        0
    }

    /// Drop clean re-bakeable host-RAM buffers on this engine's `BakedBlockOverlay`s up to `target_bytes`.
    pub fn release_baked_overlay_host_cache(&self, target_bytes: usize) -> usize {
        if target_bytes == 0 { return 0; }
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            let overlays: Vec<_> = cuda.baked_block_overlays.lock().unwrap_or_else(|e| e.into_inner()).values().cloned().collect();
            if overlays.iter().any(|o| o.has_host_buf()) {
                let _ctx = cuda.driver.push_context(cuda.context).ok();
                let _ = cuda.driver.synchronize_stream(cuda.copy_stream);
                let _ = cuda.varena_upload.sync_copy_stream();
            }
            return overlays.into_iter().fold(0usize, |freed, o| {
                if freed >= target_bytes || !o.has_host_buf() || o.is_pinned_ready() { freed }
                else { freed.saturating_add(o.drop_host_buf_preserving_invariants()) }
            });
        }
        0
    }

    /// Compatibility no-op (`P0.37`): cuDNN holds zero persistent per-device fallback workspace
    /// (every cuDNN call uses explicit caller-owned workspace/scratch).
    pub fn release_cudnn_scratch(&self) -> bool {
        false
    }

    /// Drop all copy-on-write quantized baked weight overlays (`Fp8Rowwise`, `Int8ConvRot`,
    /// `Nvfp4`), instantly reverting back to the untouched immutable `varena` base weights with
    /// zero ULP drift and zero PCIe/NVMe reload.
    ///
    /// Synchronizes streams and destroys any captured `CUgraphExec` handles that may have
    /// referenced the freed overlay pointers. Returns the number of overlay entries dropped
    /// (`0` on CPU/Metal or when no quantized overlays are cached).
    pub fn clear_baked_quant_weights(&self) -> usize {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            let _ctx = cuda.driver.push_context(cuda.context).ok();
            return cuda.reset_baked_block_overlays(0);
        }
        0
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

    /// Destroy ONLY instantiated `CUgraphExec` slots whose `(slot_idx, slot_gen)` lease still
    /// matches [`GraphSlotTable`] and recycle them cleanly (`cr-416` N8).
    ///
    /// Stale leases (e.g., slots already LRU-evicted and reassigned to another live `StepGraph`)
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

    /// Trim LRU / dead-owner CUDA graph slots down to `target_active`, tearing down evicted executables.
    pub fn trim_graph_slots(&self, #[allow(unused_variables)] target_active: usize) -> usize {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            let evicted = cuda.graph_slots.lock().unwrap_or_else(|e| e.into_inner()).trim_to(target_active);
            if !evicted.is_empty() {
                let _ = cuda.sync_compute_stream();
                if let Ok(mut rt) = cuda.runtime.lock() { rt.destroy_block_graph_slots(&evicted); }
                let _ = cuda.driver.device_graph_mem_trim(cuda.device);
            }
            return evicted.len();
        }
        0
    }

    /// Exact live ephemeral GPU bytes currently mapped/allocated on this engine across
    /// `scratch_slabs` (`VmmScratchSlab` + fallback slabs), `conv_im2col_buf`, `conv_out_buf`,
    /// `lora_cache`, `conv_ohwi_cache`, and `bicubic_weights_cache`.
    pub fn ephemeral_vram_bytes(&self) -> u64 {
        match &self.backend {
            EngineBackend::Cpu(cpu) => {
                #[allow(unused_mut)]
                let mut total = cpu
                    .scratch_slabs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .values()
                    .map(|v| v.len() as u64)
                    .fold(0u64, u64::saturating_add);
                #[cfg(test)]
                if let Some(ref vmm_test) = cpu.vmm_test {
                    total = total.saturating_add(
                        vmm_test
                            .slabs
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .values()
                            .map(|s| s.mapped_bytes() as u64)
                            .fold(0u64, u64::saturating_add),
                    );
                }
                total
            }
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => {
                let mut total = 0u64;
                total = total.saturating_add(
                    cuda.scratch_slabs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .values()
                        .map(|s| s.mapped_bytes() as u64)
                        .fold(0u64, u64::saturating_add),
                );
                if let Some(ref s) = *cuda
                    .conv_im2col_buf
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                {
                    total = total.saturating_add(s.mapped_bytes() as u64);
                }
                if let Some(ref s) = *cuda.conv_out_buf.lock().unwrap_or_else(|e| e.into_inner()) {
                    total = total.saturating_add(s.mapped_bytes() as u64);
                }
                total = total.saturating_add(
                    cuda.lora_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .values()
                        .map(|(a, b)| (a.bytes() as u64).saturating_add(b.bytes() as u64))
                        .fold(0u64, u64::saturating_add),
                );
                total = total.saturating_add(
                    cuda.conv_ohwi_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .values()
                        .map(|b| b.bytes() as u64)
                        .fold(0u64, u64::saturating_add),
                );
                total = total.saturating_add(
                    cuda.bicubic_weights_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .values()
                        .map(|b| b.bytes() as u64)
                        .fold(0u64, u64::saturating_add),
                );
                total
            }
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => {
                let slabs: u64 = metal
                    .scratch_slabs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .values()
                    .map(|b| b.len() as u64)
                    .fold(0u64, u64::saturating_add);
                slabs
            }
        }
    }

    /// Exact live GPU weight bytes currently resident in VRAM for this engine's registered
    /// `weight_regions` and copy-on-write `baked_block_overlays` (counting `varena::Region`s
    /// currently `is_resident() == Ok(true)` plus standalone `DeviceBuf`-backed regions).
    pub fn vmm_weight_vram_bytes(&self) -> u64 {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            let base_bytes = {
                let map = cuda
                    .weight_regions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                map.values()
                    .map(|bound| match bound.varena_region() {
                        Some(region) => {
                            if region.holds_contents() {
                                region.rounded_bytes() as u64
                            } else {
                                0
                            }
                        }
                        None => bound.layout.aligned_bytes,
                    })
                    .fold(0u64, u64::saturating_add)
            };
            let baked_bytes = {
                let overlays = cuda
                    .baked_block_overlays
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                overlays
                    .values()
                    .map(|overlay| {
                        if overlay.region.holds_contents() {
                            overlay.region.rounded_bytes() as u64
                        } else {
                            0
                        }
                    })
                    .fold(0u64, u64::saturating_add)
            };
            return base_bytes.saturating_add(baked_bytes);
        }
        0
    }

    /// Resident VMM weight bytes on this engine that do NOT yet have a cached pinned host slab
    /// (i.e. bytes requiring new pinned host-RAM allocation during D2H capture on
    /// [`Self::reclaim_own_vmm_weights`]). Returns `0` when all resident regions already hold
    /// pinned host backing (e.g. Invoke #2+ after D2H capture) or on CPU / Metal.
    pub fn unpinned_vmm_weight_vram_bytes(&self) -> u64 {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            let base_unpinned = {
                let map = cuda
                    .weight_regions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                map.values()
                    .map(|bound| match bound.varena_region() {
                        Some(region) if region.holds_contents() => {
                            bound.needs_pinned_host_capture().unwrap_or(0) as u64
                        }
                        _ => 0,
                    })
                    .fold(0u64, u64::saturating_add)
            };
            let baked_unpinned = {
                let overlays = cuda
                    .baked_block_overlays
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                overlays
                    .values()
                    .map(|overlay| {
                        if overlay.region.holds_contents() {
                            overlay.needs_pinned_host_capture().unwrap_or(0) as u64
                        } else {
                            0
                        }
                    })
                    .fold(0u64, u64::saturating_add)
            };
            return base_unpinned.saturating_add(baked_unpinned);
        }
        0
    }

    /// Release ephemeral GPU scratch buffers via [`Self::release_ephemeral_buffers`] and return
    /// the exact ephemeral bytes freed.
    pub fn release_ephemeral_buffers_reporting(&self) -> u64 {
        let before = self.ephemeral_vram_bytes();
        let _ = self.release_ephemeral_buffers_inner(false);
        let after = self.ephemeral_vram_bytes();
        before.saturating_sub(after)
    }

    /// Reclaim-hook entrypoint (`HookPriority::WarmCache`): skips if this engine is capturing or
    /// actively executing a step with live scratch leases, never re-enters `varena::trim_fast()`,
    /// and credits ONLY synchronous non-`PersistentPool` VMM unmaps (returning `0` for
    /// `PersistentPool`-backed `DeviceBuf` drops so `varena` polls and credits their slabs once
    /// retirement fences complete).
    pub fn release_ephemeral_buffers_from_reclaim_hook(&self) -> u64 {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend
            && (cuda.capturing.load(Ordering::Acquire) || cuda.has_active_scratch_leases())
        {
            return 0;
        }
        self.release_ephemeral_buffers_inner(true)
    }

    /// Release ephemeral GPU scratch physical backing (`scratch_slabs`, `conv_im2col_buf`,
    /// `conv_out_buf`) while keeping `weight_regions` (including active `varena` `LoopPrefix`
    /// pins and `LoopPlan`s), `lora_cache`, `conv_ohwi_cache`, `bicubic_weights_cache`, and
    /// captured `CUgraphExec` block graphs intact for fast warm reuse (`2eb14e403`).
    ///
    /// When every active scratch & conv buffer is backed by a stable-VA [`VmmScratchSlab`],
    /// physical VRAM pages are unmapped via `cuMemUnmap` + `cuMemRelease` while preserving exact
    /// virtual address reservations — so captured `CUgraphExec` block graphs survive
    /// `release_ephemera_on` / `Map(Level::Ram)` -> `Map(Level::Gpu)` swaps with **zero graph
    /// recapture** even when runtime LoRA / conv weight caches are populated!
    ///
    /// Always bumps `scratch_slab_epoch` so live [`crate::v1::ctx::StepCtx`] instances remap
    /// physical pages back into the identical VAs before executing any kernel or `cuGraphLaunch`.
    /// Only destroys captured graphs and bumps `graph_scratch_generation` when a genuine non-VMM
    /// (`cuMemAlloc`) scratch/conv fallback buffer is freed or a VMM unmap fails.
    pub fn release_ephemeral_buffers(&self) {
        let _ = self.release_ephemeral_buffers_inner(false);
    }

    fn release_ephemeral_buffers_inner(
        &self,
        #[allow(unused_variables)] from_reclaim_hook: bool,
    ) -> u64 {
        let vmm_unmapped_bytes = match &self.backend {
            EngineBackend::Cpu(cpu) => {
                cpu.scratch_slabs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                #[cfg(test)]
                let unmapped = if let Some(ref vmm_test) = cpu.vmm_test {
                    let mut any_non_vmm_freed = !vmm_test
                        .raw_fallback_arenas
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_empty();
                    let mut vmm_slabs =
                        vmm_test.slabs.lock().unwrap_or_else(|e| e.into_inner());
                    let mut unmapped_vmm = 0u64;
                    vmm_slabs.retain(|_, slab| match slab.unmap_physical() {
                        Ok(bytes) => {
                            unmapped_vmm = unmapped_vmm.saturating_add(bytes as u64);
                            true
                        }
                        Err(_) => {
                            any_non_vmm_freed = true;
                            false
                        }
                    });
                    if any_non_vmm_freed {
                        cpu.scratch_generation.fetch_add(1, Ordering::AcqRel);
                    }
                    unmapped_vmm
                } else {
                    cpu.scratch_generation.fetch_add(1, Ordering::AcqRel);
                    0
                };
                #[cfg(not(test))]
                let unmapped = {
                    cpu.scratch_generation.fetch_add(1, Ordering::AcqRel);
                    0
                };
                unmapped
            }
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => {
                // Push this engine's retained CUDA primary context before syncing streams or
                // unmapping idle VMM scratch chunks — callers (e.g. RPC/demote threads) may have
                // no active CUDA context bound.
                //
                // Owner decision (2026-12-21, tracker `2eb14e403`): model cache, persistent
                // `varena` `LoopPrefix` residency, small weight-derived caches (`lora_cache`,
                // `conv_ohwi_cache`, `bicubic_weights_cache`), and captured `CUgraphExec`s with
                // stable VMM addresses are engine-owned and MUST NOT be wiped by ephemeral
                // scratch release (they are torn down explicitly by `clear_weight_regions` /
                // `reclaim_own_vmm_weights` / `DenoisePlanGuard`).
                let _ctx = cuda.driver.push_context(cuda.context).ok();
                let _ = cuda.sync_compute_stream();
                let _ = cuda.driver.synchronize_stream(cuda.copy_stream);
                let _ = cuda.varena_upload.sync_copy_stream();
                // Streams are now drained: for explicit demotion, release step scratch leases so
                // idle VMM scratch arenas can unmap cleanly.
                if !from_reclaim_hook {
                    cuda.clear_active_scratch_leases();
                }
                cuda.release_auto_pinned_regions(true);

                let mut any_non_vmm_freed = false;
                let mut unmapped_vmm = 0u64;

                // 1. Unmap physical pages from VMM-backed scratch slabs STRICTLY OFF-LOCK while
                //    keeping their exact VA reservations intact; drop any raw `DeviceBuf` fallback slabs.
                let slab_snapshot: Vec<(u64, Arc<CudaScratchSlab>)> = {
                    let slabs = cuda.scratch_slabs.lock().unwrap_or_else(|e| e.into_inner());
                    slabs.iter().map(|(&id, s)| (id, Arc::clone(s))).collect()
                };
                let mut remove_ids = Vec::new();
                for (id, slab) in slab_snapshot {
                    match slab.as_ref() {
                        CudaScratchSlab::Vmm(vmm) => {
                            if vmm.is_in_use() {
                                continue;
                            }
                            match vmm.unmap_physical() {
                                Ok(bytes) => {
                                    unmapped_vmm = unmapped_vmm.saturating_add(bytes as u64);
                                }
                                Err(_) => {
                                    any_non_vmm_freed = true;
                                    remove_ids.push(id);
                                }
                            }
                        }
                        CudaScratchSlab::Raw(_) => {
                            any_non_vmm_freed = true;
                            remove_ids.push(id);
                        }
                    }
                }
                if !remove_ids.is_empty() {
                    let mut slabs = cuda.scratch_slabs.lock().unwrap_or_else(|e| e.into_inner());
                    for id in remove_ids {
                        slabs.remove(&id);
                    }
                }

                // 2. Unmap physical pages from VMM-backed conv2d scratch buffers STRICTLY OFF-LOCK
                //    while keeping their exact VA reservations intact; drop any raw `DeviceBuf` fallback.
                let mut unmapped_conv_vmm = false;
                let im2col_snap = cuda
                    .conv_im2col_buf
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                if let Some(slab) = im2col_snap {
                    let drop_im2col = match slab.as_ref() {
                        CudaScratchSlab::Vmm(vmm) => {
                            if vmm.mapped_bytes() > 0 && !vmm.is_in_use() {
                                match vmm.unmap_physical() {
                                    Ok(bytes) => {
                                        unmapped_vmm = unmapped_vmm.saturating_add(bytes as u64);
                                        unmapped_conv_vmm = true;
                                        false
                                    }
                                    Err(_) => {
                                        any_non_vmm_freed = true;
                                        true
                                    }
                                }
                            } else {
                                false
                            }
                        }
                        CudaScratchSlab::Raw(_) => {
                            any_non_vmm_freed = true;
                            true
                        }
                    };
                    if drop_im2col {
                        let mut im2col =
                            cuda.conv_im2col_buf.lock().unwrap_or_else(|e| e.into_inner());
                        if im2col
                            .as_ref()
                            .is_some_and(|cur| Arc::ptr_eq(cur, &slab))
                        {
                            let _ = im2col.take();
                        }
                    }
                }
                let out_snap = cuda
                    .conv_out_buf
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                if let Some(slab) = out_snap {
                    let drop_out = match slab.as_ref() {
                        CudaScratchSlab::Vmm(vmm) => {
                            if vmm.mapped_bytes() > 0 && !vmm.is_in_use() {
                                match vmm.unmap_physical() {
                                    Ok(bytes) => {
                                        unmapped_vmm = unmapped_vmm.saturating_add(bytes as u64);
                                        unmapped_conv_vmm = true;
                                        false
                                    }
                                    Err(_) => {
                                        any_non_vmm_freed = true;
                                        true
                                    }
                                }
                            } else {
                                false
                            }
                        }
                        CudaScratchSlab::Raw(_) => {
                            any_non_vmm_freed = true;
                            true
                        }
                    };
                    if drop_out {
                        let mut out_b = cuda.conv_out_buf.lock().unwrap_or_else(|e| e.into_inner());
                        if out_b.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, &slab)) {
                            let _ = out_b.take();
                        }
                    }
                }
                if unmapped_conv_vmm {
                    cuda.conv_slabs_unmapped.store(true, Ordering::Release);
                }

                // 3. Only destroy captured `CUgraphExec`s and bump `conv_scratch_generation` when
                //    non-stable-VA working buffers were actually freed. When all scratch slabs &
                //    conv buffers are stable-VA `VmmScratchSlab`, every baked VA (including
                //    preserved `lora_cache` / conv weight caches and VMM weights) stays identical!
                if any_non_vmm_freed {
                    if let Ok(mut rt) = cuda.runtime.lock() {
                        rt.destroy_block_graphs();
                    }
                    cuda.graph_slots
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clear();
                    cuda.conv_scratch_generation.fetch_add(1, Ordering::AcqRel);
                }
                // Trim unused physical VRAM trapped in the driver's per-device CUDA Graph mempool
                // and completed 2 MiB `PersistentPool` slabs (zero weight evictions). Skip calling
                // back into `varena::trim_fast()` when already running inside a `ReclaimHook`.
                let _ = cuda.driver.device_graph_mem_trim(cuda.device);
                if !from_reclaim_hook {
                    let _ = cuda
                        .varena_device
                        .trim_fast_on_stream(cuda.compute_stream.as_u64());
                }
                unmapped_vmm
            }
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => {
                let _ = metal.ctx.sync();
                metal
                    .scratch_slabs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                metal
                    .host_buf_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                metal.scratch_generation.fetch_add(1, Ordering::AcqRel);
                0
            }
        };
        self.scratch_slab_epoch.fetch_add(1, Ordering::AcqRel);
        vmm_unmapped_bytes
    }

    /// Release all registered weight regions, captured CUDA graphs, and cached conv/LoRA scratch
    /// buffers on this engine after draining GPU streams.
    ///
    /// Call after dropping model handles (e.g. UNet) and before loading the next stage (e.g. VAE)
    /// on memory-constrained GPUs (6 GiB floor) so 100% of prior weight VRAM is returned.
    pub fn clear_weight_regions(&self) {
        self.weight_group_tokens
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        match &self.backend {
            EngineBackend::Cpu(cpu) => {
                cpu.weight_bufs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                cpu.weight_seeds
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
            }
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => {
                let _ctx = cuda.driver.push_context(cuda.context).ok();
                cuda.deactivate_vmm_plans();
                let _ = cuda.sync_compute_stream();
                let _ = cuda.driver.synchronize_stream(cuda.copy_stream);
                let _ = cuda.varena_upload.sync_copy_stream();
                cuda.release_auto_pinned_regions(false);
                if let Ok(mut rt) = cuda.runtime.lock() {
                    rt.destroy_block_graphs();
                }
                cuda.graph_slots
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                cuda.lora_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                {
                    let drained_overlays: Vec<Arc<BakedBlockOverlay>> = {
                        let mut overlays = cuda
                            .baked_block_overlays
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        overlays.drain().map(|(_, v)| v).collect()
                    };
                    cuda.baked_block_no_targets
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clear();
                    cuda.active_baked_fp.store(0, Ordering::Release);
                    let mut ids = Vec::with_capacity(drained_overlays.len());
                    for overlay in &drained_overlays {
                        overlay.region.set_evict_capture_needed(false);
                        ids.push(overlay.region.id());
                    }
                    if !ids.is_empty() {
                        let _ = cuda.varena_device.reclaim_regions_on_stream(
                            &ids,
                            true,
                            cuda.compute_stream.as_u64(),
                        );
                    }
                    drop(drained_overlays);
                }
                cuda.conv_ohwi_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                cuda.bicubic_weights_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                let _ = cuda
                    .conv_im2col_buf
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take();
                let _ = cuda
                    .conv_out_buf
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take();
                cuda.conv_scratch_generation.fetch_add(1, Ordering::AcqRel);
                cuda.conv_slabs_unmapped.store(false, Ordering::Release);
                cuda.weight_regions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                let _ = cuda.driver.device_graph_mem_trim(cuda.device);
                let _ = cuda
                    .varena_device
                    .trim_fast_on_stream(cuda.compute_stream.as_u64());
            }
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => {
                let _ = metal.ctx.sync();
                metal
                    .weight_groups
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                metal
                    .host_buf_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                metal.scratch_generation.fetch_add(1, Ordering::AcqRel);
            }
        }
    }

    /// Record a unique ownership generation token for a newly bound weight group so
    /// [`Self::release_weight_group_if_token`] only drops the exact binding owned by the caller
    /// and never evicts a newer reload of the same group name.
    pub fn mark_weight_group(&self, group: &str) -> u64 {
        let token = self.next_weight_group_token.fetch_add(1, Ordering::Relaxed);
        self.weight_group_tokens
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(group.to_owned(), token);
        token
    }

    /// Release a single named weight group (`group`) from this engine if its active binding still
    /// matches `token` (returning `true` if released).
    ///
    /// On CUDA, drains `compute_stream`, `copy_stream`, and `varena_upload` strictly before
    /// dropping the `BoundBlockRegion` while leaving all other models' weight regions and captured
    /// graphs untouched.
    pub fn release_weight_group_if_token(&self, group: &str, token: u64) -> bool {
        let should_release = {
            let mut tokens = self
                .weight_group_tokens
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if tokens.get(group).copied() == Some(token) {
                tokens.remove(group);
                true
            } else {
                false
            }
        };
        if !should_release {
            return false;
        }
        self.release_weight_group_backing(group)
    }

    /// Unconditionally release a single named weight group (`group`) from this engine, draining
    /// GPU streams before dropping its backing region.
    pub fn release_weight_group(&self, group: &str) -> bool {
        self.weight_group_tokens
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(group);
        self.release_weight_group_backing(group)
    }

    fn release_weight_group_backing(&self, group: &str) -> bool {
        match &self.backend {
            EngineBackend::Cpu(cpu) => {
                let mut bufs = cpu.weight_bufs.lock().unwrap_or_else(|e| e.into_inner());
                let before = bufs.len();
                bufs.retain(|(g, _), _| g != group);
                let removed_bufs = bufs.len() != before;
                drop(bufs);
                let mut seeds = cpu.weight_seeds.lock().unwrap_or_else(|e| e.into_inner());
                let before_s = seeds.len();
                seeds.retain(|(g, _), _| g != group);
                removed_bufs || seeds.len() != before_s
            }
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => {
                let removed = {
                    let mut regions = cuda
                        .weight_regions
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    regions.remove(group)
                };
                if let Some(region) = removed {
                    let _ctx = cuda.driver.push_context(cuda.context).ok();
                    let _ = cuda.sync_compute_stream();
                    let _ = cuda.driver.synchronize_stream(cuda.copy_stream);
                    let _ = cuda.varena_upload.sync_copy_stream();
                    cuda.release_auto_pinned_group(group);
                    let removed_overlay = cuda
                        .baked_block_overlays
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(group);
                    cuda.baked_block_no_targets
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .retain(|(g, _)| g != group);
                    if let Some(overlay) = removed_overlay {
                        overlay.region.set_evict_capture_needed(false);
                        let _ = cuda.varena_device.reclaim_regions_on_stream(
                            &[overlay.region.id()],
                            true,
                            cuda.compute_stream.as_u64(),
                        );
                        drop(overlay);
                    }
                    let mut ohwi = cuda
                        .conv_ohwi_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if !ohwi.is_empty() {
                        if let Ok(mut rt) = cuda.runtime.lock() {
                            rt.destroy_block_graphs();
                        }
                        cuda.graph_slots
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .clear();
                        ohwi.clear();
                        cuda.conv_scratch_generation.fetch_add(1, Ordering::AcqRel);
                    }
                    drop(ohwi);
                    drop(region);
                    true
                } else {
                    false
                }
            }
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => {
                let removed = metal
                    .weight_groups
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(group);
                if let Some(wg) = removed {
                    let _ = metal.ctx.sync();
                    drop(wg);
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Number of currently bound weight regions (CUDA/Metal) or weight entries (CPU) on this engine.
    pub fn weight_region_count(&self) -> usize {
        match &self.backend {
            EngineBackend::Cpu(cpu) => cpu
                .weight_bufs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => cuda
                .weight_regions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => metal
                .weight_groups
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
        }
    }

    /// Fence pending GPU work on `compute_stream` and release idle scratch leases + auto-pinned
    /// weight regions for `arena_id` while preserving fixed-VA scratch reservations so `varena`
    /// Rung 2/3 and `Engine`'s `WarmCache` hook can reclaim idle memory between warm runs without
    /// invalidating captured `StepGraph` VAs.
    pub(crate) fn release_idle_run_leases(
        &self,
        #[allow(unused_variables)] arena_id: u64,
    ) -> Result<()> {
        match &self.backend {
            EngineBackend::Cpu(_) => Ok(()),
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => {
                let _ctx = cuda.driver.push_context(cuda.context).ok();
                cuda.sync_compute_stream()?;
                let _ = cuda.driver.synchronize_stream(cuda.copy_stream);
                let _ = cuda.varena_upload.sync_copy_stream();
                cuda.release_scratch_lease(arena_id);
                // Mark conv scratch eligible for lazy rematerialization in case Rung 3 tail-trims
                // idle VMM conv slabs before the next graph replay or conv2d launch.
                cuda.conv_slabs_unmapped.store(true, Ordering::Release);
                if !cuda.has_active_scratch_leases() {
                    cuda.release_auto_pinned_regions(true);
                }
                Ok(())
            }
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => metal.ctx.sync(),
        }
    }

    /// Fence pending GPU work and release ALL idle scratch leases (across every `StepCtx` bound to
    /// this `Engine`, including session-owned contexts such as audio VAE or pipeline contexts) and
    /// all auto-pinned weight regions while preserving fixed-VA scratch reservations and captured
    /// `StepGraph`s.
    ///
    /// Bumps [`Self::scratch_slab_epoch`] so every retained `StepCtx` bound to this `Engine`
    /// transparently verifies, remaps, and re-acquires its `ScratchUseGuard` lease on its next
    /// `begin_step()`, `alloc()`, or `StepGraph::run()`.
    pub fn release_all_idle_run_leases(&self) -> Result<()> {
        match &self.backend {
            EngineBackend::Cpu(_) => {
                self.scratch_slab_epoch.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => {
                if cuda.capturing.load(Ordering::Acquire) {
                    return Ok(());
                }
                let _ctx = cuda.driver.push_context(cuda.context).ok();
                cuda.sync_compute_stream()?;
                let _ = cuda.driver.synchronize_stream(cuda.copy_stream);
                let _ = cuda.varena_upload.sync_copy_stream();
                cuda.clear_active_scratch_leases();
                cuda.conv_slabs_unmapped.store(true, Ordering::Release);
                cuda.release_auto_pinned_regions(true);
                self.scratch_slab_epoch.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => {
                metal.ctx.sync()?;
                self.scratch_slab_epoch.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
        }
    }

    /// Create an RAII guard that releases all idle scratch leases and auto-pinned weight regions
    /// on this `Engine` when dropped.
    pub fn idle_run_lease_guard(self: &Arc<Self>) -> IdleRunLeaseGuard {
        IdleRunLeaseGuard {
            engine: Arc::clone(self),
        }
    }

    /// Returns `true` if this `Engine` currently holds any active CUDA scratch or conv2d lease.
    pub fn has_active_scratch_leases(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            return cuda.has_active_scratch_leases();
        }
        false
    }

    /// Return `varena::RegionId`s owned by this `Engine` (`weight_regions` + `baked_block_overlays`)
    /// ordered soonest-needed first (`PinnedShared` first, then ascending block index `0..N`),
    /// suitable for `varena::protect_reclaim_regions` and `set_upcoming_region_order`.
    pub fn varena_weight_region_ids(&self) -> Vec<u64> {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            let mut entries: Vec<(bool, Option<usize>, String, u64)> = Vec::new();
            {
                let map = cuda
                    .weight_regions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for bound in map.values() {
                    if let Some(region) = bound.varena_region() {
                        entries.push((
                            bound.layout.kind == BlockGroupKind::PinnedShared,
                            parse_trailing_block_index(&bound.layout.name),
                            bound.layout.name.clone(),
                            region.id(),
                        ));
                    }
                }
            }
            {
                let overlays = cuda
                    .baked_block_overlays
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for overlay in overlays.values() {
                    entries.push((
                        overlay.is_pinned_shared,
                        parse_trailing_block_index(&overlay.group),
                        overlay.group.clone(),
                        overlay.region.id(),
                    ));
                }
            }
            entries.sort_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
                    .then_with(|| a.3.cmp(&b.3))
            });
            let mut out = Vec::with_capacity(entries.len());
            for (_, _, _, id) in entries {
                if !out.contains(&id) {
                    out.push(id);
                }
            }
            return out;
        }
        Vec::new()
    }

    /// Partition an ordered sequence of VMM weight groups (`group_names`, e.g. MiniMax-H3's 50
    /// DiT blocks `transformer_blocks.0..49`) into a permanently resident
    /// `varena::PinClass::LoopPrefix` prefix (`0..K`) and ring-streamed `PinClass::StreamTail`
    /// tail (`K..N`) against `usable_capacity_bytes() - reserve_activation_bytes - pinned_shared_bytes`
    /// (reserving `stream_slots` concurrent streaming window slots when the sequence exceeds budget).
    ///
    /// Returns `None` on CPU / Metal or when none of `group_names` resolve to live VMM regions.
    pub fn pin_loop_prefix_for_groups(
        &self,
        #[allow(unused_variables)] group_names: &[&str],
        #[allow(unused_variables)] reserve_activation_bytes: usize,
        #[allow(unused_variables)] stream_slots: usize,
    ) -> Option<LoopPrefixPinResult> {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            let group_set: std::collections::HashSet<&str> = group_names.iter().copied().collect();
            let overlay_ids: HashMap<String, u64> = {
                let overlays = cuda
                    .baked_block_overlays
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                overlays
                    .iter()
                    .filter(|(k, _)| group_set.contains(k.as_str()))
                    .map(|(k, ov)| (k.clone(), ov.region.id()))
                    .collect()
            };
            let mut region_ids = Vec::with_capacity(group_names.len());
            let mut pinned_shared_bytes = 0usize;
            {
                let base_map = cuda
                    .weight_regions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for (name, bound) in base_map.iter() {
                    if !group_set.contains(name.as_str())
                        && bound.layout.kind == BlockGroupKind::PinnedShared
                    {
                        let bytes = bound
                            .varena_region()
                            .map_or(bound.layout.aligned_bytes as usize, |r| r.rounded_bytes());
                        pinned_shared_bytes = pinned_shared_bytes.saturating_add(bytes);
                    }
                }
                for &name in group_names {
                    let id_opt = overlay_ids.get(name).copied().or_else(|| {
                        base_map
                            .get(name)
                            .and_then(|b| b.varena_region().map(|r| r.id()))
                    });
                    if let Some(id) = id_opt {
                        region_ids.push(id);
                    }
                }
            }
            if region_ids.is_empty() {
                return None;
            }
            let budget = cuda
                .varena_device
                .usable_capacity_bytes()
                .saturating_sub(reserve_activation_bytes)
                .saturating_sub(pinned_shared_bytes);
            let summary = cuda.varena_device.pin_loop_prefix_with_stream_slots(
                &region_ids,
                budget,
                stream_slots.max(1),
            );
            return Some(LoopPrefixPinResult {
                total_regions: summary.total_regions,
                pinned_count: summary.pinned_count,
                streamed_count: summary.streamed_count,
                prefix_pinned_bytes: summary.prefix_pinned_bytes,
                tail_streamed_bytes: summary.tail_streamed_bytes,
                reserved_stream_window_bytes: summary.reserved_stream_window_bytes,
                full_resident: summary.full_resident,
            });
        }
        None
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

    /// Free the backing scratch slab associated with `arena_id` (called by `Drop for StepCtx`).
    ///
    /// On CUDA, synchronizes `compute_stream` strictly BEFORE dropping the `DeviceBuf` so no
    /// in-flight GPU work can observe a use-after-free.
    pub(crate) fn release_scratch_arena(&self, arena_id: u64) {
        match &self.backend {
            EngineBackend::Cpu(cpu) => {
                cpu.scratch_slabs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&arena_id);
                #[cfg(test)]
                if let Some(ref vmm_test) = cpu.vmm_test {
                    vmm_test
                        .slabs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&arena_id);
                    vmm_test
                        .raw_fallback_arenas
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&arena_id);
                }
            }
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => {
                let (removed, last_arena_dropped) = {
                    let mut slabs = cuda
                        .scratch_slabs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let removed = slabs.remove(&arena_id);
                    (removed, slabs.is_empty())
                };
                if let Some(buf) = removed {
                    // Push primary context before stream sync and buffer drop (caller thread may
                    // drop `StepCtx` without a CUDA context bound).
                    let _ctx = cuda.driver.push_context(cuda.context).ok();
                    let _ = cuda.sync_compute_stream();
                    cuda.release_scratch_lease(arena_id);
                    if last_arena_dropped {
                        cuda.release_auto_pinned_regions(false);
                    }
                    drop(buf);
                } else {
                    cuda.release_scratch_lease(arena_id);
                    if last_arena_dropped {
                        let _ctx = cuda.driver.push_context(cuda.context).ok();
                        cuda.release_auto_pinned_regions(false);
                    }
                }
            }
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => {
                let removed = metal
                    .scratch_slabs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&arena_id);
                if let Some(buf) = removed {
                    let _ = metal.ctx.sync();
                    drop(buf);
                }
            }
        }
    }

    /// Return the live CUDA scratch slab base virtual address for `arena_id`, or `0` on
    /// CPU/Metal or when no slab is currently allocated.
    pub(crate) fn scratch_base_device_ptr(&self, #[allow(unused_variables)] arena_id: u64) -> u64 {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            let slabs = cuda
                .scratch_slabs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            return slabs.get(&arena_id).map_or(0, |s| s.ptr());
        }
        0
    }

    #[cfg(test)]
    pub(crate) fn scratch_slab_count(&self) -> usize {
        match &self.backend {
            EngineBackend::Cpu(cpu) => cpu
                .scratch_slabs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => cuda
                .scratch_slabs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => metal
                .scratch_slabs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
        }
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
            EngineBackend::Cpu(_) => Ok(()),
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(c) => c.sync_compute_stream(),
            #[cfg(feature = "metal")]
            EngineBackend::Metal(m) => m.ctx.sync(),
        }
    }

    /// Synchronize the async H2D copy stream (no-op on CPU).
    pub fn sync_copy(&self) -> Result<()> {
        match &self.backend {
            EngineBackend::Cpu(_) => Ok(()),
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(c) => c.driver.synchronize_stream(c.copy_stream),
            #[cfg(feature = "metal")]
            EngineBackend::Metal(m) => m.ctx.sync(),
        }
    }

    /// Acquire an active-use lease on `arena_id`'s underlying `varena::ScratchArena` so Rung 1 /
    /// `WarmCache` reclaim can never evict this step's live scratch while GPU work is in flight.
    pub(crate) fn acquire_scratch_use_lease(&self, #[allow(unused_variables)] arena_id: u64) {
        #[cfg(feature = "cuda")]
        if let EngineBackend::Cuda(cuda) = &self.backend {
            let slab = cuda
                .scratch_slabs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&arena_id)
                .cloned();
            if let Some(slab) = slab {
                cuda.ensure_scratch_lease(arena_id, &slab);
            }
        }
    }

    /// Ensure scratch slab `arena_id` has at least `capacity_bytes` of backing storage.
    ///
    /// On CUDA with VMM support, reserves a stable virtual address range once
    /// (`DEFAULT_VMM_SCRATCH_RESERVE_BYTES`, 0 physical VRAM) and maps physical 2 MiB-granular
    /// pages on demand — growing or remapping in place at the **exact same VA** with zero D2D
    /// copy and zero graph invalidation. When VMM is unavailable or capacity exceeds the virtual
    /// reservation, gracefully falls back to raw `DeviceBuf`, copying `[0..live_prefix_bytes)`
    /// and synchronizing `compute_stream` strictly BEFORE dropping the old slab.
    pub(crate) fn ensure_scratch_capacity(
        &self,
        arena_id: u64,
        #[allow(unused_variables)] live_prefix_bytes: usize,
        capacity_bytes: usize,
    ) -> Result<()> {
        match &self.backend {
            EngineBackend::Cpu(cpu) => {
                #[cfg(test)]
                if let Some(ref vmm_test) = cpu.vmm_test {
                    let is_raw = vmm_test
                        .raw_fallback_arenas
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .contains(&arena_id);
                    if !is_raw && capacity_bytes > 0 {
                        let mut vmm_slabs =
                            vmm_test.slabs.lock().unwrap_or_else(|e| e.into_inner());
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            vmm_slabs.entry(arena_id)
                        {
                            let slab = VmmSlabMachine::reserve(
                                vmm_test.ops.clone(),
                                vmm_test.reserve_bytes,
                            )?;
                            e.insert(slab);
                        }
                        let slab = vmm_slabs.get_mut(&arena_id).expect("just inserted");
                        let target = capacity_bytes.max(slab.high_water_mapped_bytes());
                        let fits = slab.ensure_mapped(target)?;
                        if !fits {
                            vmm_slabs.remove(&arena_id);
                            vmm_test
                                .raw_fallback_arenas
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(arena_id);
                            cpu.scratch_generation.fetch_add(1, Ordering::AcqRel);
                        }
                    }
                }
                let mut slabs = cpu.scratch_slabs.lock().unwrap_or_else(|e| e.into_inner());
                let buf = slabs.entry(arena_id).or_default();
                if buf.len() < capacity_bytes {
                    buf.resize(capacity_bytes, 0);
                }
                Ok(())
            }
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => {
                // Exclude this engine's own `WarmCache` hook during self-triggered scratch growth
                // and NEVER hold `cuda.scratch_slabs` Mutex across any `varena` call (`var-044`).
                let _protect = cuda.varena_owner.protect_reclaim();
                let existing = {
                    let slabs = cuda.scratch_slabs.lock().unwrap_or_else(|e| e.into_inner());
                    slabs.get(&arena_id).cloned()
                };
                if let Some(existing) = existing {
                    if let CudaScratchSlab::Vmm(vmm) = existing.as_ref() {
                        // Acquire the active-use lease BEFORE checking `bytes()` or growing so
                        // Rung 3 cannot tail-trim the arena between mapping and kernel launch
                        // (zero TOCTOU window).
                        let lease = vmm.acquire_use();
                        if vmm.bytes() >= capacity_bytes {
                            cuda.install_scratch_lease(arena_id, lease);
                            return Ok(());
                        }
                        let target = capacity_bytes.max(vmm.high_water_mapped_bytes());
                        // Grow strictly OFF-LOCK so `varena::reclaim()` can never deadlock on `scratch_slabs`!
                        if vmm.ensure_mapped(target)? {
                            cuda.install_scratch_lease(arena_id, lease);
                            // Mapped or grew in-place at identical VA — zero D2D copy, zero sync!
                            return Ok(());
                        }
                        drop(lease);
                        // Exceeded virtual reservation: fall back safely to raw `DeviceBuf`.
                        let prev_mapped = vmm.mapped_bytes();
                        let alloc_len =
                            next_cuda_scratch_capacity(prev_mapped, capacity_bytes);
                        let copy_len = live_prefix_bytes.min(prev_mapped);
                        if copy_len == 0 {
                            // Always sync before removing the VMM reservation (even if `prev_mapped == 0`,
                            // a prior capture/replay may still reference its VA) and bump generation
                            // strictly BEFORE `DeviceBuf::alloc_on_stream` so an allocation failure still
                            // invalidates every captured `StepGraph`.
                            cuda.sync_compute_stream()?;
                            cuda.release_scratch_lease(arena_id);
                            {
                                let mut slabs =
                                    cuda.scratch_slabs.lock().unwrap_or_else(|e| e.into_inner());
                                slabs.remove(&arena_id);
                            }
                            cuda.conv_scratch_generation.fetch_add(1, Ordering::AcqRel);
                            let new_buf = DeviceBuf::alloc_on_stream(
                                Arc::clone(&cuda.driver),
                                cuda.device,
                                alloc_len,
                                cuda.compute_stream,
                            )?;
                            cuda.scratch_slabs
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(arena_id, Arc::new(CudaScratchSlab::Raw(new_buf)));
                        } else {
                            let new_buf = DeviceBuf::alloc_on_stream(
                                Arc::clone(&cuda.driver),
                                cuda.device,
                                alloc_len,
                                cuda.compute_stream,
                            )?;
                            let copy_len = copy_len.min(new_buf.bytes());
                            cuda.dtod_async(new_buf.ptr(), vmm.ptr(), copy_len)?;
                            cuda.sync_compute_stream()?;
                            cuda.release_scratch_lease(arena_id);
                            cuda.scratch_slabs
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(arena_id, Arc::new(CudaScratchSlab::Raw(new_buf)));
                            cuda.conv_scratch_generation.fetch_add(1, Ordering::AcqRel);
                        }
                        return Ok(());
                    }
                    // Existing fallback working slab needs growth (strictly OFF-LOCK!).
                    if existing.bytes() >= capacity_bytes {
                        return Ok(());
                    }
                    let prev_cap = existing.bytes();
                    let alloc_len = next_cuda_scratch_capacity(prev_cap, capacity_bytes);
                    let copy_len = live_prefix_bytes.min(prev_cap);
                    if copy_len == 0 {
                        cuda.sync_compute_stream()?;
                        // Drop old buffer and bump generation strictly BEFORE allocating the
                        // replacement slab so a failed allocation never leaves stale captured
                        // graphs referencing a freed VA.
                        {
                            let mut slabs =
                                cuda.scratch_slabs.lock().unwrap_or_else(|e| e.into_inner());
                            slabs.remove(&arena_id);
                        }
                        drop(existing);
                        cuda.conv_scratch_generation.fetch_add(1, Ordering::AcqRel);
                        let new_buf = DeviceBuf::alloc_on_stream(
                            Arc::clone(&cuda.driver),
                            cuda.device,
                            alloc_len,
                            cuda.compute_stream,
                        )?;
                        cuda.scratch_slabs
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(arena_id, Arc::new(CudaScratchSlab::Raw(new_buf)));
                    } else {
                        let new_buf = DeviceBuf::alloc_on_stream(
                            Arc::clone(&cuda.driver),
                            cuda.device,
                            alloc_len,
                            cuda.compute_stream,
                        )?;
                        let copy_len = copy_len.min(new_buf.bytes());
                        cuda.dtod_async(new_buf.ptr(), existing.ptr(), copy_len)?;
                        // Drain compute_stream strictly BEFORE dropping old `DeviceBuf` so any
                        // prior in-flight kernels reading/writing it complete first!
                        cuda.sync_compute_stream()?;
                        cuda.scratch_slabs
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(arena_id, Arc::new(CudaScratchSlab::Raw(new_buf)));
                        cuda.conv_scratch_generation.fetch_add(1, Ordering::AcqRel);
                    }
                    return Ok(());
                }

                // First allocation for `arena_id` (strictly OFF-LOCK!): prefer stable-VA VMM slab
                // when supported and within `cuda.vmm_scratch_reserve_bytes`.
                let alloc_len = next_cuda_scratch_capacity(0, capacity_bytes);
                if cuda.vmm_scratch_supported
                    && alloc_len <= cuda.vmm_scratch_reserve_bytes
                    && let Ok(vmm) = VmmScratchSlab::reserve_on_stream(
                        Arc::clone(&cuda.driver),
                        cuda.device,
                        cuda.context,
                        cuda.vmm_scratch_reserve_bytes,
                        cuda.compute_stream.as_u64(),
                    )
                {
                    let lease = vmm.acquire_use();
                    if vmm.ensure_mapped(alloc_len)? {
                        let slab = Arc::new(CudaScratchSlab::Vmm(vmm));
                        let installed = {
                            let mut slabs =
                                cuda.scratch_slabs.lock().unwrap_or_else(|e| e.into_inner());
                            Arc::clone(slabs.entry(arena_id).or_insert_with(|| Arc::clone(&slab)))
                        };
                        if Arc::ptr_eq(&installed, &slab) {
                            cuda.install_scratch_lease(arena_id, lease);
                        } else {
                            drop(lease);
                            cuda.ensure_scratch_lease(arena_id, &installed);
                        }
                        return Ok(());
                    }
                }
                let new_buf = DeviceBuf::alloc_on_stream(
                    Arc::clone(&cuda.driver),
                    cuda.device,
                    alloc_len,
                    cuda.compute_stream,
                )?;
                let slab = Arc::new(CudaScratchSlab::Raw(new_buf));
                let mut slabs = cuda.scratch_slabs.lock().unwrap_or_else(|e| e.into_inner());
                slabs.entry(arena_id).or_insert(slab);
                Ok(())
            }
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => {
                let mut slabs = metal
                    .scratch_slabs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(existing) = slabs.get(&arena_id) {
                    if existing.allocated_bytes() >= capacity_bytes {
                        return Ok(());
                    }
                    let prev_cap = existing.allocated_bytes();
                    let alloc_len = capacity_bytes.max(prev_cap.saturating_mul(2)).max(256);
                    let new_buf = metal.ctx.pool().alloc(alloc_len).map_err(map_metal_err)?;
                    let copy_len = live_prefix_bytes.min(prev_cap).min(new_buf.allocated_bytes());
                    if copy_len > 0 {
                        metal.ctx.sync()?;
                        new_buf
                            .copy_from_handle(0, existing, 0, copy_len)
                            .map_err(map_metal_err)?;
                    } else {
                        metal.ctx.sync()?;
                    }
                    slabs.insert(arena_id, new_buf);
                    metal.scratch_generation.fetch_add(1, Ordering::AcqRel);
                    return Ok(());
                }
                let alloc_len = capacity_bytes.max(256);
                let new_buf = metal.ctx.pool().alloc(alloc_len).map_err(map_metal_err)?;
                slabs.insert(arena_id, new_buf);
                Ok(())
            }
        }
    }

    /// Allocate backing storage for a persistent tensor of `byte_len` bytes.
    pub(crate) fn alloc_persistent_backing(
        self: &Arc<Self>,
        byte_len: usize,
    ) -> Result<PersistentBacking> {
        let backing = match &self.backend {
            EngineBackend::Cpu(_) => PersistentBacking::Cpu(Arc::new(Mutex::new(vec![
                0u8;
                byte_len
            ]))),
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => {
                let _protect = cuda.varena_owner.protect_reclaim();
                let alloc_len = byte_len.max(256);
                let buf = DeviceBuf::alloc_on_stream(
                    Arc::clone(&cuda.driver),
                    cuda.device,
                    alloc_len,
                    cuda.compute_stream,
                )?;
                PersistentBacking::Cuda(Arc::new(buf), Arc::clone(self))
            }
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => {
                let buf = metal.ctx.pool().alloc(byte_len).map_err(map_metal_err)?;
                PersistentBacking::Metal(buf, Arc::clone(self))
            }
        };
        Ok(backing)
    }

    /// Upload contiguous host bytes into persistent backing storage (GPU `DeviceBuf` on CUDA,
    /// zero-PCIe unified shared `MetalBufferHandle` on Metal, mutable CPU buffer on CPU).
    pub(crate) fn upload_persistent_bytes(
        self: &Arc<Self>,
        data: &[u8],
    ) -> Result<PersistentBacking> {
        let backing = match &self.backend {
            EngineBackend::Cpu(_) => PersistentBacking::Cpu(Arc::new(Mutex::new(
                data.to_vec(),
            ))),
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => {
                let _protect = cuda.varena_owner.protect_reclaim();
                let alloc_len = data.len().max(256);
                let buf = DeviceBuf::alloc_on_stream(
                    Arc::clone(&cuda.driver),
                    cuda.device,
                    alloc_len,
                    cuda.compute_stream,
                )?;
                if !data.is_empty() {
                    buf.upload_sync(data, cuda.compute_stream)?;
                }
                PersistentBacking::Cuda(Arc::new(buf), Arc::clone(self))
            }
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => {
                let buf = metal
                    .ctx
                    .pool()
                    .alloc_with_bytes(data)
                    .map_err(map_metal_err)?;
                PersistentBacking::Metal(buf, Arc::clone(self))
            }
        };
        Ok(backing)
    }

    /// Upload contiguous host bytes into an existing persistent tensor in-place (preserving its
    /// device VA so captured CUDA graphs stay valid across steps and warm-runner calls).
    pub(crate) fn upload_into_persistent(&self, dst: &Tensor, data: &[u8]) -> Result<()> {
        if !matches!(dst.storage(), StorageRef::Persistent(_)) {
            return Err(Error::Config(
                "upload_into_persistent requires a Persistent tensor".into(),
            ));
        }
        self.upload_into_tensor_bytes(dst, data)
    }

    /// Upload contiguous host bytes into an existing contiguous `Persistent` or `Scratch` tensor
    /// in-place on CPU or CUDA.
    pub(crate) fn upload_into_tensor_bytes(&self, dst: &Tensor, data: &[u8]) -> Result<()> {
        dst.validate_live()?;
        if !dst.is_contiguous() {
            return Err(Error::Config(
                "upload_into_tensor_bytes requires a contiguous destination tensor".into(),
            ));
        }
        if data.len() != dst.byte_len() {
            return Err(Error::Config(format!(
                "upload_into_tensor_bytes byte length {} != tensor byte_len {}",
                data.len(),
                dst.byte_len()
            )));
        }
        if data.is_empty() {
            return Ok(());
        }
        let view_off = dst.view_byte_offset();
        match (&self.backend, dst.storage()) {
            (EngineBackend::Cpu(_), StorageRef::Persistent(handle)) => {
                let buf = handle.cpu_buf().ok_or_else(|| {
                    Error::Config("persistent tensor missing CPU buffer backing".into())
                })?;
                let mut guard = buf.lock().unwrap_or_else(|e| e.into_inner());
                let end = view_off.checked_add(data.len()).ok_or_else(|| {
                    Error::Config("upload_into_tensor_bytes offset overflow".into())
                })?;
                if end > guard.len() {
                    return Err(Error::Config(format!(
                        "upload_into_tensor_bytes slice [{view_off}..{end}) exceeds {} B buffer",
                        guard.len()
                    )));
                }
                guard[view_off..end].copy_from_slice(data);
                Ok(())
            }
            (
                EngineBackend::Cpu(cpu),
                StorageRef::Scratch {
                    arena_id,
                    byte_offset,
                    ..
                },
            ) => {
                let slabs = cpu.scratch_slabs.lock().unwrap_or_else(|e| e.into_inner());
                let mut slabs = slabs;
                let buf = slabs.get_mut(arena_id).ok_or_else(|| {
                    Error::Config(format!("missing CPU scratch slab for arena {arena_id}"))
                })?;
                let off = byte_offset
                    .checked_add(view_off)
                    .ok_or_else(|| Error::Config("scratch upload offset overflow".into()))?;
                let end = off
                    .checked_add(data.len())
                    .ok_or_else(|| Error::Config("scratch upload end overflow".into()))?;
                if end > buf.len() {
                    return Err(Error::Config(format!(
                        "scratch upload slice [{off}..{end}) exceeds {} B slab",
                        buf.len()
                    )));
                }
                buf[off..end].copy_from_slice(data);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (EngineBackend::Cuda(cuda), StorageRef::Persistent(handle)) => {
                let buf = handle.cuda_buf().ok_or_else(|| {
                    Error::Config("persistent tensor missing CUDA DeviceBuf backing".into())
                })?;
                buf.upload_at_sync(view_off, data, cuda.compute_stream)
            }
            #[cfg(feature = "cuda")]
            (
                EngineBackend::Cuda(cuda),
                StorageRef::Scratch {
                    arena_id,
                    byte_offset,
                    ..
                },
            ) => {
                let slabs = cuda
                    .scratch_slabs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let buf = slabs.get(arena_id).ok_or_else(|| {
                    Error::Config(format!("missing CUDA scratch slab for arena {arena_id}"))
                })?;
                let off = byte_offset
                    .checked_add(view_off)
                    .ok_or_else(|| Error::Config("scratch upload offset overflow".into()))?;
                buf.upload_at_sync(off, data, cuda.compute_stream)
            }
            #[cfg(feature = "metal")]
            (EngineBackend::Metal(metal), StorageRef::Persistent(handle)) => {
                metal.ctx.sync()?;
                let buf = handle.metal_buf().ok_or_else(|| {
                    Error::Config("persistent tensor missing MetalBufferHandle backing".into())
                })?;
                buf.write_bytes(view_off, data).map_err(map_metal_err)
            }
            #[cfg(feature = "metal")]
            (
                EngineBackend::Metal(metal),
                StorageRef::Scratch {
                    arena_id,
                    byte_offset,
                    ..
                },
            ) => {
                metal.ctx.sync()?;
                let slabs = metal
                    .scratch_slabs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let buf = slabs.get(arena_id).ok_or_else(|| {
                    Error::Config(format!("missing Metal scratch slab for arena {arena_id}"))
                })?;
                let off = byte_offset
                    .checked_add(view_off)
                    .ok_or_else(|| Error::Config("scratch upload offset overflow".into()))?;
                buf.write_bytes(off, data).map_err(map_metal_err)
            }
            _ => Err(Error::Config(
                "upload_into_tensor_bytes requires a mutable Persistent or Scratch destination tensor"
                    .into(),
            )),
        }
    }

    /// Register host weight bytes for `(group, key)` on a CPU engine.
    pub(crate) fn register_cpu_weight(&self, group: String, key: String, bytes: Arc<Vec<u8>>) {
        match &self.backend {
            EngineBackend::Cpu(cpu) => {
                let mut map = cpu.weight_bufs.lock().unwrap_or_else(|e| e.into_inner());
                map.insert((group, key), bytes);
            }
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(_) => {}
            #[cfg(feature = "metal")]
            EngineBackend::Metal(_) => {}
        }
    }

    /// Register deterministic synthetic fallback seed and declared shape for `(group, key)` on a CPU engine.
    pub(crate) fn register_cpu_weight_seed(
        &self,
        group: String,
        key: String,
        seed: u64,
        shape: DimVec,
    ) {
        match &self.backend {
            EngineBackend::Cpu(cpu) => {
                let mut map = cpu.weight_seeds.lock().unwrap_or_else(|e| e.into_inner());
                map.insert((group, key), (seed, shape));
            }
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(_) => {}
            #[cfg(feature = "metal")]
            EngineBackend::Metal(_) => {}
        }
    }

    /// Download a tensor's logical contiguous bytes to host memory (works on CPU, CUDA & Metal).
    pub(crate) fn download_tensor_bytes(&self, tensor: &Tensor) -> Result<Vec<u8>> {
        tensor.validate_live()?;
        if !tensor.is_contiguous() {
            return Err(Error::Config(
                "to_host_bytes requires a contiguous tensor; call tensor.contiguous(ctx) first"
                    .into(),
            ));
        }
        let byte_len = tensor.byte_len();
        match &self.backend {
            EngineBackend::Cpu(cpu) => read_contiguous_bytes_cpu(cpu, tensor, byte_len),
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(cuda) => match tensor.storage() {
                StorageRef::Host(buf) => {
                    let start = tensor.view_byte_offset();
                    let end = start + byte_len;
                    buf.get(start..end).map(|s| s.to_vec()).ok_or_else(|| {
                        Error::Config(format!(
                            "host tensor slice [{start}..{end}) out of bounds for {} B buffer",
                            buf.len()
                        ))
                    })
                }
                _ => {
                    if byte_len == 0 {
                        return Ok(Vec::new());
                    }
                    let src_va = cuda.resolve_va(tensor)?;
                    let tmp = DeviceBuf::alloc_on_stream(
                        Arc::clone(&cuda.driver),
                        cuda.device,
                        byte_len,
                        cuda.compute_stream,
                    )?;
                    cuda.dtod_async(tmp.ptr(), src_va, byte_len)?;
                    let mut out = vec![0u8; byte_len];
                    tmp.download_sync(&mut out, cuda.compute_stream)?;
                    Ok(out)
                }
            },
            #[cfg(feature = "metal")]
            EngineBackend::Metal(metal) => match tensor.storage() {
                StorageRef::Host(buf) => {
                    let start = tensor.view_byte_offset();
                    let end = start + byte_len;
                    buf.get(start..end).map(|s| s.to_vec()).ok_or_else(|| {
                        Error::Config(format!(
                            "host tensor slice [{start}..{end}) out of bounds for {} B buffer",
                            buf.len()
                        ))
                    })
                }
                _ => {
                    if byte_len == 0 {
                        return Ok(Vec::new());
                    }
                    metal.ctx.sync()?;
                    let (buf, off) = metal.resolve_tensor(tensor)?;
                    let mut out = vec![0u8; byte_len];
                    buf.read_bytes(off, &mut out).map_err(map_metal_err)?;
                    Ok(out)
                }
            },
        }
    }

    /// Read any CPU-backed tensor (contiguous OR strided, any supported dtype) into logical
    /// row-major `Vec<f32>`.
    pub(crate) fn read_tensor_f32_cpu(&self, tensor: &Tensor) -> Result<Vec<f32>> {
        tensor.validate_live()?;
        #[allow(clippy::infallible_destructuring_match)]
        let cpu = match &self.backend {
            EngineBackend::Cpu(c) => c,
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(_) => {
                return Err(Error::Config(
                    "read_tensor_f32_cpu called on CUDA engine".into(),
                ));
            }
            #[cfg(feature = "metal")]
            EngineBackend::Metal(_) => {
                return Err(Error::Config(
                    "read_tensor_f32_cpu called on Metal engine".into(),
                ));
            }
        };
        read_strided_f32_cpu(cpu, tensor)
    }

    /// Write logical row-major `f32` values into a mutable CPU-backed tensor (`Scratch` or
    /// `Persistent`), respecting `shape`, `strides`, `view_byte_offset`, and `dtype`.
    pub(crate) fn write_tensor_f32_cpu(&self, tensor: &Tensor, values: &[f32]) -> Result<()> {
        tensor.validate_live()?;
        let expected = tensor.numel();
        if values.len() != expected {
            return Err(Error::Config(format!(
                "write_tensor_f32_cpu length mismatch: got {}, expected {} for shape {:?}",
                values.len(),
                expected,
                tensor.shape()
            )));
        }
        #[allow(clippy::infallible_destructuring_match)]
        let cpu = match &self.backend {
            EngineBackend::Cpu(c) => c,
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(_) => {
                return Err(Error::Config(
                    "write_tensor_f32_cpu called on CUDA engine".into(),
                ));
            }
            #[cfg(feature = "metal")]
            EngineBackend::Metal(_) => {
                return Err(Error::Config(
                    "write_tensor_f32_cpu called on Metal engine".into(),
                ));
            }
        };
        write_strided_f32_cpu(cpu, tensor, values)
    }

    /// Read a [`WeightTensor`]'s logical `f32` values on CPU (uses explicit host data if present,
    /// engine weight registry if registered, or deterministic small synthetic weights).
    pub(crate) fn read_weight_f32_cpu(&self, w: &WeightTensor) -> Result<Vec<f32>> {
        if let Some(bytes) = w.host_bytes() {
            return decode_bytes_to_f32(bytes, w.dtype);
        }
        match &self.backend {
            EngineBackend::Cpu(cpu) => {
                if matches!(w.as_tensor().storage(), StorageRef::Persistent(_)) {
                    return read_strided_f32_cpu(cpu, w.as_tensor());
                }
                let map = cpu.weight_bufs.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(bytes) = map.get(&(w.group.clone(), w.key.clone())) {
                    return decode_bytes_to_f32(bytes, w.dtype);
                }
            }
            #[cfg(feature = "cuda")]
            EngineBackend::Cuda(_) => {}
            #[cfg(feature = "metal")]
            EngineBackend::Metal(_) => {}
        }
        // Deterministic well-conditioned synthetic weights for offline CPU forward passes.
        let numel = w.shape.numel()?;
        let seed = w.synthetic_seed().unwrap_or(0x57A5_5E11);
        let values = synthesize_weight_f32(&w.key, seed, numel, w.shape.as_slice());
        // Quantize-roundtrip through w.dtype so BF16/FP16 synthetic weights match stored precision.
        let encoded = encode_f32_to_bytes(&values, w.dtype)?;
        decode_bytes_to_f32(&encoded, w.dtype)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn cuda_inner(&self) -> Result<&CudaEngineInner> {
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

    #[cfg(feature = "metal")]
    pub(crate) fn metal_inner(&self) -> Result<&MetalEngineInner> {
        match &self.backend {
            EngineBackend::Metal(m) => Ok(m),
            _ => Err(Error::Unsupported(
                "operation requires a Metal Engine".into(),
            )),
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

    pub(crate) fn register_weight_group(
        &self,
        group: String,
        tensors: HashMap<String, (Arc<MetalBufferHandle>, usize, usize)>,
    ) {
        self.weight_groups
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(group, MetalWeightGroup { tensors });
    }

    /// Resolve a [`Tensor`] to its owning unified [`MetalBufferHandle`] and byte offset,
    /// validating that `[offset .. offset + storage_span_bytes)` stays strictly within the backing
    /// buffer (and weight region bounds when backed by `StorageRef::Weight`).
    pub(crate) fn resolve_tensor(&self, tensor: &Tensor) -> Result<(Arc<MetalBufferHandle>, usize)> {
        tensor.validate_live()?;
        let view_off = tensor.view_byte_offset();
        let span_bytes = tensor.storage_span_bytes()?;
        match tensor.storage() {
            StorageRef::Persistent(handle) => {
                let buf = handle.metal_buf().ok_or_else(|| {
                    Error::Config(
                        "persistent tensor missing MetalBufferHandle backing on Metal Engine"
                            .into(),
                    )
                })?;
                let end = view_off
                    .checked_add(span_bytes)
                    .ok_or_else(|| Error::Schedule("Metal persistent tensor span overflow".into()))?;
                if end > buf.allocated_bytes() {
                    return Err(Error::Schedule(format!(
                        "Metal persistent tensor id={} span [{view_off}..{end}) exceeds buffer capacity {} B",
                        handle.id(),
                        buf.allocated_bytes()
                    )));
                }
                Ok((Arc::clone(buf), view_off))
            }
            StorageRef::Scratch {
                arena_id,
                byte_offset,
                ..
            } => {
                let slabs = self
                    .scratch_slabs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let buf = slabs.get(arena_id).ok_or_else(|| {
                    Error::Config(format!("missing Metal scratch slab for arena {arena_id}"))
                })?;
                let off = byte_offset
                    .checked_add(view_off)
                    .ok_or_else(|| Error::Config("Metal scratch offset overflow".into()))?;
                let end = off
                    .checked_add(span_bytes)
                    .ok_or_else(|| Error::Schedule("Metal scratch span overflow".into()))?;
                if end > buf.allocated_bytes() {
                    return Err(Error::Schedule(format!(
                        "Metal scratch tensor span [{off}..{end}) exceeds Metal slab capacity {} B",
                        buf.allocated_bytes()
                    )));
                }
                Ok((Arc::clone(buf), off))
            }
            StorageRef::Weight(ws) => {
                let groups = self
                    .weight_groups
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let grp = groups.get(&ws.group).ok_or_else(|| {
                    Error::Weights(format!(
                        "Metal weight group {:?} (tensor {:?}) is not bound on this Engine",
                        ws.group, ws.key
                    ))
                })?;
                let (buf, base_off, weight_bytes) = grp.tensors.get(&ws.key).ok_or_else(|| {
                    Error::Weights(format!(
                        "Metal weight tensor {:?} missing from bound group {:?}",
                        ws.key, ws.group
                    ))
                })?;
                let rel_end = view_off
                    .checked_add(span_bytes)
                    .ok_or_else(|| Error::Weights("Metal weight tensor span overflow".into()))?;
                if *weight_bytes > 0 && rel_end > *weight_bytes {
                    return Err(Error::Weights(format!(
                        "Metal weight {:?} span [{view_off}..{rel_end}) exceeds weight region size {weight_bytes} B",
                        ws.key
                    )));
                }
                let off = base_off
                    .checked_add(view_off)
                    .ok_or_else(|| Error::Config("Metal weight offset overflow".into()))?;
                let end = off
                    .checked_add(span_bytes)
                    .ok_or_else(|| Error::Weights("Metal weight buffer end overflow".into()))?;
                if end > buf.allocated_bytes() {
                    return Err(Error::Weights(format!(
                        "Metal weight {:?} buffer span [{off}..{end}) exceeds buffer capacity {} B",
                        ws.key,
                        buf.allocated_bytes()
                    )));
                }
                Ok((Arc::clone(buf), off))
            }
            StorageRef::Host(host_vec) => {
                let mut cache = self
                    .host_buf_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let buf = cache.get_or_insert(host_vec, self.ctx.pool())?;
                let end = view_off
                    .checked_add(span_bytes)
                    .ok_or_else(|| Error::Schedule("Metal host tensor span overflow".into()))?;
                if end > buf.allocated_bytes() {
                    return Err(Error::Schedule(format!(
                        "Metal host tensor span [{view_off}..{end}) exceeds buffer capacity {} B",
                        buf.allocated_bytes()
                    )));
                }
                Ok((buf, view_off))
            }
        }
    }

    /// Resolve a mutable / output [`Tensor`] to its owning unified [`MetalBufferHandle`] and
    /// byte offset, rejecting immutable `StorageRef::Host` and `StorageRef::Weight` backings
    /// loudly so in-place ops and outputs can never silently write into a detached or read-only
    /// buffer.
    pub(crate) fn resolve_tensor_mut(
        &self,
        tensor: &Tensor,
    ) -> Result<(Arc<MetalBufferHandle>, usize)> {
        match tensor.storage() {
            StorageRef::Persistent(_) | StorageRef::Scratch { .. } => self.resolve_tensor(tensor),
            StorageRef::Host(_) => Err(Error::Config(
                "Metal mutable/output tensor cannot be backed by immutable StorageRef::Host"
                    .into(),
            )),
            StorageRef::Weight(ws) => Err(Error::Config(format!(
                "Metal mutable/output tensor cannot overwrite immutable StorageRef::Weight ({:?})",
                ws.key
            ))),
        }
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

    #[inline]
    pub(crate) fn varena_device(&self) -> &Arc<varena::GpuMemoryManager> {
        &self.varena_device
    }

    #[inline]
    pub(crate) fn varena_upload(&self) -> Arc<VarenaUploadContext> {
        Arc::clone(&self.varena_upload)
    }

    /// Register a `StreamedBlocks` `varena::LoopPlan` and its `plan_activated` flag so
    /// engine-level cleanup (`release_ephemeral_buffers`, `reclaim_own_vmm_weights`,
    /// `DenoisePlanGuard`) deactivates it cleanly.
    pub(crate) fn register_vmm_plan(
        &self,
        plan: &Arc<varena::LoopPlan>,
        activated: &Arc<AtomicBool>,
    ) {
        self.vmm_plans.register(plan, activated);
        self.varena_upload.set_streaming_hint(true);
    }

    /// Deactivate all active `varena::LoopPlan`s registered on this engine and stop background
    /// lookahead prefetching.
    pub(crate) fn deactivate_vmm_plans(&self) {
        self.vmm_plans.deactivate_all_except(None);
        self.varena_upload.set_ahead_enabled(false);
        let _ = self.varena_upload.sync_copy_stream();
    }

    /// Deactivate any OTHER active `varena::LoopPlan`s registered on this same engine before
    /// activating `keep` (prevents multi-`StreamedBlocks` models like Fibo-2 / Flux-3-Klein from
    /// colliding on the active loop plan).
    pub(crate) fn deactivate_other_vmm_plans(&self, keep: &Arc<varena::LoopPlan>) {
        if self.vmm_plans.deactivate_all_except(Some(keep)) > 0 {
            let _ = self.varena_upload.sync_copy_stream();
        }
    }

    #[inline]
    pub(crate) fn runtime(&self) -> &Mutex<CudaBlockGraphRuntime> {
        &self.runtime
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

    /// Lock-free async byte-fill (`cuMemsetD8Async`) on `compute_stream` (safe during capture!).
    pub(crate) fn memset_d8_async(&self, dst: CuDevicePtr, value: u8, bytes: usize) -> Result<()> {
        self.driver
            .memset_d8_on_stream(dst, value, bytes, self.compute_stream)
    }

    /// Synchronize `compute_stream` directly through `CudaDriver` (no runtime mutex needed)
    /// and release transient per-kernel conv2d scratch leases once the stream drains.
    pub(crate) fn sync_compute_stream(&self) -> Result<()> {
        self.driver.synchronize_stream(self.compute_stream)?;
        let had_conv = {
            let mut leases = self
                .active_conv_leases
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let had = !leases.is_empty();
            leases.clear();
            had
        };
        if had_conv {
            self.conv_slabs_unmapped.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// Install an already-acquired active-use lease for `arena_id` (continuous lease handoff
    /// from `VmmScratchSlab::acquire_use` + `ensure_mapped`).
    fn install_scratch_lease(&self, arena_id: u64, guard: varena::ScratchUseGuard) {
        let mut leases = self
            .active_scratch_leases
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        leases.entry(arena_id).or_insert(guard);
    }

    /// Install an already-acquired active-use lease for a VMM conv2d scratch slab keyed by its
    /// invariant base VA (bounded O(1), deduplicated across repeated conv launches).
    fn install_conv_lease(&self, va: u64, guard: varena::ScratchUseGuard) {
        let mut leases = self
            .active_conv_leases
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        leases.entry(va).or_insert(guard);
    }

    /// Ensure an active-use lease is held for `arena_id` when backed by a `VmmScratchSlab`.
    fn ensure_scratch_lease(&self, arena_id: u64, slab: &CudaScratchSlab) {
        if self
            .active_scratch_leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&arena_id)
        {
            return;
        }
        if let Some(guard) = slab.acquire_use() {
            self.install_scratch_lease(arena_id, guard);
        }
    }

    fn release_scratch_lease(&self, arena_id: u64) {
        let removed = self
            .active_scratch_leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&arena_id);
        drop(removed);
    }

    fn clear_active_scratch_leases(&self) {
        let drained = std::mem::take(
            &mut *self
                .active_scratch_leases
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        let conv = std::mem::take(
            &mut *self
                .active_conv_leases
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        drop(drained);
        drop(conv);
    }

    fn has_active_scratch_leases(&self) -> bool {
        !self
            .active_scratch_leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
            || !self
                .active_conv_leases
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
    }

    pub(crate) fn register_weight_region(&self, group: String, region: Arc<BoundBlockRegion>) {
        let mut map = self.weight_regions.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(group, region);
    }

    /// Resolve a `Tensor` to its CUDA device virtual address (including `view_byte_offset()`),
    /// validating that `[offset .. offset + storage_span_bytes)` stays strictly within the backing
    /// `DeviceBuf` / scratch slab / `varena::Region`.
    pub(crate) fn resolve_va(&self, tensor: &Tensor) -> Result<CuDevicePtr> {
        tensor.validate_live()?;
        let view_off = tensor.view_byte_offset();
        let span_bytes = tensor.storage_span_bytes()?;
        match tensor.storage() {
            StorageRef::Scratch {
                arena_id,
                byte_offset,
                ..
            } => {
                let slabs = self.scratch_slabs.lock().unwrap_or_else(|e| e.into_inner());
                let slab = slabs.get(arena_id).ok_or_else(|| {
                    Error::Schedule(format!(
                        "scratch arena {arena_id} has no CUDA slab backing on this Engine"
                    ))
                })?;
                let start = byte_offset
                    .checked_add(view_off)
                    .ok_or_else(|| Error::Schedule("scratch byte offset overflow".into()))?;
                let end = start
                    .checked_add(span_bytes)
                    .ok_or_else(|| Error::Schedule("scratch byte span overflow".into()))?;
                if end > slab.bytes() {
                    return Err(Error::Schedule(format!(
                        "scratch tensor span [{start}..{end}) exceeds CUDA slab capacity {} B",
                        slab.bytes()
                    )));
                }
                slab.ptr_at(start)
            }
            StorageRef::Persistent(handle) => {
                let buf = handle.cuda_buf().ok_or_else(|| {
                    Error::Schedule(format!(
                        "persistent tensor id={} has no CUDA DeviceBuf backing",
                        handle.id()
                    ))
                })?;
                let end = view_off
                    .checked_add(span_bytes)
                    .ok_or_else(|| Error::Schedule("persistent tensor span overflow".into()))?;
                if end > buf.bytes() {
                    return Err(Error::Schedule(format!(
                        "persistent tensor id={} span [{view_off}..{end}) exceeds DeviceBuf size {} B",
                        handle.id(),
                        buf.bytes()
                    )));
                }
                buf.ptr_at(view_off)
            }
            StorageRef::Weight(slice) => {
                if let Some(overlay) = self.active_baked_overlay(&slice.group) {
                    self.ensure_baked_overlay_pinned(&slice.group, &overlay)?;
                    let base = overlay.tensor_va(&slice.key)?;
                    let rel = base.checked_sub(overlay.stable_va()).ok_or_else(|| {
                        Error::Weights(format!(
                            "weight {:?} VA {base:#x} precedes baked overlay base {:#x}",
                            slice.key,
                            overlay.stable_va()
                        ))
                    })?;
                    let is_quantized = overlay
                        .tensor_lane(&slice.key)
                        .and_then(crate::kernels::QuantLane::scheme_name)
                        .is_some();
                    let phys_bytes = overlay.tensor_primary_bytes(&slice.key);
                    let region_cap = overlay.layout.aligned_bytes.max(256);
                    validate_weight_region_span(
                        &slice.key,
                        &slice.group,
                        rel,
                        view_off,
                        span_bytes,
                        is_quantized,
                        phys_bytes,
                        region_cap,
                    )?;
                    return Ok(base + view_off as u64);
                }
                let region = {
                    let map = self.weight_regions.lock().unwrap_or_else(|e| e.into_inner());
                    Arc::clone(map.get(&slice.group).ok_or_else(|| {
                        Error::Weights(format!(
                            "weight group {:?} (key {:?}) is not bound on this CUDA Engine",
                            slice.group, slice.key
                        ))
                    })?)
                };
                self.ensure_weight_region_pinned(&slice.group, &region)?;
                let base = region.tensor_va(&slice.key)?;
                let rel = base.checked_sub(region.stable_va).ok_or_else(|| {
                    Error::Weights(format!(
                        "weight {:?} VA {base:#x} precedes region base {:#x}",
                        slice.key, region.stable_va
                    ))
                })?;
                let is_quantized = region
                    .tensor_lane(&slice.key)
                    .and_then(crate::kernels::QuantLane::scheme_name)
                    .is_some();
                let phys_bytes = region.tensor_primary_bytes(&slice.key);
                let region_cap = region.layout.aligned_bytes.max(256);
                validate_weight_region_span(
                    &slice.key,
                    &slice.group,
                    rel,
                    view_off,
                    span_bytes,
                    is_quantized,
                    phys_bytes,
                    region_cap,
                )?;
                Ok(base + view_off as u64)
            }
            StorageRef::Host(_) => Err(Error::Config(
                "cannot pass a Host-only Tensor directly to a CUDA kernel; upload with ctx.from_host_bf16 / ctx.from_host_f32 first"
                    .into(),
            )),
        }
    }

    /// Resolve a named encoded part (e.g. `"scale"`, `"wscales"`, `"down"`, `"up"`) of a bound weight.
    pub(crate) fn resolve_weight_part_va(&self, w: &WeightTensor, role: &str) -> Result<CuDevicePtr> {
        if let Some(overlay) = self.active_baked_overlay(&w.group) {
            self.ensure_baked_overlay_pinned(&w.group, &overlay)?;
            return overlay.tensor_part_va(&w.key, role);
        }
        let region = {
            let map = self.weight_regions.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(map.get(&w.group).ok_or_else(|| {
                Error::Weights(format!(
                    "weight group {:?} (key {:?}) is not bound on this CUDA Engine",
                    w.group, w.key
                ))
            })?)
        };
        self.ensure_weight_region_pinned(&w.group, &region)?;
        region.tensor_part_va(&w.key, role)
    }

    /// Guarantee `region` is physically mapped & pinned on `compute_stream` before returning its VA
    /// to any GPU kernel, preventing Xid 31 GPU page faults for `PinnedModule`s that did not call
    /// `.acquire_pin(ctx)` after `reclaim_own_vmm_weights()`.
    ///
    /// - Fast path: two atomic loads (`region.is_pinned_ready()`) with zero mutex locks (~1 ns).
    /// - Slow path (unpinned / demoted region): fails closed during active CUDA graph capture;
    ///   otherwise acquires a fenced `ActiveWeightPin::Base` outside all Engine locks and retains
    ///   it in `self.auto_pinned_regions` until step/engine teardown or explicit VMM reclaim.
    fn ensure_weight_region_pinned(&self, group: &str, region: &Arc<BoundBlockRegion>) -> Result<()> {
        if region.is_pinned_ready() {
            return Ok(());
        }
        if self.capturing.load(Ordering::Acquire) {
            return Err(Error::Schedule(format!(
                "VMM weight group {group:?} is not pinned/resident during CUDA graph capture; \
                 acquire_pin before capture or run an eager warmup step first"
            )));
        }
        let pin = ActiveWeightPin::from_base(region.acquire_pin(self.compute_stream)?);
        let prev = {
            let mut pins = self
                .auto_pinned_regions
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            pins.insert(group.to_owned(), pin)
        };
        drop(prev);
        Ok(())
    }

    /// Guarantee a copy-on-write `BakedBlockOverlay` is physically mapped & pinned on
    /// `compute_stream` before returning its VA to any GPU kernel.
    fn ensure_baked_overlay_pinned(
        &self,
        group: &str,
        overlay: &Arc<BakedBlockOverlay>,
    ) -> Result<()> {
        if overlay.is_pinned_ready() {
            return Ok(());
        }
        if self.capturing.load(Ordering::Acquire) {
            return Err(Error::Schedule(format!(
                "VMM baked weight overlay {group:?} is not pinned/resident during CUDA graph capture; \
                 acquire_pin before capture or run an eager warmup step first"
            )));
        }
        let pin = overlay.acquire_pin(self.compute_stream)?;
        let prev = {
            let mut pins = self
                .auto_pinned_regions
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            pins.insert(group.to_owned(), pin)
        };
        drop(prev);
        Ok(())
    }

    /// Release all auto-acquired `ActiveRegionPin`s outside the mutex lock so `varena` can
    /// reclaim their physical pages cleanly. When `record_for_replay` is `true`, records the
    /// released group names so `launch_graph` re-pins them before any preserved `CUgraphExec`
    /// replay.
    fn release_auto_pinned_regions(&self, record_for_replay: bool) {
        let drained = {
            let mut pins = self
                .auto_pinned_regions
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *pins)
        };
        if record_for_replay {
            if !drained.is_empty() {
                let mut evicted = self
                    .evicted_auto_pin_groups
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for group in drained.keys() {
                    evicted.insert(group.clone());
                }
                self.auto_pins_evicted.store(true, Ordering::Release);
            }
        } else {
            self.evicted_auto_pin_groups
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            self.auto_pins_evicted.store(false, Ordering::Release);
        }
        drop(drained);
    }

    /// Release a single group's auto-pin (if held) outside all locks before dropping that group.
    fn release_auto_pinned_group(&self, group: &str) {
        let removed = {
            let mut pins = self
                .auto_pinned_regions
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            pins.remove(group)
        };
        {
            let mut evicted = self
                .evicted_auto_pin_groups
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            evicted.remove(group);
            if evicted.is_empty() {
                self.auto_pins_evicted.store(false, Ordering::Release);
            }
        }
        drop(removed);
    }

    /// Re-pin any previously auto-pinned `PinnedModule` weight groups whose physical pages were
    /// unmapped by `reclaim_own_vmm_weights()` / `release_ephemeral_buffers()` before replaying a
    /// preserved `CUgraphExec`. Single atomic load on the hot path when nothing was evicted.
    fn ensure_auto_pinned_for_replay(&self) -> Result<()> {
        if !self.auto_pins_evicted.load(Ordering::Acquire) {
            return Ok(());
        }
        let groups: Vec<String> = {
            let evicted = self
                .evicted_auto_pin_groups
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            evicted.iter().cloned().collect()
        };
        for group in &groups {
            if let Some(overlay) = self.active_baked_overlay(group) {
                self.ensure_baked_overlay_pinned(group, &overlay)?;
                continue;
            }
            let region = {
                let map = self.weight_regions.lock().unwrap_or_else(|e| e.into_inner());
                map.get(group).cloned()
            };
            if let Some(region) = region {
                self.ensure_weight_region_pinned(group, &region)?;
            }
        }
        {
            let mut evicted = self
                .evicted_auto_pin_groups
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for group in &groups {
                evicted.remove(group);
            }
            if evicted.is_empty() {
                self.auto_pins_evicted.store(false, Ordering::Release);
            }
        }
        Ok(())
    }

    /// Query the stored shape of a named encoded part (e.g. SVDQ `"down"` `[rank, K]`) on a bound weight.
    pub(crate) fn resolve_weight_part_shape(&self, w: &WeightTensor, role: &str) -> Result<Vec<u64>> {
        let (_, shape, _) = self.resolve_weight_part_meta(w, role)?;
        Ok(shape)
    }

    /// Query the stored `(dtype, shape, byte_length)` of a named encoded part on a bound weight.
    pub(crate) fn resolve_weight_part_meta(
        &self,
        w: &WeightTensor,
        role: &str,
    ) -> Result<(String, Vec<u64>, u64)> {
        let map = self.weight_regions.lock().unwrap_or_else(|e| e.into_inner());
        let region = map.get(&w.group).ok_or_else(|| {
            Error::Weights(format!(
                "weight group {:?} (key {:?}) is not bound on this CUDA Engine",
                w.group, w.key
            ))
        })?;
        let tensor = region
            .layout
            .tensors
            .iter()
            .find(|t| t.key == w.key)
            .ok_or_else(|| {
                Error::Weights(format!(
                    "weight {:?} not found in region {:?}",
                    w.key, w.group
                ))
            })?;
        let part = tensor
            .parts
            .iter()
            .find(|p| p.role == role)
            .ok_or_else(|| {
                Error::Weights(format!(
                    "weight {:?} missing encoded part role {role:?} in region {:?}",
                    w.key, w.group
                ))
            })?;
        Ok((part.dtype.clone(), part.shape.clone(), part.length))
    }

    fn ensure_conv_slab_arc(
        &self,
        slot_lock: &Mutex<Option<Arc<CudaScratchSlab>>>,
        min_bytes: usize,
        is_capturing: bool,
        name: &str,
    ) -> Result<(Arc<CudaScratchSlab>, Option<varena::ScratchUseGuard>)> {
        let existing = slot_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let floor = if self.vram_budget_bytes >= 16 * 1024 * 1024 * 1024 {
            64 * 1024 * 1024
        } else {
            16 * 1024 * 1024
        };
        let cap = min_bytes.max(floor);

        if let Some(ref slab) = existing {
            if let CudaScratchSlab::Vmm(vmm) = slab.as_ref() {
                // Acquire active-use lease BEFORE checking `bytes()` or growing so Rung 3 cannot
                // tail-trim the conv slab between check/growth and kernel launch.
                let lease = vmm.acquire_use();
                if vmm.bytes() >= min_bytes {
                    return Ok((Arc::clone(slab), Some(lease)));
                }
                if is_capturing {
                    return Err(Error::Schedule(format!(
                        "Conv2d {name} scratch growth ({min_bytes} B) is forbidden during CUDA graph capture; warm up before capture"
                    )));
                }
                let _protect = self.varena_owner.protect_reclaim();
                let target = cap.max(vmm.high_water_mapped_bytes());
                // Grow strictly OFF-LOCK so `varena::reclaim()` can never deadlock!
                if vmm.ensure_mapped(target)? {
                    return Ok((Arc::clone(slab), Some(lease)));
                }
                drop(lease);
            } else if slab.bytes() >= min_bytes {
                return Ok((Arc::clone(slab), None));
            }
            if is_capturing {
                return Err(Error::Schedule(format!(
                    "Conv2d {name} scratch growth ({min_bytes} B) is forbidden during CUDA graph capture; warm up before capture"
                )));
            }
            let _protect = self.varena_owner.protect_reclaim();
            // Exceeded virtual reservation or raw fallback growth: sync, drop dead buffer before
            // allocating replacement (never holding 2x VRAM), and bump generation.
            self.sync_compute_stream()?;
            {
                let mut guard = slot_lock.lock().unwrap_or_else(|e| e.into_inner());
                *guard = None;
            }
            drop(existing);
            self.conv_scratch_generation.fetch_add(1, Ordering::AcqRel);
            let fresh = Arc::new(CudaScratchSlab::Raw(DeviceBuf::alloc_on_stream(
                Arc::clone(&self.driver),
                self.device,
                cap,
                self.compute_stream,
            )?));
            *slot_lock.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&fresh));
            return Ok((fresh, None));
        }

        if is_capturing {
            return Err(Error::Schedule(format!(
                "Conv2d {name} scratch growth ({min_bytes} B) is forbidden during CUDA graph capture; warm up before capture"
            )));
        }
        let _protect = self.varena_owner.protect_reclaim();
        if self.vmm_scratch_supported
            && cap <= self.vmm_scratch_reserve_bytes
            && let Ok(vmm) = VmmScratchSlab::reserve_on_stream(
                Arc::clone(&self.driver),
                self.device,
                self.context,
                self.vmm_scratch_reserve_bytes,
                self.compute_stream.as_u64(),
            )
        {
            let lease = vmm.acquire_use();
            if vmm.ensure_mapped(cap)? {
                let fresh = Arc::new(CudaScratchSlab::Vmm(vmm));
                let installed = {
                    let mut guard = slot_lock.lock().unwrap_or_else(|e| e.into_inner());
                    Arc::clone(guard.get_or_insert_with(|| Arc::clone(&fresh)))
                };
                let out_lease = if Arc::ptr_eq(&installed, &fresh) {
                    Some(lease)
                } else {
                    drop(lease);
                    installed.acquire_use()
                };
                return Ok((installed, out_lease));
            }
        }
        let fresh = Arc::new(CudaScratchSlab::Raw(DeviceBuf::alloc_on_stream(
            Arc::clone(&self.driver),
            self.device,
            cap,
            self.compute_stream,
        )?));
        let mut guard = slot_lock.lock().unwrap_or_else(|e| e.into_inner());
        let installed = guard.get_or_insert_with(|| Arc::clone(&fresh));
        Ok((Arc::clone(installed), None))
    }

    /// Remap any previously unmapped VMM conv scratch slabs (`conv_im2col_buf`, `conv_out_buf`)
    /// back to their high-water physical size at their exact preserved VAs before replaying a
    /// captured `CUgraphExec`, holding active-use leases continuously across remap and launch.
    pub(crate) fn ensure_conv_scratch_rematerialized(&self) -> Result<()> {
        if !self.conv_slabs_unmapped.load(Ordering::Acquire) {
            return Ok(());
        }
        let _protect = self.varena_owner.protect_reclaim();
        let im2col = self
            .conv_im2col_buf
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(ref slab) = im2col
            && let CudaScratchSlab::Vmm(vmm) = slab.as_ref()
        {
            let lease = vmm.acquire_use();
            let _ = vmm.remap_high_water()?;
            self.install_conv_lease(vmm.ptr(), lease);
        }
        let out_b = self
            .conv_out_buf
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(ref slab) = out_b
            && let CudaScratchSlab::Vmm(vmm) = slab.as_ref()
        {
            let lease = vmm.acquire_use();
            let _ = vmm.remap_high_water()?;
            self.install_conv_lease(vmm.ptr(), lease);
        }
        self.conv_slabs_unmapped.store(false, Ordering::Release);
        Ok(())
    }

    /// Ensure cached `im2col` & `conv_out` scratch buffers exist for `StrassenConvVaeOps::conv2d_bf16`.
    ///
    /// Rejects buffer growth during CUDA graph capture and preserves exact VAs when backed by
    /// [`VmmScratchSlab`]; falls back to synchronizing `compute_stream` + bumping
    /// `conv_scratch_generation` before replacing any raw `DeviceBuf`.
    pub(crate) fn with_conv2d_scratch<R>(
        &self,
        min_im2col_bytes: usize,
        min_out_bytes: usize,
        is_capturing: bool,
        f: impl FnOnce(&CudaScratchSlab, &CudaScratchSlab) -> Result<R>,
    ) -> Result<R> {
        if is_capturing {
            if self.conv_slabs_unmapped.load(Ordering::Acquire) {
                return Err(Error::Schedule(
                    "Conv2d VMM scratch slabs are unmapped during CUDA graph capture; rematerialize before capture"
                        .into(),
                ));
            }
        } else {
            self.ensure_conv_scratch_rematerialized()?;
        }
        let (im2col, im2col_lease) =
            self.ensure_conv_slab_arc(&self.conv_im2col_buf, min_im2col_bytes, is_capturing, "im2col")?;
        let (out_b, out_lease) =
            self.ensure_conv_slab_arc(&self.conv_out_buf, min_out_bytes, is_capturing, "output")?;
        // Hand the continuously-held leases straight into `active_conv_leases` until
        // `sync_compute_stream()` drains `compute_stream` (`var-044`).
        if let Some(g) = im2col_lease {
            self.install_conv_lease(im2col.ptr(), g);
        }
        if let Some(g) = out_lease {
            self.install_conv_lease(out_b.ptr(), g);
        }
        f(im2col.as_ref(), out_b.as_ref())
    }

    /// Fetch or lazily cache a pre-transposed BF16 `OHWI` (`[C_out, kH, kW, C_in]`) copy of an
    /// `OIHW` Conv2d weight so repeated cuDNN 9 NHWC convolutions avoid per-call weight transposes
    /// and scratch allocations. Returns `Ok(None)` when `is_capturing` and not yet warmed up.
    pub(crate) fn get_or_transpose_conv2d_ohwi_bf16(
        &self,
        w_va: CuDevicePtr,
        c_out: usize,
        c_in: usize,
        kh: usize,
        kw: usize,
        is_capturing: bool,
    ) -> Result<Option<Arc<DeviceBuf>>> {
        let key = (w_va, c_out, c_in, kh, kw);
        {
            let map = self
                .conv_ohwi_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(buf) = map.get(&key) {
                return Ok(Some(Arc::clone(buf)));
            }
        }
        if is_capturing {
            return Ok(None);
        }
        let Some(conv_ops) = self.conv_vae_ops() else {
            return Ok(None);
        };
        let bytes = c_out
            .checked_mul(c_in)
            .and_then(|v| v.checked_mul(kh))
            .and_then(|v| v.checked_mul(kw))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| Error::Config("Conv2d OHWI weight cache size overflow".into()))?;
        let _protect = self.varena_owner.protect_reclaim();
        let buf = Arc::new(DeviceBuf::alloc_on_stream(
            Arc::clone(&self.driver),
            self.device,
            bytes.max(256),
            self.compute_stream,
        )?);
        conv_ops.nchw_to_nhwc_bf16(
            w_va,
            buf.ptr(),
            c_out,
            c_in,
            kh * kw,
            self.compute_stream,
        )?;
        let mut map = self
            .conv_ohwi_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.insert(key, Arc::clone(&buf));
        Ok(Some(buf))
    }

    /// Fetch or lazily upload a cached FP32 `[out_len, in_len]` 1D Keys bicubic weight matrix
    /// for GPU separable `interpolate_2d_bicubic` (`cuBLASLt` `linear_f32`).
    /// Returns `Ok(None)` if `is_capturing` and not yet warmed up.
    pub(crate) fn get_or_upload_bicubic_weights_f32(
        &self,
        in_len: usize,
        out_len: usize,
        align_corners: bool,
        is_capturing: bool,
        build_weights: impl FnOnce() -> Vec<f32>,
    ) -> Result<Option<Arc<DeviceBuf>>> {
        let key = (in_len, out_len, align_corners);
        {
            let map = self
                .bicubic_weights_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(buf) = map.get(&key) {
                return Ok(Some(Arc::clone(buf)));
            }
        }
        if is_capturing {
            return Ok(None);
        }
        let _protect = self.varena_owner.protect_reclaim();
        let weights = build_weights();
        let bytes = encode_f32_to_bytes(&weights, DType::F32)?;
        let buf = Arc::new(DeviceBuf::alloc_on_stream(
            Arc::clone(&self.driver),
            self.device,
            bytes.len().max(256),
            self.compute_stream,
        )?);
        buf.upload_sync(&bytes, self.compute_stream)?;
        let mut map = self
            .bicubic_weights_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.insert(key, Arc::clone(&buf));
        Ok(Some(buf))
    }

    /// Fetch or upload BF16 GPU `(down_A, up_B)` buffers for a runtime LoRA delta.
    pub(crate) fn get_or_upload_lora_bf16(
        &self,
        cache_key: &str,
        down_f32: &[f32],
        up_f32: &[f32],
        is_capturing: bool,
    ) -> Result<(Arc<DeviceBuf>, Arc<DeviceBuf>)> {
        {
            let map = self.lora_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pair) = map.get(cache_key) {
                return Ok((Arc::clone(&pair.0), Arc::clone(&pair.1)));
            }
        }
        if is_capturing {
            return Err(Error::Schedule(format!(
                "runtime LoRA {cache_key:?} was not warmed up prior to CUDA graph capture"
            )));
        }
        let _protect = self.varena_owner.protect_reclaim();
        let down_bytes = encode_f32_to_bytes(down_f32, DType::Bf16)?;
        let up_bytes = encode_f32_to_bytes(up_f32, DType::Bf16)?;
        let down_buf = DeviceBuf::alloc_on_stream(
            Arc::clone(&self.driver),
            self.device,
            down_bytes.len().max(256),
            self.compute_stream,
        )?;
        let up_buf = DeviceBuf::alloc_on_stream(
            Arc::clone(&self.driver),
            self.device,
            up_bytes.len().max(256),
            self.compute_stream,
        )?;
        down_buf.upload_sync(&down_bytes, self.compute_stream)?;
        up_buf.upload_sync(&up_bytes, self.compute_stream)?;
        let pair = (Arc::new(down_buf), Arc::new(up_buf));
        let mut map = self.lora_cache.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(cache_key.to_owned(), (Arc::clone(&pair.0), Arc::clone(&pair.1)));
        Ok(pair)
    }

    /// Effective denoising step count used for [`choose_lora_execution_mode`] decisions
    /// ([`DEFAULT_LORA_EXECUTION_STEPS`] when unspecified).
    #[inline]
    pub(crate) fn planned_denoise_steps(&self) -> usize {
        let raw = self.planned_denoise_steps.load(Ordering::Acquire);
        if raw == 0 {
            DEFAULT_LORA_EXECUTION_STEPS
        } else {
            raw
        }
    }

    /// Update the planned denoising step count (`0` = unspecified ->
    /// [`DEFAULT_LORA_EXECUTION_STEPS`]). Clears negative overlay caches whenever the step count
    /// changes and drops stale overlays if the quantized `EagerBake` threshold (`steps >= 4`) is
    /// crossed so a 1–3 step run never reuses an overlay baked for a longer run.
    pub(crate) fn set_planned_denoise_steps(&self, encoded: usize) {
        let prev = self.planned_denoise_steps.swap(encoded, Ordering::AcqRel);
        if prev != encoded {
            self.baked_block_no_targets
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            let prev_steps = if prev == 0 {
                DEFAULT_LORA_EXECUTION_STEPS
            } else {
                prev
            };
            let next_steps = if encoded == 0 {
                DEFAULT_LORA_EXECUTION_STEPS
            } else {
                encoded
            };
            if (prev_steps >= 4) != (next_steps >= 4) && !self.capturing.load(Ordering::Acquire) {
                let _ = self.reset_baked_block_overlays(0);
            }
        }
    }

    /// Synchronize `self.active_baked_fp` against `loras`, dropping stale copy-on-write
    /// `BakedBlockOverlay` regions and invalidating any captured `CUgraphExec`s pointing to old
    /// weight VAs whenever a LoRA is attached, switched, or detached.
    ///
    /// Hot path (unchanged `LoraSet` fingerprint): single atomic `Acquire` load (~1 ns).
    pub(crate) fn sync_active_lora_fingerprint(&self, loras: &LoraSet, is_capturing: bool) {
        let fp = active_lora_overlay_fingerprint(loras);
        if self.active_baked_fp.load(Ordering::Acquire) == fp {
            return;
        }
        if is_capturing {
            return;
        }
        let _ = self.reset_baked_block_overlays(fp);
    }

    /// Drop every active `BakedBlockOverlay` (immediately releasing 100% of their physical VRAM
    /// without D2H capture), update `active_baked_fp` to `next_fp`, and invalidate any captured
    /// graphs referencing prior weight VAs. Returns the number of dropped overlay regions.
    pub(crate) fn reset_baked_block_overlays(&self, next_fp: u64) -> usize {
        let prev_fp = self.active_baked_fp.load(Ordering::Acquire);
        let has_overlays = !self
            .baked_block_overlays
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty();
        if prev_fp == next_fp && !has_overlays {
            return 0;
        }
        self.deactivate_vmm_plans();
        let _ = self.sync_compute_stream();
        let _ = self.driver.synchronize_stream(self.copy_stream);
        let _ = self.varena_upload.sync_copy_stream();
        self.release_auto_pinned_regions(false);
        let drained: Vec<Arc<BakedBlockOverlay>> = {
            let mut overlays = self
                .baked_block_overlays
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            overlays.drain().map(|(_, v)| v).collect()
        };
        self.baked_block_no_targets
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        let dropped = drained.len();
        let mut ids = Vec::with_capacity(dropped);
        for overlay in &drained {
            overlay.region.set_evict_capture_needed(false);
            ids.push(overlay.region.id());
        }
        if !ids.is_empty() {
            let _ = self.varena_device.reclaim_regions_on_stream(
                &ids,
                true,
                self.compute_stream.as_u64(),
            );
        }
        drop(drained);
        let had_graphs = {
            let mut slots = self.graph_slots.lock().unwrap_or_else(|e| e.into_inner());
            let had = !slots.is_empty();
            if had || dropped > 0 {
                slots.clear();
            }
            had
        };
        if dropped > 0 || had_graphs {
            if let Ok(mut rt) = self.runtime.lock() {
                rt.destroy_block_graphs();
            }
            self.conv_scratch_generation.fetch_add(1, Ordering::AcqRel);
        }
        self.active_baked_fp.store(next_fp, Ordering::Release);
        dropped
    }

    /// Lock-free-guarded lookup of the active copy-on-write `BakedBlockOverlay` for `group`.
    #[inline]
    pub(crate) fn active_baked_overlay(&self, group: &str) -> Option<Arc<BakedBlockOverlay>> {
        let fp = self.active_baked_fp.load(Ordering::Acquire);
        if fp == 0 {
            return None;
        }
        let overlays = self
            .baked_block_overlays
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        overlays
            .get(group)
            .filter(|o| o.lora_fingerprint == fp)
            .cloned()
    }

    /// Whether tensor `key` in `group` was baked for `(lane, loras.fingerprint())` inside the
    /// active copy-on-write `BakedBlockOverlay`.
    pub(crate) fn is_tensor_baked_in_group(
        &self,
        group: &str,
        key: &str,
        lane: QuantLane,
        loras: &LoraSet,
    ) -> bool {
        let fp = active_lora_overlay_fingerprint(loras);
        if fp == 0 || self.active_baked_fp.load(Ordering::Acquire) != fp {
            return false;
        }
        let overlays = self
            .baked_block_overlays
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        overlays
            .get(group)
            .is_some_and(|o| o.lora_fingerprint == fp && o.is_tensor_baked(key, lane))
    }

    /// Return the active `varena::Region` for `group`: the copy-on-write `BakedBlockOverlay`
    /// region when active for the current LoRA fingerprint, else the immutable base `Region`.
    pub(crate) fn effective_region_for_group(
        &self,
        group: &str,
        base: &Arc<BoundBlockRegion>,
    ) -> Option<Arc<varena::Region>> {
        if let Some(overlay) = self.active_baked_overlay(group) {
            return Some(Arc::clone(&overlay.region));
        }
        base.varena_region()
    }

    /// Check whether `group`'s effective region (active LoRA overlay or `base`) is already GPU-resident.
    pub(crate) fn is_group_region_resident(&self, group: &str, base: &Arc<BoundBlockRegion>, loras: &LoraSet) -> bool {
        let fp = active_lora_overlay_fingerprint(loras);
        if fp == 0 { return base.holds_contents(); }
        if self.active_baked_fp.load(Ordering::Acquire) != fp { return false; }
        if let Some(overlay) = self.active_baked_overlay(group) {
            return overlay.lora_fingerprint == fp && overlay.region.holds_contents() && !overlay.is_unbacked_evicted();
        }
        self.baked_block_no_targets
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&(group.to_owned(), fp))
            && base.holds_contents()
    }

    /// Whether any group in `groups` currently has a live `BakedBlockOverlay` for `loras`.
    pub(crate) fn has_any_baked_overlay_for_groups(
        &self,
        groups: &[String],
        loras: &LoraSet,
    ) -> bool {
        let fp = active_lora_overlay_fingerprint(loras);
        if fp == 0 || self.active_baked_fp.load(Ordering::Acquire) != fp {
            return false;
        }
        let overlays = self
            .baked_block_overlays
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        groups
            .iter()
            .any(|g| overlays.get(g).is_some_and(|o| o.lora_fingerprint == fp))
    }

    /// Opportunistically prefetch the active region (baked overlay if present, else base) for
    /// `group` on `stream` outside CUDA graph capture.
    pub(crate) fn try_prefetch_group_pin(
        &self,
        group: &str,
        base: &Arc<BoundBlockRegion>,
        stream: StreamHandle,
    ) -> Result<Option<ActiveWeightPin>> {
        if let Some(overlay) = self.active_baked_overlay(group) {
            if overlay.region.holds_contents() || overlay.is_unbacked_evicted() {
                return Ok(None);
            }
            return overlay.try_prefetch_pin(stream);
        }
        if base.holds_contents() {
            return Ok(None);
        }
        Ok(base.try_prefetch_pin(stream)?.map(ActiveWeightPin::from_base))
    }

    /// Evict any active `BakedBlockOverlay` for `group`, returning physical VRAM bytes released.
    pub(crate) fn evict_group_overlay(&self, group: &str) -> usize {
        if let Some(overlay) = self.active_baked_overlay(group) {
            return self
                .varena_device
                .reclaim_regions_on_stream(
                    &[overlay.region.id()],
                    true,
                    self.compute_stream.as_u64(),
                )
                .unwrap_or(0);
        }
        0
    }

    /// Ensure a copy-on-write `BakedBlockOverlay` exists and is resident/auto-pinned for `group`
    /// when `loras` has EagerBake-eligible quantized targets in `group`.
    ///
    /// Called at the entry of `nn::Linear` BEFORE resolving `bias`, `prologue`, or weight VAs so
    /// every tensor pointer inside `group` resolves coherently to the baked overlay after the
    /// shadowed base region is evicted (`0 B` net extra VRAM).
    pub(crate) fn ensure_block_overlay_for_group(
        &self,
        group: &str,
        loras: &LoraSet,
        policy: &QuantPolicy,
        arch: SmArch,
        is_capturing: bool,
    ) -> Result<Option<Arc<BakedBlockOverlay>>> {
        self.sync_active_lora_fingerprint(loras, is_capturing);
        let fp = active_lora_overlay_fingerprint(loras);
        if fp == 0 {
            return Ok(None);
        }
        let base = {
            let map = self.weight_regions.lock().unwrap_or_else(|e| e.into_inner());
            map.get(group).cloned()
        };
        let Some(base) = base else {
            return Ok(None);
        };
        let Some((overlay, pin_opt)) = self.get_or_bake_block_overlay_inner(
            group,
            &base,
            loras,
            policy,
            arch,
            is_capturing,
            false,
        )?
        else {
            return Ok(None);
        };
        if let Some(pin) = pin_opt {
            let prev = {
                let mut pins = self
                    .auto_pinned_regions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                pins.insert(group.to_owned(), pin)
            };
            drop(prev);
        }
        Ok(Some(overlay))
    }

    /// Pin `group` for execution on `compute_stream`, lazily baking a copy-on-write
    /// `BakedBlockOverlay` `varena::Region` and immediately evicting the shadowed base
    /// `varena::Region`'s GPU physical pages (`1-for-1` swap -> `~0 B` net extra VRAM) whenever
    /// `loras` targets quantizable layers in `group`.
    pub(crate) fn acquire_group_pin_with_cow_bake(
        &self,
        group: &str,
        base: &Arc<BoundBlockRegion>,
        loras: &LoraSet,
        policy: &QuantPolicy,
        arch: SmArch,
        is_capturing: bool,
    ) -> Result<ActiveWeightPin> {
        self.sync_active_lora_fingerprint(loras, is_capturing);
        let fp = active_lora_overlay_fingerprint(loras);
        if fp == 0 {
            return Ok(ActiveWeightPin::from_base(base.acquire_pin(self.compute_stream)?));
        }
        if let Some((overlay, pin_opt)) = self.get_or_bake_block_overlay_inner(
            group,
            base,
            loras,
            policy,
            arch,
            is_capturing,
            true,
        )? {
            if let Some(pin) = pin_opt {
                return Ok(pin);
            }
            return overlay.acquire_pin(self.compute_stream);
        }
        Ok(ActiveWeightPin::from_base(base.acquire_pin(self.compute_stream)?))
    }

    #[allow(clippy::too_many_arguments)]
    fn get_or_bake_block_overlay_inner(
        &self,
        group: &str,
        base: &Arc<BoundBlockRegion>,
        loras: &LoraSet,
        policy: &QuantPolicy,
        arch: SmArch,
        is_capturing: bool,
        want_pin: bool,
    ) -> Result<Option<(Arc<BakedBlockOverlay>, Option<ActiveWeightPin>)>> {
        let fp = active_lora_overlay_fingerprint(loras);
        if fp == 0 {
            return Ok(None);
        }
        // Fast hit check.
        let existing = {
            let overlays = self
                .baked_block_overlays
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            overlays
                .get(group)
                .filter(|o| o.lora_fingerprint == fp)
                .cloned()
        };
        if let Some(overlay) = existing {
            if !overlay.is_unbacked_evicted() {
                if want_pin {
                    let pin = overlay.acquire_pin(self.compute_stream)?;
                    return Ok(Some((overlay, Some(pin))));
                }
                return Ok(Some((overlay, None)));
            }
            // Ultra-low-host-RAM edge case: overlay was evicted without host backing. Re-bake
            // directly into the EXACT SAME `overlay.region` VA so captured graphs remain valid!
            if is_capturing {
                return Ok(None);
            }
            let support = self.ops.quant_bake_support(true);
            let steps = self.planned_denoise_steps();
            let targets =
                select_baked_overlay_targets(&base.layout, loras, policy, arch, steps, support)?;
            if targets.is_empty() {
                return Ok(None);
            }
            let Some(pin) = self.bake_block_overlay_into_region(
                base,
                &overlay.region,
                &overlay.host_state,
                fp,
                loras,
                &targets,
            )?
            else {
                return Ok(None);
            };
            return Ok(Some((overlay, Some(pin))));
        }

        // Negative-cache fast path for groups with zero EagerBake targets.
        {
            let no_targets = self
                .baked_block_no_targets
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if no_targets.contains(&(group.to_owned(), fp)) {
                return Ok(None);
            }
        }
        if is_capturing {
            return Ok(None);
        }

        let support = self.ops.quant_bake_support(true);
        let steps = self.planned_denoise_steps();
        let targets =
            select_baked_overlay_targets(&base.layout, loras, policy, arch, steps, support)?;
        if targets.is_empty() {
            self.baked_block_no_targets
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert((group.to_owned(), fp));
            return Ok(None);
        }

        let alloc_len = usize::try_from(base.layout.aligned_bytes)
            .map_err(|_| {
                Error::Weights(format!(
                    "baked overlay {group:?} size {} exceeds usize",
                    base.layout.aligned_bytes
                ))
            })?
            .max(256);
        let is_pinned_shared = base.layout.kind == BlockGroupKind::PinnedShared;
        let host_state = Arc::new(BakedOverlayHostState::new());
        let source = Arc::new(BakedOverlaySource {
            upload: Arc::clone(&self.varena_upload),
            driver: Arc::clone(&self.driver),
            context: self.context,
            copy_stream: self.copy_stream,
            state: Arc::clone(&host_state),
            alloc_len,
        });
        let set_name = if is_pinned_shared {
            "pinned_baked"
        } else {
            "denoise_baked"
        };
        let baked_region = match self
            .varena_device
            .weight_region(alloc_len, source, Some(set_name), None)
        {
            Ok(r) => r,
            Err(
                varena::Error::OutOfMemory { .. }
                | varena::Error::Exhausted { .. }
                | varena::Error::InsufficientPhysicalVram { .. },
            ) => return Ok(None),
            Err(err) => return Err(map_varena_err(err)),
        };
        if is_pinned_shared {
            baked_region.set_high(true);
        }

        let Some(pin) = self.bake_block_overlay_into_region(
            base,
            &baked_region,
            &host_state,
            fp,
            loras,
            &targets,
        )?
        else {
            return Ok(None);
        };

        let (tensor_offsets, tensor_part_offsets, tensor_lanes) =
            BakedBlockOverlay::build_maps(&base.layout);
        let baked_tensors: HashSet<(String, QuantLane)> = targets
            .iter()
            .map(|t| (t.key.clone(), t.lane))
            .collect();
        let overlay = Arc::new(BakedBlockOverlay {
            group: group.to_owned(),
            lora_fingerprint: fp,
            layout: base.layout.clone(),
            region: baked_region,
            baked_tensors,
            host_state,
            tensor_offsets,
            tensor_part_offsets,
            tensor_lanes,
            is_pinned_shared,
            alloc_len,
        });
        self.baked_block_overlays
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(group.to_owned(), Arc::clone(&overlay));
        Ok(Some((overlay, Some(pin))))
    }

    /// Populate `baked_region` directly on GPU from immutable `base`, bake every validated
    /// quantized LoRA target in-place inside `baked_region`, sync `compute_stream`, and
    /// immediately evict `base`'s physical VRAM pages (`1-for-1` swap -> `~0 B` net extra VRAM).
    fn bake_block_overlay_into_region(
        &self,
        base: &Arc<BoundBlockRegion>,
        baked_region: &Arc<varena::Region>,
        host_state: &Arc<BakedOverlayHostState>,
        lora_fingerprint: u64,
        loras: &LoraSet,
        targets: &[BakedTensorTargetSpec],
    ) -> Result<Option<ActiveWeightPin>> {
        /// Cap for the reusable FP32 delta scratch buffer (`64 MiB`); larger matrices are baked
        /// in 16-row-aligned strips reusing this single scratch allocation across strips/targets.
        const DELTA_SCRATCH_CAP_BYTES: usize = 64 * 1024 * 1024;
        /// 256-byte (`64 * sizeof(f32)`) alignment for packed `up`/`down` slices in the upload buf.
        const PACK_ALIGN_F32: usize = 64;
        #[inline]
        fn align_f32(elems: usize) -> Option<usize> {
            elems
                .checked_add(PACK_ALIGN_F32 - 1)
                .map(|v| v & !(PACK_ALIGN_F32 - 1))
        }
        struct PreparedBakeTarget<'a> {
            target: &'a BakedTensorTargetSpec,
            n_i32: i32,
            k_i32: i32,
            total_rank: usize,
            total_rank_i32: i32,
            up_elem_offset: usize,
            down_elem_offset: usize,
            scale2_offset: Option<u64>,
        }

        let alloc_len = baked_region.len();
        // 1. Pin immutable base region so its physical pages cannot be evicted while we read them.
        let base_pin = base.acquire_pin(self.compute_stream)?;

        // 2. Map & pin destination `varena::Region` (triggers `varena`'s unified Belady reclaim +
        //    lazy `capture_before_evict` automatically on 12-24 GiB consumer GPUs!).
        host_state
            .initial_gpu_populate
            .store(true, Ordering::Release);
        let baked_pin = match use_region_on(baked_region, self.compute_stream) {
            Ok(p) => p,
            Err(err) if err.is_oom() => {
                host_state
                    .initial_gpu_populate
                    .store(false, Ordering::Release);
                return Ok(None);
            }
            Err(err) => {
                host_state
                    .initial_gpu_populate
                    .store(false, Ordering::Release);
                return Err(err);
            }
        };

        let abort_overlay = |baked_pin: varena::Pin| {
            let _ = self.sync_compute_stream();
            host_state.unbacked_evicted.store(true, Ordering::Release);
            baked_region.set_evict_capture_needed(false);
            release_pin_fenced(baked_pin, self.compute_stream);
            let _ = baked_region.evict_idle(true);
        };

        let bake_res: Result<Option<()>> = (|| {
            // 3. Copy the full base region verbatim via single GPU D2D memcpy (~0.2 ms at 1.8 TB/s),
            //    preserving every norm, bias, BF16 linear, and untouched slice identically.
            self.driver.dtod_on_stream(
                baked_region.ptr(),
                base.stable_va,
                alloc_len,
                self.compute_stream,
            )?;

            // 4a. Validate targets and lay out all scaled `up[n, r]` and `down[r, k]` slices for
            //     this block into one 256-byte-aligned host FP32 buffer while the D2D copy runs.
            let mut target_deltas = Vec::with_capacity(targets.len());
            let mut total_packed_elems = 0usize;
            let mut max_target_delta_bytes = 0usize;
            for target in targets {
                let deltas = loras.unbaked_deltas_for(&target.lora_target);
                if deltas.is_empty() {
                    continue;
                }
                let total_rank: usize = deltas.iter().map(|d| d.rank).sum();
                if total_rank == 0 {
                    continue;
                }
                let n = target.n;
                let k = target.k;
                let n_i32 = i32::try_from(n)
                    .map_err(|_| Error::Config(format!("quantized bake n={n} exceeds i32::MAX")))?;
                let k_i32 = i32::try_from(k)
                    .map_err(|_| Error::Config(format!("quantized bake k={k} exceeds i32::MAX")))?;
                let total_rank_i32 = i32::try_from(total_rank).map_err(|_| {
                    Error::Config(format!("quantized bake rank={total_rank} exceeds i32::MAX"))
                })?;
                let scale2_offset = if target.lane == QuantLane::Nvfp4 {
                    Some(target.scale2_offset.ok_or_else(|| {
                        Error::Weights(format!(
                            "NVFP4 CoW bake {:?} missing scale_2 offset",
                            target.key
                        ))
                    })?)
                } else {
                    None
                };
                let up_elems = n.checked_mul(total_rank).ok_or_else(|| {
                    Error::Config(format!(
                        "quantized bake up size overflow ({n} * {total_rank})"
                    ))
                })?;
                let down_elems = total_rank.checked_mul(k).ok_or_else(|| {
                    Error::Config(format!(
                        "quantized bake down size overflow ({total_rank} * {k})"
                    ))
                })?;
                let up_elem_offset = total_packed_elems;
                let down_elem_offset = up_elem_offset
                    .checked_add(up_elems)
                    .and_then(align_f32)
                    .ok_or_else(|| {
                        Error::Config("quantized bake packed upload offset overflow".into())
                    })?;
                total_packed_elems = down_elem_offset
                    .checked_add(down_elems)
                    .and_then(align_f32)
                    .ok_or_else(|| {
                        Error::Config("quantized bake packed upload size overflow".into())
                    })?;
                if let Some(delta_bytes) = n
                    .checked_mul(k)
                    .and_then(|elems| elems.checked_mul(std::mem::size_of::<f32>()))
                {
                    max_target_delta_bytes = max_target_delta_bytes.max(delta_bytes);
                }
                target_deltas.push((
                    PreparedBakeTarget {
                        target,
                        n_i32,
                        k_i32,
                        total_rank,
                        total_rank_i32,
                        up_elem_offset,
                        down_elem_offset,
                        scale2_offset,
                    },
                    deltas,
                ));
            }

            if target_deltas.is_empty() {
                self.sync_compute_stream()?;
                return Ok(Some(()));
            }

            // 4b. Pack all LoRA factors and issue ONE stream-ordered async H2D upload per block.
            let mut packed_f32 = vec![0.0f32; total_packed_elems];
            for (prep, deltas) in &target_deltas {
                let n = prep.target.n;
                let k = prep.target.k;
                let total_rank = prep.total_rank;
                let mut r_cursor = 0usize;
                for delta in deltas {
                    let r = delta.rank;
                    let s = delta.effective_scale;
                    for o in 0..n {
                        let dst_start = prep.up_elem_offset + o * total_rank + r_cursor;
                        let dst_row = &mut packed_f32[dst_start..dst_start + r];
                        let src_row = &delta.up[o * r..(o + 1) * r];
                        for (dst_v, &src_v) in dst_row.iter_mut().zip(src_row.iter()) {
                            *dst_v = src_v * s;
                        }
                    }
                    let d_start = prep.down_elem_offset + r_cursor * k;
                    packed_f32[d_start..d_start + r * k].copy_from_slice(delta.down);
                    r_cursor += r;
                }
            }

            let packed_bytes = total_packed_elems
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| {
                    Error::Config("quantized bake packed upload byte size overflow".into())
                })?;
            let up_down_buf = match DeviceBuf::alloc_on_stream(
                Arc::clone(&self.driver),
                self.device,
                packed_bytes.max(256),
                self.compute_stream,
            ) {
                Ok(b) => b,
                Err(err) if err.is_oom() => return Ok(None),
                Err(err) => return Err(err),
            };
            let staged_upload: StagedF32Upload<'_> =
                up_down_buf.upload_f32_async(packed_f32, self.compute_stream)?;

            // Reusable FP32 delta scratch buffer for cuBLASLt GEMM (`up @ down`). On OOM, fall
            // back cleanly to the inline low-rank path inside `strassen_lora_bake_*`.
            let delta_buf = if max_target_delta_bytes > 0 {
                let scratch_bytes = max_target_delta_bytes
                    .min(DELTA_SCRATCH_CAP_BYTES)
                    .max(256);
                match DeviceBuf::alloc_on_stream(
                    Arc::clone(&self.driver),
                    self.device,
                    scratch_bytes,
                    self.compute_stream,
                ) {
                    Ok(b) => Some(b),
                    Err(err) if err.is_oom() => {
                        tracing::debug!(
                            group = %base.layout.name,
                            scratch_mib = scratch_bytes >> 20,
                            "LoRA bake delta scratch OOM; falling back to inline low-rank bake"
                        );
                        None
                    }
                    Err(err) => return Err(err),
                }
            } else {
                None
            };

            // 4c. Enqueue cuBLASLt FP32 delta GEMM + `strassen_lora_bake_*` for every target with
            //     zero intermediate stream drains.
            let factors_ptr = up_down_buf.ptr();
            let seed = (lora_fingerprint & 0x7FFF_FFFF) as u32;
            for (prep, _) in &target_deltas {
                let target = prep.target;
                let n = target.n;
                let k = target.k;
                let up_ptr =
                    factors_ptr + (prep.up_elem_offset * std::mem::size_of::<f32>()) as u64;
                let down_ptr =
                    factors_ptr + (prep.down_elem_offset * std::mem::size_of::<f32>()) as u64;
                let grid = match target.lane {
                    QuantLane::Fp8Rowwise | QuantLane::Int8ConvRot => QuantBakeGrid::Refit,
                    QuantLane::Nvfp4 => QuantBakeGrid::Keep,
                    _ => unreachable!(),
                };
                let src_w = base.stable_va + target.weight_offset;
                let src_s = base.stable_va + target.scale_offset;
                let dst_w = baked_region.ptr() + target.weight_offset;
                let dst_s = baked_region.ptr() + target.scale_offset;

                let launch_bake = |w_off: u64,
                                   s_off: u64,
                                   rows_i32: i32,
                                   args: &LoraBakeDeltaArgs|
                 -> Result<()> {
                    match target.lane {
                        QuantLane::Fp8Rowwise => self.ops.lora_bake_fp8_rowwise(
                            src_w + w_off,
                            src_s + s_off,
                            dst_w + w_off,
                            dst_s + s_off,
                            rows_i32,
                            prep.k_i32,
                            args,
                            self.compute_stream,
                        ),
                        QuantLane::Int8ConvRot => self.ops.lora_bake_int8_convrot(
                            src_w + w_off,
                            src_s + s_off,
                            dst_w + w_off,
                            dst_s + s_off,
                            rows_i32,
                            prep.k_i32,
                            args,
                            self.compute_stream,
                        ),
                        QuantLane::Nvfp4 => {
                            let s2_off = prep.scale2_offset.ok_or_else(|| {
                                Error::Weights(format!(
                                    "NVFP4 CoW bake {:?} missing scale_2 offset",
                                    target.key
                                ))
                            })?;
                            self.ops.lora_bake_nvfp4(
                                src_w + w_off,
                                src_s + s_off,
                                base.stable_va + s2_off,
                                dst_w + w_off,
                                dst_s + s_off,
                                baked_region.ptr() + s2_off,
                                None,
                                rows_i32,
                                prep.k_i32,
                                args,
                                self.compute_stream,
                            )
                        }
                        _ => unreachable!(),
                    }
                };

                let max_strip_rows = delta_buf.as_ref().and_then(|buf| {
                    let row_bytes = k.checked_mul(std::mem::size_of::<f32>())?;
                    let raw = buf.bytes().checked_div(row_bytes)?;
                    if raw == 0
                        || (target.lane == QuantLane::Nvfp4
                            && grid == QuantBakeGrid::Refit
                            && raw < n)
                    {
                        None
                    } else if raw >= n {
                        Some(n)
                    } else if raw >= 16 {
                        Some(raw & !15)
                    } else {
                        Some(raw)
                    }
                });

                if let (Some(d_buf), Some(strip_cap)) = (delta_buf.as_ref(), max_strip_rows) {
                    let args = LoraBakeDeltaArgs {
                        dense_delta: Some(d_buf.ptr()),
                        dense_delta_is_bf16: false,
                        dense_scale: 1.0,
                        rounding: QuantBakeRounding::Feedback,
                        grid,
                        seed,
                        ..LoraBakeDeltaArgs::default()
                    };
                    let mut row_start = 0usize;
                    while row_start < n {
                        let strip_rows = (n - row_start).min(strip_cap);
                        let up_strip_ptr = up_ptr
                            + (row_start as u64)
                                * (prep.total_rank as u64)
                                * (std::mem::size_of::<f32>() as u64);
                        self.cublas.matmul_nn_f32(
                            up_strip_ptr,
                            down_ptr,
                            d_buf.ptr(),
                            strip_rows,
                            k,
                            prep.total_rank,
                            &self.cublas_workspace,
                            self.compute_stream,
                        )?;
                        let (w_off, s_off) = match target.lane {
                            QuantLane::Fp8Rowwise | QuantLane::Int8ConvRot => (
                                (row_start as u64) * (k as u64),
                                (row_start as u64) * (std::mem::size_of::<f32>() as u64),
                            ),
                            QuantLane::Nvfp4 => (
                                (row_start as u64) * ((k / 2) as u64),
                                (row_start as u64) * ((k / 16) as u64),
                            ),
                            _ => unreachable!(),
                        };
                        launch_bake(w_off, s_off, strip_rows as i32, &args)?;
                        row_start += strip_rows;
                    }
                } else {
                    let args = LoraBakeDeltaArgs {
                        up: Some(up_ptr),
                        down: Some(down_ptr),
                        rank: prep.total_rank_i32,
                        alpha: 1.0,
                        rounding: QuantBakeRounding::Feedback,
                        grid,
                        seed,
                        ..LoraBakeDeltaArgs::default()
                    };
                    launch_bake(0, 0, prep.n_i32, &args)?;
                }
            }

            // 5. Single stream drain for the entire block: ensures async H2D upload, all cuBLASLt
            //    delta GEMMs, and all GPU bake writes have completed before releasing scratch.
            staged_upload.wait()?;
            Ok(Some(()))
        })();

        match bake_res {
            Ok(Some(())) => {}
            Ok(None) => {
                abort_overlay(baked_pin);
                return Ok(None);
            }
            Err(err) => {
                abort_overlay(baked_pin);
                return Err(err);
            }
        }
        host_state.unbacked_evicted.store(false, Ordering::Release);
        baked_region.set_evict_capture_needed(!host_state.has_host_buf());

        drop(base_pin);
        self.release_auto_pinned_group(&base.layout.name);
        if let Some(base_vr) = base.varena_region() {
            let released = base_vr.evict_idle(true).unwrap_or(0);
            tracing::debug!(
                group = %base.layout.name,
                baked_layers = targets.len(),
                baked_mib = alloc_len >> 20,
                base_evicted_mib = released >> 20,
                "CoW quantized LoRA overlay baked in varena; shadowed base slab evicted"
            );
        }

        Ok(Some(ActiveWeightPin::from_baked_pin(
            baked_pin,
            self.compute_stream,
        )))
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
            let mut rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
            rt.destroy_block_graph_slots(&evicted);
        }
        Ok(lease)
    }

    /// Begin capturing a graph segment into `slot` without retaining `self.runtime`'s mutex across
    /// user recording code (enables breakable CUDA graphs via `StepCtx::no_graph`).
    ///
    /// Synchronizes `compute_stream` before overwriting an existing `CUgraphExec` handle so no
    /// in-flight replay of the old graph is destroyed while still executing on GPU.
    pub(crate) fn begin_capture_segment(
        &self,
        slot: usize,
    ) -> std::result::Result<Option<varena::CaptureGuard>, CaptureSegmentError> {
        let has_prior = {
            let rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
            rt.block_graph(slot).is_some()
        };
        if has_prior {
            self.sync_compute_stream()
                .map_err(CaptureSegmentError::Fatal)?;
        }
        // Ensure any VMM conv scratch or auto-pinned weight regions unmapped by
        // `release_ephemeral_buffers()` / `reclaim_own_vmm_weights()` / `release_idle_run_leases()`
        // between Warmup and Capture are remapped/re-pinned at their preserved VAs BEFORE entering
        // stream capture (and AFTER any prior-graph stream sync so fresh conv leases stay held!).
        self.ensure_conv_scratch_rematerialized()
            .map_err(CaptureSegmentError::Fatal)?;
        self.ensure_auto_pinned_for_replay()
            .map_err(CaptureSegmentError::Fatal)?;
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
    /// and immediately launch the segment under `enter_replay`.
    pub(crate) fn end_and_launch_capture_segment(
        &self,
        slot: usize,
        cap_guard: Option<varena::CaptureGuard>,
    ) -> std::result::Result<(), CaptureSegmentError> {
        self.capturing.store(false, Ordering::Release);
        let graph_res = {
            let rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
            rt.end_stream_capture_graph_classified(slot)
        };
        // Stream capture is now closed: release `varena::CaptureGuard` BEFORE calling
        // `cuGraphInstantiateWithParams` so `acquire_with_reclaim` can evict idle
        // stable-VA weight blocks if graph instantiation hits transient VRAM pressure.
        drop(cap_guard);
        let graph = match graph_res {
            Ok(g) => g,
            Err((err, recoverable)) => {
                return Err(
                    if recoverable && !err.is_device_fault() && !matches!(err, Error::Cancelled) {
                        CaptureSegmentError::RecoverableCapture(err)
                    } else {
                        CaptureSegmentError::Fatal(err)
                    },
                );
            }
        };
        let exec = match graph.instantiate_with_reclaim() {
            Ok(e) => e,
            Err((err, recoverable)) => {
                return Err(
                    if recoverable && !err.is_device_fault() && !matches!(err, Error::Cancelled) {
                        CaptureSegmentError::RecoverableCapture(err)
                    } else {
                        CaptureSegmentError::Fatal(err)
                    },
                );
            }
        };
        {
            let mut rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
            rt.store_block_graph_exec(slot, exec);
        }
        let _replay_guard = self
            .varena_device
            .enter_replay(self.compute_stream.as_u64())
            .map_err(|e| CaptureSegmentError::Fatal(map_varena_err(e)))?;
        let rt = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        rt.launch_block_graph(slot)
            .map_err(CaptureSegmentError::Fatal)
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
        self.ensure_conv_scratch_rematerialized()?;
        self.ensure_auto_pinned_for_replay()?;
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
/// guarantee that `workspaces` never outlive `comm_stream`, and neither outlives `engine`.
///
/// Field declaration order enforces safe drop order:
/// 1. `workspaces` drops FIRST (freeing `DeviceBuf`s while `comm_stream` and `engine` live).
/// 2. `comm_stream` drops SECOND (sealing/retiring/destroying the stream while `engine` lives).
/// 3. `engine` drops LAST (releasing the retained CUDA primary context).
#[cfg(feature = "cuda")]
#[derive(Default)]
struct RankState {
    workspaces: RankWorkspaceCache,
    comm_stream: Option<RankCommStream>,
    engine: Option<Arc<Engine>>,
}

/// Per-rank Option B NCCL clique state owned by a [`ProcessGroup`] handle (`cl-1444`).
///
/// Field declaration order enforces exact safe Rust teardown when the FINAL `Arc<NcclCliqueState>`
/// drops:
/// 1. `comm` drops FIRST — releasing this rank's [`NcclProcessRankComm`] while its
///    `UlyssesRankWorkspace` `DeviceBuf`s, `comm_stream`, and CUDA primary context are still live.
/// 2. `rank_state` drops SECOND in order: `workspaces` → `comm_stream` → `engine`, with
///    the retained CUDA primary context pushed onto the calling thread.
#[cfg(feature = "cuda")]
struct NcclCliqueState {
    comm: Option<Arc<NcclProcessRankComm>>,
    rank_state: Mutex<RankState>,
    poisoned: AtomicBool,
}

#[cfg(feature = "cuda")]
impl Drop for NcclCliqueState {
    fn drop(&mut self) {
        // 1. Release this rank's NCCL communicator FIRST while all workspace buffers, stream &
        //    context remain live.
        drop(self.comm.take());
        // 2. Drop workspaces (`DeviceBuf`, `SyncEvent`) BEFORE destroying the shared
        //    `comm_stream`, and release `engine` LAST, with the retained CUDA primary context
        //    pushed onto the calling thread.
        let mut rank = self.rank_state.lock().unwrap_or_else(|e| e.into_inner());
        let rank = &mut *rank;
        {
            let _ctx = rank
                .engine
                .as_ref()
                .and_then(|e| e.cuda_inner().ok())
                .and_then(|cuda| cuda.driver.push_context(cuda.context).ok());
            rank.workspaces.clear();
            rank.comm_stream = None;
        }
        rank.engine = None;
    }
}

/// Multi-GPU process group powering transparent 1×–8× Ulysses Sequence Parallelism inside
/// [`crate::v1::nn::Attention`] and [`crate::v1::ctx::StepCtx`].
pub struct ProcessGroup {
    world_size: usize,
    rank: usize,
    comm_generation: u64,
    ordered_physical_ranks: Vec<u32>,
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
        Ok(Arc::new(Self { world_size, rank, comm_generation, ordered_physical_ranks, #[cfg(feature = "cuda")] clique: None }))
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
            comm: Some(comm),
            rank_state: Mutex::new(RankState::default()),
            poisoned: AtomicBool::new(false),
        });
        Ok(Arc::new(Self { world_size, rank, comm_generation, ordered_physical_ranks, clique: Some(clique) }))
    }

    /// Release all cached Ulysses All-to-All workspaces and retained `Engine` references for this
    /// rank so cached NCCL cliques never retain workspace VRAM or stale `Engine` instances across
    /// requests or model switches.
    pub fn clear_workspaces(&self) {
        #[cfg(feature = "cuda")]
        if let Some(ref clique) = self.clique {
            let mut rank = clique
                .rank_state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let rank = &mut *rank;
            let trim_dev = {
                let cuda_opt = rank.engine.as_ref().and_then(|e| e.cuda_inner().ok());
                let _ctx = cuda_opt.and_then(|cuda| cuda.driver.push_context(cuda.context).ok());
                let had_ws = !rank.workspaces.is_empty();
                rank.workspaces.clear();
                rank.comm_stream = None;
                if had_ws {
                    cuda_opt.map(|cuda| (cuda.device, cuda.compute_stream.as_u64()))
                } else {
                    None
                }
            };
            if let Some((dev, stream)) = trim_dev
                && let Some(mgr) = varena::GpuMemoryManager::get(dev)
            {
                let _ = mgr.trim_fast_on_stream(stream);
            }
            rank.engine = None;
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

    /// Monotonic communicator generation (`0` for single-GPU/unversioned CPU) for [`crate::graph_cache::GraphKey`].
    #[inline] pub fn comm_generation(&self) -> u64 { self.comm_generation }
    /// Canonical ordered physical GPU ordinals participating in this process group for [`crate::graph_cache::GraphKey`].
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
        if rank_state.engine.as_ref().is_none_or(|prev| !Arc::ptr_eq(prev, engine)) {
            rank_state.engine = Some(Arc::clone(engine));
        }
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
        let (clique, _comm) = self.live_clique_and_comm()?;
        let rt = cuda.runtime.try_lock().map_err(|_| {
            Error::Schedule("cannot prepare Ulysses NCCL workspace while CUDA graph capture holds runtime lock".into())
        })?;
        let mut rank_state = clique.rank_state.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.ensure_ulysses_workspace_locked(engine, cuda, &rt, &mut rank_state, global_seq_q, global_seq_kv, num_heads, head_dim)?;
        Ok(())
    }

    /// Build a validated unequal-length [`UlyssesCrossPlan`] for global query length `seq_q`,
    /// global key/value length `seq_kv`, total attention heads `num_heads`, and `head_dim`.
    pub fn ulysses_cross_plan(
        &self,
        seq_q: usize,
        seq_kv: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<UlyssesCrossPlan> {
        UlyssesCrossPlan::new(self.world_size, seq_q, seq_kv, num_heads, head_dim)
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
            engine, cuda, &rt, &mut rank_state, global_seq_q, global_seq_kv, num_heads, head_dim,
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
        clique: &NcclCliqueState,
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
        if rank_state
            .engine
            .as_ref()
            .is_none_or(|prev| !Arc::ptr_eq(prev, engine))
        {
            rank_state.engine = Some(Arc::clone(engine));
        }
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

    /// Gather equal-sized per-rank sequence shards on CUDA via `ncclAllGather`.
    #[cfg(feature = "cuda")]
    pub(crate) fn all_gather_bytes(
        &self,
        engine: &Arc<Engine>,
        send_va: CuDevicePtr,
        recv_va: CuDevicePtr,
        send_bytes: usize,
    ) -> Result<()> {
        let cuda = engine.cuda_inner()?;
        let _ctx_guard = cuda.driver.push_context(cuda.context)?;
        let (clique, comm) = self.live_clique_and_comm()?;
        self.run_on_rank_comm_stream(&clique, engine, cuda, |stream| {
            comm.all_gather(send_va, recv_va, send_bytes, NcclDataType::Uint8, stream)
        })
    }

    /// Gather arbitrary uneven (including zero-byte) per-rank sequence shards onto `dst_rank`
    /// on CUDA using grouped P2P `ncclSend`/`ncclRecv` + local D2D copy for `dst_rank`.
    ///
    /// Only `dst_rank` needs a valid `recv_va` (zero wasted VRAM on non-destination ranks).
    #[cfg(feature = "cuda")]
    pub(crate) fn gather_bytes_ragged(
        &self,
        engine: &Arc<Engine>,
        send_va: Option<CuDevicePtr>,
        send_bytes: usize,
        rank_byte_counts: &[usize],
        recv_va: Option<CuDevicePtr>,
        dst_rank: usize,
    ) -> Result<()> {
        if rank_byte_counts.len() != self.world_size {
            return Err(Error::Config(format!(
                "gather_bytes_ragged rank_byte_counts len ({}) != world_size ({})",
                rank_byte_counts.len(),
                self.world_size
            )));
        }
        if dst_rank >= self.world_size {
            return Err(Error::Config(format!(
                "gather_bytes_ragged dst_rank ({dst_rank}) >= world_size ({})",
                self.world_size
            )));
        }
        if rank_byte_counts[self.rank] != send_bytes {
            return Err(Error::Config(format!(
                "gather_bytes_ragged rank {} send_bytes ({send_bytes}) != rank_byte_counts[{}] ({})",
                self.rank, self.rank, rank_byte_counts[self.rank]
            )));
        }
        let cuda = engine.cuda_inner()?;
        let _ctx_guard = cuda.driver.push_context(cuda.context)?;
        let (clique, comm) = self.live_clique_and_comm()?;

        if self.rank == dst_rank {
            let mut offsets = Vec::with_capacity(self.world_size);
            let mut cursor = 0usize;
            for &bytes in rank_byte_counts {
                offsets.push(cursor);
                cursor = cursor
                    .checked_add(bytes)
                    .ok_or_else(|| Error::Config("gather_bytes_ragged total byte overflow".into()))?;
            }
            if cursor == 0 {
                return Ok(());
            }
            let dst_base = recv_va.ok_or_else(|| {
                Error::Config("gather_bytes_ragged dst_rank missing recv buffer".into())
            })?;
            if send_bytes > 0 {
                let src_base = send_va.ok_or_else(|| {
                    Error::Config("gather_bytes_ragged dst_rank missing send buffer".into())
                })?;
                cuda.dtod_async(dst_base + offsets[dst_rank] as u64, src_base, send_bytes)?;
            }
            let any_peer_recv = rank_byte_counts
                .iter()
                .enumerate()
                .any(|(peer, &b)| peer != dst_rank && b > 0);
            if any_peer_recv {
                self.run_on_rank_comm_stream(&clique, engine, cuda, |stream| {
                    comm.group(|c| {
                        for (peer, &bytes) in rank_byte_counts.iter().enumerate() {
                            if peer == dst_rank || bytes == 0 {
                                continue;
                            }
                            c.recv(
                                dst_base + offsets[peer] as u64,
                                bytes,
                                NcclDataType::Uint8,
                                peer,
                                stream,
                            )?;
                        }
                        Ok(())
                    })
                })?;
            }
        } else if send_bytes > 0 {
            let src_base = send_va.ok_or_else(|| {
                Error::Config("gather_bytes_ragged sender rank missing send buffer".into())
            })?;
            self.run_on_rank_comm_stream(&clique, engine, cuda, |stream| {
                comm.group(|c| c.send(src_base, send_bytes, NcclDataType::Uint8, dst_rank, stream))
            })?;
        }
        Ok(())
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
            self.run_on_rank_comm_stream(&clique, engine, cuda, |stream| {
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
        self.run_on_rank_comm_stream(&clique, engine, cuda, |stream| {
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

    /// Gather uneven (possibly zero-length) host byte shards from every rank onto `root` via
    /// [`Self::gather_bytes_ragged`], returning `Ok(Some(concatenated))` on `root` and `Ok(None)`
    /// on follower ranks. Zero-cost clone when `world_size == 1`.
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
            let send_buf = if !local_bytes.is_empty() {
                let buf = DeviceBuf::alloc_on_stream(
                    Arc::clone(&cuda.driver),
                    cuda.device,
                    local_bytes.len().max(256),
                    cuda.compute_stream,
                )?;
                buf.upload_sync(local_bytes, cuda.compute_stream)?;
                Some(buf)
            } else {
                None
            };
            let recv_buf = if self.rank == root {
                Some(DeviceBuf::alloc_on_stream(
                    Arc::clone(&cuda.driver),
                    cuda.device,
                    total_bytes.max(256),
                    cuda.compute_stream,
                )?)
            } else {
                None
            };
            self.gather_bytes_ragged(
                engine,
                send_buf.as_ref().map(DeviceBuf::ptr),
                local_bytes.len(),
                rank_byte_counts,
                recv_buf.as_ref().map(DeviceBuf::ptr),
                root,
            )?;
            if let Some(ref recv) = recv_buf {
                let mut out = vec![0u8; total_bytes];
                recv.download_sync(&mut out, cuda.compute_stream)?;
                Ok(Some(out))
            } else {
                cuda.driver.synchronize_stream(cuda.compute_stream)?;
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

fn read_contiguous_bytes_cpu(
    cpu: &CpuEngineInner,
    tensor: &Tensor,
    byte_len: usize,
) -> Result<Vec<u8>> {
    let view_off = tensor.view_byte_offset();
    match tensor.storage() {
        StorageRef::Host(buf) => {
            let end = view_off + byte_len;
            buf.get(view_off..end).map(|s| s.to_vec()).ok_or_else(|| {
                Error::Config(format!(
                    "host tensor slice [{view_off}..{end}) out of bounds for {} B buffer",
                    buf.len()
                ))
            })
        }
        StorageRef::Scratch {
            arena_id,
            byte_offset,
            ..
        } => {
            let slabs = cpu.scratch_slabs.lock().unwrap_or_else(|e| e.into_inner());
            let slab = slabs.get(arena_id).ok_or_else(|| {
                Error::Schedule(format!("scratch arena {arena_id} not initialized on CPU Engine"))
            })?;
            let start = byte_offset + view_off;
            let end = start + byte_len;
            slab.get(start..end).map(|s| s.to_vec()).ok_or_else(|| {
                Error::Schedule(format!(
                    "scratch slice [{start}..{end}) out of bounds for {} B slab",
                    slab.len()
                ))
            })
        }
        StorageRef::Persistent(handle) => {
            let buf_lock = handle.cpu_buf().ok_or_else(|| {
                Error::Config(format!(
                    "persistent tensor id={} has no CPU backing buffer",
                    handle.id()
                ))
            })?;
            let buf = buf_lock.lock().unwrap_or_else(|e| e.into_inner());
            let end = view_off + byte_len;
            buf.get(view_off..end).map(|s| s.to_vec()).ok_or_else(|| {
                Error::Config(format!(
                    "persistent tensor slice [{view_off}..{end}) out of bounds for {} B buffer",
                    buf.len()
                ))
            })
        }
        StorageRef::Weight(slice) => {
            let map = cpu.weight_bufs.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(buf) = map.get(&(slice.group.clone(), slice.key.clone())) {
                let end = view_off + byte_len;
                return buf.get(view_off..end).map(|s| s.to_vec()).ok_or_else(|| {
                    Error::Weights(format!(
                        "weight slice [{view_off}..{end}) out of bounds for {} B buffer",
                        buf.len()
                    ))
                });
            }
            drop(map);
            let (seed, synth_shape) = cpu
                .weight_seeds
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&(slice.group.clone(), slice.key.clone()))
                .copied()
                .unwrap_or((0x57A5_5E11, tensor.dim_vec()));
            let total_elems = slice.byte_len / tensor.dtype().byte_size().max(1);
            let vals = synthesize_weight_f32(&slice.key, seed, total_elems, synth_shape.as_slice());
            let synth_bytes = encode_f32_to_bytes(&vals, tensor.dtype())?;
            let end = view_off + byte_len;
            synth_bytes
                .get(view_off..end)
                .map(|s| s.to_vec())
                .ok_or_else(|| {
                    Error::Weights(format!(
                        "synthetic weight slice [{view_off}..{end}) out of bounds for {} B buffer",
                        synth_bytes.len()
                    ))
                })
        }
    }
}

fn read_strided_f32_cpu(cpu: &CpuEngineInner, tensor: &Tensor) -> Result<Vec<f32>> {
    let view_off = tensor.view_byte_offset();
    let dtype = tensor.dtype();
    let shape = tensor.shape();
    let strides = tensor.strides();
    let numel = tensor.numel();
    let elem_bytes = dtype.byte_size();

    let extract = |base: &[u8], base_off: usize| -> Result<Vec<f32>> {
        if tensor.is_contiguous() {
            let start = base_off + view_off;
            let end = start + numel * elem_bytes;
            let slice = base.get(start..end).ok_or_else(|| {
                Error::Config(format!(
                    "CPU tensor read [{start}..{end}) out of bounds for {} B buffer",
                    base.len()
                ))
            })?;
            return decode_bytes_to_f32(slice, dtype);
        }
        let mut out = Vec::with_capacity(numel);
        if numel == 0 {
            return Ok(out);
        }
        let ndim = shape.len();
        let mut coords = vec![0usize; ndim];
        for _ in 0..numel {
            let mut elem_idx = 0usize;
            for d in 0..ndim {
                elem_idx += coords[d] * strides[d];
            }
            let pos = base_off + view_off + elem_idx * elem_bytes;
            let bytes = base.get(pos..pos + elem_bytes).ok_or_else(|| {
                Error::Config(format!(
                    "strided CPU tensor read at [{pos}..{}) out of bounds for {} B buffer",
                    pos + elem_bytes,
                    base.len()
                ))
            })?;
            out.push(decode_one_f32(bytes, dtype)?);
            // Increment multi-dimensional coordinates in row-major order.
            for d in (0..ndim).rev() {
                coords[d] += 1;
                if coords[d] < shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Ok(out)
    };

    match tensor.storage() {
        StorageRef::Host(buf) => extract(buf, 0),
        StorageRef::Scratch {
            arena_id,
            byte_offset,
            ..
        } => {
            let slabs = cpu.scratch_slabs.lock().unwrap_or_else(|e| e.into_inner());
            let slab = slabs.get(arena_id).ok_or_else(|| {
                Error::Schedule(format!("scratch arena {arena_id} not initialized on CPU Engine"))
            })?;
            extract(slab, *byte_offset)
        }
        StorageRef::Persistent(handle) => {
            let buf_lock = handle.cpu_buf().ok_or_else(|| {
                Error::Config(format!(
                    "persistent tensor id={} has no CPU backing buffer",
                    handle.id()
                ))
            })?;
            let buf = buf_lock.lock().unwrap_or_else(|e| e.into_inner());
            extract(&buf, 0)
        }
        StorageRef::Weight(slice) => {
            let map = cpu.weight_bufs.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(buf) = map.get(&(slice.group.clone(), slice.key.clone())) {
                return extract(buf, 0);
            }
            drop(map);
            let (seed, synth_shape) = cpu
                .weight_seeds
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&(slice.group.clone(), slice.key.clone()))
                .copied()
                .unwrap_or((0x57A5_5E11, tensor.dim_vec()));
            let total_elems = slice.byte_len / dtype.byte_size().max(1);
            let vals = synthesize_weight_f32(&slice.key, seed, total_elems, synth_shape.as_slice());
            let synth_bytes = encode_f32_to_bytes(&vals, dtype)?;
            extract(&synth_bytes, 0)
        }
    }
}

fn write_strided_f32_cpu(cpu: &CpuEngineInner, tensor: &Tensor, values: &[f32]) -> Result<()> {
    let view_off = tensor.view_byte_offset();
    let dtype = tensor.dtype();
    let shape = tensor.shape();
    let strides = tensor.strides();
    let numel = tensor.numel();
    let elem_bytes = dtype.byte_size();

    let commit = |base: &mut [u8], base_off: usize| -> Result<()> {
        let base_len = base.len();
        if tensor.is_contiguous() {
            let encoded = encode_f32_to_bytes(values, dtype)?;
            let start = base_off + view_off;
            let end = start + encoded.len();
            let dst = base.get_mut(start..end).ok_or_else(|| {
                Error::Config(format!(
                    "CPU tensor write [{start}..{end}) out of bounds for {base_len} B buffer"
                ))
            })?;
            dst.copy_from_slice(&encoded);
            return Ok(());
        }
        if numel == 0 {
            return Ok(());
        }
        let ndim = shape.len();
        let mut coords = vec![0usize; ndim];
        for &val in values {
            let mut elem_idx = 0usize;
            for d in 0..ndim {
                elem_idx += coords[d] * strides[d];
            }
            let pos = base_off + view_off + elem_idx * elem_bytes;
            let dst = base.get_mut(pos..pos + elem_bytes).ok_or_else(|| {
                Error::Config(format!(
                    "strided CPU tensor write at [{pos}..{}) out of bounds for {base_len} B buffer",
                    pos + elem_bytes
                ))
            })?;
            encode_one_f32(val, dtype, dst)?;
            for d in (0..ndim).rev() {
                coords[d] += 1;
                if coords[d] < shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Ok(())
    };

    match tensor.storage() {
        StorageRef::Scratch {
            arena_id,
            byte_offset,
            ..
        } => {
            let mut slabs = cpu.scratch_slabs.lock().unwrap_or_else(|e| e.into_inner());
            let slab = slabs.get_mut(arena_id).ok_or_else(|| {
                Error::Schedule(format!("scratch arena {arena_id} not initialized on CPU Engine"))
            })?;
            commit(slab, *byte_offset)
        }
        StorageRef::Persistent(handle) => {
            let buf_lock = handle.cpu_buf().ok_or_else(|| {
                Error::Config(format!(
                    "persistent tensor id={} has no mutable CPU backing buffer",
                    handle.id()
                ))
            })?;
            let mut buf = buf_lock.lock().unwrap_or_else(|e| e.into_inner());
            commit(&mut buf, 0)
        }
        StorageRef::Host(_) => Err(Error::Config(
            "cannot mutate an immutable StorageRef::Host tensor in-place; upload via ctx.from_host_f32 / ctx.from_host_bf16 or allocate with ctx.alloc / ctx.alloc_persistent"
                .into(),
        )),
        StorageRef::Weight(slice) => Err(Error::Weights(format!(
            "cannot mutate immutable weight tensor {:?}",
            slice.key
        ))),
    }
}

/// Decode little-endian element bytes of `dtype` into `Vec<f32>`.
pub(crate) fn decode_bytes_to_f32(bytes: &[u8], dtype: DType) -> Result<Vec<f32>> {
    let eb = dtype.byte_size();
    if !bytes.len().is_multiple_of(eb) {
        return Err(Error::Config(format!(
            "byte length {} is not a multiple of {dtype} element size ({eb})",
            bytes.len()
        )));
    }
    let count = bytes.len() / eb;
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(eb) {
        out.push(decode_one_f32(chunk, dtype)?);
    }
    Ok(out)
}

#[inline]
fn decode_one_f32(chunk: &[u8], dtype: DType) -> Result<f32> {
    match dtype {
        DType::F32 => Ok(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])),
        DType::Bf16 => Ok(bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]))),
        DType::Fp16 => Ok(f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]))),
        DType::I8 => Ok((chunk[0] as i8) as f32),
        DType::U8 => Ok(f32::from(chunk[0])),
        DType::I32 => Ok(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f32),
        DType::I64 => Ok(i64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]) as f32),
        other => Err(Error::Unsupported(format!(
            "CPU f32 decode does not support dtype {other}"
        ))),
    }
}

/// Encode `f32` values into little-endian bytes of `dtype`.
pub(crate) fn encode_f32_to_bytes(values: &[f32], dtype: DType) -> Result<Vec<u8>> {
    let eb = dtype.byte_size();
    let mut out = vec![0u8; values.len() * eb];
    for (i, &v) in values.iter().enumerate() {
        encode_one_f32(v, dtype, &mut out[i * eb..(i + 1) * eb])?;
    }
    Ok(out)
}

#[inline]
fn encode_one_f32(v: f32, dtype: DType, dst: &mut [u8]) -> Result<()> {
    match dtype {
        DType::F32 => {
            dst.copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        DType::Bf16 => {
            dst.copy_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            Ok(())
        }
        DType::Fp16 => {
            dst.copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            Ok(())
        }
        DType::I8 => {
            dst[0] = (v.round().clamp(-128.0, 127.0) as i8) as u8;
            Ok(())
        }
        DType::U8 => {
            dst[0] = v.round().clamp(0.0, 255.0) as u8;
            Ok(())
        }
        DType::I32 => {
            dst.copy_from_slice(&(v.round() as i32).to_le_bytes());
            Ok(())
        }
        DType::I64 => {
            dst.copy_from_slice(&(v.round() as i64).to_le_bytes());
            Ok(())
        }
        other => Err(Error::Unsupported(format!(
            "CPU f32 encode does not support dtype {other}"
        ))),
    }
}

/// Deterministic small well-conditioned synthetic weights for offline CPU forward passes.
/// Norms (`*norm*.weight`) default near `1.0`; projections scale by `1 / sqrt(fan_in)`.
pub(crate) fn synthesize_weight_f32(key: &str, seed: u64, numel: usize, shape: &[usize]) -> Vec<f32> {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ seed;
    for b in key.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let is_norm_weight = (key.contains("norm") || key.contains("scale"))
        && key.ends_with(".weight")
        && shape.len() == 1;
    let is_bias = key.ends_with(".bias");
    let scale = if is_norm_weight {
        0.05f32
    } else if is_bias {
        0.02f32
    } else {
        let fan_in = shape.get(1).copied().unwrap_or(shape[0].max(1)).max(1) as f32;
        0.5 / fan_in.sqrt()
    };
    let mut state = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(numel);
    for _ in 0..numel {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        // Map top 24 bits into [-1.0, 1.0]
        let u = ((z >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0;
        let val = if is_norm_weight {
            1.0 + u * scale
        } else {
            u * scale
        };
        out.push(val);
    }
    out
}

/// Compute the CUDA scratch slab byte size when allocating or growing a raw fallback slab:
/// - Initial allocation (`prev_cap == 0`): respects requested `capacity_bytes` (minimum 256 B).
/// - Small reallocations (`< 32 MiB`): doubles geometrically up to 32 MiB.
/// - Large reallocations (`>= 32 MiB`): bounded linear cushion (`prev_cap + min(12.5%, 256 MiB)`),
///   never doubling `4.1 GiB -> 8 GiB` or `8.1 GiB -> 16 GiB`.
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
fn next_cuda_scratch_capacity(prev_cap: usize, capacity_bytes: usize) -> usize {
    if prev_cap == 0 {
        capacity_bytes.max(256)
    } else if prev_cap < crate::v1::ctx::SCRATCH_GROWTH_QUANTUM_BYTES
        && capacity_bytes < crate::v1::ctx::SCRATCH_GROWTH_QUANTUM_BYTES
    {
        capacity_bytes.max(prev_cap.saturating_mul(2))
    } else {
        let cushion = (prev_cap / 8).min(crate::v1::ctx::SCRATCH_GROWTH_MAX_CUSHION_BYTES);
        capacity_bytes.max(prev_cap.saturating_add(cushion))
    }
}

/// Validate a bound weight slice `[rel + view_off ..)` against both its physical primary payload
/// (`phys_bytes`) and its owning region (`region_cap`).
///
/// - Quantized weights (`is_quantized == true`) unconditionally refuse any non-zero `view_off`
///   and validate against `phys_bytes` (falling back to `span_bytes` only if unknown).
/// - Unquantized weights (`is_quantized == false`) never clamp `span_bytes` to `phys_bytes`; they
///   validate `view_off + span_bytes <= phys_bytes` (when known) AND
///   `rel + view_off + span_bytes <= region_cap`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
fn validate_weight_region_span(
    key: &str,
    group: &str,
    rel: u64,
    view_off: usize,
    span_bytes: usize,
    is_quantized: bool,
    phys_bytes: Option<u64>,
    region_cap: u64,
) -> Result<()> {
    let view_off_u64 = view_off as u64;
    let span_u64 = span_bytes as u64;
    let effective_span = if is_quantized {
        if view_off != 0 {
            return Err(Error::Weights(format!(
                "weight {key:?} cannot apply non-zero view_byte_offset {view_off} to quantized payload"
            )));
        }
        phys_bytes.unwrap_or(span_u64)
    } else {
        if let Some(phys) = phys_bytes {
            let view_end = view_off_u64
                .checked_add(span_u64)
                .ok_or_else(|| Error::Weights("weight view span overflow".into()))?;
            if view_end > phys {
                return Err(Error::Weights(format!(
                    "weight {key:?} view span [{view_off}..{view_end}) exceeds primary payload size {phys} B"
                )));
            }
        }
        span_u64
    };
    let end = rel
        .checked_add(view_off_u64)
        .and_then(|v| v.checked_add(effective_span))
        .ok_or_else(|| Error::Weights("weight region span overflow".into()))?;
    if end > region_cap {
        return Err(Error::Weights(format!(
            "weight {key:?} span [{rel}+{view_off}..{end}) exceeds bound region {group:?} size {region_cap} B"
        )));
    }
    Ok(())
}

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

        // EngineConfig::with_shared_gpu + process-wide default_shared_gpu
        let cfg = EngineConfig::new().with_shared_gpu(true);
        assert!(cfg.shared_gpu);
        assert!(!engine.use_vmm_streaming());
        assert_eq!(engine.reclaim_own_vmm_weights(), 0);
        assert!(!engine.release_cudnn_scratch());
        assert!(!default_shared_gpu());
        set_default_shared_gpu(true);
        assert!(default_shared_gpu());
        set_default_shared_gpu(false);
        assert!(!default_shared_gpu());

        // Engine::run_adaptive steps down reactively on OutOfMemory and propagates non-OOM immediately.
        let mut attempts = Vec::new();
        let chosen = engine
            .run_adaptive(
                "unit_test_adaptive",
                256usize,
                |cur| if cur <= 32 { None } else { Some(cur / 2) },
                |lvl| {
                    attempts.push(lvl);
                    if lvl > 64 {
                        Err(Error::OutOfMemory(format!("tile {lvl} OOM")))
                    } else {
                        Ok(lvl)
                    }
                },
            )
            .unwrap();
        assert_eq!(chosen, 64);
        assert_eq!(attempts, vec![256, 128, 64]);

        let err = engine
            .run_adaptive(
                "unit_test_adaptive_non_oom",
                128usize,
                |cur| Some(cur / 2),
                |_| Err::<usize, _>(Error::Config("bad shape".into())),
            )
            .unwrap_err();
        assert!(matches!(err, Error::Config(_)));

        // DType::I64 encode/decode roundtrip
        let enc = encode_f32_to_bytes(&[42.0, -7.0], DType::I64).unwrap();
        assert_eq!(enc.len(), 16);
        let dec = decode_bytes_to_f32(&enc, DType::I64).unwrap();
        assert_eq!(dec, vec![42.0, -7.0]);
    }

    #[test]
    fn step_ctx_drop_releases_scratch_slab_and_clear_weight_regions_frees_weights() {
        let engine = Engine::cpu(SmArch::Sm89);
        assert_eq!(engine.scratch_slab_count(), 0);
        assert_eq!(engine.weight_region_count(), 0);

        engine.register_cpu_weight("block_0".into(), "w".into(), Arc::new(vec![0u8; 32]));
        assert_eq!(engine.weight_region_count(), 1);

        {
            let ctx1 = crate::v1::ctx::StepCtx::with_engine(Arc::clone(&engine), 4096).unwrap();
            let _ctx2 = crate::v1::ctx::StepCtx::with_engine(Arc::clone(&engine), 4096).unwrap();
            assert_eq!(engine.scratch_slab_count(), 2);
            let _t = ctx1.alloc([16], DType::Bf16).unwrap();
        }
        // Dropping both transient StepCtxs must free every scratch slab with zero leak.
        assert_eq!(engine.scratch_slab_count(), 0);

        engine.clear_weight_regions();
        assert_eq!(engine.weight_region_count(), 0);
    }

    #[test]
    fn release_weight_group_if_token_prevents_stale_drop_from_evicting_reloaded_group() {
        let engine = Engine::cpu(SmArch::Sm120);
        engine.register_cpu_weight("audio_vae_encoder".into(), "w0".into(), Arc::new(vec![1u8; 16]));
        engine.register_cpu_weight("other_group".into(), "w1".into(), Arc::new(vec![2u8; 16]));
        let tok1 = engine.mark_weight_group("audio_vae_encoder");
        assert_eq!(engine.weight_region_count(), 2);

        // Reloading the same group updates the token; dropping the stale token is a no-op.
        engine.register_cpu_weight("audio_vae_encoder".into(), "w0".into(), Arc::new(vec![3u8; 16]));
        let tok2 = engine.mark_weight_group("audio_vae_encoder");
        assert_ne!(tok1, tok2);
        assert!(!engine.release_weight_group_if_token("audio_vae_encoder", tok1));
        assert_eq!(engine.weight_region_count(), 2);

        // Releasing with the current token frees only the target group and leaves other groups intact.
        assert!(engine.release_weight_group_if_token("audio_vae_encoder", tok2));
        assert_eq!(engine.weight_region_count(), 1);
    }

    #[test]
    fn cuda_scratch_growth_respects_initial_capacity_and_grows_geometrically() {
        // Initial allocation (`prev_cap == 0`) respects exact requested size (clamped to 256 B),
        // never inflating tiny 64 KiB / 64 MiB contexts to 256 MiB.
        assert_eq!(next_cuda_scratch_capacity(0, 16), 256);
        assert_eq!(next_cuda_scratch_capacity(0, 64 * 1024), 64 * 1024);
        assert_eq!(
            next_cuda_scratch_capacity(0, 64 * 1024 * 1024),
            64 * 1024 * 1024
        );
        // Subsequent small reallocations (`prev_cap > 0`, `< 32 MiB`) grow geometrically.
        assert_eq!(
            next_cuda_scratch_capacity(64 * 1024, 70 * 1024),
            128 * 1024
        );
        assert_eq!(
            next_cuda_scratch_capacity(64 * 1024, 300 * 1024),
            300 * 1024
        );
        // Large reallocations (`>= 32 MiB`) NEVER double `4.1 GiB -> 8 GiB` or `8.1 GiB -> 16 GiB`!
        const GIB: usize = 1024 * 1024 * 1024;
        const MIB: usize = 1024 * 1024;
        let grow_4_1 = next_cuda_scratch_capacity(4 * GIB, (41 * GIB) / 10);
        assert_eq!(grow_4_1, 4 * GIB + 256 * MIB);
        assert!(grow_4_1 >= (42 * GIB) / 10 && grow_4_1 <= (44 * GIB) / 10);
        let grow_8_1 = next_cuda_scratch_capacity(8 * GIB, (81 * GIB) / 10);
        assert_eq!(grow_8_1, 8 * GIB + 256 * MIB);
        assert!(grow_8_1 >= (82 * GIB) / 10 && grow_8_1 <= (84 * GIB) / 10);
    }

    #[test]
    fn vmm_scratch_reserve_scales_with_total_gpu_vram_without_16gib_cliff() {
        const MIB: usize = 1024 * 1024;
        const GIB: usize = 1024 * 1024 * 1024;
        const GRAN: usize = 2 * MIB;

        // Small GPUs keep the 16 GiB VA reservation floor; 24–192 GiB GPUs reserve >= total VRAM.
        assert_eq!(vmm_scratch_reserve_bytes(12 * GIB as u64, GRAN), 16 * GIB);
        assert_eq!(vmm_scratch_reserve_bytes(16 * GIB as u64, GRAN), 16 * GIB);
        assert_eq!(vmm_scratch_reserve_bytes(24 * GIB as u64, GRAN), 24 * GIB);
        assert_eq!(vmm_scratch_reserve_bytes(32 * GIB as u64, GRAN), 32 * GIB);
        assert_eq!(vmm_scratch_reserve_bytes(80 * GIB as u64, GRAN), 80 * GIB);
        assert_eq!(vmm_scratch_reserve_bytes(96 * GIB as u64, GRAN), 96 * GIB);
        assert_eq!(vmm_scratch_reserve_bytes(141 * GIB as u64, GRAN), 141 * GIB);
        assert_eq!(vmm_scratch_reserve_bytes(192 * GIB as u64, GRAN), 192 * GIB);
        // Non-granularity-aligned VRAM rounds up cleanly to granularity.
        assert_eq!(
            vmm_scratch_reserve_bytes(24 * GIB as u64 + 1, GRAN),
            24 * GIB + GRAN
        );

        // On a 24 GiB GPU reservation, growing across 4.1 GiB -> 8.1 GiB -> 20 GiB stays in-place
        // at the exact same VA with zero raw fallback and exact mapped physical bytes!
        let reserve_24 = vmm_scratch_reserve_bytes(24 * GIB as u64, GRAN);
        let ops = MockVmmOps::new(GRAN);
        let mut slab = VmmSlabMachine::reserve(ops.clone(), reserve_24).unwrap();
        let base_va = slab.ptr();
        let cap_4_1 = crate::v1::ctx::next_scratch_capacity_bytes((41 * GIB) / 10);
        let cap_8_1 = crate::v1::ctx::next_scratch_capacity_bytes((81 * GIB) / 10);
        assert!(slab.ensure_mapped(cap_4_1).unwrap());
        assert_eq!(slab.ptr(), base_va);
        assert_eq!(slab.mapped_bytes(), cap_4_1);
        assert!(slab.ensure_mapped(cap_8_1).unwrap());
        assert_eq!(slab.ptr(), base_va);
        assert_eq!(slab.mapped_bytes(), cap_8_1);
        assert!(slab.ensure_mapped(20 * GIB).unwrap());
        assert_eq!(slab.ptr(), base_va);
        assert_eq!(slab.mapped_bytes(), 20 * GIB);
    }

    #[test]
    fn weight_region_span_validation_enforces_quantized_and_unquantized_bounds() {
        // 1. Quantized weight (e.g. FP8: logical BF16 span = 2048 B, physical = 1024 B):
        //    - view_off == 0 validates against exact physical bytes (1024 B) and succeeds.
        validate_weight_region_span("w_fp8", "block_0", 256, 0, 2048, true, Some(1024), 1280)
            .expect("quantized weight with view_off=0 should validate against physical bytes");
        //    - Non-zero view_off on quantized weight is unconditionally refused, even when
        //      narrowed logical span <= phys!
        let err_q =
            validate_weight_region_span("w_fp8", "block_0", 256, 64, 512, true, Some(1024), 4096)
                .expect_err("narrowed view on quantized weight must be refused");
        assert!(matches!(err_q, Error::Weights(_)), "got {err_q:?}");
        //    - Quantized physical payload exceeding region_cap is refused.
        let err_q_cap =
            validate_weight_region_span("w_fp8", "block_0", 512, 0, 2048, true, Some(1024), 1280)
                .expect_err("quantized physical payload exceeding region_cap must be refused");
        assert!(matches!(err_q_cap, Error::Weights(_)), "got {err_q_cap:?}");

        // 2. Unquantized weight (e.g. BF16: physical = 1024 B):
        //    - Valid narrowed view within physical payload succeeds.
        validate_weight_region_span("w_bf16", "block_0", 256, 512, 512, false, Some(1024), 4096)
            .expect("valid narrowed unquantized view should succeed");
        //    - Out-of-bounds view (`view_off + span > phys`) is NEVER clamped and MUST fail!
        let err_u =
            validate_weight_region_span("w_bf16", "block_0", 256, 512, 1024, false, Some(1024), 4096)
                .expect_err("out-of-bounds unquantized view exceeding phys must be refused");
        assert!(matches!(err_u, Error::Weights(_)), "got {err_u:?}");
        //    - Full span exceeding phys (`span > phys`) is NEVER clamped and MUST fail!
        let err_u2 =
            validate_weight_region_span("w_bf16", "block_0", 256, 0, 2048, false, Some(1024), 4096)
                .expect_err("unquantized span exceeding phys must be refused");
        assert!(matches!(err_u2, Error::Weights(_)), "got {err_u2:?}");
    }

    #[test]
    fn vmm_slab_machine_preserves_va_across_growth_unmap_remap_and_drops_without_leaks() {
        const GRAN: usize = 2 * 1024 * 1024;
        const RESERVE: usize = 16 * 1024 * 1024;
        let ops = MockVmmOps::new(GRAN);

        {
            let mut slab = VmmSlabMachine::reserve(ops.clone(), RESERVE).unwrap();
            let base_va = slab.ptr();
            assert_ne!(base_va, 0);
            assert_eq!(slab.reserved_bytes(), RESERVE);
            assert_eq!(slab.mapped_bytes(), 0);
            assert_eq!(slab.high_water_mapped_bytes(), 0);
            assert_eq!(slab.chunk_count(), 0);
            let st = ops.stats();
            assert_eq!(st.live_reservations, 1);
            assert_eq!(st.live_handles, 0);
            assert_eq!(st.live_physical_bytes, 0);

            // Initial demand map: 1 MiB rounds up to 2 MiB granularity.
            assert!(slab.ensure_mapped(1024 * 1024).unwrap());
            assert_eq!(slab.ptr(), base_va);
            assert_eq!(slab.mapped_bytes(), GRAN);
            assert_eq!(slab.high_water_mapped_bytes(), GRAN);
            assert_eq!(slab.chunk_count(), 1);
            assert_eq!(ops.stats().live_physical_bytes, GRAN);

            // Growth within reservation: 5 MiB -> maps only 4 MiB delta at base_va + 2 MiB,
            // preserving the exact base VA!
            assert!(slab.ensure_mapped(5 * 1024 * 1024).unwrap());
            assert_eq!(slab.ptr(), base_va);
            assert_eq!(slab.mapped_bytes(), 3 * GRAN);
            assert_eq!(slab.high_water_mapped_bytes(), 3 * GRAN);
            assert_eq!(slab.chunk_count(), 2);
            assert_eq!(ops.stats().live_handles, 2);
            assert_eq!(ops.stats().live_physical_bytes, 3 * GRAN);

            // Simulate `Map(Level::Ram)` unmapping physical VRAM while preserving VA reservation.
            let freed = slab.unmap_physical().unwrap();
            assert_eq!(freed, 3 * GRAN);
            assert_eq!(slab.ptr(), base_va);
            assert_eq!(slab.mapped_bytes(), 0);
            assert_eq!(slab.high_water_mapped_bytes(), 3 * GRAN);
            assert_eq!(slab.chunk_count(), 0);
            let st_unmapped = ops.stats();
            assert_eq!(st_unmapped.live_reservations, 1);
            assert_eq!(st_unmapped.live_handles, 0);
            assert_eq!(st_unmapped.live_mapped_ranges, 0);
            assert_eq!(st_unmapped.live_physical_bytes, 0);

            // Second unmap is a clean no-op.
            assert_eq!(slab.unmap_physical().unwrap(), 0);

            // Simulate `Map(Level::Gpu)` remapping back up to high-water at identical VA.
            assert!(slab.remap_high_water().unwrap());
            assert_eq!(slab.ptr(), base_va);
            assert_eq!(slab.mapped_bytes(), 3 * GRAN);
            assert_eq!(slab.chunk_count(), 1);
            assert_eq!(ops.stats().live_handles, 1);
            assert_eq!(ops.stats().live_physical_bytes, 3 * GRAN);

            // Request exceeding virtual reservation signals safe raw fallback without corrupting state.
            assert!(!slab.ensure_mapped(RESERVE + GRAN).unwrap());
            assert_eq!(slab.ptr(), base_va);
            assert_eq!(slab.mapped_bytes(), 3 * GRAN);
            assert_eq!(ops.stats().live_handles, 1);
        }

        // Drop must unmap, release every physical handle, and free the VA reservation (zero leaks).
        let st_final = ops.stats();
        assert_eq!(st_final.live_reservations, 0);
        assert_eq!(st_final.live_handles, 0);
        assert_eq!(st_final.live_mapped_ranges, 0);
        assert_eq!(st_final.live_physical_bytes, 0);
        assert_eq!(st_final.reserve_calls, 1);
        assert_eq!(st_final.free_address_calls, 1);
    }

    #[test]
    fn vmm_slab_machine_rolls_back_handles_and_mappings_on_partial_error() {
        const GRAN: usize = 2 * 1024 * 1024;
        let ops = MockVmmOps::new(GRAN);

        {
            let mut slab = VmmSlabMachine::reserve(ops.clone(), 8 * 1024 * 1024).unwrap();
            let base_va = slab.ptr();

            // Failure in `cuMemMap` must release the freshly created physical handle.
            ops.set_fail_next_map(true);
            assert!(slab.ensure_mapped(GRAN).is_err());
            assert_eq!(slab.mapped_bytes(), 0);
            assert_eq!(ops.stats().live_handles, 0);
            assert_eq!(ops.stats().live_mapped_ranges, 0);

            // Failure in `cuMemSetAccess` must unmap AND release the physical handle.
            ops.set_fail_next_set_access(true);
            assert!(slab.ensure_mapped(GRAN).is_err());
            assert_eq!(slab.mapped_bytes(), 0);
            assert_eq!(ops.stats().live_handles, 0);
            assert_eq!(ops.stats().live_mapped_ranges, 0);

            // Subsequent retry succeeds cleanly at the exact same VA.
            assert!(slab.ensure_mapped(GRAN).unwrap());
            assert_eq!(slab.ptr(), base_va);
            assert_eq!(slab.mapped_bytes(), GRAN);
            assert_eq!(ops.stats().live_handles, 1);
        }

        let st = ops.stats();
        assert_eq!(st.live_reservations, 0);
        assert_eq!(st.live_handles, 0);
        assert_eq!(st.live_mapped_ranges, 0);
        assert_eq!(st.live_physical_bytes, 0);
    }

    #[test]
    fn default_vmm_scratch_reserve_accommodates_long_video_scratch_without_raw_fallback() {
        const GIB: usize = 1024 * 1024 * 1024;
        assert!(
            DEFAULT_VMM_SCRATCH_RESERVE_BYTES >= 16 * GIB,
            "DEFAULT_VMM_SCRATCH_RESERVE_BYTES must be >= 16 GiB (got {} B)",
            DEFAULT_VMM_SCRATCH_RESERVE_BYTES
        );

        let ops = MockVmmOps::new(2 * 1024 * 1024);
        {
            let mut slab =
                VmmSlabMachine::reserve(ops.clone(), DEFAULT_VMM_SCRATCH_RESERVE_BYTES).unwrap();
            let base_va = slab.ptr();
            // Pure virtual reservation consumes 0 bytes of physical VRAM.
            assert_eq!(ops.stats().live_physical_bytes, 0);
            // Growing across 6.5 GiB -> 9 GiB (e.g. Orbit 112.5k-token Q/K/V/out + 2.32 GiB Sol
            // workspace) stays on the exact same virtual address with zero raw fallback!
            assert!(slab.ensure_mapped(6_500 * 1024 * 1024).unwrap());
            assert_eq!(slab.ptr(), base_va);
            assert!(slab.ensure_mapped(9 * GIB).unwrap());
            assert_eq!(slab.ptr(), base_va);
            assert_eq!(slab.mapped_bytes(), 9 * GIB);
        }
        assert_eq!(ops.stats().live_reservations, 0);
        assert_eq!(ops.stats().live_handles, 0);
        assert_eq!(ops.stats().live_physical_bytes, 0);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn vmm_plan_registry_deactivates_and_allows_plan_switch_and_reactivation() {
        struct StubVmmBackend;
        impl varena::VmmBackend for StubVmmBackend {
            fn device_ordinal(&self) -> i32 { 8 }
            fn granularity(&self) -> usize { varena::SLAB_GRANULARITY }
            fn nvml_free_at_open(&self) -> usize { 64 << 20 }
            fn measured_ctx_overhead(&self) -> usize { 0 }
            fn reserve_va(&self, _bytes: usize) -> varena::Result<u64> { Ok(0x1000_0000) }
            fn free_va(&self, _va: u64, _bytes: usize) -> varena::Result<()> { Ok(()) }
            fn create_physical(&self, _bytes: usize) -> varena::Result<u64> { Ok(1) }
            fn map(&self, _va: u64, _bytes: usize, _handle: u64) -> varena::Result<()> { Ok(()) }
            fn unmap(&self, _va: u64, _bytes: usize) -> varena::Result<()> { Ok(()) }
            fn release_physical(&self, _handle: u64) -> varena::Result<()> { Ok(()) }
            fn record_event(&self, _stream: u64) -> varena::Result<u64> { Ok(1) }
            fn query_event(&self, _event: u64) -> varena::Result<bool> { Ok(true) }
            fn sync_event(&self, _event: u64) -> varena::Result<()> { Ok(()) }
            fn destroy_event(&self, _event: u64) -> varena::Result<()> { Ok(()) }
            fn stream_wait_event(&self, _stream: u64, _event: u64) -> varena::Result<()> { Ok(()) }
            fn stream_is_capturing(&self, _stream: u64) -> varena::Result<bool> { Ok(false) }
            fn ctx_synchronize(&self) -> varena::Result<()> { Ok(()) }
            fn copy_dtoh_sync(&self, _dst: &mut [u8], _src_va: u64, _stream: u64) -> varena::Result<()> { Ok(()) }
            fn copy_htod_sync(&self, _dst_va: u64, _src: &[u8], _stream: u64) -> varena::Result<()> { Ok(()) }
            fn memset_async(&self, _dst_va: u64, _value: u8, _bytes: usize, _stream: u64) -> varena::Result<()> { Ok(()) }
            fn mem_info(&self) -> varena::Result<(usize, usize)> { Ok((64 << 20, 64 << 20)) }
            fn nvml_free_bytes(&self) -> Option<u64> { Some(64 << 20) }
            fn nvml_process_used_bytes(&self, _pid: u32) -> Option<u64> { Some(0) }
            fn device_graph_mem_trim(&self) -> varena::Result<()> { Ok(()) }
        }
        let mgr = varena::GpuMemoryManager::with_backend_and_reserve(Arc::new(StubVmmBackend), 0);
        let reg_a = VmmPlanRegistry::default();
        let reg_b = VmmPlanRegistry::default();

        let plan_a = varena::LoopPlan::new_on_manager(
            Arc::clone(&mgr),
            vec![("denoise".to_owned(), Vec::new())],
        )
        .unwrap();
        let flag_a = Arc::new(AtomicBool::new(false));
        reg_a.register(&plan_a, &flag_a);

        let plan_b = varena::LoopPlan::new_on_manager(
            Arc::clone(&mgr),
            vec![("denoise".to_owned(), Vec::new())],
        )
        .unwrap();
        let flag_b = Arc::new(AtomicBool::new(false));
        reg_b.register(&plan_b, &flag_b);

        // Model A activates its denoise plan.
        plan_a.activate("denoise").unwrap();
        flag_a.store(true, Ordering::Release);
        assert!(plan_a.is_active());
        assert!(plan_b.activate("denoise").is_err());

        // Engine A demotes (`release_ephemeral_buffers` / `reclaim_own_vmm_weights` / guard drop).
        assert_eq!(reg_a.deactivate_all_except(None), 1);
        assert!(!plan_a.is_active());
        assert!(!flag_a.load(Ordering::Acquire));

        // Model B activates on the exact same GPU without error.
        plan_b.activate("denoise").unwrap();
        flag_b.store(true, Ordering::Release);
        assert!(plan_b.is_active());

        // Engine B finishes denoise / demotes; Model A cleanly re-activates on its next warm invoke.
        assert_eq!(reg_b.deactivate_all_except(None), 1);
        assert!(!plan_b.is_active());
        assert!(!flag_b.load(Ordering::Acquire));
        plan_a.activate("denoise").unwrap();
        flag_a.store(true, Ordering::Release);
        assert!(plan_a.is_active());

        // Dead weak references are pruned cleanly after dropping a temporary plan.
        {
            let ephemeral = varena::LoopPlan::new_on_manager(
                Arc::clone(&mgr),
                vec![("denoise".to_owned(), Vec::new())],
            )
            .unwrap();
            let ephemeral_flag = Arc::new(AtomicBool::new(false));
            reg_a.register(&ephemeral, &ephemeral_flag);
            assert_eq!(reg_a.entries.lock().unwrap().len(), 2);
        }
        assert_eq!(reg_a.deactivate_all_except(None), 1);
        assert_eq!(reg_a.entries.lock().unwrap().len(), 1);
        assert!(!plan_a.is_active());
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_host_buf_cache_prunes_dead_entries_and_prevents_aba() {
        let pool = MetalBufferPool::new_in_memory(512);
        let mut cache = MetalHostBufCache::default();

        let h1 = Arc::new(vec![1u8; 256]);
        let b1 = cache.get_or_insert(&h1, &pool).unwrap();
        let b1_again = cache.get_or_insert(&h1, &pool).unwrap();
        assert!(Arc::ptr_eq(&b1, &b1_again));
        assert_eq!(pool.used_bytes(), 256);

        // Drop the host Arc and our handles; next insert must prune the dead cache entry so
        // budget (512 B) never leaks and a new host buffer with different contents gets fresh GPU
        // bytes even if the allocator reuses the exact same heap address.
        drop(b1);
        drop(b1_again);
        drop(h1);

        let h2 = Arc::new(vec![2u8; 256]);
        let b2 = cache.get_or_insert(&h2, &pool).unwrap();
        let mut readback = [0u8; 4];
        b2.read_bytes(0, &mut readback).unwrap();
        assert_eq!(readback, [2, 2, 2, 2]);
        assert_eq!(pool.used_bytes(), 256);

        drop(b2);
        cache.clear();
        assert_eq!(pool.used_bytes(), 0);
    }

    #[test]
    fn deficit_vmm_eviction_prioritizes_backed_farthest_blocks_and_stops_at_shortfall() {
        const MIB: usize = 1024 * 1024;
        const GIB: usize = 1024 * MIB;

        assert_eq!(parse_trailing_block_index("blocks.49"), Some(49));
        assert_eq!(parse_trailing_block_index("layers.0"), Some(0));
        assert_eq!(parse_trailing_block_index("pinned_shared"), None);

        // Simulate P-H3 Image's 89 resident regions (~24,030 MiB): 1 PinnedShared + 88 blocks
        // (each 270 MiB). Blocks 0..44 are unpinned Direct; blocks 44..88 already have pinned host
        // backing. A 5 GiB shortfall must evict ONLY ~19 already-backed late blocks, keeping
        // early blocks and `pinned_shared` warm in VRAM!
        let mut candidates = Vec::with_capacity(89);
        candidates.push(VmmEvictCandidate {
            index: 0,
            region_id: 1,
            name: "pinned_shared".into(),
            is_pinned_shared: true,
            has_host_backing: true,
            resident_bytes: 270 * MIB,
        });
        for b in 0..88usize {
            candidates.push(VmmEvictCandidate {
                index: b + 1,
                region_id: (b + 2) as u64,
                name: format!("blocks.{b}"),
                is_pinned_shared: false,
                has_host_backing: b >= 44,
                resident_bytes: 270 * MIB,
            });
        }
        sort_vmm_evict_candidates(&mut candidates);

        // Ordering invariants:
        // - First victim: already-backed farthest-next-use block (`blocks.87`)
        // - Then already-backed blocks descending down to `blocks.44`
        // - Then unpinned blocks descending (`blocks.43` down to `blocks.0`)
        // - Last victim: `pinned_shared`
        assert_eq!(candidates[0].name, "blocks.87");
        assert_eq!(candidates[43].name, "blocks.44");
        assert_eq!(candidates[44].name, "blocks.43");
        assert_eq!(candidates[87].name, "blocks.0");
        assert_eq!(candidates[88].name, "pinned_shared");

        let shortfall = 5 * GIB;
        let mut evicted_names = Vec::new();
        let mut batch_count = 0usize;
        let freed = run_deficit_eviction_batches(
            &candidates,
            |so_far| shortfall.saturating_sub(so_far),
            |batch| {
                batch_count += 1;
                let mut b_freed = 0usize;
                for c in batch {
                    evicted_names.push(c.name.clone());
                    b_freed += c.resident_bytes;
                }
                b_freed
            },
        );
        assert!(
            freed >= shortfall,
            "deficit reclaim must satisfy 5 GiB shortfall, got {} MiB",
            freed >> 20
        );
        assert!(
            batch_count >= 2,
            "5 GiB deficit must run in bounded <=2 GiB batches so live VRAM is rechecked between batches"
        );
        // 5 GiB = 5120 MiB; 5120 / 270 = 18.96 -> 19 or 20 regions (far fewer than all 89!).
        assert!(
            evicted_names.len() <= 21,
            "deficit reclaim must stop near 5 GiB (~19–21 regions), evicted {} of 89",
            evicted_names.len()
        );
        assert_eq!(evicted_names[0], "blocks.87");
        assert!(
            !evicted_names.iter().any(|n| n == "blocks.0" || n == "pinned_shared"),
            "early blocks and pinned_shared must stay resident"
        );

        // External VRAM relief arriving after batch 1 stops eviction immediately on recheck.
        let mut external_batches = 0usize;
        let freed_ext = run_deficit_eviction_batches(
            &candidates,
            |so_far| if so_far == 0 { 6 * GIB } else { 0 },
            |batch| {
                external_batches += 1;
                batch.iter().map(|c| c.resident_bytes).sum()
            },
        );
        assert_eq!(external_batches, 1);
        assert!(freed_ext < 3 * GIB);

        // Zero shortfall performs 0 batches; `usize::MAX` evicts all 89 regions in 1 single batch.
        assert_eq!(
            run_deficit_eviction_batches(&candidates, |_| 0, |_| panic!("must not evict")),
            0
        );
        let mut full_batches = 0usize;
        let mut full_evicted = 0usize;
        let full_freed = run_deficit_eviction_batches(
            &candidates,
            |_| usize::MAX,
            |batch| {
                full_batches += 1;
                full_evicted += batch.len();
                batch.iter().map(|c| c.resident_bytes).sum()
            },
        );
        assert_eq!(full_batches, 1);
        assert_eq!(full_evicted, 89);
        assert_eq!(full_freed, 89 * 270 * MIB);

        // CPU Engine safely returns 0 on deficit APIs.
        let cpu = Engine::cpu(SmArch::Sm90);
        assert_eq!(cpu.reclaim_own_vmm_weights_up_to(0), 0);
        assert_eq!(cpu.reclaim_own_vmm_weights_up_to(5 * GIB), 0);
    }

    #[test]
    fn select_baked_overlay_targets_handles_shared_block_norms_dora_and_revert_safely() {
        use crate::raw_weights::{BoundPart, BoundTensor};
        use crate::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta};

        let make_part = |role: &str, offset: u64, length: u64| BoundPart {
            role: role.into(),
            dtype: "u8".into(),
            shape: vec![length],
            region_offset: offset,
            length,
            chunk: 0,
            chunk_offset: 0,
        };

        // Shared transformer block packing 1D RMSNorm + FP8 + INT8 (256-aligned) + NVFP4 +
        // unaligned INT8 + BF16 linear inside ONE `varena::Region` (matching MiniMax H3).
        let layout = BlockRegionLayout {
            name: "transformer_blocks.0".into(),
            kind: BlockGroupKind::StreamedBlock,
            aligned_bytes: 16 * 1024 * 1024,
            raw_stored_bytes: 16 * 1024 * 1024,
            logical_bytes: 16 * 1024 * 1024,
            dominant_lane: QuantLane::Fp8Rowwise,
            tensors: vec![
                BoundTensor {
                    key: "transformer_blocks.0.norm1.weight".into(),
                    logical_dtype: "bf16".into(),
                    logical_shape: vec![512],
                    lane: QuantLane::Bf16,
                    stored_bytes: 1024,
                    logical_bytes: 1024,
                    parts: vec![make_part("", 0, 1024)],
                },
                BoundTensor {
                    key: "transformer_blocks.0.attn.to_q.weight".into(),
                    logical_dtype: "fp8_e4m3".into(),
                    logical_shape: vec![64, 256],
                    lane: QuantLane::Fp8Rowwise,
                    stored_bytes: 64 * 256 + 256,
                    logical_bytes: 64 * 256 * 2,
                    parts: vec![
                        make_part("weight", 1024, 64 * 256),
                        make_part("scale", 1024 + 64 * 256, 64 * 4),
                    ],
                },
                BoundTensor {
                    key: "transformer_blocks.0.attn.to_k.weight".into(),
                    logical_dtype: "i8".into(),
                    logical_shape: vec![64, 256],
                    lane: QuantLane::Int8ConvRot,
                    stored_bytes: 64 * 256 + 256,
                    logical_bytes: 64 * 256 * 2,
                    parts: vec![
                        make_part("weight", 32768, 64 * 256),
                        make_part("scale", 32768 + 64 * 256, 64 * 4),
                    ],
                },
                BoundTensor {
                    key: "transformer_blocks.0.attn.to_v.weight".into(),
                    logical_dtype: "u8".into(),
                    logical_shape: vec![64, 256],
                    lane: QuantLane::Nvfp4,
                    stored_bytes: 64 * 128 + 64 * 16 + 4,
                    logical_bytes: 64 * 256 * 2,
                    parts: vec![
                        make_part("weight", 65536, 64 * 128),
                        make_part("scale", 65536 + 64 * 128, 64 * 16),
                        make_part("scale_2", 65536 + 64 * 128 + 64 * 16, 4),
                    ],
                },
                BoundTensor {
                    key: "transformer_blocks.0.attn.odd_int8.weight".into(),
                    logical_dtype: "i8".into(),
                    logical_shape: vec![64, 128],
                    lane: QuantLane::Int8ConvRot,
                    stored_bytes: 64 * 128 + 256,
                    logical_bytes: 64 * 128 * 2,
                    parts: vec![
                        make_part("weight", 98304, 64 * 128),
                        make_part("scale", 98304 + 64 * 128, 64 * 4),
                    ],
                },
                BoundTensor {
                    key: "transformer_blocks.0.attn.bf16_proj.weight".into(),
                    logical_dtype: "bf16".into(),
                    logical_shape: vec![64, 256],
                    lane: QuantLane::Bf16,
                    stored_bytes: 64 * 256 * 2,
                    logical_bytes: 64 * 256 * 2,
                    parts: vec![make_part("", 131072, 64 * 256 * 2)],
                },
            ],
        };

        let policy = QuantPolicy::default();
        let support = QuantBakeSupport::all_copy_on_write();

        // Empty LoraSet maps to canonical fingerprint 0 (clean revert state) with 0 bake targets.
        let empty = LoraSet::empty();
        assert_eq!(active_lora_overlay_fingerprint(&empty), 0);
        assert!(
            select_baked_overlay_targets(
                &layout,
                &empty,
                &policy,
                SmArch::Sm120,
                DEFAULT_LORA_EXECUTION_STEPS,
                support,
            )
            .unwrap()
            .is_empty()
        );

        let mk_delta = |name: &str, k: usize, n: usize, dora: Option<Vec<f32>>| {
            LoraLayerDelta::new(
                name,
                k,
                n,
                4,
                4.0,
                vec![0.01f32; 4 * k],
                vec![0.02f32; n * 4],
                dora,
                LoraFormat::StandardLora,
            )
            .unwrap()
        };

        let adapter = LoraAdapter::from_layers(
            "h3_turbo",
            LoraFormat::StandardLora,
            1.0,
            vec![
                mk_delta("transformer_blocks.0.attn.to_q", 256, 64, None),
                mk_delta("transformer_blocks.0.attn.to_k", 256, 64, None),
                // DoRA on `to_v` must skip baking `to_v` without breaking `to_q` / `to_k`.
                mk_delta("transformer_blocks.0.attn.to_v", 256, 64, Some(vec![1.0; 64])),
                // Non-256-aligned INT8 must skip cleanly to LiveLowRank.
                mk_delta("transformer_blocks.0.attn.odd_int8", 128, 64, None),
                // BF16 linear stays untouched in the CoW region and runs BF16 runtime LoRA.
                mk_delta("transformer_blocks.0.attn.bf16_proj", 256, 64, None),
            ],
        );
        let loras = LoraSet::empty().with_adapter(adapter);
        assert_ne!(active_lora_overlay_fingerprint(&loras), 0);

        let targets = select_baked_overlay_targets(
            &layout,
            &loras,
            &policy,
            SmArch::Sm120,
            DEFAULT_LORA_EXECUTION_STEPS,
            support,
        )
        .unwrap();
        let keys: Vec<&str> = targets.iter().map(|t| t.key.as_str()).collect();
        assert_eq!(
            keys,
            vec![
                "transformer_blocks.0.attn.to_q.weight",
                "transformer_blocks.0.attn.to_k.weight",
            ]
        );
        assert_eq!(targets[0].lane, QuantLane::Fp8Rowwise);
        assert_eq!(targets[1].lane, QuantLane::Int8ConvRot);

        // 1–3 step runs without DoRA fall back to LiveLowRank (0 bake targets), while 4-step Turbo
        // quantized runs remain eligible for EagerBake.
        let no_dora_loras = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "turbo_no_dora",
            LoraFormat::StandardLora,
            1.0,
            vec![mk_delta("transformer_blocks.0.attn.to_q", 256, 64, None)],
        ));
        assert!(
            select_baked_overlay_targets(&layout, &no_dora_loras, &policy, SmArch::Sm120, 1, support)
                .unwrap()
                .is_empty()
        );
        assert!(
            select_baked_overlay_targets(&layout, &no_dora_loras, &policy, SmArch::Sm120, 3, support)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            select_baked_overlay_targets(&layout, &no_dora_loras, &policy, SmArch::Sm120, 4, support)
                .unwrap()
                .len(),
            1
        );

        // Engine::set_planned_denoise_steps propagates actual step counts and defaults cleanly.
        let engine = Engine::cpu(SmArch::Sm120);
        assert_eq!(engine.planned_denoise_steps(), DEFAULT_LORA_EXECUTION_STEPS);
        engine.set_planned_denoise_steps(Some(4));
        assert_eq!(engine.planned_denoise_steps(), 4);
        engine.set_planned_denoise_steps(Some(1));
        assert_eq!(engine.planned_denoise_steps(), 1);
        engine.set_planned_denoise_steps(None);
        assert_eq!(engine.planned_denoise_steps(), DEFAULT_LORA_EXECUTION_STEPS);

        // Non-DoRA NVFP4 target includes exact `scale_2` offset.
        let nvfp4_loras = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "nvfp4_only",
            LoraFormat::StandardLora,
            1.0,
            vec![mk_delta("transformer_blocks.0.attn.to_v", 256, 64, None)],
        ));
        let nvfp4_targets = select_baked_overlay_targets(
            &layout,
            &nvfp4_loras,
            &policy,
            SmArch::Sm120,
            DEFAULT_LORA_EXECUTION_STEPS,
            support,
        )
        .unwrap();
        assert_eq!(nvfp4_targets.len(), 1);
        assert_eq!(nvfp4_targets[0].lane, QuantLane::Nvfp4);
        assert_eq!(nvfp4_targets[0].scale2_offset, Some(65536 + 64 * 128 + 64 * 16));

        // Shape mismatch fails loudly with Error::Weights.
        let bad_shape = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "bad_shape",
            LoraFormat::StandardLora,
            1.0,
            vec![mk_delta("transformer_blocks.0.attn.to_q", 256, 32, None)],
        ));
        assert!(matches!(
            select_baked_overlay_targets(
                &layout,
                &bad_shape,
                &policy,
                SmArch::Sm120,
                DEFAULT_LORA_EXECUTION_STEPS,
                support,
            ),
            Err(Error::Weights(_))
        ));
    }

    #[test]
    fn process_group_comm_generation_ordered_physical_ranks_and_graph_key() {
        use crate::toolkit::graph_cache::GraphKey;
        let single = ProcessGroup::single();
        assert_eq!((single.world_size(), single.rank(), single.comm_generation(), single.ordered_physical_ranks()), (1, 0, 0, &[0][..]));
        let sim = ProcessGroup::simulated_cpu(4, 2).unwrap();
        assert_eq!((sim.comm_generation(), sim.ordered_physical_ranks()), (0, &[0, 1, 2, 3][..]));

        let pg_a = ProcessGroup::simulated_cpu_with_ranks(4, 1, 41, vec![2, 3, 5, 7]).unwrap();
        let pg_b = ProcessGroup::simulated_cpu_with_ranks(4, 1, 42, vec![2, 3, 5, 7]).unwrap();
        let pg_c = ProcessGroup::simulated_cpu_with_ranks(4, 1, 41, vec![7, 5, 3, 2]).unwrap();
        assert_eq!((pg_a.comm_generation(), pg_a.ordered_physical_ranks()), (41, &[2, 3, 5, 7][..]));
        assert!(ProcessGroup::simulated_cpu_with_ranks(2, 0, 1, vec![0]).is_err());
        assert!(ProcessGroup::simulated_cpu_with_ranks(2, 0, 1, vec![3, 3]).is_err());
        assert!(ProcessGroup::simulated_cpu_with_ranks(2, 2, 1, vec![0, 1]).is_err());

        let key = |pg: &ProcessGroup| GraphKey::builder(0, 0).comm(pg.comm_generation(), pg.ordered_physical_ranks().to_vec()).build().fingerprint();
        assert_ne!(key(&pg_a), key(&pg_b), "distinct comm_generation must produce distinct GraphKey");
        assert_ne!(key(&pg_a), key(&pg_c), "distinct ordered_physical_ranks must produce distinct GraphKey");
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
    fn release_ephemeral_buffers_preserves_lora_cache_captured_graphs_and_loop_prefix() {
        // 1. Structural contract on the CUDA implementation of `release_ephemeral_buffers_inner`:
        //    must NEVER wipe `lora_cache`, `conv_ohwi_cache`, `bicubic_weights_cache`, or call
        //    `cuda.deactivate_vmm_plans()` (which previously forced `any_non_vmm_freed = true`,
        //    destroying all 100 captured DiT `CUgraphExec`s and deactivating `LoopPrefix` plans).
        let src = include_str!("engine.rs");
        let start = src
            .find("fn release_ephemeral_buffers_inner(")
            .expect("release_ephemeral_buffers_inner must exist");
        let end = src[start..]
            .find("pub fn clear_weight_regions(")
            .map(|off| start + off)
            .expect("clear_weight_regions must follow release_ephemeral_buffers_inner");
        let body = &src[start..end];
        assert!(
            !body.contains("cuda.deactivate_vmm_plans()"),
            "release_ephemeral_buffers_inner must NOT call cuda.deactivate_vmm_plans()"
        );
        assert!(
            !body.contains("cuda.lora_cache"),
            "release_ephemeral_buffers_inner must NOT clear cuda.lora_cache"
        );
        assert!(
            !body.contains("cuda.conv_ohwi_cache"),
            "release_ephemeral_buffers_inner must NOT clear cuda.conv_ohwi_cache"
        );
        assert!(
            !body.contains("cuda.bicubic_weights_cache"),
            "release_ephemeral_buffers_inner must NOT clear cuda.bicubic_weights_cache"
        );

        // 2. Runtime invariant: on a stable-VA VMM scratch engine, `release_ephemeral_buffers()`
        //    and `release_ephemeral_buffers_reporting()` unmap idle scratch pages while preserving
        //    `graph_scratch_generation == 0` and leaving `pin_loop_prefix_for_groups` callable
        //    cleanly on non-CUDA builds.
        const GRAN: usize = 2 * 1024 * 1024;
        const RESERVE: usize = 16 * 1024 * 1024;
        let eng = Engine::cpu_with_stable_va_scratch(SmArch::Sm120, GRAN, RESERVE);
        let ctx = crate::v1::ctx::StepCtx::with_engine(Arc::clone(&eng), 64 * 1024).unwrap();
        let arena_id = ctx.scratch().arena_id();
        assert_eq!(eng.cpu_vmm_slab_mapped_bytes(arena_id), Some(GRAN));
        assert_eq!(eng.graph_scratch_generation(), 0);
        let freed = eng.release_ephemeral_buffers_reporting();
        assert_eq!(freed, (GRAN + 64 * 1024) as u64);
        assert_eq!(eng.ephemeral_vram_bytes(), 0);
        assert_eq!(eng.cpu_vmm_slab_mapped_bytes(arena_id), Some(0));
        assert_eq!(
            eng.graph_scratch_generation(),
            0,
            "stable-VA ephemeral release must preserve captured graph generation"
        );
        assert!(eng.pin_loop_prefix_for_groups(&["transformer_blocks.0"], 0, 1).is_none());
    }

    #[test]
    fn release_ephemeral_buffers_from_reclaim_hook_credits_only_vmm_unmaps() {
        const GRAN: usize = 2 * 1024 * 1024;
        const RESERVE: usize = 16 * 1024 * 1024;
        let eng = Engine::cpu_with_stable_va_scratch(SmArch::Sm120, GRAN, RESERVE);
        let ctx = crate::v1::ctx::StepCtx::with_engine(Arc::clone(&eng), 64 * 1024).unwrap();
        let arena_id = ctx.scratch().arena_id();
        assert_eq!(eng.cpu_vmm_slab_mapped_bytes(arena_id), Some(GRAN));
        // Reclaim-hook path must credit ONLY synchronous VMM unmaps, excluding non-VMM buffers.
        let freed = eng.release_ephemeral_buffers_from_reclaim_hook();
        assert_eq!(freed, GRAN as u64);
        assert_eq!(eng.ephemeral_vram_bytes(), 0);
        assert_eq!(eng.cpu_vmm_slab_mapped_bytes(arena_id), Some(0));
    }
}
