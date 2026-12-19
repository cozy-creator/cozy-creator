//! Fixed-VA 2 MiB [`ScratchArena`] for lane activation/temporary scratch.
//!
//! - Reserves a contiguous virtual address window ONCE (`DEFAULT_SCRATCH_WINDOW_BYTES = 64 GiB`,
//!   or caller-specified size rounded up to 2 MiB): `base_va` **never moves** for the arena's
//!   lifetime so captured `CUgraphExec` graphs survive `trim_tail` / `unmap_physical` /
//!   `remap_high_water` with zero recapture!
//! - Grows and tail-trims strictly in **2 MiB VMM physical increments** (zero 16 MiB stranding).
//! - O(1) `AtomicU64` generation counter incremented on every map/unmap mutation.
//! - Capture `freeze()` guard: refuses any physical map/unmap with [`Error::CaptureMap`] while
//!   frozen or while `manager.capture_depth > 0`.
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::backend::{VmmBackend, align_up};
use crate::error::{Error, Result};
use crate::manager::GpuMemoryManager;

/// Default fixed virtual-address reservation window per lane (`64 GiB`, 0 B physical until mapped).
pub const DEFAULT_SCRATCH_WINDOW_BYTES: usize = 64 * 1024 * 1024 * 1024;

#[derive(Clone, Copy)]
struct MappedSlab {
    va: u64,
    handle: u64,
    bytes: usize,
}

struct ArenaInner {
    slabs: Vec<MappedSlab>,
    mapped_bytes: usize,
    high_water_bytes: usize,
}

/// Shared backing state so [`GpuMemoryManager`] can hold a `Weak<ScratchArenaCore>` and
/// automatically tail-trim idle arenas in Rung 1 of `reclaim()`.
pub(crate) struct ScratchArenaCore {
    pub(crate) id: u64,
    manager: Arc<GpuMemoryManager>,
    backend: Arc<dyn VmmBackend>,
    base_va: u64,
    reserved_bytes: usize,
    granularity: usize,
    frozen: AtomicBool,
    in_use: AtomicUsize,
    generation: AtomicU64,
    mapped_bytes_atomic: AtomicUsize,
    inner: Mutex<ArenaInner>,
}

impl ScratchArenaCore {
    pub(crate) fn is_idle_and_unfrozen(&self) -> bool {
        !self.frozen.load(Ordering::Acquire) && self.in_use.load(Ordering::Acquire) == 0
    }

    pub(crate) fn mapped_bytes(&self) -> usize {
        self.mapped_bytes_atomic.load(Ordering::Acquire)
    }

    /// Tail-trim slabs down to `keep_bytes` (aligned up to 2 MiB).
    /// Returns physical bytes released.
    pub(crate) fn trim_tail(&self, keep_bytes: usize) -> Result<usize> {
        if self.frozen.load(Ordering::Acquire) || self.manager.is_capturing() {
            return Err(Error::CaptureMap { requested_bytes: 0 });
        }
        let target = align_up(keep_bytes, self.granularity)?;
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut freed = 0usize;
        while inner.mapped_bytes > target {
            let Some(slab) = inner.slabs.pop() else {
                break;
            };
            self.backend.unmap(slab.va, slab.bytes)?;
            self.backend.release_physical(slab.handle)?;
            inner.mapped_bytes = inner.mapped_bytes.saturating_sub(slab.bytes);
            freed = freed.saturating_add(slab.bytes);
        }
        if freed > 0 {
            self.mapped_bytes_atomic
                .store(inner.mapped_bytes, Ordering::Release);
            self.generation.fetch_add(1, Ordering::AcqRel);
            self.manager.account_scratch_sub(freed);
        }
        Ok(freed)
    }
}

impl Drop for ScratchArenaCore {
    fn drop(&mut self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut freed = 0usize;
        while let Some(slab) = inner.slabs.pop() {
            let _ = self.backend.unmap(slab.va, slab.bytes);
            let _ = self.backend.release_physical(slab.handle);
            freed = freed.saturating_add(slab.bytes);
        }
        inner.mapped_bytes = 0;
        self.mapped_bytes_atomic.store(0, Ordering::Release);
        if freed > 0 {
            self.manager.account_scratch_sub(freed);
        }
        let _ = self.backend.free_va(self.base_va, self.reserved_bytes);
    }
}

/// RAII capture-freeze guard for [`ScratchArena`]. While held, any grow or trim fails closed with
/// [`Error::CaptureMap`].
#[must_use = "dropping ScratchFreezeGuard immediately unfreezes the ScratchArena"]
pub struct ScratchFreezeGuard {
    core: Arc<ScratchArenaCore>,
}

impl Drop for ScratchFreezeGuard {
    fn drop(&mut self) {
        self.core.frozen.store(false, Ordering::Release);
    }
}

/// RAII active-use lease preventing Rung 1 `reclaim()` from tail-trimming an in-flight arena.
#[must_use]
pub struct ScratchUseGuard {
    core: Arc<ScratchArenaCore>,
}

impl Drop for ScratchUseGuard {
    fn drop(&mut self) {
        self.core.in_use.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Fixed-VA 2 MiB VMM scratch arena owned by one execution lane.
pub struct ScratchArena {
    core: Arc<ScratchArenaCore>,
}

impl ScratchArena {
    /// Reserve a fixed-VA scratch window of `reserve_bytes` (defaults to 64 GiB if `0`),
    /// registered with `manager` for automatic Rung-1 tail-trimming when idle.
    pub fn reserve(manager: &Arc<GpuMemoryManager>, reserve_bytes: usize) -> Result<Self> {
        let backend = manager.backend();
        let gran = backend.granularity();
        let raw_reserve = if reserve_bytes == 0 {
            DEFAULT_SCRATCH_WINDOW_BYTES
        } else {
            reserve_bytes
        };
        let aligned = align_up(raw_reserve, gran)?.max(gran);
        let base_va = backend.reserve_va(aligned)?;
        let id = crate::backend::next_id();
        let core = Arc::new(ScratchArenaCore {
            id,
            manager: Arc::clone(manager),
            backend,
            base_va,
            reserved_bytes: aligned,
            granularity: gran,
            frozen: AtomicBool::new(false),
            in_use: AtomicUsize::new(0),
            generation: AtomicU64::new(0),
            mapped_bytes_atomic: AtomicUsize::new(0),
            inner: Mutex::new(ArenaInner {
                slabs: Vec::new(),
                mapped_bytes: 0,
                high_water_bytes: 0,
            }),
        });
        manager.register_scratch_arena(&core);
        Ok(Self { core })
    }

    /// Fixed base virtual address (`CUdeviceptr`) — guaranteed invariant for the arena's lifetime.
    #[inline]
    pub fn base_va(&self) -> u64 {
        self.core.base_va
    }

    /// Alias for [`Self::base_va`].
    #[inline]
    pub fn ptr(&self) -> u64 {
        self.core.base_va
    }

    /// Total reserved virtual address span in bytes.
    #[inline]
    pub fn reserved_bytes(&self) -> usize {
        self.core.reserved_bytes
    }

    /// VMM physical slab granularity in bytes (2 MiB).
    #[inline]
    pub fn granularity(&self) -> usize {
        self.core.granularity
    }

    /// Currently mapped physical bytes (`0` when fully trimmed).
    #[inline]
    pub fn mapped_bytes(&self) -> usize {
        self.core.mapped_bytes()
    }

    /// Peak mapped physical bytes remembered across [`Self::trim_tail`] / [`Self::unmap_physical`].
    #[inline]
    pub fn high_water_mapped_bytes(&self) -> usize {
        self.core
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .high_water_bytes
    }

    /// Number of currently mapped 2 MiB physical slabs.
    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.core
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .slabs
            .len()
    }

    /// O(1) monotonic generation counter incremented on every map/unmap mutation.
    #[inline]
    pub fn generation(&self) -> u64 {
        self.core.generation.load(Ordering::Acquire)
    }

    /// Freeze this arena during CUDA graph capture: any grow or trim fails closed with
    /// [`Error::CaptureMap`] until the returned [`ScratchFreezeGuard`] drops.
    pub fn freeze(&self) -> ScratchFreezeGuard {
        self.core.frozen.store(true, Ordering::Release);
        ScratchFreezeGuard {
            core: Arc::clone(&self.core),
        }
    }

    /// Mark this arena actively in use so Rung 1 `reclaim()` will not tail-trim it.
    pub fn acquire_use(&self) -> ScratchUseGuard {
        self.core.in_use.fetch_add(1, Ordering::AcqRel);
        ScratchUseGuard {
            core: Arc::clone(&self.core),
        }
    }

    /// Ensure at least `min_bytes` of physical VRAM are mapped contiguously from [`Self::base_va`]
    /// in 2 MiB increments.
    ///
    /// Returns `Ok(true)` if mapped, `Ok(false)` if `min_bytes > reserved_bytes`, or
    /// `Err(Error::CaptureMap)` if frozen or CUDA capture is active when growth is needed.
    pub fn ensure_mapped(&mut self, min_bytes: usize) -> Result<bool> {
        if min_bytes == 0 {
            return Ok(true);
        }
        let target = align_up(min_bytes, self.core.granularity)?;
        if target > self.core.reserved_bytes {
            return Ok(false);
        }
        let current_mapped = self.core.mapped_bytes();
        if current_mapped >= target {
            return Ok(true);
        }
        let needed = target - current_mapped;
        if self.core.frozen.load(Ordering::Acquire) || self.core.manager.is_capturing() {
            return Err(Error::CaptureMap {
                requested_bytes: needed,
            });
        }

        // Grow strictly in 2 MiB physical slab increments so tail-trimming later frees exact 2 MiB slabs.
        let gran = self.core.granularity;
        let slabs_needed = needed / gran;
        let mut newly_mapped = 0usize;

        for _ in 0..slabs_needed {
            let handle = self
                .core
                .manager
                .allocate_physical_slab_with_reclaim(gran)?;
            let mut inner = self.core.inner.lock().unwrap_or_else(|e| e.into_inner());
            let va = self.core.base_va + inner.mapped_bytes as u64;
            if let Err(err) = self.core.backend.map(va, gran, handle) {
                drop(inner);
                let _ = self.core.backend.release_physical(handle);
                return Err(err);
            }
            inner.slabs.push(MappedSlab {
                va,
                handle,
                bytes: gran,
            });
            inner.mapped_bytes += gran;
            if inner.mapped_bytes > inner.high_water_bytes {
                inner.high_water_bytes = inner.mapped_bytes;
            }
            self.core
                .mapped_bytes_atomic
                .store(inner.mapped_bytes, Ordering::Release);
            newly_mapped += gran;
        }

        if newly_mapped > 0 {
            self.core.generation.fetch_add(1, Ordering::AcqRel);
            self.core.manager.account_scratch_add(newly_mapped);
        }
        Ok(true)
    }

    /// Tail-trim trailing 2 MiB physical slabs down to `keep_bytes` (aligned up to 2 MiB)
    /// while preserving `base_va` and `high_water_mapped_bytes`.
    pub fn trim_tail(&mut self, keep_bytes: usize) -> Result<usize> {
        self.core.trim_tail(keep_bytes)
    }

    /// Unmap 100% of physical 2 MiB slabs while preserving `base_va` and `high_water_mapped_bytes`.
    pub fn unmap_physical(&mut self) -> Result<usize> {
        self.core.trim_tail(0)
    }

    /// Remap 2 MiB physical slabs back up to `high_water_mapped_bytes` at the identical `base_va`.
    pub fn remap_high_water(&mut self) -> Result<bool> {
        let hw = self.high_water_mapped_bytes();
        if hw == 0 {
            return Ok(true);
        }
        self.ensure_mapped(hw)
    }
}
