//! Fixed-VA 2 MiB [`ScratchArena`] for lane activation/temporary scratch.
//!
//! - Reserves a contiguous virtual address window ONCE (`DEFAULT_SCRATCH_WINDOW_BYTES = 64 GiB`,
//!   or caller-specified size rounded up to 2 MiB): `base_va` **never moves** for the arena's
//!   lifetime so captured `CUgraphExec` graphs survive `trim_tail` / `unmap_physical` /
//!   `remap_high_water` with zero recapture!
//! - Grows and tail-trims strictly in **2 MiB VMM physical increments** (zero 16 MiB stranding).
//! - O(1) `AtomicU64` generation counter incremented on every map/unmap mutation.
//! - Capture `freeze()` guard & per-stream capture gate: refuses any physical map/unmap with
//!   [`Error::CaptureMap`] while frozen or while this arena's stream is capturing, without
//!   blocking sibling streams (`var-048`).
//! - NCCL-pinned range protection: refuses to unmap any slab overlapping an NCCL-registered
//!   range (`var-047`).
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::backend::{VmmBackend, align_up};
use crate::error::{Error, Result};
use crate::manager::{GpuMemoryManager, ReclaimProtect};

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
    /// True while `trim_tail_inner` is zeroing/syncing/unmapping trailing slabs off-lock.
    trimming: bool,
    /// Sticky fault latch: once memset/sync/unmap fails on this arena, retain slabs mapped and
    /// never unmap/release/free_va so in-flight GPU work cannot hit unmapped pages (`var-052`).
    quarantined: bool,
}

/// Shared backing state so [`GpuMemoryManager`] can hold a `Weak<ScratchArenaCore>` and
/// automatically tail-trim idle arenas in Rung 3 (`IdleScratchAndEphemera`) of `reclaim()`.
pub(crate) struct ScratchArenaCore {
    pub(crate) id: u64,
    manager: Arc<GpuMemoryManager>,
    backend: Arc<dyn VmmBackend>,
    base_va: u64,
    reserved_bytes: usize,
    granularity: usize,
    stream: AtomicU64,
    frozen: AtomicBool,
    in_use: AtomicUsize,
    generation: AtomicU64,
    mapped_bytes_atomic: AtomicUsize,
    trimming_atomic: AtomicBool,
    quarantined_atomic: AtomicBool,
    /// Serializes concurrent `ensure_mapped` growth on this arena (never locked by `reclaim()` or
    /// `trim_tail`, so it cannot deadlock with reclaim).
    grow_lock: Mutex<()>,
    inner: Mutex<ArenaInner>,
    trim_done: Condvar,
}

struct TrimFinishGuard<'a> {
    core: &'a ScratchArenaCore,
    armed: bool,
}

impl Drop for TrimFinishGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let err = Error::Poisoned("scratch arena off-lock trim aborted before commit".into());
        self.core.manager.mark_poisoned(&err);
        let mut inner = self.core.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.quarantined = true;
        inner.trimming = false;
        self.core.quarantined_atomic.store(true, Ordering::Release);
        self.core.trimming_atomic.store(false, Ordering::Release);
        self.core.trim_done.notify_all();
        self.armed = false;
    }
}

impl ScratchArenaCore {
    #[inline]
    pub(crate) fn stream(&self) -> u64 {
        self.stream.load(Ordering::Acquire)
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub(crate) fn is_idle_and_unfrozen(&self) -> bool {
        !self.frozen.load(Ordering::Acquire)
            && self.in_use.load(Ordering::Acquire) == 0
            && !self.manager.is_stream_capturing_live(self.stream())
    }

    pub(crate) fn mapped_bytes(&self) -> usize {
        self.mapped_bytes_atomic.load(Ordering::Acquire)
    }

    /// Tail-trim slabs down to `keep_bytes` (aligned up to 2 MiB) ONLY if currently idle
    /// (`in_use == 0`), unfrozen, not on a capturing stream, AND `generation` still matches
    /// `expected_generation`, checked atomically under `self.inner` lock. Never unmaps any
    /// NCCL-pinned VA range (`var-047`). Returns `Ok(0)` if busy or generation advanced.
    pub(crate) fn trim_tail_if_idle(
        &self,
        keep_bytes: usize,
        expected_generation: u64,
    ) -> Result<usize> {
        self.trim_tail_inner(keep_bytes, false, Some(expected_generation), self.stream(), false)
            .map(|(freed, _, _)| freed)
    }

    /// Zero-fill and tail-trim idle slabs down to `keep_bytes`, returning
    /// `(released_bytes, zeroed_bytes, ranges_zeroed)`. Used by
    /// [`GpuMemoryManager::scrub_free_vram`].
    pub(crate) fn scrub_and_trim_if_idle(
        &self,
        keep_bytes: usize,
        expected_generation: u64,
    ) -> Result<(usize, usize, usize)> {
        self.trim_tail_inner(keep_bytes, false, Some(expected_generation), self.stream(), true)
    }

    /// Tail-trim slabs down to `keep_bytes` (aligned up to 2 MiB) on `stream`. Refuses with
    /// `Error::Busy` if an active [`ScratchUseGuard`] is held, `Error::CaptureMap` if frozen or
    /// `stream` is capturing, or `Error::NcclPinned` if any slab to unmap overlaps an NCCL-pinned range.
    pub(crate) fn trim_tail_on(&self, keep_bytes: usize, stream: u64) -> Result<usize> {
        self.trim_tail_inner(keep_bytes, true, None, stream, false)
            .map(|(freed, _, _)| freed)
    }

    fn trim_tail_inner(
        &self,
        keep_bytes: usize,
        error_if_in_use: bool,
        expected_generation: Option<u64>,
        stream: u64,
        force_zero: bool,
    ) -> Result<(usize, usize, usize)> {
        self.manager.check_not_poisoned()?;
        if self.frozen.load(Ordering::Acquire) || self.manager.is_stream_capturing_live(stream) {
            return Err(Error::CaptureMap { requested_bytes: 0 });
        }
        let _vmm_guard = self.manager.begin_stream_vmm_op(stream, 0)?;
        let mut target = align_up(keep_bytes, self.granularity)?;

        let mut to_trim: Vec<MappedSlab> = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.quarantined {
                return Err(Error::Poisoned(
                    "scratch arena quarantined after prior CUDA fault".into(),
                ));
            }
            if inner.trimming {
                return if error_if_in_use {
                    Err(Error::Busy)
                } else {
                    Ok((0, 0, 0))
                };
            }
            if self.frozen.load(Ordering::Acquire)
                || self.manager.is_stream_capturing_live(stream)
            {
                return Err(Error::CaptureMap { requested_bytes: 0 });
            }
            if let Some(exp_gen) = expected_generation
                && self.generation.load(Ordering::Acquire) != exp_gen
            {
                return Ok((0, 0, 0));
            }
            if self.in_use.load(Ordering::Acquire) > 0 {
                return if error_if_in_use {
                    Err(Error::Busy)
                } else {
                    Ok((0, 0, 0))
                };
            }
            self.manager.check_not_poisoned()?;
            // Protect NCCL-registered pages (`var-047`): NEVER unmap pages overlapping an active
            // NCCL registration (explicit trim/Pause fails loudly; reclaim stops above the pinned end).
            let max_pinned_end = self
                .manager
                .highest_nccl_pinned_end_offset(self.base_va, inner.mapped_bytes);
            if max_pinned_end > target {
                if error_if_in_use {
                    return Err(Error::NcclPinned {
                        va: self.base_va.saturating_add(target as u64),
                        bytes: max_pinned_end - target,
                    });
                }
                target = align_up(max_pinned_end, self.granularity)?;
            }
            if inner.mapped_bytes <= target {
                return Ok((0, 0, 0));
            }
            let keep_slabs = target / self.granularity;
            if keep_slabs >= inner.slabs.len() {
                return Ok((0, 0, 0));
            }
            let detached = inner.slabs.split_off(keep_slabs);
            inner.trimming = true;
            self.trimming_atomic.store(true, Ordering::Release);
            detached
        };

        let mut finish_guard = TrimFinishGuard {
            core: self,
            armed: true,
        };

        // Strictly OFF-LOCK (`self.inner` not held): zero-fill + stream_synchronize + unmap.
        let mut zeroed = 0usize;
        let mut ranges_zeroed = 0usize;
        let mut freed = 0usize;
        let mut first_err: Option<Error> = None;

        let should_zero = force_zero || self.manager.is_zero_vram_on_free();
        if should_zero {
            if let Err(err) = self.manager.check_not_poisoned() {
                first_err = Some(err);
            } else {
                let start_va = to_trim[0].va;
                let trim_bytes: usize = to_trim.iter().map(|s| s.bytes).sum();
                if let Err(err) = self.backend.memset_async(start_va, 0, trim_bytes, stream) {
                    self.manager.mark_poisoned(&err);
                    first_err = Some(err);
                } else if let Err(err) = self.backend.stream_synchronize(stream) {
                    self.manager.mark_poisoned(&err);
                    first_err = Some(err);
                } else {
                    zeroed = trim_bytes;
                    ranges_zeroed = 1;
                }
            }
        }

        if first_err.is_none() {
            while let Some(slab) = to_trim.pop() {
                if let Err(err) = self.backend.unmap(slab.va, slab.bytes) {
                    // Keep the still-mapped slab recorded so accounting never diverges on failed unmap.
                    to_trim.push(slab);
                    self.manager.mark_poisoned(&err);
                    first_err = Some(err);
                    break;
                }
                freed = freed.saturating_add(slab.bytes);
                if let Err(err) = self.backend.release_physical(slab.handle) {
                    self.manager.mark_poisoned(&err);
                    first_err = Some(err);
                    break;
                }
            }
        }

        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.slabs.extend(to_trim);
            inner.mapped_bytes = inner.mapped_bytes.saturating_sub(freed);
            if first_err.is_some() {
                inner.quarantined = true;
                self.quarantined_atomic.store(true, Ordering::Release);
            }
            inner.trimming = false;
            self.trimming_atomic.store(false, Ordering::Release);
            self.mapped_bytes_atomic
                .store(inner.mapped_bytes, Ordering::Release);
            if freed > 0 {
                self.generation.fetch_add(1, Ordering::AcqRel);
            }
            self.trim_done.notify_all();
        }
        finish_guard.armed = false;

        if freed > 0 {
            self.manager.account_scratch_sub(freed);
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok((freed, zeroed, ranges_zeroed))
    }
}

impl Drop for ScratchArenaCore {
    fn drop(&mut self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.quarantined || self.manager.is_poisoned() {
            // Quarantined or poisoned: retain slabs mapped and skip `free_va` so no GPU work
            // or in-flight async memset can fault on unmapped addresses (`var-052`).
            return;
        }
        let mapped = inner.mapped_bytes;
        let stream = self.stream();
        let vmm_guard = if mapped > 0 {
            self.manager.begin_stream_vmm_op(stream, 0).ok()
        } else {
            None
        };
        if mapped > 0 && vmm_guard.is_none() {
            // Stream (or legacy stream 0) is capturing: never inject memset or unmap during capture.
            inner.quarantined = true;
            return;
        }
        if mapped > 0 && self.manager.is_zero_vram_on_free() {
            if let Err(err) = self.backend.memset_async(self.base_va, 0, mapped, stream) {
                self.manager.mark_poisoned(&err);
                inner.quarantined = true;
                return;
            }
            if let Err(err) = self.backend.stream_synchronize(stream) {
                self.manager.mark_poisoned(&err);
                inner.quarantined = true;
                return;
            }
        }
        let mut freed = 0usize;
        let mut any_failed = false;
        while let Some(slab) = inner.slabs.pop() {
            if let Err(err) = self.backend.unmap(slab.va, slab.bytes) {
                self.manager.mark_poisoned(&err);
                inner.slabs.push(slab);
                any_failed = true;
                break;
            }
            freed = freed.saturating_add(slab.bytes);
            if let Err(err) = self.backend.release_physical(slab.handle) {
                self.manager.mark_poisoned(&err);
                any_failed = true;
                break;
            }
        }
        drop(vmm_guard);
        inner.mapped_bytes = inner.mapped_bytes.saturating_sub(freed);
        self.mapped_bytes_atomic
            .store(inner.mapped_bytes, Ordering::Release);
        if freed > 0 {
            self.manager.account_scratch_sub(freed);
        }
        if any_failed {
            inner.quarantined = true;
        } else {
            let _ = self.backend.free_va(self.base_va, self.reserved_bytes);
        }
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
    /// registered with `manager` for automatic Rung-3 tail-trimming when idle.
    pub fn reserve(manager: &Arc<GpuMemoryManager>, reserve_bytes: usize) -> Result<Self> {
        Self::reserve_on_stream(manager, reserve_bytes, 0)
    }

    /// Reserve a fixed-VA scratch window bound to `stream` so per-stream capture checks on
    /// `stream` isolate this lane from sibling streams (`var-048`).
    pub fn reserve_on_stream(
        manager: &Arc<GpuMemoryManager>,
        reserve_bytes: usize,
        stream: u64,
    ) -> Result<Self> {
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
            stream: AtomicU64::new(stream),
            frozen: AtomicBool::new(false),
            in_use: AtomicUsize::new(0),
            generation: AtomicU64::new(0),
            mapped_bytes_atomic: AtomicUsize::new(0),
            trimming_atomic: AtomicBool::new(false),
            quarantined_atomic: AtomicBool::new(false),
            grow_lock: Mutex::new(()),
            inner: Mutex::new(ArenaInner {
                slabs: Vec::new(),
                mapped_bytes: 0,
                high_water_bytes: 0,
                trimming: false,
                quarantined: false,
            }),
            trim_done: Condvar::new(),
        });
        manager.register_scratch_arena(&core);
        Ok(Self { core })
    }

    /// Bound CUDA stream handle associated with this arena (`0` if unbound).
    #[inline]
    pub fn stream(&self) -> u64 {
        self.core.stream()
    }

    /// Bind this scratch arena to a specific CUDA stream handle (`var-048`).
    #[inline]
    pub fn bind_stream(&self, stream: u64) {
        self.core.stream.store(stream, Ordering::Release);
    }

    /// Unique identifier of this scratch arena.
    #[inline]
    pub fn id(&self) -> u64 {
        self.core.id
    }

    /// Returns `true` if one or more [`ScratchUseGuard`]s are currently held on this arena.
    #[inline]
    pub fn is_in_use(&self) -> bool {
        self.core.in_use.load(Ordering::Acquire) > 0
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

    /// Mark this arena actively in use so Rung 3 `reclaim()` will not tail-trim it.
    ///
    /// Whenever transitioning `in_use` from `0 -> 1` OR while an off-lock `trim_tail_inner` is in
    /// progress (`trimming_atomic == true`), waits on `trim_done` under `inner` lock so no caller
    /// (including concurrent second/third `acquire_use` callers) can observe a slab mid-trim.
    pub fn acquire_use(&self) -> ScratchUseGuard {
        let prev = self.core.in_use.fetch_add(1, Ordering::AcqRel);
        if prev == 0 || self.core.trimming_atomic.load(Ordering::Acquire) {
            let mut inner = self.core.inner.lock().unwrap_or_else(|e| e.into_inner());
            while inner.trimming {
                inner = self
                    .core
                    .trim_done
                    .wait(inner)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
        ScratchUseGuard {
            core: Arc::clone(&self.core),
        }
    }

    /// Ensure at least `min_bytes` of physical VRAM are mapped contiguously from [`Self::base_va`]
    /// in 2 MiB increments and return a continuously held [`ScratchUseGuard`] lease.
    ///
    /// Acquires the lease BEFORE checking `mapped_bytes()` or growing physical slabs so Rung 3
    /// cannot tail-trim the arena between mapping and kernel execution (zero TOCTOU window).
    ///
    /// Returns `Ok(Some(guard))` if mapped, `Ok(None)` if `min_bytes > reserved_bytes`, or
    /// `Err(Error::CaptureMap)` if frozen or CUDA capture is active when growth is needed.
    pub fn ensure_mapped_leased(&self, min_bytes: usize) -> Result<Option<ScratchUseGuard>> {
        self.ensure_mapped_leased_on(min_bytes, self.stream())
    }

    /// Stream-scoped variant of [`Self::ensure_mapped_leased`]: checks capture state ONLY on
    /// `stream` and coordinates with `enter_capture(stream)` via `begin_stream_vmm_op(stream)` so
    /// a sibling capturing stream never blocks this lane (`var-048`).
    pub fn ensure_mapped_leased_on(
        &self,
        min_bytes: usize,
        stream: u64,
    ) -> Result<Option<ScratchUseGuard>> {
        self.core.manager.check_not_poisoned()?;
        if self.core.quarantined_atomic.load(Ordering::Acquire) {
            return Err(Error::Poisoned(
                "scratch arena quarantined after prior CUDA fault".into(),
            ));
        }
        if min_bytes == 0 {
            let guard = self.acquire_use();
            self.core.manager.check_not_poisoned()?;
            if self.core.quarantined_atomic.load(Ordering::Acquire) {
                return Err(Error::Poisoned(
                    "scratch arena quarantined after prior CUDA fault".into(),
                ));
            }
            return Ok(Some(guard));
        }
        let target = align_up(min_bytes, self.core.granularity)?;
        if target > self.core.reserved_bytes {
            return Ok(None);
        }
        // Acquire the active-use lease BEFORE checking `mapped_bytes()` so Rung 3 cannot
        // tail-trim the arena between the fast-path check / growth completion and caller use.
        let use_guard = self.acquire_use();
        // Re-check poison & quarantine AFTER `acquire_use()` (which waits for any in-flight
        // off-lock trim to settle) so the fast path never hands out a faulted/quarantined arena.
        self.core.manager.check_not_poisoned()?;
        if self.core.quarantined_atomic.load(Ordering::Acquire) {
            return Err(Error::Poisoned(
                "scratch arena quarantined after prior CUDA fault".into(),
            ));
        }
        if self.core.mapped_bytes() >= target {
            return Ok(Some(use_guard));
        }

        let _grow_guard = self.core.grow_lock.lock().unwrap_or_else(|e| e.into_inner());
        let protect = ReclaimProtect::scratch_arena(self.core.id);
        let gran = self.core.granularity;

        let rollback_added = |initial_slab_count: usize, initial_high_water: usize| {
            let mut inner = self.core.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut rolled_back = 0usize;
            while inner.slabs.len() > initial_slab_count {
                let Some(slab) = inner.slabs.pop() else {
                    break;
                };
                if let Err(err) = self.core.backend.unmap(slab.va, slab.bytes) {
                    // Failed unmap: retain slab in `inner.slabs` and poison device so accounting
                    // stays exact and physical backing is never released while mapped.
                    inner.slabs.push(slab);
                    self.core.manager.mark_poisoned(&err);
                    break;
                }
                let _ = self.core.backend.release_physical(slab.handle);
                inner.mapped_bytes = inner.mapped_bytes.saturating_sub(slab.bytes);
                rolled_back = rolled_back.saturating_add(slab.bytes);
            }
            if inner.slabs.len() == initial_slab_count {
                inner.high_water_bytes = initial_high_water;
            }
            self.core
                .mapped_bytes_atomic
                .store(inner.mapped_bytes, Ordering::Release);
            drop(inner);
            if rolled_back > 0 {
                self.core.manager.account_scratch_sub(rolled_back);
            }
        };

        while self.core.mapped_bytes() < target {
            let (initial_slab_count, initial_mapped, initial_high_water) = {
                let inner = self.core.inner.lock().unwrap_or_else(|e| e.into_inner());
                if inner.quarantined {
                    return Err(Error::Poisoned(
                        "scratch arena quarantined after prior CUDA fault".into(),
                    ));
                }
                (inner.slabs.len(), inner.mapped_bytes, inner.high_water_bytes)
            };
            if initial_mapped >= target {
                break;
            }
            let needed = target - initial_mapped;
            if self.core.frozen.load(Ordering::Acquire)
                || self.core.manager.is_stream_capturing_live(stream)
            {
                return Err(Error::CaptureMap {
                    requested_bytes: needed,
                });
            }

            // Coordinate with `enter_capture(stream)` BEFORE reserving/creating/mapping slabs to
            // eliminate any TOCTOU window between capture check and `cuMemCreate`/`cuMemMap`.
            let _vmm_guard = self.core.manager.begin_stream_vmm_op(stream, needed)?;

            // Reserve the ENTIRE physical growth delta upfront so multi-slab growth can never
            // exceed `--vram-cap` or leave partial accounting on failure.
            let mut reservation = self
                .core
                .manager
                .reserve_vram_with_reclaim_on_stream(needed, protect, Some(stream))?;
            let slabs_needed = needed / gran;
            let mut newly_mapped = 0usize;

            for _ in 0..slabs_needed {
                let handle = match reservation.allocate_physical_slab(gran, protect) {
                    Ok(h) => h,
                    Err(err) => {
                        rollback_added(initial_slab_count, initial_high_water);
                        return Err(err);
                    }
                };
                let mut inner = self.core.inner.lock().unwrap_or_else(|e| e.into_inner());
                if self.core.frozen.load(Ordering::Acquire) {
                    drop(inner);
                    let _ = self.core.backend.release_physical(handle);
                    rollback_added(initial_slab_count, initial_high_water);
                    return Err(Error::CaptureMap {
                        requested_bytes: target.saturating_sub(self.core.mapped_bytes()),
                    });
                }
                if inner.mapped_bytes >= target {
                    drop(inner);
                    let _ = self.core.backend.release_physical(handle);
                    break;
                }
                let va = self.core.base_va + inner.mapped_bytes as u64;
                if let Err(err) = self.core.backend.map(va, gran, handle) {
                    drop(inner);
                    let _ = self.core.backend.release_physical(handle);
                    rollback_added(initial_slab_count, initial_high_water);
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
                // Commit accounting atomically per mapped slab (moves `pending_reserved -> scratch`).
                reservation.commit_to_scratch(gran);
                newly_mapped += gran;
            }

            if newly_mapped > 0 {
                self.core.generation.fetch_add(1, Ordering::AcqRel);
            }
        }

        let final_mapped = self.core.mapped_bytes();
        debug_assert!(
            final_mapped >= target,
            "ScratchArena::ensure_mapped postcondition violated: {final_mapped} < {target}"
        );
        if final_mapped < target {
            return Err(Error::OutOfMemory {
                requested_bytes: target.saturating_sub(final_mapped),
            });
        }
        Ok(Some(use_guard))
    }

    /// Ensure at least `min_bytes` of physical VRAM are mapped contiguously from [`Self::base_va`]
    /// in 2 MiB increments.
    ///
    /// Prefer [`Self::ensure_mapped_leased`] when the caller will immediately launch GPU work on
    /// this arena so the [`ScratchUseGuard`] stays held continuously across growth and execution.
    pub fn ensure_mapped(&self, min_bytes: usize) -> Result<bool> {
        self.ensure_mapped_on(min_bytes, self.stream())
    }

    /// Stream-scoped variant of [`Self::ensure_mapped`]: checks capture state ONLY on `stream`
    /// and coordinates with `enter_capture(stream)` via `begin_stream_vmm_op(stream)` so a sibling
    /// capturing stream never blocks this lane (`var-048`).
    pub fn ensure_mapped_on(&self, min_bytes: usize, stream: u64) -> Result<bool> {
        Ok(self.ensure_mapped_leased_on(min_bytes, stream)?.is_some())
    }

    /// Tail-trim trailing 2 MiB physical slabs down to `keep_bytes` (aligned up to 2 MiB)
    /// while preserving `base_va` and `high_water_mapped_bytes`.
    pub fn trim_tail(&self, keep_bytes: usize) -> Result<usize> {
        self.trim_tail_on(keep_bytes, self.stream())
    }

    /// Stream-scoped variant of [`Self::trim_tail`].
    pub fn trim_tail_on(&self, keep_bytes: usize, stream: u64) -> Result<usize> {
        self.core.trim_tail_on(keep_bytes, stream)
    }

    /// Unmap 100% of physical 2 MiB slabs while preserving `base_va` and `high_water_mapped_bytes`.
    pub fn unmap_physical(&self) -> Result<usize> {
        self.trim_tail(0)
    }

    /// Stream-scoped variant of [`Self::unmap_physical`].
    pub fn unmap_physical_on(&self, stream: u64) -> Result<usize> {
        self.trim_tail_on(0, stream)
    }

    /// Remap 2 MiB physical slabs back up to `high_water_mapped_bytes` at the identical `base_va`
    /// and return a continuously held [`ScratchUseGuard`] lease.
    pub fn remap_high_water_leased(&self) -> Result<Option<ScratchUseGuard>> {
        self.remap_high_water_leased_on(self.stream())
    }

    /// Stream-scoped variant of [`Self::remap_high_water_leased`].
    pub fn remap_high_water_leased_on(&self, stream: u64) -> Result<Option<ScratchUseGuard>> {
        let hw = self.high_water_mapped_bytes();
        self.ensure_mapped_leased_on(hw, stream)
    }

    /// Remap 2 MiB physical slabs back up to `high_water_mapped_bytes` at the identical `base_va`.
    pub fn remap_high_water(&self) -> Result<bool> {
        self.remap_high_water_on(self.stream())
    }

    /// Stream-scoped variant of [`Self::remap_high_water`].
    pub fn remap_high_water_on(&self, stream: u64) -> Result<bool> {
        Ok(self.remap_high_water_leased_on(stream)?.is_some())
    }
}
