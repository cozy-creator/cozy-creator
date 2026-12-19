//! Comprehensive CPU-mock unit test suite for `varena::GpuMemoryManager` (`var-043`).
#![allow(unsafe_code)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::backend::mock::MockBackend;
use crate::backend::{
    NvmlDeviceSelector, SLAB_GRANULARITY, format_cuda_uuid, resolve_visible_device_selector,
};
use crate::chunk_slab::ChunkSha256;
use crate::error::{Error, Result};
use crate::hooks::{FnReclaimHook, HookPriority, ReclaimHook};
use crate::host_cache::{PinnedHostCache, compute_host_cache_limit_bytes};
use crate::manager::GpuMemoryManager;
use crate::regime::{
    DEFAULT_PHYSICAL_RESERVE_BYTES, ExecutionRegime, RegimeInput, measured_usable_vram_bytes,
    select_regime,
};
use crate::scratch::ScratchArena;
use crate::weights::{
    Fill, FillOwners, FillResource, FillRetirement, LoopPlan, Pin, RegionState, Source,
};

const MIB: usize = 1024 * 1024;
const GIB: usize = 1024 * 1024 * 1024;

/// Test `Source` that commits synchronously and optionally records `capture_before_evict`
/// into a `PinnedHostCache` while asserting `manager.state_is_unlocked()`.
struct MockWeightSource {
    sha: ChunkSha256,
    host_cache: Option<Arc<PinnedHostCache>>,
    manager: Option<Arc<GpuMemoryManager>>,
    fill_count: AtomicUsize,
    capture_count: AtomicUsize,
    capture_saw_unlocked: AtomicBool,
    fail_capture: AtomicBool,
}

impl MockWeightSource {
    fn new(id_byte: u8) -> Self {
        Self {
            sha: [id_byte; 32],
            host_cache: None,
            manager: None,
            fill_count: AtomicUsize::new(0),
            capture_count: AtomicUsize::new(0),
            capture_saw_unlocked: AtomicBool::new(false),
            fail_capture: AtomicBool::new(false),
        }
    }

    fn with_capture(
        id_byte: u8,
        manager: Arc<GpuMemoryManager>,
        host_cache: Arc<PinnedHostCache>,
    ) -> Self {
        Self {
            sha: [id_byte; 32],
            host_cache: Some(host_cache),
            manager: Some(manager),
            fill_count: AtomicUsize::new(0),
            capture_count: AtomicUsize::new(0),
            capture_saw_unlocked: AtomicBool::new(false),
            fail_capture: AtomicBool::new(false),
        }
    }
}

#[allow(unsafe_code)]
impl Source for MockWeightSource {
    fn fill(&self, fill: Fill, _consumer: Option<u64>) -> Result<Option<Pin>> {
        self.fill_count.fetch_add(1, Ordering::Relaxed);
        let pin = unsafe { fill.commit_completed() }?;
        Ok(Some(pin))
    }

    fn capture_before_evict(&self, pin: &Pin) -> Result<()> {
        if let Some(ref mgr) = self.manager {
            assert!(
                mgr.state_is_unlocked(),
                "GpuMemoryManager::state MUST be unlocked during Source::capture_before_evict"
            );
            self.capture_saw_unlocked.store(true, Ordering::Release);
        }
        if self.fail_capture.load(Ordering::Acquire) {
            return Err(Error::Source {
                status: -1,
                detail: "simulated D2H failure".into(),
                bytes: pin.len() as u64,
            });
        }
        let mut buf = vec![0u8; pin.len()];
        pin.copy_to_host_on_stream(&mut buf, 1)?;
        if let Some(ref cache) = self.host_cache {
            assert!(cache.insert_admitted(self.sha, "baked-overlay", Arc::new(buf), i64::MAX, &[]));
        }
        self.capture_count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

struct RecordingHook {
    name: &'static str,
    priority: HookPriority,
    freed_per_call: usize,
    log: Arc<Mutex<Vec<&'static str>>>,
    manager: Arc<GpuMemoryManager>,
    calls: AtomicUsize,
}

impl ReclaimHook for RecordingHook {
    fn name(&self) -> &str {
        self.name
    }

    fn priority(&self) -> HookPriority {
        self.priority
    }

    fn reclaimable_bytes(&self) -> usize {
        self.freed_per_call
    }

    fn reclaim(&self, target_bytes: usize) -> usize {
        // Verify strictly OFF-LOCK execution and re-entrancy safety!
        assert!(
            self.manager.state_is_unlocked(),
            "ReclaimHook '{}' was invoked while GpuMemoryManager::state Mutex was held!",
            self.name
        );
        // Calling stats() re-entrantly must NOT deadlock.
        let _ = self.manager.stats();
        self.log.lock().unwrap().push(self.name);
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.freed_per_call.min(target_bytes)
    }
}

#[test]
fn four_rung_reclaim_ordering_and_off_lock_invariants() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    let mgr_for_sync = Arc::clone(&mgr);
    let sync_saw_unlocked = Arc::new(AtomicBool::new(false));
    let sync_flag = Arc::clone(&sync_saw_unlocked);
    backend.set_on_sync_event(move |_ev| {
        assert!(
            mgr_for_sync.state_is_unlocked(),
            "cuEventSynchronize MUST run strictly outside GpuMemoryManager::state Mutex!"
        );
        sync_flag.store(true, Ordering::Release);
    });

    let log = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let h1 = Arc::new(RecordingHook {
        name: "rung1_zero_cost",
        priority: HookPriority::ZeroCost,
        freed_per_call: 2 * MIB,
        log: Arc::clone(&log),
        manager: Arc::clone(&mgr),
        calls: AtomicUsize::new(0),
    });
    let h2 = Arc::new(RecordingHook {
        name: "rung2_warm_cache",
        priority: HookPriority::WarmCache,
        freed_per_call: 2 * MIB,
        log: Arc::clone(&log),
        manager: Arc::clone(&mgr),
        calls: AtomicUsize::new(0),
    });
    let h4 = Arc::new(RecordingHook {
        name: "rung4_last_resort",
        priority: HookPriority::LastResort,
        freed_per_call: 4 * MIB,
        log: Arc::clone(&log),
        manager: Arc::clone(&mgr),
        calls: AtomicUsize::new(0),
    });
    let _g1 = mgr.register_hook(h1.clone());
    let _g2 = mgr.register_hook(h2.clone());
    let _g4 = mgr.register_hook(h4.clone());

    // 1. Seed a pending-fence 2 MiB PersistentPool allocation so Rung 2 must sync its event off-lock.
    backend.set_events_start_pending(true);
    let p_large = mgr.alloc_persistent(2 * MIB, 1).unwrap();
    mgr.free_persistent(p_large, 1).unwrap();

    // 2. Seed an idle 2 MiB ScratchArena (reclaimed in Rung 1).
    let arena = mgr.scratch_arena(16 * MIB).unwrap();
    assert!(arena.ensure_mapped(2 * MIB).unwrap());

    // 3. Seed an unpinned 4 MiB WeightRegion with `capture_before_evict` into PinnedHostCache (Rung 3).
    let host_cache = Arc::new(PinnedHostCache::with_limit(32 * MIB));
    let src = Arc::new(MockWeightSource::with_capture(
        0xAB,
        Arc::clone(&mgr),
        Arc::clone(&host_cache),
    ));
    let region = mgr
        .weight_region(4 * MIB, src.clone(), Some("baked"), None)
        .unwrap();
    #[allow(unsafe_code)]
    let pin = unsafe { region.use_on(1) }.unwrap();
    region.set_evict_capture_needed(true);
    drop(pin);
    assert_eq!(region.state(), RegionState::Mapped);

    // Ask for more than Rungs 1+2+3 combined so ALL 4 rungs execute in strict order!
    // Rung 1: 2 MiB arena + 2 MiB ZeroCost hook = 4 MiB
    // Rung 2: 2 MiB synced PersistentPool + 2 MiB WarmCache hook = 4 MiB
    // Rung 3: 4 MiB WeightRegion (with off-lock D2H capture into PinnedHostCache) = 4 MiB
    // Rung 4: 4 MiB LastResort hook = 4 MiB
    let report = mgr.reclaim(20 * MIB).unwrap();
    assert_eq!(report.rung_reached, 4);
    assert_eq!(report.rung1_bytes, 4 * MIB);
    assert_eq!(report.rung2_bytes, 4 * MIB);
    assert_eq!(report.rung3_bytes, 4 * MIB);
    assert_eq!(report.rung4_bytes, 4 * MIB);
    assert_eq!(report.reclaimed_bytes, 16 * MIB);
    assert_eq!(report.evicted_regions, 1);

    // Strict ordering verified: ZeroCost -> WarmCache -> LastResort.
    assert_eq!(
        *log.lock().unwrap(),
        vec!["rung1_zero_cost", "rung2_warm_cache", "rung4_last_resort"]
    );
    // Built-in cuDeviceGraphMemTrim ZeroCost hook also ran in Rung 1!
    assert!(backend.graph_mem_trim_calls() >= 1);
    // Off-lock event sync and off-lock D2H capture both verified!
    assert!(sync_saw_unlocked.load(Ordering::Acquire));
    assert!(src.capture_saw_unlocked.load(Ordering::Acquire));
    assert_eq!(src.capture_count.load(Ordering::Relaxed), 1);
    assert!(host_cache.get(&[0xAB; 32]).is_some());
    assert_eq!(region.state(), RegionState::Unmapped);
    assert_eq!(arena.mapped_bytes(), 0);
}

#[test]
fn reclaim_stops_early_at_rung1_when_satisfied() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend, 0);
    let log = Arc::new(Mutex::new(Vec::<&'static str>::new()));

    let _g1 = mgr.register_hook(Arc::new(RecordingHook {
        name: "rung1",
        priority: HookPriority::ZeroCost,
        freed_per_call: 4 * MIB,
        log: Arc::clone(&log),
        manager: Arc::clone(&mgr),
        calls: AtomicUsize::new(0),
    }));
    let _g2 = mgr.register_hook(Arc::new(RecordingHook {
        name: "rung2",
        priority: HookPriority::WarmCache,
        freed_per_call: 4 * MIB,
        log: Arc::clone(&log),
        manager: Arc::clone(&mgr),
        calls: AtomicUsize::new(0),
    }));
    let _g4 = mgr.register_hook(Arc::new(RecordingHook {
        name: "rung4",
        priority: HookPriority::LastResort,
        freed_per_call: 4 * MIB,
        log: Arc::clone(&log),
        manager: Arc::clone(&mgr),
        calls: AtomicUsize::new(0),
    }));

    let report = mgr.reclaim(2 * MIB).unwrap();
    assert_eq!(report.rung_reached, 1);
    assert_eq!(report.rung1_bytes, 2 * MIB);
    assert_eq!(report.rung2_bytes, 0);
    assert_eq!(report.rung3_bytes, 0);
    assert_eq!(report.rung4_bytes, 0);
    assert_eq!(*log.lock().unwrap(), vec!["rung1"]);
}

#[test]
fn capture_depth_fails_closed_with_capture_map() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend, 0);

    let arena = mgr.scratch_arena(32 * MIB).unwrap();
    assert!(arena.ensure_mapped(2 * MIB).unwrap());

    let src_mapped = Arc::new(MockWeightSource::new(1));
    let mapped_region = mgr.weight_region(2 * MIB, src_mapped, None, None).unwrap();
    #[allow(unsafe_code)]
    let pin = unsafe { mapped_region.use_on(1) }.unwrap();
    drop(pin);

    let src_cold = Arc::new(MockWeightSource::new(2));
    let cold_region = mgr.weight_region(2 * MIB, src_cold, None, None).unwrap();

    // Seed one small slab with a free slot before capture.
    let small1 = mgr.alloc_persistent(4096, 1).unwrap();
    assert_ne!(small1, 0);

    // Enter CUDA Graph capture (`capture_depth == 1`).
    let cap_guard = mgr.enter_capture().unwrap();
    assert!(mgr.is_capturing());

    // 1. reclaim() MUST fail closed with CaptureMap.
    assert!(matches!(
        mgr.reclaim(2 * MIB),
        Err(Error::CaptureMap { .. })
    ));
    assert!(matches!(mgr.trim_fast(), Err(Error::CaptureMap { .. })));

    // 2. ScratchArena growth & trim MUST fail closed with CaptureMap.
    assert!(matches!(
        arena.ensure_mapped(4 * MIB),
        Err(Error::CaptureMap { .. })
    ));
    assert!(matches!(arena.trim_tail(0), Err(Error::CaptureMap { .. })));
    // Already-mapped request succeeds cleanly.
    assert!(arena.ensure_mapped(2 * MIB).unwrap());

    // 3. Unmapped WeightRegion::use_on MUST fail closed with CaptureMap; mapped succeeds!
    #[allow(unsafe_code)]
    {
        assert!(matches!(
            unsafe { cold_region.use_on(1) },
            Err(Error::CaptureMap { .. })
        ));
        let hit_pin = unsafe { mapped_region.use_on(1) }.unwrap();
        drop(hit_pin);
    }

    // 4. PersistentPool: existing small slab free slot succeeds; new 2 MiB slab fails closed!
    let small2 = mgr.alloc_persistent(4096, 1).unwrap();
    assert_ne!(small2, 0);
    assert!(matches!(
        mgr.alloc_persistent(4 * MIB, 1),
        Err(Error::CaptureMap { .. })
    ));

    // Drop capture guard -> normal mapping/reclaim resumes immediately!
    drop(cap_guard);
    assert!(!mgr.is_capturing());
    assert!(arena.ensure_mapped(4 * MIB).unwrap());
}

#[test]
fn scratch_arena_fixed_va_2mib_grow_trim_and_freeze() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);

    let arena = mgr.scratch_arena(64 * GIB).unwrap();
    let initial_va = arena.base_va();
    assert_eq!(arena.reserved_bytes(), 64 * GIB);
    assert_eq!(arena.mapped_bytes(), 0);
    assert_eq!(arena.generation(), 0);

    // Grow by 3 MiB -> rounds to 4 MiB (2 x 2 MiB physical slabs).
    assert!(arena.ensure_mapped(3 * MIB).unwrap());
    assert_eq!(arena.base_va(), initial_va);
    assert_eq!(arena.mapped_bytes(), 4 * MIB);
    assert_eq!(arena.chunk_count(), 2);
    assert_eq!(arena.high_water_mapped_bytes(), 4 * MIB);
    assert_eq!(arena.generation(), 1);
    assert_eq!(backend.allocated_bytes(), 4 * MIB);

    // Grow to 6 MiB -> adds ONE 2 MiB slab.
    assert!(arena.ensure_mapped(6 * MIB).unwrap());
    assert_eq!(arena.base_va(), initial_va);
    assert_eq!(arena.mapped_bytes(), 6 * MIB);
    assert_eq!(arena.chunk_count(), 3);
    assert_eq!(arena.generation(), 2);

    // Freeze arena -> grow and trim both refuse with CaptureMap.
    let freeze = arena.freeze();
    assert!(matches!(
        arena.ensure_mapped(8 * MIB),
        Err(Error::CaptureMap { .. })
    ));
    assert!(matches!(
        arena.trim_tail(2 * MIB),
        Err(Error::CaptureMap { .. })
    ));
    drop(freeze);

    // Tail-trim down to 2 MiB -> frees exact 4 MiB while base_va & high_water stay invariant!
    let trimmed = arena.trim_tail(2 * MIB).unwrap();
    assert_eq!(trimmed, 4 * MIB);
    assert_eq!(arena.base_va(), initial_va);
    assert_eq!(arena.mapped_bytes(), 2 * MIB);
    assert_eq!(arena.chunk_count(), 1);
    assert_eq!(arena.high_water_mapped_bytes(), 6 * MIB);
    assert_eq!(arena.generation(), 3);
    assert_eq!(backend.allocated_bytes(), 2 * MIB);

    // Remap high water restores exact 6 MiB at identical base_va!
    assert!(arena.remap_high_water().unwrap());
    assert_eq!(arena.base_va(), initial_va);
    assert_eq!(arena.mapped_bytes(), 6 * MIB);
    assert_eq!(arena.generation(), 4);
}

#[test]
fn persistent_pool_2mib_granularity_zero_16mib_stranding() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);

    // 1. Small allocation (64 KiB) allocates ONLY ONE 2 MiB slab (NEVER a 16 MiB chunk!).
    let s1 = mgr.alloc_persistent(64 * 1024, 1).unwrap();
    let s2 = mgr.alloc_persistent(64 * 1024, 1).unwrap();
    assert_eq!(backend.allocated_bytes(), SLAB_GRANULARITY);
    assert_eq!(mgr.persistent_stats().small_slab_count, 1);

    // 2. Large allocation (3 MiB) allocates exact 4 MiB (2 x 2 MiB handles, NOT 16 MiB!).
    let l1 = mgr.alloc_persistent(3 * MIB, 1).unwrap();
    assert_eq!(backend.allocated_bytes(), 6 * MIB);
    assert_eq!(mgr.persistent_stats().large_alloc_count, 1);

    // 3. Freeing large allocation immediately unmaps all 4 MiB on Rung 1 (events complete).
    mgr.free_persistent(l1, 1).unwrap();
    let freed_large = mgr.trim_fast().unwrap();
    assert_eq!(freed_large, 4 * MIB);
    assert_eq!(backend.allocated_bytes(), 2 * MIB);

    // 4. Freeing 1 of 2 small slots keeps the 2 MiB slab; freeing the 2nd unmaps the exact 2 MiB!
    mgr.free_persistent(s1, 1).unwrap();
    assert_eq!(mgr.trim_fast().unwrap(), 0);
    assert_eq!(backend.allocated_bytes(), 2 * MIB);

    mgr.free_persistent(s2, 1).unwrap();
    let freed_small = mgr.trim_fast().unwrap();
    assert_eq!(freed_small, 2 * MIB);
    assert_eq!(backend.allocated_bytes(), 0);
    assert_eq!(backend.physical_handle_count(), 0);
}

#[test]
fn belady_loop_plan_evicts_outside_lru_then_furthest_cyclic_distance() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend, 0);

    let make_region = |tag: u8| {
        let src = Arc::new(MockWeightSource::new(tag));
        mgr.weight_region(2 * MIB, src, None, None).unwrap()
    };

    let outside_old = make_region(10);
    let outside_new = make_region(11);
    let b0 = make_region(0);
    let b1 = make_region(1);
    let b2 = make_region(2);
    let b3 = make_region(3);

    // Touch outside_old, then outside_new, then loop blocks b0..b3.
    #[allow(unsafe_code)]
    {
        drop(unsafe { outside_old.use_on(1) }.unwrap());
        drop(unsafe { outside_new.use_on(1) }.unwrap());
        drop(unsafe { b0.use_on(1) }.unwrap());
        drop(unsafe { b1.use_on(1) }.unwrap());
        drop(unsafe { b2.use_on(1) }.unwrap());
        drop(unsafe { b3.use_on(1) }.unwrap());
    }

    // Activate cyclic LoopPlan [b0, b1, b2, b3] and touch b0 so cursor = 0.
    // Cyclic distances from cursor=0: b1 -> 1, b2 -> 2, b3 -> 3, b0 -> 4 (furthest!).
    let plan = LoopPlan::new_on_manager(
        Arc::clone(&mgr),
        vec![(
            "denoise".into(),
            vec![b0.clone(), b1.clone(), b2.clone(), b3.clone()],
        )],
    )
    .unwrap();
    plan.activate("denoise").unwrap();
    #[allow(unsafe_code)]
    {
        drop(unsafe { b0.use_on(1) }.unwrap());
    }

    // Reclaim 2 MiB -> MUST evict `outside_old` (outside plan, oldest LRU).
    let r1 = mgr.reclaim(2 * MIB).unwrap();
    assert_eq!(r1.evicted_regions, 1);
    assert_eq!(outside_old.state(), RegionState::Unmapped);
    assert_eq!(outside_new.state(), RegionState::Mapped);

    // Reclaim 2 MiB -> MUST evict `outside_new` (remaining outside-plan region).
    let r2 = mgr.reclaim(2 * MIB).unwrap();
    assert_eq!(r2.evicted_regions, 1);
    assert_eq!(outside_new.state(), RegionState::Unmapped);

    // Reclaim 2 MiB -> inside plan from cursor=0: furthest next-use is b0 (dist=4)!
    let r3 = mgr.reclaim(2 * MIB).unwrap();
    assert_eq!(r3.evicted_regions, 1);
    assert_eq!(b0.state(), RegionState::Unmapped);
    assert_eq!(b1.state(), RegionState::Mapped);
    assert_eq!(b2.state(), RegionState::Mapped);
    assert_eq!(b3.state(), RegionState::Mapped);

    // Reclaim 2 MiB -> next furthest from cursor=0 is b3 (dist=3), keeping b1 (dist=1) & b2 (dist=2)!
    let r4 = mgr.reclaim(2 * MIB).unwrap();
    assert_eq!(r4.evicted_regions, 1);
    assert_eq!(b3.state(), RegionState::Unmapped);
    assert_eq!(b1.state(), RegionState::Mapped);
    assert_eq!(b2.state(), RegionState::Mapped);
}

#[test]
fn sha256_weight_dedup_shares_physical_2mib_slabs_zero_extra_vram() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    let sha: ChunkSha256 = [0x42; 32];

    let src_a = Arc::new(MockWeightSource::new(0x42));
    let src_b = Arc::new(MockWeightSource::new(0x42));
    let reg_a = mgr
        .weight_region(4 * MIB, src_a.clone(), Some("model-a"), Some(sha))
        .unwrap();
    let reg_b = mgr
        .weight_region(4 * MIB, src_b.clone(), Some("model-b"), Some(sha))
        .unwrap();

    #[allow(unsafe_code)]
    let pin_a = unsafe { reg_a.use_on(1) }.unwrap();
    assert_eq!(backend.allocated_bytes(), 4 * MIB);
    assert_eq!(src_a.fill_count.load(Ordering::Relaxed), 1);

    // Second region with same SHA aliases the exact same 2x 2 MiB slabs -> 0 extra bytes, 0 fills!
    #[allow(unsafe_code)]
    let pin_b = unsafe { reg_b.use_on(1) }.unwrap();
    assert_ne!(reg_a.ptr(), reg_b.ptr());
    assert_eq!(backend.allocated_bytes(), 4 * MIB);
    assert_eq!(src_b.fill_count.load(Ordering::Relaxed), 0);
    assert_eq!(mgr.chunk_slab_stats().dedup_hits, 2);

    drop(pin_a);
    drop(pin_b);
}

#[test]
fn select_regime_thresholds_and_6gib_vram_cap() {
    // 1. Measured usable VRAM formula: NVML_free_at_open - ctx_overhead - 384 MiB, respecting 6 GiB cap.
    let usable_6g = measured_usable_vram_bytes(
        24 * GIB,
        300 * MIB,
        DEFAULT_PHYSICAL_RESERVE_BYTES,
        Some(6 * GIB),
    );
    assert_eq!(
        usable_6g,
        6 * GIB - 300 * MIB - DEFAULT_PHYSICAL_RESERVE_BYTES
    );

    // 2. Test all 4 regimes on a 12 GiB model (400 MiB/block, 1 GiB pinned, 1.5 GiB peak act, 256 MiB tiled act):
    let base = RegimeInput {
        usable_vram_bytes: 0,
        total_weight_bytes: 12 * GIB,
        pinned_weight_bytes: 1 * GIB,
        max_block_bytes: 400 * MIB,
        peak_activation_bytes: 1536 * MIB,
        tiled_activation_bytes: 256 * MIB,
    };

    // 24 GiB card -> FullResident
    let d_full = select_regime(RegimeInput {
        usable_vram_bytes: 20 * GIB,
        ..base
    });
    assert_eq!(d_full.regime, ExecutionRegime::FullResident);
    assert!(d_full.fits);

    // 6 GiB cap (~5.3 GiB usable) -> DoubleBuffered (1 GiB + 800 MiB + 1.5 GiB = 3.3 GiB <= 5.3 GiB)
    let d_double = select_regime(RegimeInput {
        usable_vram_bytes: usable_6g,
        ..base
    });
    assert_eq!(d_double.regime, ExecutionRegime::DoubleBuffered);
    assert!(d_double.fits);

    // Tight 3.0 GiB usable -> SingleBlock (1 GiB + 400 MiB + 1.5 GiB = 2.9 GiB <= 3.0 GiB)
    let d_single = select_regime(RegimeInput {
        usable_vram_bytes: 3 * GIB,
        ..base
    });
    assert_eq!(d_single.regime, ExecutionRegime::SingleBlock);
    assert!(d_single.fits);

    // Ultra-tight 2.0 GiB usable -> TiledFallback (1 GiB + 400 MiB + 256 MiB = 1.65 GiB <= 2.0 GiB)
    let d_tiled = select_regime(RegimeInput {
        usable_vram_bytes: 2 * GIB,
        ..base
    });
    assert_eq!(d_tiled.regime, ExecutionRegime::TiledFallback);
    assert!(d_tiled.fits);

    // Physically impossible 1.0 GiB usable -> TiledFallback with fits == false
    let d_impossible = select_regime(RegimeInput {
        usable_vram_bytes: 1 * GIB,
        ..base
    });
    assert_eq!(d_impossible.regime, ExecutionRegime::TiledFallback);
    assert!(!d_impossible.fits);
}

#[test]
fn pinned_host_cache_bounds_and_lru_eviction() {
    // 64 GiB host -> min(70% * 64 = 44.8 GiB, 64 - 8 = 56 GiB) = 44.8 GiB
    assert_eq!(
        compute_host_cache_limit_bytes(Some(64 * GIB as u64), None),
        ((64u128 * GIB as u128 * 70) / 100) as usize
    );
    // 16 GiB host (< 32 GiB -> 4 GiB OS floor) -> min(11.2 GiB, 12 GiB) = 11.2 GiB
    assert_eq!(
        compute_host_cache_limit_bytes(Some(16 * GIB as u64), None),
        ((16u128 * GIB as u128 * 70) / 100) as usize
    );
    // 8 GiB host (< 32 GiB -> 4 GiB OS floor) -> min(5.6 GiB, 4 GiB) = 4 GiB
    assert_eq!(
        compute_host_cache_limit_bytes(Some(8 * GIB as u64), None),
        4 * GIB
    );

    let cache = PinnedHostCache::<Arc<Vec<u8>>>::with_limit(8 * MIB);
    let k1 = [1u8; 32];
    let k2 = [2u8; 32];
    let k3 = [3u8; 32];

    assert!(cache.insert_admitted(k1, "model-a", Arc::new(vec![1u8; 4 * MIB]), i64::MAX, &[]));
    assert!(cache.insert_admitted(k2, "model-b", Arc::new(vec![2u8; 4 * MIB]), i64::MAX, &[]));
    // Touch k1 so k2 becomes LRU.
    assert!(cache.get(&k1).is_some());
    // Insert k3 (4 MiB) -> must evict k2 (LRU) while keeping k1!
    assert!(cache.insert_admitted(k3, "model-c", Arc::new(vec![3u8; 4 * MIB]), i64::MAX, &[]));
    assert!(cache.get(&k1).is_some());
    assert!(cache.get(&k2).is_none());
    assert!(cache.get(&k3).is_some());
    assert_eq!(cache.stats().cached_bytes, 8 * MIB);
    assert_eq!(cache.stats().evictions, 1);
}

// ---------------------------------------------------------------------------
// Regression tests for var-044, var-045, var-046, and UUID identity (#1-#3, #9-#11)
// ---------------------------------------------------------------------------

#[test]
fn bug1_scratch_ensure_mapped_never_reclaims_own_live_prefix_on_pressure() {
    // Exact Codex repro (`var-044`):
    // 4 MiB total VRAM; Arena maps 2 MiB live prefix, idle weight region fills remaining 2 MiB
    // (0 free slabs). Growing Arena to 4 MiB without holding an external ScratchUseGuard MUST:
    //   1) NEVER unmap Arena's existing 2 MiB prefix (`unmap_count(base_va) == 0`),
    //   2) Reclaim the idle weight region instead, and
    //   3) Finish with `mapped_bytes() == 4 MiB`.
    let backend = Arc::new(MockBackend::new(0, 4 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    mgr.set_vram_cap(Some(4 * MIB));

    let arena = mgr.scratch_arena(16 * MIB).unwrap();
    assert!(arena.ensure_mapped(2 * MIB).unwrap());
    let prefix_va = arena.base_va();
    assert_eq!(arena.mapped_bytes(), 2 * MIB);
    assert!(backend.is_mapped(prefix_va));

    let donor_src = Arc::new(MockWeightSource::new(0x55));
    let donor_reg = mgr.weight_region(2 * MIB, donor_src, None, None).unwrap();
    #[allow(unsafe_code)]
    let donor_pin = unsafe { donor_reg.use_on(1) }.unwrap();
    drop(donor_pin);
    assert_eq!(donor_reg.state(), RegionState::Mapped);
    assert_eq!(backend.allocated_bytes(), 4 * MIB);

    // Grow Arena from 2 MiB -> 4 MiB under 0 free slabs!
    assert!(arena.ensure_mapped(4 * MIB).unwrap());
    assert_eq!(
        backend.unmap_count(prefix_va),
        0,
        "live 2 MiB scratch prefix MUST NEVER be unmapped during ensure_mapped() reclaim"
    );
    assert_eq!(arena.mapped_bytes(), 4 * MIB);
    assert!(backend.is_mapped(prefix_va));
    assert!(backend.is_mapped(prefix_va + (2 * MIB) as u64));
    assert_eq!(donor_reg.state(), RegionState::Unmapped);

    // Part 2: 0 free slabs AND nothing else reclaimable (2 MiB live scratch + 2 MiB PINNED weight).
    // Growing scratch to 4 MiB MUST return Err(OOM) while leaving the existing 2 MiB untouched!
    assert_eq!(arena.trim_tail(2 * MIB).unwrap(), 2 * MIB);
    #[allow(unsafe_code)]
    let pinned_blocker = unsafe { donor_reg.use_on(1) }.unwrap();
    assert_eq!(arena.mapped_bytes(), 2 * MIB);
    let pre_unmaps = backend.unmap_count(prefix_va);

    let err = arena
        .ensure_mapped(4 * MIB)
        .expect_err("must fail with OOM when nothing else is reclaimable");
    assert!(err.is_oom(), "expected OOM error, got: {err:?}");
    assert_eq!(arena.mapped_bytes(), 2 * MIB);
    assert_eq!(
        backend.unmap_count(prefix_va),
        pre_unmaps,
        "OOM growth failure MUST preserve existing live 2 MiB scratch prefix"
    );
    assert_eq!(mgr.pending_reserved_bytes(), 0);
    drop(pinned_blocker);
}

#[test]
fn bug2_warm_cache_hook_and_recursive_reclaim_guard_zero_deadlock() {
    use std::collections::HashMap;

    // 1. Reproduce Strassen's pattern: owner holds `Arc<ScratchArena>` inside a `Mutex<HashMap>`,
    //    clones the `Arc` and DROPS the lock before calling `ensure_mapped()`. When OOM triggers
    //    Rung 2 `WarmCache`, the hook locks the same `HashMap`, inspects `mapped_bytes()`, and
    //    even attempts `unmap_physical()` -> ZERO deadlock AND `unmap_physical()` fails with
    //    `Error::Busy` because `ensure_mapped()` holds an active `ScratchUseGuard`!
    let backend = Arc::new(MockBackend::new(0, 4 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    mgr.set_vram_cap(Some(4 * MIB));

    let slabs: Arc<Mutex<HashMap<u64, Arc<ScratchArena>>>> = Arc::new(Mutex::new(HashMap::new()));
    let arena = Arc::new(mgr.scratch_arena(16 * MIB).unwrap());
    assert!(arena.ensure_mapped(2 * MIB).unwrap());
    slabs.lock().unwrap().insert(1, Arc::clone(&arena));

    // Fill remaining 2 MiB with a pinned weight so Rung 1 frees nothing and Rung 2 WarmCache runs!
    let blocker = mgr
        .weight_region(2 * MIB, Arc::new(MockWeightSource::new(0x77)), None, None)
        .unwrap();
    #[allow(unsafe_code)]
    let _blocker_pin = unsafe { blocker.use_on(1) }.unwrap();

    let slabs_for_hook = Arc::clone(&slabs);
    let mgr_for_hook = Arc::clone(&mgr);
    let hook_ran = Arc::new(AtomicBool::new(false));
    let hook_ran_c = Arc::clone(&hook_ran);
    let unmap_was_busy = Arc::new(AtomicBool::new(false));
    let unmap_was_busy_c = Arc::clone(&unmap_was_busy);
    let recursive_alloc_rejected = Arc::new(AtomicBool::new(false));
    let recursive_alloc_rejected_c = Arc::clone(&recursive_alloc_rejected);

    let _hook_guard = mgr.register_hook(Arc::new(FnReclaimHook::new(
        "test_warm_cache_callback",
        HookPriority::WarmCache,
        move |_| {
            hook_ran_c.store(true, Ordering::Release);
            // Re-locking owner's slab map MUST NOT deadlock!
            let snap: Vec<Arc<ScratchArena>> =
                slabs_for_hook.lock().unwrap().values().cloned().collect();
            for s in snap {
                let _ = s.mapped_bytes();
                if matches!(s.unmap_physical(), Err(Error::Busy)) {
                    unmap_was_busy_c.store(true, Ordering::Release);
                }
            }
            // Recursively entering allocation or reclaim from inside a ReclaimHook MUST fail
            // loudly and immediately rather than deadlocking or recursing infinitely!
            if matches!(
                mgr_for_hook.alloc_persistent(2 * MIB, 1),
                Err(Error::Invalid(_))
            ) && matches!(mgr_for_hook.reclaim(2 * MIB), Err(Error::Invalid(_)))
            {
                recursive_alloc_rejected_c.store(true, Ordering::Release);
            }
            0
        },
    )));

    // Clone Arc and drop `slabs` Mutex BEFORE calling `ensure_mapped`!
    let cloned = Arc::clone(slabs.lock().unwrap().get(&1).unwrap());
    let err = cloned
        .ensure_mapped(4 * MIB)
        .expect_err("expected OOM with pinned blocker");
    assert!(err.is_oom());
    assert!(hook_ran.load(Ordering::Acquire), "WarmCache hook must have run");
    assert!(
        unmap_was_busy.load(Ordering::Acquire),
        "in-flight ensure_mapped arena MUST refuse unmap_physical() with Error::Busy"
    );
    assert!(
        recursive_alloc_rejected.load(Ordering::Acquire),
        "recursive allocation/reclaim inside ReclaimHook MUST fail loudly with Error::Invalid"
    );
    assert_eq!(cloned.mapped_bytes(), 2 * MIB);

    // 2. Verify `OwnerHandle::protect_reclaim()` excludes owner A's hook while still running owner B's.
    let owner_a = mgr.register_owner("owner_a");
    let owner_b = mgr.register_owner("owner_b");
    let a_calls = Arc::new(AtomicUsize::new(0));
    let b_calls = Arc::new(AtomicUsize::new(0));
    let a_c = Arc::clone(&a_calls);
    let b_c = Arc::clone(&b_calls);
    let _ga = mgr.register_hook(Arc::new(
        FnReclaimHook::new("owner_a_hook", HookPriority::WarmCache, move |_| {
            a_c.fetch_add(1, Ordering::Relaxed);
            0
        })
        .with_owner_id(owner_a.id()),
    ));
    let _gb = mgr.register_hook(Arc::new(
        FnReclaimHook::new("owner_b_hook", HookPriority::WarmCache, move |_| {
            b_c.fetch_add(1, Ordering::Relaxed);
            0
        })
        .with_owner_id(owner_b.id()),
    ));
    {
        let _keep_in_use = cloned.acquire_use();
        let _protect = owner_a.protect_reclaim();
        let _ = mgr.reclaim(2 * MIB).unwrap();
    }
    assert_eq!(
        a_calls.load(Ordering::Relaxed),
        0,
        "protected owner_a hook must be skipped"
    );
    assert_eq!(
        b_calls.load(Ordering::Relaxed),
        1,
        "unprotected sibling owner_b hook must still run"
    );
}

struct TrackingFillResource {
    retired: Arc<AtomicBool>,
}

#[allow(unsafe_code)]
unsafe impl FillResource for TrackingFillResource {
    fn retire(&mut self) -> Result<FillRetirement> {
        self.retired.store(true, Ordering::Release);
        Ok(FillRetirement::Complete)
    }
}

struct AsyncMockWeightSource {
    copy_stream: u64,
    fill_count: AtomicUsize,
    retired: Arc<AtomicBool>,
}

impl AsyncMockWeightSource {
    fn new(copy_stream: u64, retired: Arc<AtomicBool>) -> Self {
        Self {
            copy_stream,
            fill_count: AtomicUsize::new(0),
            retired,
        }
    }
}

#[allow(unsafe_code)]
impl Source for AsyncMockWeightSource {
    fn fill(&self, fill: Fill, consumer: Option<u64>) -> Result<Option<Pin>> {
        self.fill_count.fetch_add(1, Ordering::Relaxed);
        let res = Box::new(TrackingFillResource {
            retired: Arc::clone(&self.retired),
        });
        let owners = unsafe { FillOwners::new(vec![self.copy_stream], vec![res]) };
        let mut session = unsafe { fill.into_async(owners) };
        let _dest = session.begin()?;
        match consumer {
            Some(c_stream) => Ok(Some(unsafe { session.publish_to(c_stream) }?)),
            None => {
                let _ = unsafe { session.publish() }?;
                Ok(None)
            }
        }
    }
}

#[test]
fn bug3_async_weight_dedup_orders_peer_stream_behind_incomplete_producer_event() {
    // Exact Codex repro (`var-045`):
    // Region A starts an async H2D fill on copy_stream=10 and publishes to stream_a=100 while
    // the producer CUevent stays INCOMPLETE. Region B pins the exact same `ChunkSha256` on
    // stream_b=200 and MUST wait on Region A's exact producer event before returning a Pin!
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    backend.set_events_start_pending(true);
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    let sha: ChunkSha256 = [0x99; 32];

    let retired_a = Arc::new(AtomicBool::new(false));
    let src_a = Arc::new(AsyncMockWeightSource::new(10, Arc::clone(&retired_a)));
    let src_b = Arc::new(AsyncMockWeightSource::new(20, Arc::new(AtomicBool::new(false))));
    let src_c = Arc::new(AsyncMockWeightSource::new(30, Arc::new(AtomicBool::new(false))));

    let reg_a = mgr
        .weight_region(2 * MIB, src_a.clone(), Some("reg-a"), Some(sha))
        .unwrap();
    let reg_b = mgr
        .weight_region(2 * MIB, src_b.clone(), Some("reg-b"), Some(sha))
        .unwrap();
    let reg_c = mgr
        .weight_region(2 * MIB, src_c.clone(), Some("reg-c"), Some(sha))
        .unwrap();

    // 1. Region A fills asynchronously on stream 100 -> producer event `ev_a` stays PENDING.
    #[allow(unsafe_code)]
    let pin_a = unsafe { reg_a.use_on(100) }.unwrap();
    assert_eq!(src_a.fill_count.load(Ordering::Relaxed), 1);
    let waits_after_a = backend.stream_wait_events();
    assert_eq!(waits_after_a.len(), 1);
    assert_eq!(waits_after_a[0].0, 100);
    let prod_ev_a = waits_after_a[0].1;
    assert!(!retired_a.load(Ordering::Acquire));

    // 2. Region B deduplicates against `sha` on independent stream 200 while `prod_ev_a` is STILL PENDING!
    #[allow(unsafe_code)]
    let pin_b = unsafe { reg_b.use_on(200) }.unwrap();
    assert_eq!(
        src_b.fill_count.load(Ordering::Relaxed),
        0,
        "Region B must deduplicate against Region A's physical slab with 0 extra H2D"
    );
    assert_eq!(backend.allocated_bytes(), 2 * MIB);
    let waits_after_b = backend.stream_wait_events();
    assert!(
        waits_after_b.contains(&(200, prod_ev_a)),
        "Region B stream 200 MUST wait on Region A's incomplete producer event {prod_ev_a}, observed: {waits_after_b:?}"
    );
    // While `prod_ev_a` is incomplete, `try_pin()` (which has no consumer stream) must NOT expose
    // the unfinished transfer, and `FillResource` must stay alive!
    assert!(reg_b.try_pin().unwrap().is_none());
    assert!(!retired_a.load(Ordering::Acquire));

    // 3. Re-using Region B on a third stream 300 while still incomplete ALSO waits on `prod_ev_a`!
    #[allow(unsafe_code)]
    let pin_b2 = unsafe { reg_b.use_on(300) }.unwrap();
    assert!(backend.stream_wait_events().contains(&(300, prod_ev_a)));
    drop(pin_b2);

    // 4. Mark `prod_ev_a` complete -> Rung 1 retires FillResource AND Region C clears slab fence!
    backend.set_event_complete(prod_ev_a, true);
    let _ = mgr.trim_fast().unwrap();
    assert!(
        retired_a.load(Ordering::Acquire),
        "FillResource must retire once producer event completes"
    );
    let waits_before_c = backend.stream_wait_events().len();
    #[allow(unsafe_code)]
    let pin_c = unsafe { reg_c.use_on(400) }.unwrap();
    assert_eq!(src_c.fill_count.load(Ordering::Relaxed), 0);
    assert_eq!(
        backend.stream_wait_events().len(),
        waits_before_c,
        "completed fence should clear so subsequent dedup hits incur zero extra stream waits"
    );

    drop(pin_a);
    drop(pin_b);
    drop(pin_c);
}

#[test]
fn bug3_mixed_hit_miss_multislab_never_overwrites_shared_page() {
    // Regression for `var-045`: a 2-slab (4 MiB) region whose slab 0 hits `AlreadyReady`
    // in `ChunkSlabPool` while slab 1 is a miss (`Claimed`) MUST NOT hand the already-shared
    // slab 0 physical handle to `source.fill(...)` (which writes the full contiguous VA range).
    let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    let base_sha: ChunkSha256 = [0x5A; 32];

    // Region A (4 MiB = 2 slabs) populates both slab 0 and slab 1.
    let reg_a = mgr
        .weight_region(
            4 * MIB,
            Arc::new(MockWeightSource::new(1)),
            Some("a"),
            Some(base_sha),
        )
        .unwrap();
    #[allow(unsafe_code)]
    let pin_a = unsafe { reg_a.use_on(1) }.unwrap();
    assert_eq!(backend.allocated_bytes(), 4 * MIB);

    // Hold ONLY slab 0 alive in `ChunkSlabPool` via an extra reference, then evict Region A so
    // slab 1 disappears from the pool while slab 0 stays `AlreadyReady` & live!
    let slab0_sha = {
        let mut out = base_sha;
        let idx_bytes = 0u64.to_le_bytes();
        let tot_bytes = 2u64.to_le_bytes();
        for i in 0..8 {
            out[i] ^= idx_bytes[i].wrapping_mul(0x9e).wrapping_add(i as u8);
            out[8 + i] ^= tot_bytes[i].wrapping_mul(0x37).wrapping_add(0x5a);
            out[16 + i] = out[16 + i].wrapping_add(idx_bytes[i] ^ 0xa5);
            out[24 + i] = out[24 + i].wrapping_add(tot_bytes[i] ^ 0x3c);
        }
        out
    };
    let held_slab0 = mgr
        .chunk_slab_pool()
        .peek(&slab0_sha, 2 * MIB)
        .expect("slab 0 must be in ChunkSlabPool");
    let shared_handle0 = held_slab0.handle();

    drop(pin_a);
    assert_eq!(mgr.reclaim_regions(&[reg_a.id()], true).unwrap(), 2 * MIB);
    assert_eq!(backend.allocated_bytes(), 2 * MIB);

    // Now Region B (4 MiB, same `base_sha`) hits `AlreadyReady` on slab 0 and misses on slab 1!
    let src_b = Arc::new(MockWeightSource::new(2));
    let reg_b = mgr
        .weight_region(4 * MIB, src_b.clone(), Some("b"), Some(base_sha))
        .unwrap();
    #[allow(unsafe_code)]
    let pin_b = unsafe { reg_b.use_on(1) }.unwrap();
    assert_eq!(src_b.fill_count.load(Ordering::Relaxed), 1);
    // Region B replaced slab 0 with a private slab so `source.fill` did NOT overwrite `held_slab0`!
    assert_eq!(
        Arc::strong_count(&held_slab0),
        1,
        "mixed hit/miss fill MUST NOT retain/overwrite the already-shared slab 0"
    );
    assert_eq!(backend.allocated_bytes(), 6 * MIB); // held_slab0 (2 MiB) + reg_b private (4 MiB)
    assert_eq!(held_slab0.handle(), shared_handle0);

    drop(pin_b);
    drop(reg_b);
    drop(held_slab0);
    assert_eq!(backend.allocated_bytes(), 0);
    assert_eq!(mgr.stats().weight_resident_bytes, 0);
}

#[test]
fn bug9_atomic_reservation_cap_scratch_rollback_and_dedup_race() {
    use std::sync::Barrier;

    // (a) 4 MiB persistent alloc with only 2 MiB cap room MUST fail cleanly with 0 leaked accounting.
    {
        let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        mgr.set_vram_cap(Some(4 * MIB));

        let p1 = mgr.alloc_persistent(2 * MIB, 1).unwrap();
        assert_eq!(mgr.tracked_resident_bytes(), 2 * MIB);
        assert_eq!(backend.allocated_bytes(), 2 * MIB);

        let err = mgr
            .alloc_persistent(4 * MIB, 1)
            .expect_err("4 MiB alloc with only 2 MiB cap room MUST fail");
        assert!(matches!(err, Error::Exhausted { .. }), "got {err:?}");
        assert_eq!(mgr.tracked_resident_bytes(), 2 * MIB);
        assert_eq!(mgr.pending_reserved_bytes(), 0);
        assert_eq!(backend.allocated_bytes(), 2 * MIB);

        mgr.free_persistent(p1, 1).unwrap();
        assert_eq!(mgr.trim_fast().unwrap(), 2 * MIB);
        assert_eq!(mgr.tracked_resident_bytes(), 0);
    }

    // (b) Mid-growth ScratchArena failure (slab 1 maps, slab 2 fails map) rolls back slab 1 cleanly
    //     while preserving pre-existing 2 MiB prefix and exact accounting!
    {
        let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let arena = mgr.scratch_arena(16 * MIB).unwrap();
        assert!(arena.ensure_mapped(2 * MIB).unwrap());
        let prefix_va = arena.base_va();
        assert_eq!(mgr.stats().scratch_mapped_bytes, 2 * MIB);

        // Grow 2 MiB -> 6 MiB (2 new slabs). Fail on the 2nd `map()` call!
        backend.set_fail_map_on_call(Some(2));
        let err = arena
            .ensure_mapped(6 * MIB)
            .expect_err("2nd slab map failure must propagate");
        assert!(matches!(err, Error::Cuda { .. }), "got {err:?}");
        assert_eq!(arena.mapped_bytes(), 2 * MIB);
        assert_eq!(arena.high_water_mapped_bytes(), 2 * MIB);
        assert_eq!(backend.unmap_count(prefix_va), 0);
        assert_eq!(mgr.stats().scratch_mapped_bytes, 2 * MIB);
        assert_eq!(mgr.pending_reserved_bytes(), 0);
        assert_eq!(backend.allocated_bytes(), 2 * MIB);
    }

    // (c) Concurrent SHA-256 dedup race: 2 threads simultaneously enter `create_physical` for the
    //     exact same `ChunkSha256`. Loser releases its own redundant slab WITHOUT underflowing
    //     `weight_resident_bytes`!
    {
        let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
        let barrier = Arc::new(Barrier::new(2));
        let barrier_cb = Arc::clone(&barrier);
        let hit_count = Arc::new(AtomicUsize::new(0));
        let hit_cb = Arc::clone(&hit_count);
        backend.set_on_create_physical(Some(Arc::new(move || {
            // Synchronize exactly the first 2 concurrent creators so BOTH race into `ChunkSlabPool`.
            if hit_cb.fetch_add(1, Ordering::AcqRel) < 2 {
                barrier_cb.wait();
            }
        })));

        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let sha: ChunkSha256 = [0xCC; 32];
        let reg1 = mgr
            .weight_region(2 * MIB, Arc::new(MockWeightSource::new(1)), None, Some(sha))
            .unwrap();
        let reg2 = mgr
            .weight_region(2 * MIB, Arc::new(MockWeightSource::new(2)), None, Some(sha))
            .unwrap();

        let r1 = Arc::clone(&reg1);
        let r2 = Arc::clone(&reg2);
        let t1 = std::thread::spawn(move || {
            #[allow(unsafe_code)]
            unsafe { r1.use_on(1) }.unwrap()
        });
        let t2 = std::thread::spawn(move || {
            #[allow(unsafe_code)]
            unsafe { r2.use_on(2) }.unwrap()
        });
        let p1 = t1.join().unwrap();
        let p2 = t2.join().unwrap();

        assert!(!mgr.is_poisoned(), "dedup race must NOT underflow or poison");
        assert_eq!(mgr.stats().weight_resident_bytes, 2 * MIB);
        assert_eq!(mgr.pending_reserved_bytes(), 0);
        assert_eq!(backend.allocated_bytes(), 2 * MIB);
        assert_eq!(mgr.chunk_slab_stats().unique_slabs, 1);

        drop(p1);
        drop(p2);
        drop(reg1);
        drop(reg2);
        assert!(!mgr.is_poisoned());
        assert_eq!(mgr.stats().weight_resident_bytes, 0);
        assert_eq!(backend.allocated_bytes(), 0);
    }
}

#[test]
fn bug10_fence_errors_quarantine_slabs_propagate_error_and_poison_manager() {
    // (a) `record_event` error during `free_persistent`: quarantines slot (never recycled!),
    //     propagates original CUDA error, and marks manager poisoned.
    {
        let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let p = mgr.alloc_persistent(2 * MIB, 1).unwrap();
        assert_eq!(backend.allocated_bytes(), 2 * MIB);

        backend.set_fail_next_record_event(Some(Error::Cuda {
            operation: "cuEventRecord",
            code: 700,
        }));
        let err = mgr
            .free_persistent(p, 1)
            .expect_err("record_event failure must propagate");
        assert!(matches!(err, Error::Cuda { code: 700, .. }));
        assert!(mgr.is_poisoned());
        assert_eq!(mgr.persistent_stats().quarantined_count, 1);
        assert_eq!(mgr.persistent_stats().quarantined_bytes, 2 * MIB);
        assert_eq!(backend.allocated_bytes(), 2 * MIB);
        assert!(matches!(
            mgr.alloc_persistent(4096, 1),
            Err(Error::Poisoned(_))
        ));
    }

    // (b) `query_event` error during `trim_fast`: quarantines pending slab (never unmapped!),
    //     propagates original CUDA error, and marks manager poisoned.
    {
        let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
        backend.set_events_start_pending(true);
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let p = mgr.alloc_persistent(2 * MIB, 1).unwrap();
        mgr.free_persistent(p, 1).unwrap();

        backend.set_fail_next_query_event(Some(Error::DeviceFault {
            operation: "cuEventQuery",
            code: 719,
        }));
        let err = mgr
            .trim_fast()
            .expect_err("query_event failure must propagate");
        assert!(matches!(err, Error::DeviceFault { code: 719, .. }));
        assert!(mgr.is_poisoned());
        assert_eq!(mgr.persistent_stats().quarantined_count, 1);
        assert_eq!(mgr.persistent_stats().quarantined_bytes, 2 * MIB);
        assert_eq!(backend.allocated_bytes(), 2 * MIB);
    }

    // (c) `sync_event` error during Rung 2 `reclaim()`: quarantines pending slab (never unmapped!),
    //     propagates original CUDA error, and marks manager poisoned.
    {
        let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
        backend.set_events_start_pending(true);
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let p = mgr.alloc_persistent(2 * MIB, 1).unwrap();
        mgr.free_persistent(p, 1).unwrap();

        backend.set_fail_next_sync_event(Some(Error::DeviceFault {
            operation: "cuEventSynchronize",
            code: 700,
        }));
        let err = mgr
            .reclaim(2 * MIB)
            .expect_err("sync_event failure must propagate");
        assert!(matches!(err, Error::DeviceFault { code: 700, .. }));
        assert!(mgr.is_poisoned());
        assert_eq!(mgr.persistent_stats().quarantined_count, 1);
        assert_eq!(mgr.persistent_stats().quarantined_bytes, 2 * MIB);
        assert_eq!(backend.allocated_bytes(), 2 * MIB);
    }

    // (d) `record_event` error inside `FillSession::publish_to`: shared slab is NOT marked ready,
    //     FillResource is NOT retired prematurely, error propagates, and manager is poisoned!
    {
        let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let sha: ChunkSha256 = [0xEE; 32];
        let retired = Arc::new(AtomicBool::new(false));
        let src = Arc::new(AsyncMockWeightSource::new(10, Arc::clone(&retired)));
        let reg = mgr
            .weight_region(2 * MIB, src, Some("async-fail"), Some(sha))
            .unwrap();

        backend.set_fail_next_record_event(Some(Error::Cuda {
            operation: "cuEventRecord",
            code: 719,
        }));
        #[allow(unsafe_code)]
        let err = match unsafe { reg.use_on(100) } {
            Ok(_) => panic!("publish record_event error must propagate"),
            Err(e) => e,
        };
        assert!(matches!(err, Error::Cuda { code: 719, .. }));
        assert!(mgr.is_poisoned());
        assert!(
            !retired.load(Ordering::Acquire),
            "host staging FillResource must NOT retire on failed producer fence"
        );
        // Shared slab MUST NOT be marked Ready!
        if let Some(slab) = mgr.chunk_slab_pool().peek(&sha, 2 * MIB) {
            assert!(
                !slab.is_ready(),
                "shared slab MUST NOT be marked Ready after failed publish_to fence"
            );
        }
    }
}

#[test]
fn bug11_cuda_uuid_formatting_and_visible_devices_remapping() {
    let bytes: [u8; 16] = [
        0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88,
    ];
    assert_eq!(
        format_cuda_uuid(bytes),
        "GPU-12345678-9abc-def0-1122-334455667788"
    );

    // Unset / empty CUDA_VISIBLE_DEVICES -> identity mapping.
    assert_eq!(
        resolve_visible_device_selector(0, None),
        NvmlDeviceSelector::Index(0)
    );
    assert_eq!(
        resolve_visible_device_selector(1, Some("")),
        NvmlDeviceSelector::Index(1)
    );

    // Remapped physical indices: CUDA ordinal 0 -> physical GPU 2, ordinal 1 -> physical GPU 3!
    assert_eq!(
        resolve_visible_device_selector(0, Some("2,3")),
        NvmlDeviceSelector::Index(2)
    );
    assert_eq!(
        resolve_visible_device_selector(1, Some("2,3")),
        NvmlDeviceSelector::Index(3)
    );
    assert_eq!(
        resolve_visible_device_selector(2, Some("2,3")),
        NvmlDeviceSelector::Invalid
    );

    // UUID-based CUDA_VISIBLE_DEVICES -> direct UUID lookup!
    assert_eq!(
        resolve_visible_device_selector(0, Some("GPU-aaaa, GPU-bbbb")),
        NvmlDeviceSelector::Uuid("GPU-aaaa".into())
    );
    assert_eq!(
        resolve_visible_device_selector(1, Some("GPU-aaaa, GPU-bbbb")),
        NvmlDeviceSelector::Uuid("GPU-bbbb".into())
    );

    // Hidden devices / negative ordinal -> Invalid.
    assert_eq!(
        resolve_visible_device_selector(0, Some("NoDevFiles")),
        NvmlDeviceSelector::Invalid
    );
    assert_eq!(
        resolve_visible_device_selector(-1, None),
        NvmlDeviceSelector::Invalid
    );
}
