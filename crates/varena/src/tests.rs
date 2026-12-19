//! Comprehensive CPU-mock unit test suite for `varena::GpuMemoryManager` (`var-043`).
#![allow(unsafe_code)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::backend::SLAB_GRANULARITY;
use crate::backend::mock::MockBackend;
use crate::chunk_slab::ChunkSha256;
use crate::error::{Error, Result};
use crate::hooks::{HookPriority, ReclaimHook};
use crate::host_cache::{PinnedHostCache, compute_host_cache_limit_bytes};
use crate::manager::GpuMemoryManager;
use crate::regime::{
    DEFAULT_PHYSICAL_RESERVE_BYTES, ExecutionRegime, RegimeInput, measured_usable_vram_bytes,
    select_regime,
};
use crate::weights::{Fill, LoopPlan, Pin, RegionState, Source};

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
    let mut arena = mgr.scratch_arena(16 * MIB).unwrap();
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

    let mut arena = mgr.scratch_arena(32 * MIB).unwrap();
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

    let mut arena = mgr.scratch_arena(64 * GIB).unwrap();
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
