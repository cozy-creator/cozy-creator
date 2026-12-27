//! Comprehensive CPU-mock unit test suite for `varena::GpuMemoryManager` (`var-043`).
#![allow(unsafe_code)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::backend::mock::MockBackend;
use crate::backend::{
    NvmlDeviceSelector, SLAB_GRANULARITY, format_cuda_uuid, resolve_visible_device_selector,
};
use crate::chunk_slab::ChunkSha256;
use crate::error::{Error, Result};
use crate::hooks::{FnReclaimHook, HookPriority, ReclaimHook};
use crate::host_cache::{PinnedHostBudget, compute_host_cache_limit_bytes};
use crate::manager::{
    AdaptiveOp, ExternalVramKind, GpuMemoryManager, ReclaimProtect, ReclaimRung, RegionId,
    WorkingScope,
};
use crate::regime::{
    DRIVER_ROOM_BYTES, ExecutionRegime, FALLBACK_PHYSICAL_RESERVE_BYTES, MEASURED_BASELINE_SLACK_BYTES, RegimeInput,
    measured_usable_vram_bytes, select_regime,
};
use crate::scratch::ScratchArena;
use crate::weights::{
    Fill, FillOwners, FillResource, FillRetirement, LoopPlan, Pin, RegionState, Source,
};

const MIB: usize = 1024 * 1024;
const GIB: usize = 1024 * 1024 * 1024;

type CapturedHostStore = Arc<Mutex<HashMap<ChunkSha256, Vec<u8>>>>;

/// Test `Source` that commits synchronously and optionally records `capture_before_evict`
/// into an in-memory host map while asserting `manager.state_is_unlocked()`.
struct MockWeightSource {
    sha: ChunkSha256,
    host_store: Option<CapturedHostStore>,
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
            host_store: None,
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
        host_store: CapturedHostStore,
    ) -> Self {
        Self {
            sha: [id_byte; 32],
            host_store: Some(host_store),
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
        if let Some(ref store) = self.host_store {
            store.lock().unwrap().insert(self.sha, buf);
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

    // 1. Seed a pending-fence 2 MiB PersistentPool allocation so Rung 4 must sync its event off-lock.
    backend.set_events_start_pending(true);
    let p_large = mgr.alloc_persistent(2 * MIB, 1).unwrap();
    mgr.free_persistent(p_large, 1).unwrap();

    // 2. Seed an idle 2 MiB ScratchArena (reclaimed in Rung 3: IdleScratchAndEphemera).
    let arena = mgr.scratch_arena(16 * MIB).unwrap();
    assert!(arena.ensure_mapped(2 * MIB).unwrap());

    // 3. Seed an unpinned 4 MiB WeightRegion with `capture_before_evict` into host RAM
    //    (reclaimed in Rung 2: ColdWeights, BEFORE idle scratch or WarmCache hooks!).
    let host_store: CapturedHostStore = Arc::new(Mutex::new(HashMap::new()));
    let src = Arc::new(MockWeightSource::with_capture(
        0xAB,
        Arc::clone(&mgr),
        Arc::clone(&host_store),
    ));
    let region = mgr
        .weight_region(4 * MIB, src.clone(), Some("baked"), None)
        .unwrap();
    #[allow(unsafe_code)]
    let pin = unsafe { region.use_on(1) }.unwrap();
    region.set_evict_capture_needed(true);
    drop(pin);
    assert_eq!(region.state(), RegionState::Mapped);

    // Ask for more than Rungs 1+2+3+4 combined so ALL 4 rungs execute in strict cost order!
    // Rung 1 (ZeroCost):               2 MiB ZeroCost hook = 2 MiB (zero sync, zero scratch trim)
    // Rung 2 (ColdWeights):            4 MiB WeightRegion (off-lock D2H capture) = 4 MiB
    // Rung 3 (IdleScratchAndEphemera): 2 MiB idle arena + 2 MiB WarmCache hook = 4 MiB
    // Rung 4 (FenceWaitAndRetry):      2 MiB synced PersistentPool + 4 MiB LastResort hook = 6 MiB
    let report = mgr.reclaim(20 * MIB).unwrap();
    assert_eq!(report.rung_reached, 4);
    assert_eq!(report.max_rung(), ReclaimRung::Rung4FenceWaitAndRetry);
    assert_eq!(report.rung1_bytes, 2 * MIB);
    assert_eq!(report.rung2_bytes, 4 * MIB);
    assert_eq!(report.rung3_bytes, 4 * MIB);
    assert_eq!(report.rung4_bytes, 6 * MIB);
    assert_eq!(report.reclaimed_bytes, 16 * MIB);
    assert_eq!(report.evicted_regions, 1);

    // Strict ordering verified: ZeroCost -> (ColdWeights) -> WarmCache -> (FenceWait) -> LastResort.
    assert_eq!(
        *log.lock().unwrap(),
        vec!["rung1_zero_cost", "rung2_warm_cache", "rung4_last_resort"]
    );
    // Built-in cuDeviceGraphMemTrim ZeroCost hook also ran in Rung 1, with ZERO ctx_synchronize!
    assert!(backend.graph_mem_trim_calls() >= 1);
    assert_eq!(backend.ctx_synchronize_calls(), 0);
    // Off-lock event sync and off-lock D2H capture both verified!
    assert!(sync_saw_unlocked.load(Ordering::Acquire));
    assert!(src.capture_saw_unlocked.load(Ordering::Acquire));
    assert_eq!(src.capture_count.load(Ordering::Relaxed), 1);
    assert!(host_store.lock().unwrap().contains_key(&[0xAB; 32]));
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
    const STREAM_A: u64 = 1;

    let arena = mgr.scratch_arena_on_stream(32 * MIB, STREAM_A).unwrap();
    assert!(arena.ensure_mapped(2 * MIB).unwrap());

    let src_mapped = Arc::new(MockWeightSource::new(1));
    let mapped_region = mgr.weight_region(2 * MIB, src_mapped, None, None).unwrap();
    #[allow(unsafe_code)]
    let pin = unsafe { mapped_region.use_on(STREAM_A) }.unwrap();
    drop(pin);

    let src_cold = Arc::new(MockWeightSource::new(2));
    let cold_region = mgr.weight_region(2 * MIB, src_cold, None, None).unwrap();

    // Seed one small slab with a free slot before capture.
    let small1 = mgr.alloc_persistent(4096, STREAM_A).unwrap();
    assert_ne!(small1, 0);

    // Enter CUDA Graph capture on STREAM_A.
    let cap_guard = mgr.enter_capture(STREAM_A).unwrap();
    assert!(mgr.is_stream_capturing(STREAM_A));
    assert!(mgr.is_any_stream_capturing());

    // 1. Global reclaim() / trim_fast() MUST fail closed with CaptureMap.
    assert!(matches!(
        mgr.reclaim(2 * MIB),
        Err(Error::CaptureMap { .. })
    ));
    assert!(matches!(mgr.trim_fast(), Err(Error::CaptureMap { .. })));

    // 2. ScratchArena growth & trim on STREAM_A MUST fail closed with CaptureMap.
    assert!(matches!(
        arena.ensure_mapped(4 * MIB),
        Err(Error::CaptureMap { .. })
    ));
    assert!(matches!(arena.trim_tail(0), Err(Error::CaptureMap { .. })));
    // Already-mapped request succeeds cleanly.
    assert!(arena.ensure_mapped(2 * MIB).unwrap());

    // 3. Unmapped WeightRegion::use_on(STREAM_A) MUST fail closed with CaptureMap; mapped succeeds!
    #[allow(unsafe_code)]
    {
        assert!(matches!(
            unsafe { cold_region.use_on(STREAM_A) },
            Err(Error::CaptureMap { .. })
        ));
        let hit_pin = unsafe { mapped_region.use_on(STREAM_A) }.unwrap();
        drop(hit_pin);
    }

    // 4. PersistentPool on STREAM_A: existing small slab free slot succeeds; new 2 MiB slab fails closed!
    let small2 = mgr.alloc_persistent(4096, STREAM_A).unwrap();
    assert_ne!(small2, 0);
    assert!(matches!(
        mgr.alloc_persistent(4 * MIB, STREAM_A),
        Err(Error::CaptureMap { .. })
    ));

    // Drop capture guard -> normal mapping/reclaim resumes immediately!
    drop(cap_guard);
    assert!(!mgr.is_stream_capturing(STREAM_A));
    assert!(!mgr.is_any_stream_capturing());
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

    // 2. Large allocation (3 MiB) allocates exact 4 MiB (NOT 16 MiB!).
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

    // Second region with same SHA aliases the exact same single contiguous 4 MiB physical VMM
    // handle -> 0 extra bytes, 0 fills, 1 dedup hit (1 contiguous handle instead of 2 x 2 MiB)!
    #[allow(unsafe_code)]
    let pin_b = unsafe { reg_b.use_on(1) }.unwrap();
    assert_ne!(reg_a.ptr(), reg_b.ptr());
    assert_eq!(backend.allocated_bytes(), 4 * MIB);
    assert_eq!(backend.create_physical_calls(), 1);
    assert_eq!(src_b.fill_count.load(Ordering::Relaxed), 0);
    assert_eq!(mgr.chunk_slab_stats().dedup_hits, 1);

    drop(pin_a);
    drop(pin_b);
}

/// Fails if a run is refused for good by a worker that has loaded no library yet, though it would fit once it has.
#[test]
fn what_is_kept_back_for_unloaded_libraries_is_known() {
    let mgr = GpuMemoryManager::with_backend(Arc::new(MockBackend::new(0, 6 * GIB, 0)));
    let (before, may_come) = (mgr.usable_capacity_bytes(), mgr.unmeasured_reserve_bytes());
    assert!(may_come > 0);
    let taken = 14 * MIB;
    mgr.record_baseline_overhead(taken);
    assert_eq!(mgr.usable_capacity_bytes(), before + may_come - taken);
    assert_eq!(mgr.unmeasured_reserve_bytes(), 0);
}

#[test]
fn select_regime_thresholds_and_6gib_vram_cap() {
    // 1. Measured usable VRAM formula: NVML_free_at_open - baseline - slack, respecting 6 GiB cap.
    let usable_6g = measured_usable_vram_bytes(
        24 * GIB,
        300 * MIB,
        MEASURED_BASELINE_SLACK_BYTES,
        Some(6 * GIB),
    );
    assert_eq!(
        usable_6g,
        6 * GIB - 300 * MIB - MEASURED_BASELINE_SLACK_BYTES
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

    // PinnedHostBudget enforces atomic reservation ceiling and credits back on drop.
    let budget = PinnedHostBudget::with_limit(8 * MIB);
    let r1 = budget.try_reserve(4 * MIB).expect("4 MiB fits");
    let r2 = budget.try_reserve(4 * MIB).expect("8 MiB fits");
    assert!(budget.try_reserve(MIB).is_none());
    assert_eq!(budget.used_bytes(), 8 * MIB);
    drop(r1);
    assert_eq!(budget.remaining_bytes(), 4 * MIB);
    let r3 = budget.try_reserve(4 * MIB).expect("freed 4 MiB fits");
    assert_eq!(budget.used_bytes(), 8 * MIB);
    drop((r2, r3));
    assert_eq!(budget.used_bytes(), 0);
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
    // Owner decision (2026-12-21, Smoking Gun #3): each weight region maps ONE contiguous
    // physical VMM handle (`cuMemCreate(rounded_bytes)` + 1 `cuMemMap`) keyed directly by
    // `(base_sha, rounded_bytes)` in `ChunkSlabPool`, making partial slab eviction / mixed
    // hit-miss overwrite structurally impossible while cutting VMM ioctls by 100x-200x.
    let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    let base_sha: ChunkSha256 = [0x5A; 32];

    // Region A (4 MiB = 2 x 2 MiB granularity) allocates ONE single contiguous 4 MiB handle.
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
    assert_eq!(backend.create_physical_calls(), 1);
    assert_eq!(backend.total_map_calls(), 1);

    // Hold the shared 4 MiB physical slab alive in `ChunkSlabPool`, then evict Region A:
    // physical backing stays alive and uncorrupted (`strong_count == 1`).
    let held_slab = mgr
        .chunk_slab_pool()
        .peek(&base_sha, 4 * MIB)
        .expect("contiguous 4 MiB slab must be in ChunkSlabPool");
    let shared_handle = held_slab.handle();

    drop(pin_a);
    assert_eq!(mgr.reclaim_regions(&[reg_a.id()], true).unwrap(), 0);
    assert_eq!(backend.allocated_bytes(), 4 * MIB);
    assert_eq!(backend.total_unmap_calls(), 1);

    // Region B (4 MiB, same `base_sha`) reuses the exact Ready shared handle with 0 fills and
    // 0 overwrite of `held_slab`, mapping in 1 single `map()` call!
    let src_b = Arc::new(MockWeightSource::new(2));
    let reg_b = mgr
        .weight_region(4 * MIB, src_b.clone(), Some("b"), Some(base_sha))
        .unwrap();
    #[allow(unsafe_code)]
    let pin_b = unsafe { reg_b.use_on(1) }.unwrap();
    assert_eq!(
        src_b.fill_count.load(Ordering::Relaxed),
        0,
        "Region B must alias Ready shared slab with 0 fills and 0 overwrite"
    );
    assert_eq!(Arc::strong_count(&held_slab), 2);
    assert_eq!(backend.allocated_bytes(), 4 * MIB);
    assert_eq!(backend.create_physical_calls(), 1);
    assert_eq!(backend.total_map_calls(), 2);
    assert_eq!(held_slab.handle(), shared_handle);

    drop(pin_b);
    drop(reg_b);
    drop(held_slab);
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

// ---------------------------------------------------------------------------
// Regression tests for var-047 (NCCL pinned ranges & external VRAM accounting)
// and var-048 (reclaim cost order, per-stream capture scope, device-wide cap,
// measured baseline, foreign-process typed wait).
// ---------------------------------------------------------------------------

#[test]
fn var047_nccl_registered_pages_immune_to_reclaim_trim_and_pause() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    let owner = mgr.register_owner("ulysses-comm");

    // 1. WeightRegion whose VA range is NCCL-pinned MUST NEVER be evicted by reclaim or demote!
    let reg_nccl = owner
        .weight_region(4 * MIB, Arc::new(MockWeightSource::new(1)), None)
        .unwrap();
    let reg_std = owner
        .weight_region(4 * MIB, Arc::new(MockWeightSource::new(2)), None)
        .unwrap();
    #[allow(unsafe_code)]
    {
        drop(unsafe { reg_nccl.use_on(1) }.unwrap());
        drop(unsafe { reg_std.use_on(1) }.unwrap());
    }
    let reg_nccl_pin_guard = mgr
        .register_nccl_pinned_range_guard(reg_nccl.ptr(), 4 * MIB)
        .unwrap();
    assert!(reg_nccl.is_nccl_registered());

    // 2. ScratchArena with first 2 MiB registered with NCCL, second 2 MiB unpinned:
    //    - Explicit `unmap_physical()` / `trim_tail(0)` (Tier-2 suspend / Pause) MUST fail loudly
    //      with `Error::NcclPinned` without unmapping the pinned range!
    //    - `reclaim(usize::MAX)` may trim ONLY the unpinned tail slab (4 MiB -> 2 MiB) and MUST
    //      preserve the pinned 2 MiB!
    let arena = mgr.scratch_arena(16 * MIB).unwrap();
    assert!(arena.ensure_mapped(4 * MIB).unwrap());
    let arena_va = arena.base_va();
    let arena_pin_guard = mgr
        .register_nccl_pinned_range_guard(arena_va, 2 * MIB)
        .unwrap();

    // 3. PersistentPool buffer registered with NCCL: `free_persistent` MUST refuse with `Error::NcclPinned`!
    let comm_buf = mgr.alloc_persistent(2 * MIB, 1).unwrap();
    let comm_pin_id = mgr.register_nccl_pinned_range(comm_buf, 2 * MIB).unwrap();
    assert!(matches!(
        mgr.free_persistent(comm_buf, 1),
        Err(Error::NcclPinned { .. })
    ));

    // Explicit Tier-2 suspend / Pause on arena MUST fail closed with `Error::NcclPinned`!
    assert!(matches!(
        arena.unmap_physical(),
        Err(Error::NcclPinned { .. })
    ));
    assert_eq!(arena.mapped_bytes(), 4 * MIB);
    assert_eq!(backend.unmap_count(arena_va), 0);

    // Full reclaim(usize::MAX), trim_fast(), and OwnerHandle::demote_to_host():
    // - evicts `reg_std` (4 MiB)
    // - trims ONLY the unpinned 2 MiB tail of `arena` (preserving pinned `arena_va .. +2 MiB`)
    // - leaves `reg_nccl` (4 MiB) and `comm_buf` (2 MiB) 100% mapped!
    let report = mgr.reclaim(usize::MAX).unwrap();
    assert_eq!(report.evicted_regions, 1);
    assert_eq!(reg_std.state(), RegionState::Unmapped);
    assert_eq!(reg_nccl.state(), RegionState::Mapped);
    assert!(backend.is_mapped(reg_nccl.ptr()));
    assert_eq!(arena.mapped_bytes(), 2 * MIB);
    assert!(backend.is_mapped(arena_va));
    assert_eq!(backend.unmap_count(arena_va), 0);
    assert!(backend.is_mapped(comm_buf));

    assert_eq!(mgr.trim_fast().unwrap(), 0);
    assert_eq!(owner.demote_to_host().unwrap(), 0);
    assert_eq!(reg_nccl.state(), RegionState::Mapped);

    // Deregister everything -> now reclaim / unmap / free succeed cleanly!
    drop(reg_nccl_pin_guard);
    drop(arena_pin_guard);
    assert!(mgr.unregister_nccl_pinned_range(comm_pin_id));

    mgr.free_persistent(comm_buf, 1).unwrap();
    assert_eq!(arena.unmap_physical().unwrap(), 2 * MIB);
    let report2 = mgr.reclaim(usize::MAX).unwrap();
    assert_eq!(report2.reclaimed_bytes, 6 * MIB); // 2 MiB comm_buf + 4 MiB reg_nccl
    assert_eq!(reg_nccl.state(), RegionState::Unmapped);
    assert_eq!(backend.allocated_bytes(), 0);
}

#[test]
fn var047_external_vram_nccl_comm_debit_reduces_admission_and_credit_restores() {
    let backend = Arc::new(MockBackend::new(0, 32 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    mgr.set_vram_cap(Some(16 * MIB));
    assert_eq!(mgr.usable_capacity_bytes(), 16 * MIB);
    assert_eq!(mgr.free_bytes(), 16 * MIB);

    // Debit 6 MiB for an NCCL communicator + 2 MiB for ModuleCode + 2 MiB for GraphExec.
    mgr.debit_external_vram(ExternalVramKind::NcclComm, 100, (6 * MIB) as u64);
    mgr.debit_external_vram(ExternalVramKind::ModuleCode, 1, (2 * MIB) as u64);
    mgr.debit_external_vram(ExternalVramKind::GraphExec, 0, (2 * MIB) as u64);

    assert_eq!(mgr.external_vram_bytes(), 10 * MIB);
    assert_eq!(mgr.usable_capacity_bytes(), 6 * MIB);
    assert_eq!(mgr.free_bytes(), 6 * MIB);
    assert_eq!(mgr.stats().external_vram_bytes, 10 * MIB);

    // 8 MiB VMM allocation MUST be rejected because only 6 MiB remains under the 16 MiB cap!
    let err = mgr
        .alloc_persistent(8 * MIB, 1)
        .expect_err("NcclComm + external debits must reduce VMM admission capacity");
    assert!(matches!(
        err,
        Error::Exhausted {
            requested_bytes,
            available_bytes,
        } if requested_bytes == 8 * MIB && available_bytes == 6 * MIB
    ));

    // 6 MiB allocation succeeds.
    let p = mgr.alloc_persistent(6 * MIB, 1).unwrap();
    assert_eq!(mgr.free_bytes(), 0);

    // Credit NCCL comm back on destroy -> exact 6 MiB restored immediately!
    let credited = mgr.credit_external_vram(ExternalVramKind::NcclComm, 100);
    assert_eq!(credited, (6 * MIB) as u64);
    assert_eq!(mgr.usable_capacity_bytes(), 12 * MIB);
    assert_eq!(mgr.free_bytes(), 6 * MIB);

    // Now another 6 MiB VMM allocation succeeds!
    let p2 = mgr.alloc_persistent(6 * MIB, 1).unwrap();
    mgr.free_persistent(p, 1).unwrap();
    mgr.free_persistent(p2, 1).unwrap();
    assert_eq!(mgr.trim_fast().unwrap(), 12 * MIB);
}

#[test]
fn var048_reclaim_cost_order_cold_weights_furthest_ahead_before_warm_ephemera() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    let log = Arc::new(Mutex::new(Vec::<&'static str>::new()));

    // Register a WarmCache hook (LoRA cache / cuDNN plans) that MUST NOT run while cold weights satisfy!
    let warm_calls = Arc::new(AtomicUsize::new(0));
    let warm_calls_c = Arc::clone(&warm_calls);
    let _g_warm = mgr.register_hook(Arc::new(RecordingHook {
        name: "warm_lora_and_cudnn",
        priority: HookPriority::WarmCache,
        freed_per_call: 4 * MIB,
        log: Arc::clone(&log),
        manager: Arc::clone(&mgr),
        calls: AtomicUsize::new(0),
    }));
    let _g_warm_count = mgr.register_hook(Arc::new(FnReclaimHook::new(
        "warm_counter",
        HookPriority::WarmCache,
        move |_| {
            warm_calls_c.fetch_add(1, Ordering::Relaxed);
            0
        },
    )));

    // Idle ScratchArena (2 MiB): MUST stay intact while cold weights satisfy Rung 2!
    let idle_arena = mgr.scratch_arena(16 * MIB).unwrap();
    assert!(idle_arena.ensure_mapped(2 * MIB).unwrap());

    // 4 cold WeightRegions:
    //   r_soon, r_mid, r_far declared in upcoming queue order [r_soon, r_mid, r_far],
    //   plus r_unsched (not in upcoming queue at all).
    let mk = |tag: u8| {
        let r = mgr
            .weight_region(2 * MIB, Arc::new(MockWeightSource::new(tag)), None, None)
            .unwrap();
        #[allow(unsafe_code)]
        drop(unsafe { r.use_on(1) }.unwrap());
        r
    };
    let r_soon = mk(1);
    let r_mid = mk(2);
    let r_far = mk(3);
    let r_unsched = mk(4);

    // Declare upcoming queue order: soonest first -> furthest ahead last!
    mgr.set_upcoming_region_order(&[r_soon.id(), r_mid.id(), r_far.id()]);

    // Reclaim 4 MiB: MUST stop at Rung 2 (`Rung2ColdWeights`), evicting `r_unsched` (unscheduled)
    // then `r_far` (furthest ahead in queue), keeping `r_soon`, `r_mid`, `idle_arena`, and
    // `WarmCache` (LoRA/cuDNN) 100% intact with ZERO sync_event / ctx_synchronize calls!
    let rep1 = mgr.reclaim(4 * MIB).unwrap();
    assert_eq!(rep1.max_rung(), ReclaimRung::Rung2ColdWeights);
    assert_eq!(rep1.rung2_bytes, 4 * MIB);
    assert_eq!(rep1.rung3_bytes, 0);
    assert_eq!(rep1.rung4_bytes, 0);
    assert_eq!(r_unsched.state(), RegionState::Unmapped);
    assert_eq!(r_far.state(), RegionState::Unmapped);
    assert_eq!(r_mid.state(), RegionState::Mapped);
    assert_eq!(r_soon.state(), RegionState::Mapped);
    assert_eq!(idle_arena.mapped_bytes(), 2 * MIB);
    assert_eq!(warm_calls.load(Ordering::Relaxed), 0);
    assert_eq!(backend.sync_event_calls(), 0);
    assert_eq!(backend.ctx_synchronize_calls(), 0);

    // Reclaim 2 MiB more -> MUST evict `r_mid` (further ahead than `r_soon`), STILL at Rung 2!
    let rep2 = mgr.reclaim(2 * MIB).unwrap();
    assert_eq!(rep2.max_rung(), ReclaimRung::Rung2ColdWeights);
    assert_eq!(r_mid.state(), RegionState::Unmapped);
    assert_eq!(r_soon.state(), RegionState::Mapped);
    assert_eq!(idle_arena.mapped_bytes(), 2 * MIB);
    assert_eq!(warm_calls.load(Ordering::Relaxed), 0);

    // Pin `r_soon` so no cold weights remain -> reclaiming 4 MiB now escalates to Rung 3
    // (`Rung3IdleScratchAndEphemera`): trims idle_arena (2 MiB) + WarmCache hook (2 MiB),
    // STILL with zero `ctx_synchronize` and zero `sync_event`!
    #[allow(unsafe_code)]
    let _keep_soon = unsafe { r_soon.use_on(1) }.unwrap();
    let rep3 = mgr.reclaim(4 * MIB).unwrap();
    assert_eq!(rep3.max_rung(), ReclaimRung::Rung3IdleScratchAndEphemera);
    assert_eq!(rep3.rung2_bytes, 0);
    assert_eq!(rep3.rung3_bytes, 4 * MIB);
    assert_eq!(idle_arena.mapped_bytes(), 0);
    assert_eq!(backend.sync_event_calls(), 0);
    assert_eq!(backend.ctx_synchronize_calls(), 0);
}

#[test]
fn var048_run_adaptive_shortfall_reclaim_preserves_other_resident_models() {
    let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend, 0);
    mgr.set_vram_cap(Some(16 * MIB));

    let owner_models = mgr.register_owner("resident-models");
    let owner_vae = mgr.register_owner("vae-decode");

    // Load 3 independent 4 MiB resident models (12 MiB total, leaving 4 MiB free).
    let mk_model = |tag: u8| {
        let r = owner_models
            .weight_region(4 * MIB, Arc::new(MockWeightSource::new(tag)), None)
            .unwrap();
        #[allow(unsafe_code)]
        drop(unsafe { r.use_on(1) }.unwrap());
        r
    };
    let model_a = mk_model(1);
    let model_b = mk_model(2);
    let model_c = mk_model(3);
    assert_eq!(mgr.free_bytes(), 4 * MIB);

    // VAE adaptive op:
    // - Level 2 (Full): needs 10 MiB -> OOMs (`Exhausted { requested: 10 MiB, available: 4 MiB }`)
    // - Level 1 (Tiled): needs 6 MiB (estimated_bytes(1) == 6 MiB -> shortfall is ONLY 2 MiB,
    //   rounded to 2 MiB -> evicts ONLY ONE 4 MiB model `model_a` leaving `model_b` & `model_c`
    //   100% resident!)
    struct VaeTileOp {
        attempts: Vec<u32>,
    }
    impl AdaptiveOp for VaeTileOp {
        type Level = u32;
        type Output = u32;

        fn site_key(&self) -> String {
            "vae.decode.tile".into()
        }
        fn max_level(&self) -> u32 {
            2
        }
        fn step_down(&self, cur: u32) -> Option<u32> {
            (cur > 1).then_some(cur - 1)
        }
        fn estimated_bytes(&self, level: u32) -> usize {
            match level {
                2 => 10 * MIB,
                _ => 6 * MIB,
            }
        }
        fn execute(&mut self, level: u32, scope: &mut WorkingScope<'_>) -> Result<u32> {
            self.attempts.push(level);
            let need = self.estimated_bytes(level);
            if scope.manager().free_bytes() < need {
                return Err(Error::Exhausted {
                    requested_bytes: need,
                    available_bytes: scope.manager().free_bytes(),
                });
            }
            let ptr = scope.manager().alloc_persistent(need, scope.stream())?;
            scope.manager().free_persistent(ptr, scope.stream())?;
            Ok(level)
        }
    }

    let mut op = VaeTileOp {
        attempts: Vec::new(),
    };
    let chosen = mgr.run_adaptive(&owner_vae, 1, &mut op).unwrap();
    assert_eq!(chosen, 1);
    assert_eq!(op.attempts, vec![2, 1]);

    // CRITICAL `var-048` INVARIANT: run_adaptive reclaimed ONLY the shortfall (NOT `usize::MAX`)!
    // Oldest model_a was evicted (freeing 4 MiB -> 8 MiB free >= 6 MiB), while BOTH model_b and
    // model_c SURVIVED untouched!
    assert_eq!(model_a.state(), RegionState::Unmapped);
    assert_eq!(model_b.state(), RegionState::Mapped);
    assert_eq!(model_c.state(), RegionState::Mapped);
}

#[test]
fn var048_per_stream_capture_isolation_lookahead_join_and_toctou_close() {
    use std::sync::Barrier;

    const STREAM_A: u64 = 101; // DiT lane capturing
    const STREAM_B: u64 = 202; // TE lane running concurrently

    // Part 1: Per-stream capture isolation — while STREAM_A captures, STREAM_B runs `use_on`,
    // `ScratchArena::ensure_mapped`, and `alloc_persistent` (even triggering reclaim!) without
    // `CaptureMap`, while STREAM_A fails closed with `CaptureMap`.
    {
        let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend, 0);
        mgr.set_vram_cap(Some(16 * MIB));

        let arena_a = mgr.scratch_arena_on_stream(16 * MIB, STREAM_A).unwrap();
        assert!(arena_a.ensure_mapped(2 * MIB).unwrap());
        let arena_b = mgr.scratch_arena_on_stream(16 * MIB, STREAM_B).unwrap();
        assert!(arena_b.ensure_mapped(2 * MIB).unwrap());

        let cold_donor = mgr
            .weight_region(4 * MIB, Arc::new(MockWeightSource::new(1)), None, None)
            .unwrap();
        #[allow(unsafe_code)]
        drop(unsafe { cold_donor.use_on(STREAM_B) }.unwrap());

        let reg_a_cold = mgr
            .weight_region(2 * MIB, Arc::new(MockWeightSource::new(2)), None, None)
            .unwrap();
        let reg_b_cold = mgr
            .weight_region(4 * MIB, Arc::new(MockWeightSource::new(3)), None, None)
            .unwrap();

        // Enter capture ONLY on STREAM_A.
        let cap_a = mgr.enter_capture(STREAM_A).unwrap();
        assert!(mgr.is_stream_capturing(STREAM_A));
        assert!(!mgr.is_stream_capturing(STREAM_B));

        // STREAM_A fails closed with CaptureMap on every physical map/reclaim path:
        assert!(matches!(
            arena_a.ensure_mapped(4 * MIB),
            Err(Error::CaptureMap { .. })
        ));
        #[allow(unsafe_code)]
        {
            assert!(matches!(
                unsafe { reg_a_cold.use_on(STREAM_A) },
                Err(Error::CaptureMap { .. })
            ));
        }
        assert!(matches!(
            mgr.alloc_persistent(2 * MIB, STREAM_A),
            Err(Error::CaptureMap { .. })
        ));

        // STREAM_B succeeds on `use_on`, scratch growth, AND persistent allocation (even forcing
        // cold weight reclaim of `cold_donor` while STREAM_A's `arena_a` stays untouched!):
        #[allow(unsafe_code)]
        let pin_b = unsafe { reg_b_cold.use_on(STREAM_B) }.unwrap();
        assert!(arena_b.ensure_mapped(6 * MIB).unwrap());
        let p_b = mgr.alloc_persistent(4 * MIB, STREAM_B).unwrap();
        // Total needed on B + A: arena_a(2) + arena_b(6) + reg_b_cold(4) + p_b(4) = 16 MiB!
        // `cold_donor` was reclaimed cleanly while `arena_a` stayed 100% mapped!
        assert_eq!(cold_donor.state(), RegionState::Unmapped);
        assert_eq!(arena_a.mapped_bytes(), 2 * MIB);
        assert_eq!(arena_b.mapped_bytes(), 6 * MIB);

        drop(pin_b);
        mgr.free_persistent(p_b, STREAM_B).unwrap();
        drop(cap_a);
        assert!(!mgr.is_stream_capturing(STREAM_A));
    }

    // Part 2: `enter_capture(STREAM_A)` joins any active `AheadWorker` lookahead before returning!
    {
        struct BlockingAheadSource {
            started: Arc<Barrier>,
            stopped: Arc<AtomicBool>,
            allow_finish: Arc<Barrier>,
        }
        #[allow(unsafe_code)]
        impl Source for BlockingAheadSource {
            fn fill(&self, fill: Fill, consumer: Option<u64>) -> Result<Option<Pin>> {
                if consumer.is_none() {
                    // Signal test thread that background lookahead fill is actively in-flight.
                    self.started.wait();
                    // Wait until test lets us finish after verifying `enter_capture` blocked!
                    self.allow_finish.wait();
                    if self.stopped.load(Ordering::Acquire) {
                        return Err(Error::Busy);
                    }
                }
                let pin = unsafe { fill.commit_completed() }?;
                Ok(if consumer.is_some() { Some(pin) } else { None })
            }
            fn ahead(&self) -> bool {
                true
            }
            fn stop(&self) {
                self.stopped.store(true, Ordering::Release);
            }
        }

        let backend = Arc::new(MockBackend::new(0, 32 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend, 0);
        let started = Arc::new(Barrier::new(2));
        let allow_finish = Arc::new(Barrier::new(2));
        let stopped = Arc::new(AtomicBool::new(false));

        let r0 = mgr
            .weight_region(2 * MIB, Arc::new(MockWeightSource::new(1)), None, None)
            .unwrap();
        let r1 = mgr
            .weight_region(
                2 * MIB,
                Arc::new(BlockingAheadSource {
                    started: Arc::clone(&started),
                    stopped: Arc::clone(&stopped),
                    allow_finish: Arc::clone(&allow_finish),
                }),
                None,
                None,
            )
            .unwrap();
        let plan = LoopPlan::new_on_manager(
            Arc::clone(&mgr),
            vec![("loop".into(), vec![r0.clone(), r1.clone()])],
        )
        .unwrap();
        plan.activate("loop").unwrap();

        // Using r0 triggers background `AheadWorker` fill of r1.
        #[allow(unsafe_code)]
        let p0 = unsafe { r0.use_on(STREAM_A) }.unwrap();
        drop(p0);
        // Wait until AheadWorker is inside `r1.source.fill`.
        started.wait();

        // Spawn `enter_capture(STREAM_A)`: it MUST call `stop()` and block until AheadWorker settles!
        let entered = Arc::new(AtomicBool::new(false));
        let entered_c = Arc::clone(&entered);
        let mgr_c = Arc::clone(&mgr);
        let cap_thread = std::thread::spawn(move || {
            let g = mgr_c.enter_capture(STREAM_A).unwrap();
            entered_c.store(true, Ordering::Release);
            g
        });

        // Spin briefly until `stop()` was delivered to the lookahead source, asserting
        // `enter_capture` has NOT returned yet while lookahead is still running!
        for _ in 0..200 {
            if stopped.load(Ordering::Acquire) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(stopped.load(Ordering::Acquire));
        assert!(
            !entered.load(Ordering::Acquire),
            "enter_capture MUST wait for active lookahead worker to settle before returning"
        );

        // Let lookahead unwind -> now `enter_capture` completes with ZERO running lookahead!
        allow_finish.wait();
        let cap_guard = cap_thread.join().unwrap();
        assert!(entered.load(Ordering::Acquire));
        assert!(!mgr.ahead_worker().has_running_or_wanted());
        drop(cap_guard);
    }

    // Part 3: TOCTOU closure — an in-flight VMM `create_physical`/`map` on STREAM_A delays
    // `enter_capture(STREAM_A)` until the map finishes, then rejects subsequent maps on STREAM_A!
    {
        let backend = Arc::new(MockBackend::new(0, 32 * MIB, 0));
        let in_create = Arc::new(Barrier::new(2));
        let release_create = Arc::new(Barrier::new(2));
        let fired = Arc::new(AtomicBool::new(false));
        let in_c = Arc::clone(&in_create);
        let rel_c = Arc::clone(&release_create);
        let fired_c = Arc::clone(&fired);
        backend.set_on_create_physical(Some(Arc::new(move || {
            if !fired_c.swap(true, Ordering::AcqRel) {
                in_c.wait();
                rel_c.wait();
            }
        })));

        let mgr = GpuMemoryManager::with_backend_and_reserve(backend, 0);
        let mgr_alloc = Arc::clone(&mgr);
        let alloc_thread = std::thread::spawn(move || mgr_alloc.alloc_persistent(2 * MIB, STREAM_A));

        // Wait until `alloc_persistent` on STREAM_A is mid-`create_physical`!
        in_create.wait();

        let cap_entered = Arc::new(AtomicBool::new(false));
        let cap_entered_c = Arc::clone(&cap_entered);
        let mgr_cap = Arc::clone(&mgr);
        let cap_thread = std::thread::spawn(move || {
            let g = mgr_cap.enter_capture(STREAM_A).unwrap();
            cap_entered_c.store(true, Ordering::Release);
            g
        });

        // Wait until `STREAM_A` becomes capture-pending (blocking any NEW map on STREAM_A), while
        // confirming `enter_capture` has NOT returned before the in-flight map completes!
        for _ in 0..200 {
            if mgr.is_stream_capturing(STREAM_A) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(mgr.is_stream_capturing(STREAM_A));
        assert!(
            !cap_entered.load(Ordering::Acquire),
            "enter_capture MUST wait for in-flight VMM map on STREAM_A to finish"
        );
        // Any NEW map on STREAM_A while capture is pending fails closed immediately!
        assert!(matches!(
            mgr.alloc_persistent(2 * MIB, STREAM_A),
            Err(Error::CaptureMap { .. })
        ));

        // Release the in-flight `create_physical` -> both finish cleanly with zero race!
        release_create.wait();
        let ptr = alloc_thread.join().unwrap().unwrap();
        let cap_guard = cap_thread.join().unwrap();
        assert!(cap_entered.load(Ordering::Acquire));
        assert_ne!(ptr, 0);
        drop(cap_guard);
        mgr.free_persistent(ptr, STREAM_A).unwrap();
    }
}

#[test]
fn var048_ensure_free_vram_obeys_vram_cap_and_measured_baseline_replaces_fallback() {
    // 1. Measured baseline overhead replaces hardcoded 384 MiB fallback with measured + 192 MiB slack!
    {
        let backend = Arc::new(MockBackend::new(0, 24 * GIB, 250 * MIB));
        let mgr = GpuMemoryManager::with_backend(backend.clone());
        assert!(!mgr.is_baseline_measured());
        assert_eq!(mgr.stats().physical_reserve_bytes, FALLBACK_PHYSICAL_RESERVE_BYTES);

        // Simulate eager cuBLAS/cuDNN init consuming an extra 150 MiB (total baseline = 400 MiB).
        backend.set_extra_driver_used_bytes(150 * MIB);
        let measured = mgr.measure_baseline_overhead();
        assert_eq!(measured, 400 * MIB);
        assert!(mgr.is_baseline_measured());
        assert_eq!(mgr.baseline_overhead_bytes(), 400 * MIB);
        assert_eq!(mgr.stats().physical_reserve_bytes, MEASURED_BASELINE_SLACK_BYTES);
        mgr.set_vram_cap(Some(6 * GIB));
        assert_eq!(
            mgr.usable_capacity_bytes(),
            6 * GIB - MEASURED_BASELINE_SLACK_BYTES - 400 * MIB
        );
    }

    // 2. `ensure_free_vram` MUST obey `vram_cap_bytes` (`min(driver_free, cap_remaining)`) even on
    //    a large 24 GiB GPU where raw NVML/driver free memory is huge!
    {
        let backend = Arc::new(MockBackend::new(0, 24 * GIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend, 0);
        mgr.set_vram_cap(Some(16 * MIB)); // tight cap on a 24 GiB card

        let mk = |tag: u8| {
            let r = mgr
                .weight_region(4 * MIB, Arc::new(MockWeightSource::new(tag)), None, None)
                .unwrap();
            #[allow(unsafe_code)]
            drop(unsafe { r.use_on(1) }.unwrap());
            r
        };
        let r1 = mk(1);
        let r2 = mk(2);
        let r3 = mk(3);
        // 12 MiB resident under 16 MiB cap -> cap_remaining = 4 MiB, while raw driver free > 23 GiB!
        assert_eq!(mgr.free_bytes(), 4 * MIB);
        let (raw_free, _) = mgr.raw_mem_info().unwrap();
        assert!(raw_free > 20 * GIB);

        // `ensure_free_vram(8 MiB)` MUST NOT bypass the cap using raw_free > 20 GiB:
        // it must reclaim the 4 MiB shortfall so `free_bytes()` reaches 8 MiB!
        let freed = mgr.ensure_free_vram(8 * MIB).unwrap();
        assert_eq!(freed, 4 * MIB);
        assert_eq!(mgr.free_bytes(), 8 * MIB);
        assert_eq!(r1.state(), RegionState::Unmapped);
        assert_eq!(r2.state(), RegionState::Mapped);
        assert_eq!(r3.state(), RegionState::Mapped);
    }
}

#[test]
fn var048_shared_gpu_foreign_pressure_surfaces_typed_wait_not_oom() {
    let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    mgr.set_shared(true);
    mgr.set_vram_cap(Some(12 * MIB));
    assert!(mgr.is_shared());

    // Local process actively pins 6 MiB (`cap_remaining = 6 MiB`, non-reclaimable).
    // (Unpinned idle local weights are reclaimed FIRST before raising ForeignMemoryPressure;
    // see `p1_shared_gpu_foreign_pressure_reclaims_own_idle_weights_first_and_evicting_guard`.)
    let resident_model = mgr
        .weight_region(6 * MIB, Arc::new(MockWeightSource::new(1)), None, None)
        .unwrap();
    #[allow(unsafe_code)]
    let _resident_pin = unsafe { resident_model.use_on(1) }.unwrap();
    assert_eq!(mgr.free_bytes(), 6 * MIB);

    // Foreign process suddenly takes 8 MiB on the shared 16 MiB GPU -> driver free drops to 2 MiB!
    backend.set_foreign_used_bytes(8 * MIB);
    assert_eq!(mgr.free_bytes(), 2 * MIB);
    // The cap alone would have room for both.
    assert_eq!([2, 5].map(|mib| mgr.shortfall_bytes(mib * MIB)), [0, 3 * MIB]);

    // 1. `alloc_persistent(4 MiB)` MUST return `Error::ForeignMemoryPressure`, NOT `OutOfMemory`!
    let err_p = mgr
        .alloc_persistent(4 * MIB, 1)
        .expect_err("foreign pressure must fail with typed wait");
    assert!(!err_p.is_oom(), "ForeignMemoryPressure MUST NOT be is_oom()");
    assert!(err_p.is_foreign_pressure());
    assert!(matches!(
        err_p,
        Error::ForeignMemoryPressure {
            requested_bytes,
            available_driver_bytes,
            cap_remaining_bytes,
            foreign_used_bytes,
        } if requested_bytes == 4 * MIB
            && available_driver_bytes == 2 * MIB
            && cap_remaining_bytes == 6 * MIB
            && foreign_used_bytes == 8 * MIB
    ));

    // 2. `ScratchArena::ensure_mapped(4 MiB)` MUST return `Error::ForeignMemoryPressure`!
    let arena = mgr.scratch_arena(16 * MIB).unwrap();
    let err_s = arena
        .ensure_mapped(4 * MIB)
        .expect_err("scratch growth under foreign pressure must return ForeignMemoryPressure");
    assert!(err_s.is_foreign_pressure());
    assert!(!err_s.is_oom());

    // 3. `WeightRegion::use_on` MUST return `Error::ForeignMemoryPressure` without evicting local model!
    let incoming = mgr
        .weight_region(4 * MIB, Arc::new(MockWeightSource::new(2)), None, None)
        .unwrap();
    #[allow(unsafe_code)]
    let err_w = match unsafe { incoming.use_on(1) } {
        Ok(_) => panic!("expected ForeignMemoryPressure"),
        Err(e) => e,
    };
    assert!(err_w.is_foreign_pressure());
    assert_eq!(
        resident_model.state(),
        RegionState::Pinned,
        "foreign pressure must NOT thrash our own active resident model"
    );

    // 4. `run_adaptive` MUST propagate `ForeignMemoryPressure` immediately without stepping down!
    struct ForeignCheckOp {
        calls: usize,
    }
    impl AdaptiveOp for ForeignCheckOp {
        type Level = u32;
        type Output = ();
        fn site_key(&self) -> String {
            "foreign.check".into()
        }
        fn max_level(&self) -> u32 {
            2
        }
        fn step_down(&self, cur: u32) -> Option<u32> {
            (cur > 1).then_some(cur - 1)
        }
        fn execute(&mut self, _level: u32, scope: &mut WorkingScope<'_>) -> Result<()> {
            self.calls += 1;
            let _ = scope.manager().alloc_persistent(4 * MIB, scope.stream())?;
            Ok(())
        }
    }
    let owner = mgr.register_owner("adaptive-foreign");
    let mut op = ForeignCheckOp { calls: 0 };
    let err_a = mgr
        .run_adaptive(&owner, 1, &mut op)
        .expect_err("run_adaptive must surface ForeignMemoryPressure");
    assert!(err_a.is_foreign_pressure());
    assert_eq!(op.calls, 1, "run_adaptive must NOT step down on ForeignMemoryPressure");
    assert_eq!(resident_model.state(), RegionState::Pinned);

    // Once foreign process releases its 8 MiB, the exact same allocation succeeds!
    backend.set_foreign_used_bytes(0);
    let ptr = mgr.alloc_persistent(4 * MIB, 1).unwrap();
    mgr.free_persistent(ptr, 1).unwrap();
    assert_eq!(mgr.trim_fast().unwrap(), 4 * MIB);
    drop(_resident_pin);
}

// ---------------------------------------------------------------------------
// Deterministic P0/P1 regression tests (event-race, capture-safe free,
// non-sticky poison guard, shared-GPU reclaim-first, evicting VA guard).
// ---------------------------------------------------------------------------

struct StrictEvent {
    complete: bool,
    active_ops: usize,
    destroyed: bool,
    captured: bool,
}

#[derive(Default)]
struct StrictEventState {
    next_event: u64,
    events: std::collections::HashMap<u64, StrictEvent>,
    capturing_streams: std::collections::HashSet<u64>,
    mapped_vas: std::collections::HashSet<u64>,
}

type EventHook = Arc<dyn Fn(u64) + Send + Sync>;
type MemInfoHook = Arc<dyn Fn() + Send + Sync>;

/// Strict CUDA event/capture/VMM backend wrapper detecting use-after-destroy,
/// concurrent destroy-during-sync, captured-event recording, and map-while-mapped.
struct StrictEventBackend {
    inner: MockBackend,
    events_start_pending: AtomicBool,
    use_after_destroy: AtomicUsize,
    captured_event_records: AtomicUsize,
    map_while_mapped: AtomicUsize,
    state: Mutex<StrictEventState>,
    on_sync_enter: Mutex<Option<EventHook>>,
    fail_next_sync_event: Mutex<Option<Error>>,
    on_unmap_enter: Mutex<Option<EventHook>>,
    on_mem_info: Mutex<Option<MemInfoHook>>,
}

impl StrictEventBackend {
    fn new(total_capacity: usize) -> Self {
        Self {
            inner: MockBackend::new(0, total_capacity, 0),
            events_start_pending: AtomicBool::new(false),
            use_after_destroy: AtomicUsize::new(0),
            captured_event_records: AtomicUsize::new(0),
            map_while_mapped: AtomicUsize::new(0),
            state: Mutex::new(StrictEventState { next_event: 1, ..Default::default() }),
            on_sync_enter: Mutex::new(None),
            fail_next_sync_event: Mutex::new(None),
            on_unmap_enter: Mutex::new(None),
            on_mem_info: Mutex::new(None),
        }
    }
    fn set_fail_next_sync_event(&self, err: Option<Error>) {
        *self.fail_next_sync_event.lock().unwrap() = err;
    }
    fn set_stream_capturing(&self, stream: u64, on: bool) {
        let mut st = self.state.lock().unwrap();
        if on { st.capturing_streams.insert(stream); } else { st.capturing_streams.remove(&stream); }
    }
    fn set_event_complete(&self, event: u64, complete: bool) {
        if let Some(ev) = self.state.lock().unwrap().events.get_mut(&event) { ev.complete = complete; }
    }
    fn live_event_count(&self) -> usize {
        self.state.lock().unwrap().events.values().filter(|e| !e.destroyed).count()
    }
    fn record_uad(&self, op: &'static str) -> Error {
        self.use_after_destroy.fetch_add(1, Ordering::AcqRel);
        Error::Cuda { operation: op, code: 400 }
    }
}

impl crate::backend::VmmBackend for StrictEventBackend {
    fn device_ordinal(&self) -> i32 { self.inner.device_ordinal() }
    fn granularity(&self) -> usize { self.inner.granularity() }
    fn nvml_free_at_open(&self) -> usize { self.inner.nvml_free_at_open() }
    fn measured_ctx_overhead(&self) -> usize { self.inner.measured_ctx_overhead() }
    fn reserve_va(&self, b: usize) -> Result<u64> { self.inner.reserve_va(b) }
    fn free_va(&self, va: u64, b: usize) -> Result<()> { self.inner.free_va(va, b) }
    fn create_physical(&self, b: usize) -> Result<u64> { self.inner.create_physical(b) }
    fn release_physical(&self, h: u64) -> Result<()> { self.inner.release_physical(h) }
    fn ctx_synchronize(&self) -> Result<()> { self.inner.ctx_synchronize() }
    fn copy_dtoh_sync(&self, d: &mut [u8], s: u64, st: u64) -> Result<()> { self.inner.copy_dtoh_sync(d, s, st) }
    fn copy_htod_sync(&self, d: u64, s: &[u8], st: u64) -> Result<()> { self.inner.copy_htod_sync(d, s, st) }
    fn memset_async(&self, d: u64, v: u8, b: usize, st: u64) -> Result<()> { self.inner.memset_async(d, v, b, st) }
    fn nvml_free_bytes(&self) -> Option<u64> { self.inner.nvml_free_bytes() }
    fn nvml_process_used_bytes(&self, pid: u32) -> Option<u64> { self.inner.nvml_process_used_bytes(pid) }
    fn device_graph_mem_trim(&self) -> Result<()> { self.inner.device_graph_mem_trim() }
    fn mem_info(&self) -> Result<(usize, usize)> {
        let hook = self.on_mem_info.lock().unwrap().clone();
        if let Some(f) = hook { f(); }
        self.inner.mem_info()
    }
    fn map(&self, va: u64, b: usize, h: u64) -> Result<()> {
        if !self.state.lock().unwrap().mapped_vas.insert(va) {
            self.map_while_mapped.fetch_add(1, Ordering::AcqRel);
            return Err(Error::Cuda { operation: "cuMemMap", code: 1 });
        }
        self.inner.map(va, b, h)
    }
    fn unmap(&self, va: u64, b: usize) -> Result<()> {
        let hook = self.on_unmap_enter.lock().unwrap().clone();
        if let Some(f) = hook { f(va); }
        self.state.lock().unwrap().mapped_vas.remove(&va);
        self.inner.unmap(va, b)
    }
    fn record_event(&self, stream: u64) -> Result<u64> {
        let mut st = self.state.lock().unwrap();
        let captured = st.capturing_streams.contains(&stream);
        if captured { self.captured_event_records.fetch_add(1, Ordering::AcqRel); }
        let id = st.next_event;
        st.next_event += 1;
        let complete = !captured && !self.events_start_pending.load(Ordering::Acquire);
        st.events.insert(id, StrictEvent { complete, active_ops: 0, destroyed: false, captured });
        Ok(id)
    }
    fn query_event(&self, event: u64) -> Result<bool> {
        match self.state.lock().unwrap().events.get(&event) {
            Some(ev) if !ev.destroyed && ev.captured => Err(Error::Cuda { operation: "cuEventQuery", code: 907 }),
            Some(ev) if !ev.destroyed => Ok(ev.complete),
            _ => Err(self.record_uad("cuEventQuery")),
        }
    }
    fn sync_event(&self, event: u64) -> Result<()> {
        struct ActiveOpGuard<'a> {
            state: &'a Mutex<StrictEventState>,
            event: u64,
            active: bool,
        }
        impl Drop for ActiveOpGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(ev) = st.events.get_mut(&self.event) {
                        ev.active_ops = ev.active_ops.saturating_sub(1);
                    }
                }
            }
        }
        match self.state.lock().unwrap().events.get_mut(&event) {
            Some(ev) if !ev.destroyed && ev.captured => return Err(Error::Cuda { operation: "cuEventSynchronize", code: 907 }),
            Some(ev) if !ev.destroyed => ev.active_ops += 1,
            _ => return Err(self.record_uad("cuEventSynchronize")),
        }
        let mut active_guard = ActiveOpGuard {
            state: &self.state,
            event,
            active: true,
        };
        let hook = self.on_sync_enter.lock().unwrap().clone();
        if let Some(f) = hook { f(event); }
        let mut st = self.state.lock().unwrap();
        let ev = st.events.get_mut(&event).unwrap();
        ev.active_ops -= 1;
        active_guard.active = false;
        if ev.destroyed { return Err(self.record_uad("cuEventSynchronize")); }
        drop(st);
        if let Some(err) = self.fail_next_sync_event.lock().unwrap().take() {
            return Err(err);
        }
        let mut st = self.state.lock().unwrap();
        let ev = st.events.get_mut(&event).unwrap();
        ev.complete = true;
        Ok(())
    }
    fn destroy_event(&self, event: u64) -> Result<()> {
        let mut st = self.state.lock().unwrap();
        let Some(ev) = st.events.get_mut(&event) else { return Err(self.record_uad("cuEventDestroy_v2")); };
        if ev.destroyed || ev.active_ops > 0 { let _ = self.record_uad("cuEventDestroy_v2"); }
        ev.destroyed = true;
        Ok(())
    }
    fn stream_wait_event(&self, stream: u64, event: u64) -> Result<()> {
        if self.state.lock().unwrap().events.get(&event).is_none_or(|e| e.destroyed) {
            return Err(self.record_uad("cuStreamWaitEvent"));
        }
        self.inner.stream_wait_event(stream, event)
    }
    fn stream_is_capturing(&self, stream: u64) -> Result<bool> {
        Ok(self.state.lock().unwrap().capturing_streams.contains(&stream))
    }
}

fn run_sync_vs_poll_race(
    backend: &Arc<StrictEventBackend>,
    sync_fn: impl FnOnce() -> Result<()> + Send + 'static,
    poll_fn: impl FnOnce(),
) {
    use std::sync::Barrier;
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let synced_ev = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let (e_c, r_c, s_c) = (Arc::clone(&entered), Arc::clone(&release), Arc::clone(&synced_ev));
    *backend.on_sync_enter.lock().unwrap() = Some(Arc::new(move |ev| {
        s_c.store(ev, Ordering::Release);
        e_c.wait();
        r_c.wait();
    }));
    let t = std::thread::spawn(sync_fn);
    entered.wait();
    backend.set_event_complete(synced_ev.load(Ordering::Acquire), true);
    poll_fn();
    release.wait();
    *backend.on_sync_enter.lock().unwrap() = None;
    t.join().unwrap().expect("concurrent off-lock sync must succeed cleanly");
    assert_eq!(backend.use_after_destroy.load(Ordering::Acquire), 0);
}

#[test]
fn p0_off_lock_sync_event_vs_poll_destroy_event_zero_use_after_destroy() {
    // 1A: PersistentPool Rung 4 off-lock sync_event vs alloc_persistent -> poll_and_unmap_free.
    {
        let backend = Arc::new(StrictEventBackend::new(32 * MIB));
        backend.events_start_pending.store(true, Ordering::Release);
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let p = mgr.alloc_persistent(2 * MIB, 1).unwrap();
        mgr.free_persistent(p, 1).unwrap();
        let mgr_t = Arc::clone(&mgr);
        let mut small = 0u64;
        run_sync_vs_poll_race(
            &backend,
            move || mgr_t.reclaim(2 * MIB).map(|_| ()),
            || small = mgr.alloc_persistent(4096, 2).unwrap(),
        );
        assert!(!mgr.is_poisoned());
        mgr.free_persistent(small, 2).unwrap();
        let _ = mgr.reclaim(2 * MIB).unwrap();
        assert_eq!(backend.live_event_count(), 0);
    }

    // 1B: SlabAsyncFence sync_off_lock vs trim_fast -> poll_pending_retire -> poll_complete.
    {
        let backend = Arc::new(StrictEventBackend::new(32 * MIB));
        backend.events_start_pending.store(true, Ordering::Release);
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let retired = Arc::new(AtomicBool::new(false));
        let reg = mgr
            .weight_region(
                2 * MIB,
                Arc::new(AsyncMockWeightSource::new(10, Arc::clone(&retired))),
                Some("async-race"),
                Some([0x7A; 32]),
            )
            .unwrap();
        // SAFETY: mock stream ID 100 is valid for `StrictEventBackend`.
        #[allow(unsafe_code)]
        drop(unsafe { reg.use_on(100) }.unwrap());
        let (mgr_t, reg_id) = (Arc::clone(&mgr), reg.id());
        run_sync_vs_poll_race(
            &backend,
            move || mgr_t.reclaim_regions(&[reg_id], true).map(|_| ()),
            || { let _ = mgr.trim_fast().unwrap(); },
        );
        assert!(!mgr.is_poisoned());
        assert!(retired.load(Ordering::Acquire));
        assert_eq!(backend.live_event_count(), 0);
    }

    // 1C: WeightRegion::consumer_events sync_pending_fences_off_lock vs poll_consumer_events.
    {
        let backend = Arc::new(StrictEventBackend::new(32 * MIB));
        backend.events_start_pending.store(true, Ordering::Release);
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let reg = mgr
            .weight_region(2 * MIB, Arc::new(MockWeightSource::new(1)), None, None)
            .unwrap();
        // SAFETY: mock stream ID 1 is valid for `StrictEventBackend`.
        #[allow(unsafe_code)]
        let pin = unsafe { reg.use_on(1) }.unwrap();
        // SAFETY: mock stream ID 1 is valid for `StrictEventBackend`.
        #[allow(unsafe_code)]
        let _ = unsafe { pin.try_into_fenced_region(&[1]) }.unwrap();
        let (mgr_t, reg_id) = (Arc::clone(&mgr), reg.id());
        run_sync_vs_poll_race(
            &backend,
            move || mgr_t.reclaim_regions(&[reg_id], true).map(|_| ()),
            || { let _ = mgr.trim_fast().unwrap(); },
        );
        assert!(!mgr.is_poisoned());
        assert_eq!(backend.live_event_count(), 0);
    }
}

fn run_strict_sync_race_with_outcome(
    backend: &Arc<StrictEventBackend>,
    fail_err: Option<Error>,
    panic_in_sync: bool,
    sync_fn: impl FnOnce() -> Result<()> + Send + 'static,
    poll_fn: impl FnOnce(),
) -> std::thread::Result<Result<()>> {
    use std::sync::Barrier;
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let synced_ev = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let (e_c, r_c, s_c) = (Arc::clone(&entered), Arc::clone(&release), Arc::clone(&synced_ev));
    *backend.on_sync_enter.lock().unwrap() = Some(Arc::new(move |ev| {
        s_c.store(ev, Ordering::Release);
        e_c.wait();
        r_c.wait();
        if panic_in_sync {
            panic!("simulated off-lock sync_event panic");
        }
    }));
    backend.set_fail_next_sync_event(fail_err);
    let t = std::thread::spawn(sync_fn);
    entered.wait();
    backend.set_event_complete(synced_ev.load(Ordering::Acquire), true);
    poll_fn();
    release.wait();
    *backend.on_sync_enter.lock().unwrap() = None;
    let res = t.join();
    assert_eq!(backend.use_after_destroy.load(Ordering::Acquire), 0);
    res
}

#[test]
fn p0_failed_sync_vs_concurrent_poll_preserves_quarantine_zero_unmap_zero_reuse() {
    use std::sync::Barrier;
    let fault_700 = || Error::DeviceFault {
        operation: "cuEventSynchronize",
        code: 700,
    };

    // 2A-mock: Exact S1 reproducer on MockBackend (Thread A blocks in cuEventSynchronize and
    // returns DeviceFault 700 while Thread B marks event Ready and calls trim_fast).
    for poll_during_wait in [false, true] {
        let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
        backend.set_events_start_pending(true);
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let p = mgr.alloc_persistent(2 * MIB, 1).unwrap();
        mgr.free_persistent(p, 1).unwrap();

        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let handle = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let (e_c, r_c, h_c) = (Arc::clone(&entered), Arc::clone(&release), Arc::clone(&handle));
        backend.set_on_sync_event(move |ev| {
            h_c.store(ev, Ordering::Release);
            e_c.wait();
            r_c.wait();
        });
        backend.set_fail_next_sync_event(Some(fault_700()));

        let mgr_t = Arc::clone(&mgr);
        let t = std::thread::spawn(move || mgr_t.reclaim(2 * MIB));
        entered.wait();
        let freed = if poll_during_wait {
            backend.set_event_complete(handle.load(Ordering::Acquire), true);
            mgr.trim_fast().unwrap()
        } else {
            0
        };
        assert_eq!(freed, 0, "poll/trim MUST NOT unmap while off-lock wait is in flight");
        release.wait();

        let err = t.join().unwrap().expect_err("sync_event error 700 must propagate");
        assert!(matches!(err, Error::DeviceFault { operation: "cuEventSynchronize", code: 700 }));
        assert!(mgr.is_poisoned(), "manager must be poisoned on CUDA error 700");
        let stats = mgr.persistent_stats();
        assert_eq!(stats.quarantined_count, 1, "poll_during_wait={poll_during_wait}");
        assert_eq!(stats.quarantined_bytes, 2 * MIB);
        assert_eq!(stats.pending_fence_bytes, 0);
        assert_eq!(backend.allocated_bytes(), 2 * MIB, "0 bytes unmapped");
        assert_eq!(backend.unmap_count(p), 0, "0 unmaps");
        assert!(
            matches!(mgr.alloc_persistent(2 * MIB, 1), Err(Error::Poisoned(_))),
            "poisoned manager must refuse reuse"
        );
    }

    // 2A-strict: Same S1 race on StrictEventBackend verifying zero UAD and zero leaked handles.
    {
        let backend = Arc::new(StrictEventBackend::new(16 * MIB));
        backend.events_start_pending.store(true, Ordering::Release);
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let p = mgr.alloc_persistent(2 * MIB, 1).unwrap();
        mgr.free_persistent(p, 1).unwrap();
        let mgr_t = Arc::clone(&mgr);
        let err = run_strict_sync_race_with_outcome(
            &backend,
            Some(fault_700()),
            false,
            move || mgr_t.reclaim(2 * MIB).map(|_| ()),
            || assert_eq!(mgr.trim_fast().unwrap(), 0),
        )
        .unwrap()
        .expect_err("sync_event error 700 must propagate");
        assert!(matches!(err, Error::DeviceFault { code: 700, .. }));
        assert!(mgr.is_poisoned());
        assert_eq!(mgr.persistent_stats().quarantined_count, 1);
        assert_eq!(mgr.persistent_stats().quarantined_bytes, 2 * MIB);
        assert_eq!(backend.inner.allocated_bytes(), 2 * MIB);
        assert_eq!(backend.inner.unmap_count(p), 0);
        assert_eq!(backend.live_event_count(), 0);
    }

    // 2B: Small-slab slot reuse race — Thread B observes query == Ready and calls trim_fast +
    // alloc_persistent(1 MiB) while Thread A is blocked in failing sync_event(700).
    // Slot s1 MUST NOT be reused (s3 != s1), 0 unmaps, and s1 is permanently quarantined.
    {
        let backend = Arc::new(StrictEventBackend::new(16 * MIB));
        backend.events_start_pending.store(true, Ordering::Release);
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let s1 = mgr.alloc_persistent(MIB, 1).unwrap();
        let _s2 = mgr.alloc_persistent(MIB, 1).unwrap();
        mgr.free_persistent(s1, 1).unwrap();
        let mgr_t = Arc::clone(&mgr);
        let err = run_strict_sync_race_with_outcome(
            &backend,
            Some(fault_700()),
            false,
            move || mgr_t.reclaim(2 * MIB).map(|_| ()),
            || {
                assert_eq!(mgr.trim_fast().unwrap(), 0);
                let s3 = mgr.alloc_persistent(MIB, 2).unwrap();
                assert_ne!(s3, s1, "slot s1 MUST NOT be reused while off-lock sync is in flight");
                assert_eq!(backend.inner.allocated_bytes(), 4 * MIB);
            },
        )
        .unwrap()
        .expect_err("sync_event error 700 must propagate");
        assert!(matches!(err, Error::DeviceFault { code: 700, .. }));
        assert!(mgr.is_poisoned());
        assert_eq!(mgr.persistent_stats().quarantined_count, 1);
        assert_eq!(mgr.persistent_stats().quarantined_bytes, MIB);
        assert_eq!(backend.inner.unmap_count(s1), 0);
        assert_eq!(backend.inner.allocated_bytes(), 4 * MIB);
        assert_eq!(backend.live_event_count(), 0);
    }

    // 2C: Two concurrent off-lock waiters on the same retirement: Waiter B succeeds after
    // query == Ready (while Waiter A is still in flight), then Waiter A fails 700 -> Waiter B
    // MUST NOT finalize while waiters_in_flight > 0, and failure wins permanently.
    {
        let backend = Arc::new(StrictEventBackend::new(16 * MIB));
        backend.events_start_pending.store(true, Ordering::Release);
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let p = mgr.alloc_persistent(2 * MIB, 1).unwrap();
        mgr.free_persistent(p, 1).unwrap();
        let mgr_a = Arc::clone(&mgr);
        let err = run_strict_sync_race_with_outcome(
            &backend,
            Some(fault_700()),
            false,
            move || mgr_a.reclaim(2 * MIB).map(|_| ()),
            || {
                assert_eq!(mgr.trim_fast().unwrap(), 0);
                let rep_b = mgr.reclaim(2 * MIB).unwrap();
                assert_eq!(rep_b.reclaimed_bytes, 0);
                assert_eq!(backend.inner.allocated_bytes(), 2 * MIB);
                assert_eq!(backend.inner.unmap_count(p), 0);
            },
        )
        .unwrap()
        .expect_err("Waiter A error 700 must propagate");
        assert!(matches!(err, Error::DeviceFault { code: 700, .. }));
        assert!(mgr.is_poisoned());
        assert_eq!(mgr.persistent_stats().quarantined_count, 1);
        assert_eq!(mgr.persistent_stats().quarantined_bytes, 2 * MIB);
        assert_eq!(backend.inner.allocated_bytes(), 2 * MIB);
        assert_eq!(backend.inner.unmap_count(p), 0);
        assert_eq!(backend.live_event_count(), 0);
    }

    // 2D: Panic/unwind safety — if an off-lock waiter panics inside sync_event without reconciling,
    // PersistentWaitGuard::drop quarantines permanently, poisons manager, and never leaks waiters.
    {
        let backend = Arc::new(StrictEventBackend::new(16 * MIB));
        backend.events_start_pending.store(true, Ordering::Release);
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let p = mgr.alloc_persistent(2 * MIB, 1).unwrap();
        mgr.free_persistent(p, 1).unwrap();
        let mgr_t = Arc::clone(&mgr);
        let join_res = run_strict_sync_race_with_outcome(
            &backend,
            None,
            true,
            move || mgr_t.reclaim(2 * MIB).map(|_| ()),
            || assert_eq!(mgr.trim_fast().unwrap(), 0),
        );
        assert!(join_res.is_err(), "waiter thread should unwind with panic");
        assert!(mgr.is_poisoned());
        let stats = mgr.persistent_stats();
        assert_eq!(stats.quarantined_count, 1);
        assert_eq!(stats.quarantined_bytes, 2 * MIB);
        assert_eq!(stats.pending_fence_bytes, 0);
        assert_eq!(backend.inner.allocated_bytes(), 2 * MIB);
        assert_eq!(backend.inner.unmap_count(p), 0);
        assert_eq!(backend.live_event_count(), 0);
    }

    // 2E: SlabAsyncFence failing sync_event(700) vs concurrent trim_fast + evict_idle(false) ->
    // host staging FillResource MUST NOT retire and WeightRegion MUST NOT unmap.
    {
        let backend = Arc::new(StrictEventBackend::new(16 * MIB));
        backend.events_start_pending.store(true, Ordering::Release);
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let retired = Arc::new(AtomicBool::new(false));
        let reg = mgr
            .weight_region(
                2 * MIB,
                Arc::new(AsyncMockWeightSource::new(10, Arc::clone(&retired))),
                Some("async-quarantine-race"),
                Some([0x7B; 32]),
            )
            .unwrap();
        // SAFETY: mock stream ID 100 is valid for `StrictEventBackend`.
        #[allow(unsafe_code)]
        drop(unsafe { reg.use_on(100) }.unwrap());
        let (mgr_t, reg_id) = (Arc::clone(&mgr), reg.id());
        let err = run_strict_sync_race_with_outcome(
            &backend,
            Some(fault_700()),
            false,
            move || mgr_t.reclaim_regions(&[reg_id], true).map(|_| ()),
            || {
                assert_eq!(mgr.trim_fast().unwrap(), 0);
                assert_eq!(reg.evict_idle(false).unwrap(), 0);
                assert!(!retired.load(Ordering::Acquire));
                assert_eq!(reg.state(), RegionState::Mapped);
            },
        )
        .unwrap()
        .expect_err("SlabAsyncFence error 700 must propagate");
        assert!(matches!(err, Error::DeviceFault { code: 700, .. }));
        assert!(mgr.is_poisoned());
        assert!(!retired.load(Ordering::Acquire), "FillResource MUST remain quarantined");
        assert_eq!(reg.state(), RegionState::Mapped);
        assert_eq!(backend.inner.allocated_bytes(), 2 * MIB);
    }

    // 2F: WeightRegion::consumer_events failing sync_event(700) vs concurrent trim_fast +
    // evict_idle(false) -> WeightRegion MUST remain quarantined and mapped (0 bytes unmapped).
    {
        let backend = Arc::new(StrictEventBackend::new(16 * MIB));
        backend.events_start_pending.store(true, Ordering::Release);
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let reg = mgr
            .weight_region(2 * MIB, Arc::new(MockWeightSource::new(1)), None, None)
            .unwrap();
        // SAFETY: mock stream ID 1 is valid for `StrictEventBackend`.
        #[allow(unsafe_code)]
        let pin = unsafe { reg.use_on(1) }.unwrap();
        // SAFETY: mock stream ID 1 is valid for `StrictEventBackend`.
        #[allow(unsafe_code)]
        let _ = unsafe { pin.try_into_fenced_region(&[1]) }.unwrap();
        let (mgr_t, reg_id) = (Arc::clone(&mgr), reg.id());
        let err = run_strict_sync_race_with_outcome(
            &backend,
            Some(fault_700()),
            false,
            move || mgr_t.reclaim_regions(&[reg_id], true).map(|_| ()),
            || {
                assert_eq!(mgr.trim_fast().unwrap(), 0);
                assert_eq!(reg.evict_idle(false).unwrap(), 0);
                assert_eq!(reg.state(), RegionState::Mapped);
            },
        )
        .unwrap()
        .expect_err("consumer_events error 700 must propagate");
        assert!(matches!(err, Error::DeviceFault { code: 700, .. }));
        assert!(mgr.is_poisoned());
        assert_eq!(reg.state(), RegionState::Mapped);
        assert_eq!(backend.inner.allocated_bytes(), 2 * MIB);
    }
}

#[test]
fn p0_free_persistent_on_capturing_stream_defers_without_captured_event_or_poison() {
    const STREAM_A: u64 = 42;
    let backend = Arc::new(StrictEventBackend::new(32 * MIB));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    let p = mgr.alloc_persistent(2 * MIB, STREAM_A).unwrap();

    let cap = mgr.enter_capture(STREAM_A).unwrap();
    backend.set_stream_capturing(STREAM_A, true);

    mgr.free_persistent(p, STREAM_A)
        .expect("free_persistent during capture must defer cleanly");
    assert_eq!(backend.captured_event_records.load(Ordering::Acquire), 0);
    assert!(!mgr.is_poisoned());
    assert_eq!(mgr.persistent_stats().quarantined_count, 0);
    assert_eq!(backend.inner.allocated_bytes(), 2 * MIB);

    backend.set_stream_capturing(STREAM_A, false);
    drop(cap);
    assert_eq!(mgr.trim_fast().unwrap(), 2 * MIB);
    assert!(!mgr.is_poisoned());
    assert_eq!(backend.inner.allocated_bytes(), 0);
    assert_eq!(backend.live_event_count(), 0);

    // Non-sticky CUDA error (`CUDA_ERROR_INVALID_VALUE` = 1) must NOT poison GpuMemoryManager.
    let mock = Arc::new(MockBackend::new(0, 16 * MIB, 0));
    let mgr2 = GpuMemoryManager::with_backend_and_reserve(mock.clone(), 0);
    let p2 = mgr2.alloc_persistent(2 * MIB, 1).unwrap();
    mock.set_fail_next_record_event(Some(Error::Cuda { operation: "cuEventRecord", code: 1 }));
    assert!(matches!(mgr2.free_persistent(p2, 1), Err(Error::Cuda { code: 1, .. })));
    assert!(!mgr2.is_poisoned());
}

#[test]
fn p1_shared_gpu_foreign_pressure_reclaims_own_idle_weights_first_and_evicting_guard() {
    use std::sync::Barrier;

    // Part A: Shared GPU reclaims own idle weights FIRST and drops `reserve_lock` across `mem_info`.
    {
        let backend = Arc::new(StrictEventBackend::new(16 * MIB));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        mgr.set_shared(true);
        mgr.set_vram_cap(Some(12 * MIB));
        let mgr_chk = Arc::clone(&mgr);
        let saw_unlocked = Arc::new(AtomicBool::new(false));
        let saw_c = Arc::clone(&saw_unlocked);
        *backend.on_mem_info.lock().unwrap() = Some(Arc::new(move || {
            assert!(mgr_chk.reserve_lock_is_unlocked(), "reserve_lock must NOT be held across mem_info()");
            saw_c.store(true, Ordering::Release);
        }));

        let w1 = mgr.weight_region(4 * MIB, Arc::new(MockWeightSource::new(1)), None, None).unwrap();
        let w2 = mgr.weight_region(4 * MIB, Arc::new(MockWeightSource::new(2)), None, None).unwrap();
        #[allow(unsafe_code)]
        {
            drop(unsafe { w1.use_on(1) }.unwrap());
            drop(unsafe { w2.use_on(1) }.unwrap());
        }
        backend.inner.set_foreign_used_bytes(6 * MIB); // driver_free = 2 MiB, cap_remaining = 4 MiB

        let p = mgr
            .alloc_persistent(4 * MIB, 1)
            .expect("shared GPU must reclaim own idle weights before ForeignMemoryPressure");
        assert!(saw_unlocked.load(Ordering::Acquire));
        assert_eq!(w1.state(), RegionState::Unmapped);
        assert_eq!(w2.state(), RegionState::Mapped);

        // Pin `w2` so 0 own idle weights remain -> now ForeignMemoryPressure surfaces cleanly!
        #[allow(unsafe_code)]
        let _pin_w2 = unsafe { w2.use_on(1) }.unwrap();
        let err = mgr.alloc_persistent(4 * MIB, 1).expect_err("expected ForeignMemoryPressure");
        assert!(err.is_foreign_pressure() && !err.is_oom());
        mgr.free_persistent(p, 1).unwrap();
        assert_eq!(mgr.trim_fast().unwrap(), 4 * MIB);
    }

    // Part B: Evicting state guard blocks concurrent `use_on` until off-lock `unmap` completes!
    {
        let backend = Arc::new(StrictEventBackend::new(32 * MIB));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let reg = mgr.weight_region(2 * MIB, Arc::new(MockWeightSource::new(9)), None, None).unwrap();
        #[allow(unsafe_code)]
        drop(unsafe { reg.use_on(1) }.unwrap());

        let (eu, ru) = (Arc::new(Barrier::new(2)), Arc::new(Barrier::new(2)));
        let fired = Arc::new(AtomicBool::new(false));
        let (eu_c, ru_c, f_c) = (Arc::clone(&eu), Arc::clone(&ru), Arc::clone(&fired));
        *backend.on_unmap_enter.lock().unwrap() = Some(Arc::new(move |_va| {
            if !f_c.swap(true, Ordering::AcqRel) {
                eu_c.wait();
                ru_c.wait();
            }
        }));

        let (mgr_t, reg_id) = (Arc::clone(&mgr), reg.id());
        let evict_t = std::thread::spawn(move || mgr_t.reclaim_regions(&[reg_id], true));
        eu.wait();
        let reg_t = Arc::clone(&reg);
        let use_t = std::thread::spawn(move || {
            #[allow(unsafe_code)]
            unsafe { reg_t.use_on(1) }
        });
        std::thread::sleep(std::time::Duration::from_millis(15));
        assert_eq!(backend.map_while_mapped.load(Ordering::Acquire), 0);
        ru.wait();
        assert_eq!(evict_t.join().unwrap().unwrap(), 2 * MIB);
        let pin = use_t.join().unwrap().expect("use_on after eviction must succeed");
        assert_eq!(backend.map_while_mapped.load(Ordering::Acquire), 0);
        drop(pin);
    }
}

/// Wrapper backend with configurable pre-existing external VRAM at `open()` (e.g. another
/// process already holding 8 GiB before the first diffusion `Engine` opens `GpuMemoryManager`).
struct PreexistingExternalBackend {
    inner: MockBackend,
    open_free_bytes: usize,
    live_external_bytes: AtomicUsize,
}

impl PreexistingExternalBackend {
    fn new(total_bytes: usize, ctx_overhead: usize, preexisting_bytes: usize) -> Self {
        Self {
            inner: MockBackend::new(0, total_bytes, ctx_overhead),
            open_free_bytes: total_bytes.saturating_sub(preexisting_bytes),
            live_external_bytes: AtomicUsize::new(preexisting_bytes),
        }
    }

    fn set_live_external_bytes(&self, bytes: usize) {
        self.live_external_bytes.store(bytes, Ordering::Release);
    }
}

impl crate::backend::VmmBackend for PreexistingExternalBackend {
    fn device_ordinal(&self) -> i32 {
        self.inner.device_ordinal()
    }
    fn granularity(&self) -> usize {
        self.inner.granularity()
    }
    fn nvml_free_at_open(&self) -> usize {
        self.open_free_bytes
    }
    fn measured_ctx_overhead(&self) -> usize {
        self.inner.measured_ctx_overhead()
    }
    fn reserve_va(&self, bytes: usize) -> Result<u64> {
        self.inner.reserve_va(bytes)
    }
    fn free_va(&self, va: u64, bytes: usize) -> Result<()> {
        self.inner.free_va(va, bytes)
    }
    fn create_physical(&self, bytes: usize) -> Result<u64> {
        let (free, _) = self.mem_info()?;
        if bytes > free {
            return Err(Error::OutOfMemory {
                requested_bytes: bytes,
            });
        }
        self.inner.create_physical(bytes)
    }
    fn map(&self, va: u64, bytes: usize, handle: u64) -> Result<()> {
        self.inner.map(va, bytes, handle)
    }
    fn unmap(&self, va: u64, bytes: usize) -> Result<()> {
        self.inner.unmap(va, bytes)
    }
    fn release_physical(&self, handle: u64) -> Result<()> {
        self.inner.release_physical(handle)
    }
    fn record_event(&self, stream: u64) -> Result<u64> {
        self.inner.record_event(stream)
    }
    fn query_event(&self, event: u64) -> Result<bool> {
        self.inner.query_event(event)
    }
    fn sync_event(&self, event: u64) -> Result<()> {
        self.inner.sync_event(event)
    }
    fn destroy_event(&self, event: u64) -> Result<()> {
        self.inner.destroy_event(event)
    }
    fn stream_wait_event(&self, stream: u64, event: u64) -> Result<()> {
        self.inner.stream_wait_event(stream, event)
    }
    fn stream_is_capturing(&self, stream: u64) -> Result<bool> {
        self.inner.stream_is_capturing(stream)
    }
    fn ctx_synchronize(&self) -> Result<()> {
        self.inner.ctx_synchronize()
    }
    fn copy_dtoh_sync(&self, dst: &mut [u8], src_va: u64, stream: u64) -> Result<()> {
        self.inner.copy_dtoh_sync(dst, src_va, stream)
    }
    fn copy_htod_sync(&self, dst_va: u64, src: &[u8], stream: u64) -> Result<()> {
        self.inner.copy_htod_sync(dst_va, src, stream)
    }
    fn memset_async(&self, dst_va: u64, value: u8, bytes: usize, stream: u64) -> Result<()> {
        self.inner.memset_async(dst_va, value, bytes, stream)
    }
    fn mem_info(&self) -> Result<(usize, usize)> {
        let (inner_free, total) = self.inner.mem_info()?;
        let ext = self.live_external_bytes.load(Ordering::Acquire);
        Ok((inner_free.saturating_sub(ext), total))
    }
    fn nvml_free_bytes(&self) -> Option<u64> {
        self.mem_info().ok().map(|(free, _)| free as u64)
    }
    fn nvml_process_used_bytes(&self, pid: u32) -> Option<u64> {
        self.inner.nvml_process_used_bytes(pid)
    }
    fn device_graph_mem_trim(&self) -> Result<()> {
        self.inner.device_graph_mem_trim()
    }
}

#[test]
fn finding4_and_finding9_warm_lease_release_and_continuous_ensure_mapped_leased() {
    use std::sync::Barrier;

    // Part A (Finding #4): While a warm context holds a `ScratchUseGuard` lease & weight `Pin`,
    // Rung 2 & Rung 3 cannot reclaim them; once idle leases & pins are released at end-of-run,
    // Rung 2 evicts cold weights and Rung 3 trims idle scratch while preserving `base_va`, and
    // `ensure_mapped_leased` remaps at the identical `base_va` with a continuously held lease.
    {
        let backend = Arc::new(MockBackend::new(0, 8 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let arena_a = mgr.scratch_arena_on_stream(16 * MIB, 1).unwrap();
        let base_va = arena_a.base_va();
        let weight_a = mgr
            .weight_region(4 * MIB, Arc::new(MockWeightSource::new(1)), Some("model-a"), None)
            .unwrap();

        let lease_a = arena_a
            .ensure_mapped_leased(4 * MIB)
            .unwrap()
            .expect("4 MiB fits in 16 MiB VA window");
        assert!(arena_a.is_in_use());
        #[allow(unsafe_code)]
        let pin_a = unsafe { weight_a.use_on(1) }.unwrap();

        // While Model A's run leases/pins are held, Rung 2 & Rung 3 reclaim 0 B.
        let blocked = mgr.reclaim(8 * MIB).unwrap();
        assert_eq!(blocked.reclaimed_bytes, 0);
        assert_eq!(arena_a.mapped_bytes(), 4 * MIB);
        assert_eq!(weight_a.state(), RegionState::Pinned);

        // End of Model A run: release idle leases & auto-pins while preserving fixed VA.
        drop(lease_a);
        drop(pin_a);
        assert!(!arena_a.is_in_use());

        // Model B triggers reclaim: Rung 2 evicts Model A's weight, Rung 3 trims Model A's scratch.
        let rep = mgr.reclaim(8 * MIB).unwrap();
        assert_eq!(rep.rung2_bytes, 4 * MIB);
        assert_eq!(rep.rung3_bytes, 4 * MIB);
        assert_eq!(weight_a.state(), RegionState::Unmapped);
        assert_eq!(arena_a.mapped_bytes(), 0);
        assert_eq!(arena_a.base_va(), base_va, "fixed VA must never change");

        // Next Model A run: `remap_high_water_leased` remaps at identical VA & holds lease.
        let lease_a2 = arena_a
            .remap_high_water_leased()
            .unwrap()
            .expect("remap high water must return active lease");
        assert!(arena_a.is_in_use());
        assert_eq!(arena_a.base_va(), base_va);
        assert_eq!(arena_a.mapped_bytes(), 4 * MIB);
        assert_eq!(mgr.reclaim(4 * MIB).unwrap().reclaimed_bytes, 0);
        drop(lease_a2);
    }

    // Part B (Finding #9): `ensure_mapped_leased` acquires the lease BEFORE checking/mapping and
    // linearizes against a concurrent Rung 3 `trim_tail_if_idle` mid-unmap so kernels can never
    // observe unmapped pages!
    {
        let backend = Arc::new(StrictEventBackend::new(16 * MIB));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let arena = Arc::new(mgr.scratch_arena_on_stream(16 * MIB, 1).unwrap());
        let g = arena.ensure_mapped_leased(4 * MIB).unwrap().unwrap();
        drop(g); // arena is now idle with 4 MiB mapped

        // Pause Rung 3 right inside `backend.unmap()` while holding `arena.inner`.
        let (enter_b, release_b) = (Arc::new(Barrier::new(2)), Arc::new(Barrier::new(2)));
        let fired = Arc::new(AtomicBool::new(false));
        let (eb, rb, fc) = (Arc::clone(&enter_b), Arc::clone(&release_b), Arc::clone(&fired));
        *backend.on_unmap_enter.lock().unwrap() = Some(Arc::new(move |_va| {
            if !fc.swap(true, Ordering::AcqRel) {
                eb.wait();
                rb.wait();
            }
        }));

        let mgr_r = Arc::clone(&mgr);
        let reclaim_t = std::thread::spawn(move || mgr_r.reclaim(4 * MIB));
        enter_b.wait();

        // While Rung 3 is mid-unmap on `arena`, another thread calls `ensure_mapped_leased(4 MiB)`.
        // Because `acquire_use()` linearizes against `inner` on `0 -> 1`, it MUST wait for the
        // in-flight trim to finish, observe the post-trim mapped size, and remap 4 MiB cleanly!
        let arena_t = Arc::clone(&arena);
        let grow_t = std::thread::spawn(move || arena_t.ensure_mapped_leased(4 * MIB));
        std::thread::sleep(std::time::Duration::from_millis(15));
        release_b.wait();

        let rep = reclaim_t.join().unwrap().unwrap();
        assert!(rep.rung3_bytes >= 2 * MIB);
        let lease = grow_t
            .join()
            .unwrap()
            .unwrap()
            .expect("ensure_mapped_leased must succeed and return active lease");
        assert!(arena.is_in_use());
        assert_eq!(
            arena.mapped_bytes(),
            4 * MIB,
            "ensure_mapped_leased must never return with unmapped pages after concurrent trim"
        );
        // Rung 3 cannot trim while `lease` is held.
        assert_eq!(mgr.reclaim(4 * MIB).unwrap().reclaimed_bytes, 0);
        assert_eq!(arena.mapped_bytes(), 4 * MIB);
        drop(lease);
    }
}

/// Captured graphs and kernels' code take from the slack what the driver doesn't need, so a plan that fits goes on fitting. What
/// is more than that lowers the ceiling, and the driver's room is what is free, or what a cap leaves.
#[test]
fn graphs_and_code_lie_in_the_slack_but_for_the_drivers_room() {
    let backend = Arc::new(PreexistingExternalBackend::new(24 * GIB, 250 * MIB, 8 * GIB));
    let mgr = GpuMemoryManager::with_backend(backend.clone());
    mgr.record_baseline_overhead(250 * MIB);
    let fits = 16 * GIB - MEASURED_BASELINE_SLACK_BYTES - 250 * MIB;
    assert_eq!(mgr.usable_capacity_bytes(), fits);
    let model = mgr.alloc_persistent(fits - 100 * MIB, 1).unwrap();
    let unused = mgr.usable_capacity_bytes() - mgr.tracked_resident_bytes();
    assert!(unused >= 90 * MIB);

    let holds = MEASURED_BASELINE_SLACK_BYTES - DRIVER_ROOM_BYTES;
    backend.inner.set_extra_driver_used_bytes(holds);
    mgr.debit_external_vram(ExternalVramKind::GraphExec, 7, (holds - 8 * MIB) as u64);
    mgr.debit_external_vram(ExternalVramKind::ModuleCode, 7, 8 * MIB as u64);
    assert_eq!(mgr.usable_capacity_bytes(), fits, "they lie in the slack");
    assert_eq!(mgr.driver_room_bytes() - unused, DRIVER_ROOM_BYTES, "beside a full plan the driver keeps its room");
    // Then no more graphs where the plan needs the rest again, but some where it leaves more than the driver needs.
    assert_eq!(mgr.room_for_graphs(), unused - DRIVER_ROOM_BYTES);
    // On a card that is shared as well, a user's own, where what is really free decides beside the ceiling.
    for shared in [false, true] {
        mgr.set_shared(shared);
        assert_eq!(mgr.free_bytes(), unused);
        let more = mgr.alloc_persistent(unused - 50 * MIB, 1).unwrap();
        assert_eq!(mgr.room_for_graphs(), 0);
        mgr.free_persistent(more, 1).unwrap();
        mgr.trim_fast().unwrap();
    }
    mgr.set_shared(false);
    mgr.free_persistent(model, 1).unwrap();
    mgr.trim_fast().unwrap();
    assert_eq!(mgr.tracked_resident_bytes(), 0);

    backend.inner.set_extra_driver_used_bytes(holds + 100 * MIB);
    mgr.debit_external_vram(ExternalVramKind::GraphExec, 7, (holds + 92 * MIB) as u64);
    assert_eq!(mgr.usable_capacity_bytes(), fits - 100 * MIB, "the slack holds no more");
    assert_eq!(mgr.driver_room_bytes() - mgr.usable_capacity_bytes(), DRIVER_ROOM_BYTES);

    mgr.set_vram_cap(Some(6 * GIB));
    assert_eq!(mgr.driver_room_bytes(), 6 * GIB - 250 * MIB - holds - 100 * MIB, "a cap counts what is Cozy's own");
    mgr.credit_external_vram(ExternalVramKind::GraphExec, 7);
    mgr.credit_external_vram(ExternalVramKind::ModuleCode, 7);
    assert_eq!(mgr.usable_capacity_bytes(), 6 * GIB - MEASURED_BASELINE_SLACK_BYTES - 250 * MIB);
}

#[test]
fn finding6_effective_ceiling_no_double_subtraction_and_recovers_on_external_exit() {
    // 1. Dedicated 24 GiB GPU with a pre-existing external process holding 8 GiB at `open()`:
    {
        let backend = Arc::new(PreexistingExternalBackend::new(
            24 * GIB,
            250 * MIB,
            8 * GIB,
        ));
        let mgr = GpuMemoryManager::with_backend(backend.clone());
        let slack0 = FALLBACK_PHYSICAL_RESERVE_BYTES;

        // Before the pre-existing allocation is debited as own external VRAM:
        // `nvml_free_at_open == 16 GiB`, `LibraryBaseline == 250 MiB`.
        assert_eq!(mgr.usable_capacity_bytes(), 16 * GIB - slack0 - 250 * MIB);

        // Debiting the pre-existing 8 GiB as own external VRAM MUST NOT double-subtract down to 8 GiB!
        mgr.debit_external_vram(ExternalVramKind::NcclComm, 0, (8 * GIB) as u64);
        assert_eq!(
            mgr.usable_capacity_bytes(),
            16 * GIB - slack0 - 250 * MIB,
            "pre-existing external VRAM MUST NOT be subtracted twice"
        );

        // `measure_baseline_overhead` after eager cuBLAS/cuDNN (+150 MiB -> 400 MiB total)
        // must still measure exact 400 MiB even with the pre-existing allocation already debited!
        backend.inner.set_extra_driver_used_bytes(150 * MIB);
        let measured = mgr.measure_baseline_overhead();
        assert_eq!(measured, 400 * MIB);
        assert_eq!(
            mgr.usable_capacity_bytes(),
            16 * GIB - MEASURED_BASELINE_SLACK_BYTES - 400 * MIB
        );

        // Explicit `--vram-cap 12 GiB` covers whole Cozy footprint (`usable + external + baseline + slack == 12 GiB`):
        mgr.set_vram_cap(Some(12 * GIB));
        assert_eq!(
            mgr.usable_capacity_bytes(),
            12 * GIB - MEASURED_BASELINE_SLACK_BYTES - 8 * GIB - 400 * MIB
        );

        // The allocation is freed and `credit_external_vram(NcclComm, 0)` runs:
        // Under 12 GiB cap, recovers full 8 GiB up to 12 GiB cap!
        backend.set_live_external_bytes(0);
        let credited = mgr.credit_external_vram(ExternalVramKind::NcclComm, 0);
        assert_eq!(credited, (8 * GIB) as u64);
        assert_eq!(
            mgr.usable_capacity_bytes(),
            12 * GIB - MEASURED_BASELINE_SLACK_BYTES - 400 * MIB
        );

        // Clearing cap recovers the full 24 GiB physical card without restarting the worker!
        mgr.set_vram_cap(None);
        assert_eq!(
            mgr.usable_capacity_bytes(),
            24 * GIB - MEASURED_BASELINE_SLACK_BYTES - 400 * MIB
        );
    }

    // 2. Pre-existing external VRAM exiting without explicit credit still recovers on `free_bytes()`:
    {
        let backend = Arc::new(PreexistingExternalBackend::new(24 * GIB, 0, 8 * GIB));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        assert_eq!(mgr.usable_capacity_bytes(), 16 * GIB);
        let epoch_before = mgr.room_epoch();
        backend.set_live_external_bytes(0);
        assert_eq!(mgr.free_bytes(), 24 * GIB);
        assert_eq!(mgr.usable_capacity_bytes(), 24 * GIB);
        assert!(mgr.room_epoch() > epoch_before);
    }

    // 3. Shared GPU with pre-existing Xorg (1 GiB) + pre-existing external allocation (8 GiB):
    //    debiting it removes double-subtraction while preserving Xorg exclusion AND post-open
    //    `Error::ForeignMemoryPressure` semantics!
    {
        let backend = Arc::new(PreexistingExternalBackend::new(24 * GIB, 0, 9 * GIB));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        mgr.set_shared(true);
        assert_eq!(mgr.usable_capacity_bytes(), 15 * GIB);

        // Debit 8 GiB -> only 1 GiB (Xorg) remains unaccounted; usable stays 15 GiB!
        mgr.debit_external_vram(ExternalVramKind::NcclComm, 0, (8 * GIB) as u64);
        assert_eq!(mgr.usable_capacity_bytes(), 15 * GIB);

        // The allocation is freed (only 1 GiB Xorg remains live) -> usable recovers to 23 GiB!
        backend.set_live_external_bytes(1 * GIB);
        mgr.credit_external_vram(ExternalVramKind::NcclComm, 0);
        assert_eq!(mgr.usable_capacity_bytes(), 23 * GIB);

        // Post-open foreign surge (22 GiB foreign -> only 1 GiB driver free) MUST NOT shrink
        // usable_capacity below 23 GiB; it must surface typed `Error::ForeignMemoryPressure`.
        backend.inner.set_foreign_used_bytes(22 * GIB);
        assert_eq!(mgr.free_bytes(), 1 * GIB);
        assert_eq!(mgr.usable_capacity_bytes(), 23 * GIB);
        let err = mgr
            .alloc_persistent(2 * GIB, 1)
            .expect_err("post-open foreign surge on shared GPU must raise ForeignMemoryPressure");
        assert!(err.is_foreign_pressure());
    }
}

#[test]
fn finding7_per_stream_trim_fast_reclaim_regions_and_acquire_with_reclaim() {
    const STREAM_A: u64 = 101;
    const STREAM_B: u64 = 202;

    let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    let owner_b = mgr.register_owner("lane-b");

    // Seed completed persistent frees on STREAM_A and STREAM_B, plus idle weights for owner_b.
    let p_a = mgr.alloc_persistent(2 * MIB, STREAM_A).unwrap();
    let p_b = mgr.alloc_persistent(2 * MIB, STREAM_B).unwrap();
    mgr.free_persistent(p_a, STREAM_A).unwrap();
    mgr.free_persistent(p_b, STREAM_B).unwrap();

    let w_b1 = owner_b
        .weight_region(4 * MIB, Arc::new(MockWeightSource::new(1)), None)
        .unwrap();
    let w_b2 = owner_b
        .weight_region(4 * MIB, Arc::new(MockWeightSource::new(2)), None)
        .unwrap();
    #[allow(unsafe_code)]
    {
        drop(unsafe { w_b1.use_on(STREAM_B) }.unwrap());
        drop(unsafe { w_b2.use_on(STREAM_B) }.unwrap());
    }

    // Enter capture strictly on STREAM_A.
    let _cap_a = mgr.enter_capture(STREAM_A).unwrap();

    // Global & STREAM_A-scoped calls MUST fail closed with `CaptureMap`.
    assert!(matches!(mgr.trim_fast(), Err(Error::CaptureMap { .. })));
    assert!(matches!(
        mgr.trim_fast_on_stream(STREAM_A),
        Err(Error::CaptureMap { .. })
    ));
    assert!(matches!(
        mgr.reclaim_regions(&[w_b1.id()], true),
        Err(Error::CaptureMap { .. })
    ));
    assert!(matches!(
        mgr.reclaim_regions_on_stream(&[w_b1.id()], true, STREAM_A),
        Err(Error::CaptureMap { .. })
    ));
    assert!(matches!(
        mgr.acquire_with_reclaim_on_stream(2 * MIB, STREAM_A, || Err::<(), _>(
            Error::OutOfMemory {
                requested_bytes: 2 * MIB
            }
        )),
        Err(Error::CaptureMap { .. })
    ));

    // 1. `trim_fast_on_stream(STREAM_B)` succeeds while STREAM_A captures, freeing STREAM_B's
    //    2 MiB completed slab while skipping STREAM_A's 2 MiB slab!
    let trimmed_b = mgr.trim_fast_on_stream(STREAM_B).unwrap();
    assert_eq!(trimmed_b, 2 * MIB);

    // 2. `reclaim_regions_on_stream(..., STREAM_B)` evicts w_b1 while STREAM_A captures!
    let evicted_b1 = mgr
        .reclaim_regions_on_stream(&[w_b1.id()], true, STREAM_B)
        .unwrap();
    assert_eq!(evicted_b1, 4 * MIB);
    assert_eq!(w_b1.state(), RegionState::Unmapped);
    assert_eq!(w_b2.state(), RegionState::Mapped);

    // 3. `acquire_with_reclaim_on_stream(..., STREAM_B)` triggers Rung 2 on OOM and retries!
    let mut attempts = 0usize;
    let acquired = mgr
        .acquire_with_reclaim_on_stream(4 * MIB, STREAM_B, || {
            attempts += 1;
            if attempts == 1 {
                Err(Error::OutOfMemory {
                    requested_bytes: 4 * MIB,
                })
            } else {
                Ok(42usize)
            }
        })
        .unwrap();
    assert_eq!(acquired, 42);
    assert_eq!(attempts, 2);
    assert_eq!(w_b2.state(), RegionState::Unmapped);

    // 4. `OwnerHandle::demote_to_host_on_stream(STREAM_B)` and `ensure_free_vram_on_stream` work!
    #[allow(unsafe_code)]
    drop(unsafe { w_b1.use_on(STREAM_B) }.unwrap());
    assert_eq!(owner_b.demote_to_host_on_stream(STREAM_B).unwrap(), 4 * MIB);
    assert_eq!(w_b1.state(), RegionState::Unmapped);

    #[allow(unsafe_code)]
    drop(unsafe { w_b2.use_on(STREAM_B) }.unwrap());
    let freed_hdr = mgr.ensure_free_vram_on_stream(14 * MIB, STREAM_B).unwrap();
    assert_eq!(freed_hdr, 4 * MIB);
    assert_eq!(w_b2.state(), RegionState::Unmapped);

    // Once STREAM_A exits capture, STREAM_A's skipped 2 MiB slab reclaims cleanly.
    drop(_cap_a);
    assert_eq!(mgr.trim_fast().unwrap(), 2 * MIB);
}

#[test]
fn protect_reclaim_regions_preserves_incoming_warm_weights_across_rungs() {
    let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend, 0);

    let w_incoming = mgr
        .weight_region(4 * MIB, Arc::new(MockWeightSource::new(1)), Some("incoming"), None)
        .unwrap();
    let w_sibling = mgr
        .weight_region(4 * MIB, Arc::new(MockWeightSource::new(2)), Some("sibling"), None)
        .unwrap();

    // Load incoming FIRST so it has an OLDER LRU sequence than sibling!
    #[allow(unsafe_code)]
    {
        drop(unsafe { w_incoming.use_on(0) }.unwrap());
        drop(unsafe { w_sibling.use_on(0) }.unwrap());
    }
    assert_eq!(w_incoming.state(), RegionState::Mapped);
    assert_eq!(w_sibling.state(), RegionState::Mapped);

    let last_resort_calls = Arc::new(AtomicUsize::new(0));
    let lr_clone = Arc::clone(&last_resort_calls);
    let _donor = mgr.register_hook(Arc::new(FnReclaimHook::new(
        "test-last-resort-donor",
        HookPriority::LastResort,
        move |target| {
            lr_clone.fetch_add(1, Ordering::AcqRel);
            target
        },
    )));

    // 1. Protect incoming's region: even though incoming is older LRU, ensure_free_vram MUST evict
    //    sibling first and never touch incoming or the LastResort donor.
    let protect = mgr.protect_regions(&[w_incoming.id()]);
    let freed1 = mgr.ensure_free_vram(12 * MIB).unwrap();
    assert_eq!(freed1, 4 * MIB);
    assert_eq!(w_sibling.state(), RegionState::Unmapped);
    assert_eq!(w_incoming.state(), RegionState::Mapped);
    assert_eq!(last_resort_calls.load(Ordering::Acquire), 0);

    // 2. Ask for even more headroom while incoming is still protected: Rung 2 & Rung 4 MUST skip
    //    incoming and invoke the LastResort donor hook instead of wiping incoming warm weights.
    let freed2 = mgr.ensure_free_vram(16 * MIB).unwrap();
    assert_eq!(freed2, 4 * MIB);
    assert_eq!(w_incoming.state(), RegionState::Mapped);
    assert_eq!(last_resort_calls.load(Ordering::Acquire), 1);

    // 3. Dropping the guard restores normal evictability.
    drop(protect);
    let report = mgr.reclaim(4 * MIB).unwrap();
    assert_eq!(report.reclaimed_bytes, 4 * MIB);
    assert_eq!(w_incoming.state(), RegionState::Unmapped);
}

fn seed_unpinned_regions(
    mgr: &Arc<GpuMemoryManager>,
    count: u8,
    bytes: usize,
) -> Vec<Arc<crate::weights::WeightRegion>> {
    (0..count)
        .map(|i| {
            let r = mgr
                .weight_region(bytes, Arc::new(MockWeightSource::new(i + 1)), None, None)
                .unwrap();
            #[allow(unsafe_code)]
            drop(unsafe { r.use_on(1) }.unwrap());
            r
        })
        .collect()
}

#[test]
fn kogorou_overceiling_deficit_use_on_evicts_two_regions_and_succeeds() {
    const DEFICIT: usize = 320 * 1024; // 385,875,968 - 385,548,288
    let backend = Arc::new(MockBackend::new(0, 18 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 2 * MIB);
    assert!(!mgr.is_shared());
    let regions = seed_unpinned_regions(&mgr, 4, 4 * MIB);
    backend.set_extra_driver_used_bytes(DEFICIT);
    assert_eq!(mgr.free_bytes(), 0);
    assert_eq!(mgr.usable_capacity_bytes(), 16 * MIB - DEFICIT);

    let incoming = mgr
        .weight_region(4 * MIB, Arc::new(MockWeightSource::new(99)), None, None)
        .unwrap();
    #[allow(unsafe_code)]
    let _pin = unsafe { incoming.use_on(1) }
        .expect("use_on must cover over-ceiling deficit + request by evicting 2 regions");
    assert_eq!(regions[0].state(), RegionState::Unmapped);
    assert_eq!(regions[1].state(), RegionState::Unmapped);
    assert_eq!(regions[2].state(), RegionState::Mapped);
    assert_eq!(regions[3].state(), RegionState::Mapped);
    assert!(mgr.tracked_resident_bytes() <= mgr.usable_capacity_bytes());
}

#[test]
fn ensure_free_vram_reclaims_overceiling_deficit_plus_target() {
    const DEFICIT: usize = 320 * 1024;
    let backend = Arc::new(MockBackend::new(0, 18 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 2 * MIB);
    let _regions = seed_unpinned_regions(&mgr, 4, 4 * MIB);
    backend.set_extra_driver_used_bytes(DEFICIT);
    assert_eq!(mgr.free_bytes(), 0);

    assert_eq!(mgr.ensure_free_vram(4 * MIB).unwrap(), 8 * MIB);
    assert_eq!(mgr.free_bytes(), 8 * MIB - DEFICIT);
}

#[test]
fn reserve_vram_with_reclaim_all_pinned_genuine_oom_and_last_resort_ceiling_refresh() {
    let backend = Arc::new(MockBackend::new(0, 18 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 2 * MIB);
    let calls = Arc::new(AtomicUsize::new(0));
    let c = Arc::clone(&calls);
    let guard = mgr.register_hook(Arc::new(FnReclaimHook::new(
        "zero-progress-probe",
        HookPriority::LastResort,
        move |_| {
            c.fetch_add(1, Ordering::AcqRel);
            0
        },
    )));
    let pins: Vec<_> = (0..4u8)
        .map(|i| {
            let r = mgr
                .weight_region(4 * MIB, Arc::new(MockWeightSource::new(i + 1)), None, None)
                .unwrap();
            #[allow(unsafe_code)]
            unsafe { r.use_on(1) }.unwrap()
        })
        .collect();
    let extra = mgr
        .weight_region(4 * MIB, Arc::new(MockWeightSource::new(99)), None, None)
        .unwrap();
    #[allow(unsafe_code)]
    let err = unsafe { extra.use_on(1) }.err().expect("expected Exhausted");
    assert!(matches!(err, Error::Exhausted { requested_bytes, available_bytes: 0 } if requested_bytes == 4 * MIB));
    assert_eq!(calls.load(Ordering::Acquire), 1, "genuine OOM must not spin");
    drop((guard, pins));

    // Part B: LastResort hook freeing external driver VRAM refreshes ceiling before retry.
    backend.set_extra_driver_used_bytes(4 * MIB);
    assert_eq!(mgr.free_bytes(), 12 * MIB);
    let pins3: Vec<_> = (0..3u8)
        .map(|i| {
            let r = mgr
                .weight_region(4 * MIB, Arc::new(MockWeightSource::new(i + 10)), None, None)
                .unwrap();
            #[allow(unsafe_code)]
            unsafe { r.use_on(1) }.unwrap()
        })
        .collect();
    let b_hook = Arc::clone(&backend);
    let _lr = mgr.register_hook(Arc::new(FnReclaimHook::new(
        "release-driver-exec",
        HookPriority::LastResort,
        move |_| {
            b_hook.set_extra_driver_used_bytes(0);
            4 * MIB
        },
    )));
    #[allow(unsafe_code)]
    let _pin_extra = unsafe { extra.use_on(1) }.expect("LastResort ceiling refresh must allow retry");
    assert_eq!(mgr.usable_capacity_bytes(), 16 * MIB);
    drop(pins3);
}

#[test]
fn prefix_pin_50_block_cyclic_scan_eliminates_belady_thrash_and_reuses_warm() {
    // Part A: 50 blocks (2 MiB each = 100 MiB) scanned cyclically for 8 steps with 34-block
    // prefix + 1 streaming slot (35-block VRAM = 70 MiB), WITHOUT any active `LoopPlan`
    // (proving persistent `PinClass::LoopPrefix` + `PinClass::StreamTail` ring eviction):
    //   - Cold 8-step run: 50 (step 0) + 7 * 16 = 162 fills (exact Belady OPT vs 400 naive LRU!)
    //   - 0 evictions of blocks `0..34`!
    //   - Warm Request #2 (8 steps): 0 refills of blocks `0..34`, 16 * 8 = 128 fills total!
    //   - Pending consumer fences on `StreamTail` NEVER escalate to Rung 3 (`WarmCache` hook
    //     calls == 0, idle `ScratchArena` untouched -> 0 graph invalidations)!
    {
        let block_bytes = 2 * MIB;
        let backend = Arc::new(MockBackend::new(0, 35 * block_bytes, 0));
        backend.set_events_start_pending(true);
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);

        let warm_hook_calls = Arc::new(AtomicUsize::new(0));
        let wh = Arc::clone(&warm_hook_calls);
        let _warm_guard = mgr.register_hook(Arc::new(FnReclaimHook::new(
            "graph_cache_probe",
            HookPriority::WarmCache,
            move |_| {
                wh.fetch_add(1, Ordering::Relaxed);
                0
            },
        )));

        let mut sources = Vec::with_capacity(50);
        let mut regions = Vec::with_capacity(50);
        for i in 0..50usize {
            let src = Arc::new(MockWeightSource::new(i as u8));
            let reg = mgr
                .weight_region(block_bytes, src.clone(), Some("h3-block"), None)
                .unwrap();
            sources.push(src);
            regions.push(reg);
        }
        let ids: Vec<RegionId> = regions.iter().map(|r| r.id()).collect();

        let summary = mgr.pin_loop_prefix(&ids, 35 * block_bytes);
        assert_eq!(summary.total_regions, 50);
        assert_eq!(summary.pinned_count, 34);
        assert_eq!(summary.streamed_count, 16);
        assert_eq!(summary.prefix_pinned_bytes, 34 * block_bytes);
        assert_eq!(summary.tail_streamed_bytes, 16 * block_bytes);
        assert!(!summary.full_resident);

        let st0 = mgr.stats();
        assert_eq!(st0.prefix_pinned_bytes, 34 * block_bytes);
        assert_eq!(st0.tail_streamed_bytes, 16 * block_bytes);

        // Cold Request #1: 8 steps × 50 blocks, fencing every block on compute stream 1.
        for step in 0..8usize {
            let fills_before = mgr.stats().fills;
            for reg in &regions {
                #[allow(unsafe_code)]
                let pin = unsafe { reg.use_on(1) }.unwrap();
                #[allow(unsafe_code)]
                let _ = unsafe { pin.into_fenced_region(&[1]) };
            }
            let step_fills = mgr.stats().fills - fills_before;
            if step == 0 {
                assert_eq!(step_fills, 50, "cold step 0 fills all 50 blocks once");
            } else {
                assert_eq!(
                    step_fills, 16,
                    "steady step {step} must refill <= 16 StreamTail blocks (exact Belady OPT)"
                );
            }
        }

        let after_cold = mgr.stats();
        assert_eq!(after_cold.fills, 162, "total cold fills must be 50 + 7*16 = 162");
        assert_eq!(
            after_cold.warm_reuse_hits,
            (34 * 7) as u64,
            "every steady-state prefix access must record a warm reuse hit"
        );
        assert_eq!(
            warm_hook_calls.load(Ordering::Relaxed),
            0,
            "pending-fence StreamTail pacing must NEVER escalate to Rung 3 WarmCache"
        );
        for (idx, reg) in regions[..34].iter().enumerate() {
            assert_eq!(
                backend.unmap_count(reg.ptr()),
                0,
                "LoopPrefix block {idx} must NEVER be evicted"
            );
            assert_eq!(sources[idx].fill_count.load(Ordering::Relaxed), 1);
            assert!(reg.holds_contents());
        }

        // Warm Request #2: 8 more steps × 50 blocks -> 0 refills of blocks `0..34`!
        let fills_before_warm = mgr.stats().fills;
        let warm_hits_before = mgr.stats().warm_reuse_hits;
        for _step in 0..8usize {
            for reg in &regions {
                #[allow(unsafe_code)]
                let pin = unsafe { reg.use_on(1) }.unwrap();
                #[allow(unsafe_code)]
                let _ = unsafe { pin.into_fenced_region(&[1]) };
            }
        }
        assert_eq!(
            mgr.stats().fills - fills_before_warm,
            (16 * 8) as u64,
            "warm request must refill ONLY the 16 StreamTail blocks per step"
        );
        assert_eq!(
            mgr.stats().warm_reuse_hits - warm_hits_before,
            (34 * 8) as u64
        );
        for (idx, reg) in regions[..34].iter().enumerate() {
            assert_eq!(
                sources[idx].fill_count.load(Ordering::Relaxed),
                1,
                "LoopPrefix block {idx} must have 0 refills on Warm Request #2"
            );
            assert_eq!(backend.unmap_count(reg.ptr()), 0);
        }
        assert_eq!(warm_hook_calls.load(Ordering::Relaxed), 0);
    }

    // Part B: Strict 34-block total VRAM capacity (33 `LoopPrefix` blocks `0..33` + 1 stream slot):
    // proves exact Belady OPT (`17` refills/step, `169` cold fills vs `400` naive LRU, `0`
    // evictions of blocks `0..33`, and `0` refills of blocks `0..33` on Warm Request #2).
    {
        let block_bytes = 2 * MIB;
        let backend = Arc::new(MockBackend::new(0, 34 * block_bytes, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let mut sources = Vec::with_capacity(50);
        let mut regions = Vec::with_capacity(50);
        for i in 0..50usize {
            let src = Arc::new(MockWeightSource::new(i as u8));
            let reg = mgr
                .weight_region(block_bytes, src.clone(), Some("h3-34"), None)
                .unwrap();
            sources.push(src);
            regions.push(reg);
        }
        let ids: Vec<RegionId> = regions.iter().map(|r| r.id()).collect();
        let summary = mgr.pin_loop_prefix(&ids, 34 * block_bytes);
        assert_eq!(summary.pinned_count, 33);
        assert_eq!(summary.streamed_count, 17);

        for _step in 0..8usize {
            for reg in &regions {
                #[allow(unsafe_code)]
                drop(unsafe { reg.use_on(1) }.unwrap());
            }
        }
        assert_eq!(mgr.stats().fills, (50 + 7 * 17) as u64);
        for (idx, reg) in regions[..33].iter().enumerate() {
            assert_eq!(backend.unmap_count(reg.ptr()), 0);
            assert_eq!(sources[idx].fill_count.load(Ordering::Relaxed), 1);
        }
        let warm_start = mgr.stats().fills;
        for _step in 0..8usize {
            for reg in &regions {
                #[allow(unsafe_code)]
                drop(unsafe { reg.use_on(1) }.unwrap());
            }
        }
        assert_eq!(mgr.stats().fills - warm_start, (17 * 8) as u64);
        for (idx, src) in sources[..33].iter().enumerate() {
            assert_eq!(
                src.fill_count.load(Ordering::Relaxed),
                1,
                "block {idx} in 0..33 must have 0 refills on warm run"
            );
        }
    }
}

#[test]
fn loop_plan_lookahead_streams_tail_without_rung3_or_prefix_eviction() {
    // Production path: `LoopPlan::activate` sizes the prefix, the lookahead worker fills block
    // `i + 1` while block `i` is pinned, and each pin is released behind a pending consumer fence.
    struct AheadSource {
        fills: AtomicUsize,
    }
    #[allow(unsafe_code)]
    impl Source for AheadSource {
        fn fill(&self, fill: Fill, consumer: Option<u64>) -> Result<Option<Pin>> {
            self.fills.fetch_add(1, Ordering::Relaxed);
            let pin = unsafe { fill.commit_completed() }?;
            Ok(consumer.map(|_| pin))
        }
        fn ahead(&self) -> bool {
            true
        }
    }

    let block = 2 * MIB;
    let backend = Arc::new(MockBackend::new(0, 35 * block, 0));
    backend.set_events_start_pending(true);
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    let warm_calls = Arc::new(AtomicUsize::new(0));
    let wc = Arc::clone(&warm_calls);
    let _warm = mgr.register_hook(Arc::new(FnReclaimHook::new(
        "graph_cache_probe",
        HookPriority::WarmCache,
        move |_| {
            wc.fetch_add(1, Ordering::Relaxed);
            0
        },
    )));

    let sources: Vec<Arc<AheadSource>> = (0..50)
        .map(|_| {
            Arc::new(AheadSource {
                fills: AtomicUsize::new(0),
            })
        })
        .collect();
    let regions: Vec<_> = sources
        .iter()
        .map(|src| mgr.weight_region(block, src.clone(), None, None).unwrap())
        .collect();
    let plan =
        LoopPlan::new_on_manager(Arc::clone(&mgr), vec![("denoise".into(), regions.clone())])
            .unwrap();
    plan.activate("denoise").unwrap();
    let prefix = regions
        .iter()
        .take_while(|r| r.pin_class() == crate::regime::PinClass::LoopPrefix)
        .count();
    assert_eq!(
        prefix, 33,
        "35 blocks of VRAM keep 2 stream slots: pinned + prefetch"
    );

    let total_fills = || -> usize {
        sources
            .iter()
            .map(|s| s.fills.load(Ordering::Relaxed))
            .sum()
    };
    let run_step = || {
        for reg in &regions {
            #[allow(unsafe_code)]
            let pin = unsafe { reg.use_on(1) }.unwrap();
            mgr.ahead_worker().wait_settled();
            #[allow(unsafe_code)]
            let _ = unsafe { pin.into_fenced_region(&[1]) };
        }
    };
    for step in 0..4 {
        let before = total_fills();
        run_step();
        // A prefetch deeper than the free slots would evict a block needed sooner (> 17).
        let expected = if step == 0 { 50 } else { 17 };
        assert_eq!(total_fills() - before, expected, "step {step} fills");
    }
    assert_eq!(
        warm_calls.load(Ordering::Relaxed),
        0,
        "prefetch reached Rung 3"
    );
    for (idx, reg) in regions[..prefix].iter().enumerate() {
        assert_eq!(
            backend.unmap_count(reg.ptr()),
            0,
            "prefix block {idx} evicted"
        );
    }

    // Activation growth after `activate` leaves one stream slot: prefetch must then shrink the
    // prefix back-to-front inside Rung 2 rather than escalate to Rung 3.
    let growth = mgr.alloc_persistent(block, 1).unwrap();
    run_step();
    run_step();
    assert_eq!(
        warm_calls.load(Ordering::Relaxed),
        0,
        "prefetch reached Rung 3"
    );
    assert!(regions[..prefix - 1].iter().all(|r| r.holds_contents()));
    mgr.free_persistent(growth, 1).unwrap();
}

#[test]
fn full_resident_32_blocks_zero_evictions_cold_and_warm_even_after_external_vram_frees() {
    // Reproduces the 32 GB RTX 5090 Qwen-Image-2 bug (`drv_peak = 12.71 GiB`, >19 GiB free, yet
    // 64 evictions!): a temporary external VRAM consumer (e.g. another process) latches
    // `unaccounted_external_bytes` when `free_bytes()` is queried, then frees its VRAM before the
    // 32-block FullResident model runs. `reserve_vram_with_reclaim_on_stream_for_region` MUST
    // refresh the device ceiling BEFORE running reclaim, yielding 0 evictions on cold & warm runs!
    let block_bytes = 2 * MIB;
    let total_vram = 96 * MIB; // 32 blocks = 64 MiB -> >32 MiB free (mirrors 32 GB 5090 headroom)
    let backend = Arc::new(MockBackend::new(0, total_vram, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);

    // 1. Temporary external consumer holds 56 MiB while `free_bytes()` is probed -> latches
    //    `unaccounted_external_bytes = 56 MiB`, shrinking cached `usable_capacity_bytes` to 40 MiB!
    backend.set_extra_driver_used_bytes(56 * MIB);
    assert_eq!(mgr.free_bytes(), 40 * MIB);
    assert_eq!(mgr.usable_capacity_bytes(), 40 * MIB);
    assert_eq!(mgr.model_ceiling_bytes(), total_vram, "it can leave again");

    // 2. External consumer exits (frees 56 MiB in CUDA) without explicitly notifying `varena`.
    backend.set_extra_driver_used_bytes(0);

    // 3. Build 32-block model (64 MiB total, fits easily in 96 MiB!) and run 4 cold + 4 warm steps.
    let mut regions = Vec::with_capacity(32);
    for i in 0..32usize {
        regions.push(
            mgr.weight_region(
                block_bytes,
                Arc::new(MockWeightSource::new(i as u8)),
                Some("qwen-block"),
                None,
            )
            .unwrap(),
        );
    }
    let ids: Vec<RegionId> = regions.iter().map(|r| r.id()).collect();
    let summary = mgr.pin_loop_prefix(&ids, total_vram);
    assert!(summary.full_resident);
    assert_eq!(summary.pinned_count, 32);
    assert_eq!(summary.streamed_count, 0);

    for _step in 0..4usize {
        for reg in &regions {
            #[allow(unsafe_code)]
            drop(unsafe { reg.use_on(1) }.unwrap());
        }
    }
    let st_cold = mgr.stats();
    assert_eq!(st_cold.fills, 32, "cold 4-step FullResident must fill each block once");
    assert_eq!(st_cold.evictions, 0, "must have ZERO evictions when VRAM is free");
    assert_eq!(st_cold.warm_reuse_hits, (32 * 3) as u64);
    assert_eq!(mgr.usable_capacity_bytes(), total_vram);

    // Warm repeated request (4 more steps): 0 fills, 0 evictions!
    for _step in 0..4usize {
        for reg in &regions {
            #[allow(unsafe_code)]
            drop(unsafe { reg.use_on(1) }.unwrap());
        }
    }
    let st_warm = mgr.stats();
    assert_eq!(st_warm.fills, 32, "warm FullResident run must perform 0 additional fills");
    assert_eq!(st_warm.evictions, 0, "warm FullResident run must perform 0 evictions");
    assert_eq!(st_warm.warm_reuse_hits, (32 * 7) as u64);
}

#[test]
fn single_contiguous_vmm_handle_per_region_and_peer_abort_recovery() {
    use std::sync::Barrier;

    // Part A: 16 MiB (8 x 2 MiB granularity) regions map with 1 contiguous physical handle
    // (`create_physical == 1, map == 1, unmap == 1`), both with and without `content_sha`.
    {
        let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);

        let reg_plain = mgr
            .weight_region(16 * MIB, Arc::new(MockWeightSource::new(1)), Some("plain"), None)
            .unwrap();
        #[allow(unsafe_code)]
        let pin = unsafe { reg_plain.use_on(1) }.unwrap();
        assert_eq!(backend.create_physical_calls(), 1);
        assert_eq!(backend.total_map_calls(), 1);
        assert_eq!(backend.physical_handle_count(), 1);
        drop(pin);
        assert_eq!(mgr.reclaim_regions(&[reg_plain.id()], true).unwrap(), 16 * MIB);
        assert_eq!(backend.total_unmap_calls(), 1);
        assert_eq!(backend.physical_handle_count(), 0);

        let sha: ChunkSha256 = [0xAB; 32];
        let reg_sha = mgr
            .weight_region(
                16 * MIB,
                Arc::new(MockWeightSource::new(2)),
                Some("dedup"),
                Some(sha),
            )
            .unwrap();
        #[allow(unsafe_code)]
        let pin2 = unsafe { reg_sha.use_on(1) }.unwrap();
        assert_eq!(backend.create_physical_calls(), 2);
        assert_eq!(backend.total_map_calls(), 2);
        assert_eq!(backend.physical_handle_count(), 1);
        drop(pin2);
        assert_eq!(mgr.reclaim_regions(&[reg_sha.id()], true).unwrap(), 16 * MIB);
        assert_eq!(backend.total_unmap_calls(), 2);
        assert_eq!(backend.physical_handle_count(), 0);
    }

    // Part B (Owner decision 2026-12-21): If Borrower A aborts/cancels mid-fill on a shared
    // `ChunkSha256` slab while Borrower B is waiting (`SlabFillClaim::Busy`), Borrower B cleanly
    // claims the slab and completes the fill instead of failing with `Error::Busy`!
    {
        struct AbortOnceSource {
            entered: Arc<Barrier>,
            release: Arc<Barrier>,
        }
        impl Source for AbortOnceSource {
            fn fill(&self, _fill: Fill, _consumer: Option<u64>) -> Result<Option<Pin>> {
                self.entered.wait();
                self.release.wait();
                // Abort without committing (`Fill::drop` calls `slab.abort_fill()`).
                Err(Error::Busy)
            }
        }

        let backend = Arc::new(MockBackend::new(0, 32 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let sha: ChunkSha256 = [0xCD; 32];
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));

        let reg_a = mgr
            .weight_region(
                4 * MIB,
                Arc::new(AbortOnceSource {
                    entered: Arc::clone(&entered),
                    release: Arc::clone(&release),
                }),
                Some("borrower-a"),
                Some(sha),
            )
            .unwrap();
        let src_b = Arc::new(MockWeightSource::new(7));
        let reg_b = mgr
            .weight_region(4 * MIB, src_b.clone(), Some("borrower-b"), Some(sha))
            .unwrap();

        let ra = Arc::clone(&reg_a);
        let t_a = std::thread::spawn(move || {
            #[allow(unsafe_code)]
            unsafe { ra.use_on(1) }
        });
        // Wait until Borrower A holds `SlabFillClaim::Claimed` and is inside `source.fill`.
        entered.wait();

        let rb = Arc::clone(&reg_b);
        let t_b = std::thread::spawn(move || {
            #[allow(unsafe_code)]
            unsafe { rb.use_on(2) }
        });
        std::thread::sleep(std::time::Duration::from_millis(15));
        // Now Borrower A aborts/cancels!
        release.wait();

        assert!(matches!(t_a.join().unwrap(), Err(Error::Busy)));
        let pin_b = t_b
            .join()
            .unwrap()
            .expect("Borrower B must cleanly recover and complete fill after Borrower A aborts");
        assert_eq!(src_b.fill_count.load(Ordering::Relaxed), 1);
        assert_eq!(reg_b.state(), RegionState::Pinned);
        assert_eq!(backend.allocated_bytes(), 4 * MIB);
        drop(pin_b);
    }
}

fn mock_loop_blocks(
    mgr: &Arc<GpuMemoryManager>,
    count: usize,
) -> (
    Vec<Arc<MockWeightSource>>,
    Vec<Arc<crate::weights::WeightRegion>>,
) {
    let sources: Vec<Arc<MockWeightSource>> = (0..count)
        .map(|i| Arc::new(MockWeightSource::new(i as u8)))
        .collect();
    let regions = sources
        .iter()
        .map(|src| mgr.weight_region(2 * MIB, src.clone(), None, None).unwrap())
        .collect();
    (sources, regions)
}

fn run_loop_steps(blocks: &[Arc<crate::weights::WeightRegion>], steps: usize) {
    for _ in 0..steps {
        for reg in blocks {
            #[allow(unsafe_code)]
            drop(unsafe { reg.use_on(1) }.unwrap());
        }
    }
}

#[test]
fn idle_construction_cache_stays_resident_until_running_construction_needs_room() {
    // Owner decision (2026-12-21): "model cache is an independent consideration from the request
    // itself. The runtime (engine) is in charge of managing its memory, and cancelling a request
    // or ending a request doesn't necessarily evict anything it happened to be using, because
    // anotehr request may re-use it"
    let backend = Arc::new(MockBackend::new(0, 80 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);

    // Construction A pins all 30 blocks, runs a request, then goes idle.
    let (_, a) = mock_loop_blocks(&mgr, 30);
    let a_ids: Vec<RegionId> = a.iter().map(|r| r.id()).collect();
    assert!(
        mgr.pin_loop_prefix_with_stream_slots(&a_ids, 80 * MIB, 2)
            .full_resident
    );
    let plan_a =
        LoopPlan::new_on_manager(Arc::clone(&mgr), vec![("denoise".into(), a.clone())]).unwrap();
    plan_a.activate("denoise").unwrap();
    run_loop_steps(&a, 2);
    plan_a.deactivate().unwrap();
    assert_eq!(mgr.stats().evictions, 0);
    assert!(
        a.iter().all(|r| r.holds_contents()),
        "ending a request evicts nothing"
    );

    // Construction B needs 40 MiB with 20 MiB free: A's idle cache yields, and B never evicts
    // its own blocks. On the old ranking B sized its prefix around A's cache and streamed.
    let (b_sources, b) = mock_loop_blocks(&mgr, 20);
    let plan_b =
        LoopPlan::new_on_manager(Arc::clone(&mgr), vec![("denoise".into(), b.clone())]).unwrap();
    plan_b.activate("denoise").unwrap();
    run_loop_steps(&b, 3);
    for (idx, (src, reg)) in b_sources.iter().zip(&b).enumerate() {
        assert_eq!(
            src.fill_count.load(Ordering::Relaxed),
            1,
            "B block {idx} refilled"
        );
        assert_eq!(backend.unmap_count(reg.ptr()), 0, "B block {idx} evicted");
    }
    assert_eq!(
        mgr.stats().evictions,
        10,
        "only the room B needed comes from A"
    );
    assert_eq!(a.iter().filter(|r| r.holds_contents()).count(), 20);
}

#[test]
fn queued_construction_preupload_yields_to_running_loop_plan() {
    let backend = Arc::new(MockBackend::new(0, 80 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);

    // A queued construction, pinned for an earlier request, pre-uploads 10 blocks into free VRAM.
    let (_, queued) = mock_loop_blocks(&mgr, 10);
    let queued_ids: Vec<RegionId> = queued.iter().map(|r| r.id()).collect();
    assert!(mgr.pin_loop_prefix(&queued_ids, 80 * MIB).full_resident);
    for reg in &queued {
        assert!(reg.preupload_if_free(0).unwrap());
    }

    // The running construction sizes its prefix against the device, not around the queued
    // cache (the old budget subtracted it, leaving a 29-block prefix), and evicts the queued
    // blocks before any of its own.
    let (sources, running) = mock_loop_blocks(&mgr, 50);
    let plan =
        LoopPlan::new_on_manager(Arc::clone(&mgr), vec![("denoise".into(), running.clone())])
            .unwrap();
    plan.activate("denoise").unwrap();
    let prefix = running
        .iter()
        .take_while(|r| r.pin_class() == crate::regime::PinClass::LoopPrefix)
        .count();
    assert!(prefix >= 38, "prefix sized around idle cache: {prefix}");
    run_loop_steps(&running, 3);
    assert!(
        queued.iter().all(|r| !r.holds_contents()),
        "queued cache yields first"
    );
    for (idx, src) in sources[..prefix].iter().enumerate() {
        assert_eq!(
            src.fill_count.load(Ordering::Relaxed),
            1,
            "prefix block {idx} refilled"
        );
    }
}

#[test]
fn sync_pending_persistent_fences_unmaps_slabs_without_running_rung2_or_rung3() {
    // 1. Happy path: pending `PersistentPool` retirement unmaps directly off-lock while sibling
    //    `ScratchArena`, unpinned `WeightRegion`, and `HookPriority::WarmCache` stay intact.
    {
        let backend = Arc::new(MockBackend::new(0, 32 * MIB, 0));
        backend.set_events_start_pending(true);
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let mgr_for_sync = Arc::clone(&mgr);
        let sync_saw_unlocked = Arc::new(AtomicBool::new(false));
        let sync_flag = Arc::clone(&sync_saw_unlocked);
        backend.set_on_sync_event(move |_ev| {
            assert!(
                mgr_for_sync.state_is_unlocked(),
                "sync_pending_persistent_fences must wait strictly off-lock"
            );
            sync_flag.store(true, Ordering::Release);
        });

        let log = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let warm_hook = Arc::new(RecordingHook {
            name: "sibling_cudnn_cache",
            priority: HookPriority::WarmCache,
            freed_per_call: 4 * MIB,
            log: Arc::clone(&log),
            manager: Arc::clone(&mgr),
            calls: AtomicUsize::new(0),
        });
        let _guard = mgr.register_hook(warm_hook.clone());

        let arena = mgr.scratch_arena(8 * MIB).unwrap();
        assert!(arena.ensure_mapped(2 * MIB).unwrap());
        let src = Arc::new(MockWeightSource::new(0x55));
        let region = mgr
            .weight_region(2 * MIB, src, Some("sibling-weights"), None)
            .unwrap();
        #[allow(unsafe_code)]
        let pin = unsafe { region.use_on(1) }.unwrap();
        drop(pin);

        let p = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        mgr.free_persistent(p, 1).unwrap();
        assert_eq!(mgr.trim_fast().unwrap(), 0);
        assert_eq!(mgr.persistent_stats().pending_fence_bytes, 4 * MIB);

        let freed = mgr.sync_pending_persistent_fences().unwrap();
        assert_eq!(freed, 4 * MIB);
        assert!(sync_saw_unlocked.load(Ordering::Acquire));
        assert_eq!(mgr.persistent_stats().pending_fence_bytes, 0);
        assert_eq!(mgr.persistent_stats().mapped_bytes, 0);
        assert_eq!(
            warm_hook.calls.load(Ordering::Relaxed),
            0,
            "WarmCache (cuDNN/VAE) hooks must NOT run during direct persistent fence wait"
        );
        assert_eq!(
            arena.mapped_bytes(),
            2 * MIB,
            "sibling ScratchArena must NOT be trimmed during direct persistent fence wait"
        );
        assert_eq!(
            region.state(),
            RegionState::Mapped,
            "sibling WeightRegion must NOT be evicted during direct persistent fence wait"
        );
    }

    // 2. Fence failure path: quarantines slab permanently, poisons manager, and propagates Err.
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
            .sync_pending_persistent_fences()
            .expect_err("sync_event failure must propagate");
        assert!(matches!(err, Error::DeviceFault { code: 700, .. }));
        assert!(mgr.is_poisoned());
        assert_eq!(mgr.persistent_stats().quarantined_count, 1);
        assert_eq!(mgr.persistent_stats().quarantined_bytes, 2 * MIB);
        assert_eq!(backend.allocated_bytes(), 2 * MIB);
    }
}

/// The public CUDA API does not expose whether a repeated address was remapped.
/// Count actual backend operations across complete fresh batches of K and V.
#[test]
fn persistent_reuses_fenced_batches_without_hiding_physical_charge() {
    for (len, slabs, maps) in [(MIB, 36, 36), (MIB + MIB / 2, 72, 72), (4 * MIB, 144, 72)] {
        let backend = Arc::new(MockBackend::new(0, 1024 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        let physical = slabs * SLAB_GRANULARITY;
        for stream in [1, 2, 3] {
            let batch: std::collections::HashSet<_> = (0..72)
                .map(|_| mgr.alloc_persistent(len, stream).unwrap())
                .collect();
            assert_eq!(batch.len(), 72, "each live tensor needs a distinct slot");
            assert_eq!(mgr.persistent_stats().live_bytes, 72 * len);
            assert_eq!(mgr.tracked_resident_bytes(), physical);
            assert_eq!(backend.total_map_calls(), maps, "allocation size {len}");
            assert_eq!(backend.total_unmap_calls(), 0);
            for ptr in batch {
                mgr.free_persistent(ptr, stream).unwrap();
            }
        }
        assert_eq!(mgr.trim_fast().unwrap(), physical);
        assert_eq!(backend.total_unmap_calls(), maps);
        assert_eq!(mgr.tracked_resident_bytes(), 0);
        assert_eq!(backend.allocated_bytes(), 0);
    }
}

#[test]
fn persistent_handoff_preserves_secondary_fences_and_forgets_completed_borrowers() {
    let backend = Arc::new(MockBackend::new(0, 32 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    backend.set_events_start_pending(true);
    let first = mgr.alloc_persistent(3 * MIB, 1).unwrap();
    mgr.record_stream_persistent(first, 2).unwrap();
    mgr.free_persistent(first, 1).unwrap();
    backend.set_event_complete(1, true);
    let second = mgr.alloc_persistent(4 * MIB, 3).unwrap();
    assert_ne!(first, second, "stream 2 still owns a read");
    assert_eq!(mgr.persistent_stats().pending_fence_bytes, 4 * MIB);
    backend.set_event_complete(2, true);
    backend.set_events_start_pending(false);
    let third = mgr.alloc_persistent(4 * MIB, 3).unwrap();
    assert_eq!(third, first, "same physical size class");
    let stats = mgr.persistent_stats();
    assert_eq!(stats.live_bytes, 8 * MIB);
    assert_eq!((stats.maps, stats.unmaps, stats.mapping_reuses), (2, 0, 1));
    // Capturing the prior borrower cannot defer a subsequent owner's fences.
    let capture = mgr.enter_capture(2).unwrap();
    mgr.free_persistent(third, 3).unwrap();
    assert_eq!(mgr.alloc_persistent(3 * MIB, 3).unwrap(), first);
    drop(capture);
    mgr.free_persistent(first, 3).unwrap();
    mgr.free_persistent(second, 3).unwrap();
    assert_eq!(mgr.sync_pending_persistent_fences().unwrap(), 8 * MIB);
}

#[test]
fn persistent_idle_reclaim_excludes_registered_ranges_and_tracks_cap_changes() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    let original: Vec<_> = (0..3)
        .map(|_| mgr.alloc_persistent(4 * MIB, 1).unwrap())
        .collect();
    for &ptr in &original {
        mgr.free_persistent(ptr, 1).unwrap();
    }
    let active = mgr.alloc_persistent(4 * MIB, 2).unwrap();
    assert_eq!(mgr.persistent_stats().idle_mapped_bytes, 8 * MIB);
    let idle = *original.iter().find(|&&p| p != active).unwrap();
    let registration = mgr.register_nccl_pinned_range_guard(idle, MIB).unwrap();
    let capture = mgr.enter_capture(3).unwrap();
    assert!(matches!(
        mgr.alloc_persistent(4 * MIB, 3),
        Err(Error::CaptureMap { .. })
    ));
    drop(capture);
    let another = mgr.alloc_persistent(4 * MIB, 2).unwrap();
    assert_ne!(another, idle);
    assert_eq!(mgr.trim_fast().unwrap(), 0);
    drop(registration);
    mgr.set_vram_cap(Some(8 * MIB));
    assert_eq!(mgr.persistent_stats().idle_mapped_bytes, 0);
    assert_eq!(mgr.tracked_resident_bytes(), 8 * MIB);
    assert_eq!(backend.allocated_bytes(), 8 * MIB);
    mgr.free_persistent(active, 2).unwrap();
    mgr.free_persistent(another, 2).unwrap();
    assert_eq!(mgr.reclaim(8 * MIB).unwrap().reclaimed_bytes, 8 * MIB);
    assert_eq!(backend.allocated_bytes(), 0);
}

#[test]
fn persistent_mixed_handoff_never_grows_while_holding_idle_mappings() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    {
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        // One small slab, two dedicated 2 MiB ranges and one dedicated 4 MiB range.
        let requests = [MIB, MIB, MIB + 1, MIB + 2, 3 * MIB];
        for _ in 0..2 {
            let live = requests.map(|len| mgr.alloc_persistent(len, 1).unwrap());
            assert_eq!(backend.total_map_calls(), 4);
            for ptr in live {
                mgr.free_persistent(ptr, 1).unwrap();
            }
        }
        let big = mgr.alloc_persistent(4 * MIB, 2).unwrap();
        assert_eq!(mgr.persistent_stats().idle_mapped_bytes, 6 * MIB);
        assert_eq!(mgr.reclaim(MIB).unwrap().rung1_bytes, 2 * MIB);
        assert_eq!(mgr.persistent_stats().idle_mapped_bytes, 4 * MIB);
        let different = mgr.alloc_persistent(6 * MIB, 2).unwrap();
        assert_eq!(mgr.tracked_resident_bytes(), 10 * MIB);
        assert_eq!(mgr.persistent_stats().idle_mapped_bytes, 0);
        mgr.free_persistent(different, 2).unwrap();
        mgr.free_persistent(big, 2).unwrap();
    }
    assert_eq!(
        backend.allocated_bytes(),
        0,
        "teardown must release ready storage"
    );
}

#[test]
fn an_allocation_grows_at_its_address_and_gives_all_of_it_back() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    let ptr = mgr.alloc_persistent_to_grow(3 * MIB, 32 * MIB, 1).unwrap();
    assert_eq!(backend.allocated_bytes(), 4 * MIB); // Addresses alone take no memory.

    let maps = mgr.persistent_stats().maps;
    assert!(mgr.grow_persistent(ptr, 4 * MIB, 1).unwrap());
    assert_eq!(mgr.persistent_stats().maps, maps); // There was room.
    assert!(mgr.grow_persistent(ptr, 9 * MIB, 1).unwrap());
    assert_eq!((backend.allocated_bytes(), mgr.tracked_resident_bytes()), (10 * MIB, 10 * MIB));
    assert!(backend.is_mapped(ptr + 4 * MIB as u64));
    assert_eq!(mgr.persistent_stats().live_bytes, 9 * MIB);
    assert_eq!(backend.total_unmap_calls(), 0);
    assert!(!mgr.grow_persistent(ptr, 33 * MIB, 1).unwrap()); // Past the reserved addresses.

    // What can't be had changes nothing, and a stream that records a graph maps nothing.
    mgr.set_vram_cap(Some(12 * MIB));
    assert!(mgr.grow_persistent(ptr, 20 * MIB, 1).unwrap_err().is_oom());
    let capture = mgr.enter_capture(1).unwrap();
    assert!(matches!(mgr.grow_persistent(ptr, 12 * MIB, 1), Err(Error::CaptureMap { .. })));
    drop(capture);
    backend.set_fail_map_on_call(Some(1));
    assert!(mgr.grow_persistent(ptr, 12 * MIB, 1).is_err());
    assert_eq!((backend.allocated_bytes(), mgr.tracked_resident_bytes()), (10 * MIB, 10 * MIB));

    // A smaller allocation shares its pages, so it has room up to its size class only.
    let small = mgr.alloc_persistent_to_grow(300 * 1024, 32 * MIB, 1).unwrap();
    assert!(mgr.grow_persistent(small, 512 * 1024, 1).unwrap());
    assert!(!mgr.grow_persistent(small, 513 * 1024, 1).unwrap());
    mgr.free_persistent(small, 1).unwrap();

    mgr.free_persistent(ptr, 1).unwrap();
    assert_eq!(mgr.trim_fast().unwrap(), 12 * MIB);
    assert_eq!((backend.allocated_bytes(), mgr.tracked_resident_bytes()), (0, 0));
    assert!(!backend.is_mapped(ptr) && !backend.is_mapped(ptr + 4 * MIB as u64));
    assert_eq!(mgr.persistent_stats().quarantined_count, 0);
}

#[test]
fn a_retired_range_serves_a_growing_allocation_only_with_addresses_to_grow() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend, 0);
    let short = mgr.alloc_persistent(4 * MIB, 1).unwrap();
    mgr.free_persistent(short, 1).unwrap();
    let long = mgr.alloc_persistent_to_grow(4 * MIB, 32 * MIB, 1).unwrap();
    assert!(mgr.grow_persistent(long, 6 * MIB, 1).unwrap());
    mgr.free_persistent(long, 1).unwrap();
    assert_eq!(mgr.alloc_persistent_to_grow(6 * MIB, 32 * MIB, 1).unwrap(), long);
}

#[test]
fn persistent_rejects_recursive_claim_of_an_already_mapped_slot() {
    let backend = Arc::new(MockBackend::new(0, 4 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend, 0);
    let ptr = mgr.alloc_persistent(MIB, 1).unwrap(); // Leaves one slot free.
    let owner = Arc::downgrade(&mgr);
    let _guard = mgr.register_hook(Arc::new(FnReclaimHook::new(
        "recursive_mapped_slot",
        HookPriority::WarmCache,
        move |_| {
            assert!(matches!(
                owner.upgrade().unwrap().alloc_persistent(MIB, 2),
                Err(Error::Invalid(_))
            ));
            0
        },
    )));
    mgr.reclaim(MIB).unwrap();
    assert_eq!(mgr.persistent_stats().live_bytes, MIB);
    mgr.free_persistent(ptr, 1).unwrap();
}

#[test]
fn set_vram_cap_shrink_defers_trim_during_capture_and_while_poisoned() {
    // Part A: shrinking `vram_cap` during active CUDA graph capture must NOT invoke
    // `unmap`/`release_physical`/`free_va` and must NOT quarantine idle mappings; once capture
    // ends, the idle mappings drain cleanly on the next trim.
    {
        let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);

        let p1 = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        let p2 = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        let s1 = mgr.alloc_persistent(64 * 1024, 1).unwrap();
        mgr.free_persistent(p1, 1).unwrap();
        mgr.free_persistent(p2, 1).unwrap();
        mgr.free_persistent(s1, 1).unwrap();
        let live = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        let idle_large = if live == p1 { p2 } else { p1 };

        assert_eq!(mgr.persistent_stats().live_bytes, 4 * MIB);
        assert_eq!(mgr.persistent_stats().idle_mapped_bytes, 6 * MIB);
        assert_eq!(mgr.tracked_resident_bytes(), 10 * MIB);
        assert_eq!(backend.total_unmap_calls(), 0);
        assert_eq!(backend.total_release_physical_calls(), 0);
        assert_eq!(backend.total_free_va_calls(), 0);

        let capture = mgr.enter_capture(7).unwrap();
        mgr.set_vram_cap(Some(4 * MIB));

        assert_eq!(mgr.vram_cap_bytes(), Some(4 * MIB));
        assert!(!mgr.is_poisoned());
        assert_eq!(backend.total_unmap_calls(), 0);
        assert_eq!(backend.total_release_physical_calls(), 0);
        assert_eq!(backend.total_free_va_calls(), 0);
        assert_eq!(backend.allocated_bytes(), 10 * MIB);
        assert!(backend.is_mapped(idle_large));
        let during = mgr.persistent_stats();
        assert_eq!(during.idle_mapped_bytes, 6 * MIB);
        assert_eq!(during.quarantined_count, 0);
        assert_eq!(during.quarantined_bytes, 0);

        drop(capture);
        assert_eq!(mgr.trim_fast().unwrap(), 6 * MIB);
        assert_eq!(mgr.persistent_stats().idle_mapped_bytes, 0);
        assert_eq!(mgr.persistent_stats().quarantined_count, 0);
        assert_eq!(mgr.tracked_resident_bytes(), 4 * MIB);
        assert_eq!(backend.allocated_bytes(), 4 * MIB);
        assert_eq!(backend.total_unmap_calls(), 2);
        assert_eq!(backend.total_release_physical_calls(), 2);
        assert_eq!(backend.total_free_va_calls(), 2);

        mgr.free_persistent(live, 1).unwrap();
        assert_eq!(mgr.trim_fast().unwrap(), 4 * MIB);
        assert_eq!(backend.allocated_bytes(), 0);
    }

    // Part B: shrinking `vram_cap` while poisoned must NOT invoke
    // `unmap`/`release_physical`/`free_va` and must NOT quarantine additional idle mappings.
    {
        let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);

        let p1 = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        let p2 = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        let s1 = mgr.alloc_persistent(64 * 1024, 1).unwrap();
        mgr.free_persistent(p1, 1).unwrap();
        mgr.free_persistent(p2, 1).unwrap();
        mgr.free_persistent(s1, 1).unwrap();
        let live = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        assert_eq!(mgr.persistent_stats().idle_mapped_bytes, 6 * MIB);

        backend.set_fail_next_record_event(Some(Error::DeviceFault {
            operation: "cuEventRecord",
            code: 700,
        }));
        let err = mgr
            .free_persistent(live, 1)
            .expect_err("sticky record_event fault must fail and poison");
        assert!(matches!(err, Error::DeviceFault { code: 700, .. }));
        assert!(mgr.is_poisoned());
        assert_eq!(mgr.persistent_stats().quarantined_count, 1);
        assert_eq!(mgr.persistent_stats().quarantined_bytes, 4 * MIB);

        mgr.set_vram_cap(Some(2 * MIB));

        assert_eq!(mgr.vram_cap_bytes(), Some(2 * MIB));
        assert_eq!(backend.total_unmap_calls(), 0);
        assert_eq!(backend.total_release_physical_calls(), 0);
        assert_eq!(backend.total_free_va_calls(), 0);
        assert_eq!(backend.allocated_bytes(), 10 * MIB);
        assert_eq!(mgr.persistent_stats().idle_mapped_bytes, 6 * MIB);
        assert_eq!(mgr.persistent_stats().quarantined_count, 1);
    }
}

#[test]
fn sticky_fence_error_poisons_manager_without_unmapping_idle_mappings() {
    // Part A: `alloc_persistent` fence error poisons and returns without calling `trim_idle_locked`.
    {
        let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);

        let p1 = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        let p2 = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        let p3 = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        mgr.free_persistent(p1, 1).unwrap();
        mgr.free_persistent(p2, 1).unwrap();
        let _reused = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        assert_eq!(mgr.persistent_stats().idle_mapped_bytes, 4 * MIB);

        backend.set_events_start_pending(true);
        mgr.free_persistent(p3, 1).unwrap();
        backend.set_fail_next_query_event(Some(Error::DeviceFault {
            operation: "cuEventQuery",
            code: 700,
        }));

        let err = mgr
            .alloc_persistent(6 * MIB, 1)
            .expect_err("sticky query_event fault must fail alloc_persistent");
        assert!(matches!(err, Error::DeviceFault { code: 700, .. }));
        assert!(mgr.is_poisoned());
        assert_eq!(backend.total_unmap_calls(), 0);
        assert_eq!(backend.total_release_physical_calls(), 0);
        assert_eq!(backend.total_free_va_calls(), 0);
        assert_eq!(backend.allocated_bytes(), 12 * MIB);
        assert_eq!(mgr.persistent_stats().idle_mapped_bytes, 4 * MIB);
        assert_eq!(mgr.persistent_stats().quarantined_count, 1);
        assert_eq!(mgr.persistent_stats().quarantined_bytes, 4 * MIB);
    }

    // Part B: `poll_persistent_up_to_locked` (`trim_fast`) fence error skips `trim_idle_locked`.
    {
        let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);

        let p1 = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        let p2 = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        let p3 = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        mgr.free_persistent(p1, 1).unwrap();
        mgr.free_persistent(p2, 1).unwrap();
        let _reused = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        assert_eq!(mgr.persistent_stats().idle_mapped_bytes, 4 * MIB);

        backend.set_events_start_pending(true);
        mgr.free_persistent(p3, 1).unwrap();
        backend.set_fail_next_query_event(Some(Error::DeviceFault {
            operation: "cuEventQuery",
            code: 700,
        }));

        let err = mgr
            .trim_fast()
            .expect_err("sticky query_event fault must fail trim_fast");
        assert!(matches!(err, Error::DeviceFault { code: 700, .. }));
        assert!(mgr.is_poisoned());
        assert_eq!(backend.total_unmap_calls(), 0);
        assert_eq!(backend.total_release_physical_calls(), 0);
        assert_eq!(backend.total_free_va_calls(), 0);
        assert_eq!(backend.allocated_bytes(), 12 * MIB);
        assert_eq!(mgr.persistent_stats().idle_mapped_bytes, 4 * MIB);
        assert_eq!(mgr.persistent_stats().quarantined_count, 1);
        assert_eq!(mgr.persistent_stats().quarantined_bytes, 4 * MIB);
    }

    // Part C: `PersistentWaitGuard::reconcile` skips `trim_idle_locked` after an off-lock sync fault
    // even when an earlier retirement in the same batch completed into idle backing.
    {
        let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
        backend.set_events_start_pending(true);
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);

        let p_ok = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        let p_fail = mgr.alloc_persistent(4 * MIB, 1).unwrap();
        mgr.free_persistent(p_ok, 1).unwrap();
        mgr.free_persistent(p_fail, 1).unwrap();

        let weak_backend = Arc::downgrade(&backend);
        let sync_idx = AtomicUsize::new(0);
        backend.set_on_sync_event(move |_ev| {
            if sync_idx.fetch_add(1, Ordering::AcqRel) == 1
                && let Some(b) = weak_backend.upgrade()
            {
                b.set_fail_next_sync_event(Some(Error::DeviceFault {
                    operation: "cuEventSynchronize",
                    code: 700,
                }));
            }
        });

        let err = mgr
            .sync_pending_persistent_fences()
            .expect_err("sticky sync_event fault must poison without unmapping");
        assert!(matches!(err, Error::DeviceFault { code: 700, .. }));
        assert!(mgr.is_poisoned());
        assert_eq!(backend.total_unmap_calls(), 0);
        assert_eq!(backend.total_release_physical_calls(), 0);
        assert_eq!(backend.total_free_va_calls(), 0);
        assert_eq!(backend.allocated_bytes(), 8 * MIB);
        assert_eq!(mgr.persistent_stats().idle_mapped_bytes, 4 * MIB);
        assert_eq!(mgr.persistent_stats().quarantined_count, 1);
        assert_eq!(mgr.persistent_stats().quarantined_bytes, 4 * MIB);
    }
}

#[test]
fn persistent_small_alloc_prefers_partially_live_slab_over_idle_slab() {
    let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);

    let a1 = mgr.alloc_persistent(MIB, 1).unwrap();
    let a2 = mgr.alloc_persistent(MIB, 1).unwrap();
    let b1 = mgr.alloc_persistent(MIB, 1).unwrap();
    let b2 = mgr.alloc_persistent(MIB, 1).unwrap();
    assert_eq!(mgr.persistent_stats().small_slab_count, 2);

    // Free both slots of slab 1 (becomes completely idle) and 1 slot of slab 2 (partially live).
    mgr.free_persistent(a1, 1).unwrap();
    mgr.free_persistent(a2, 1).unwrap();
    mgr.free_persistent(b1, 1).unwrap();

    // Next 1 MiB alloc must prefer the free slot in partially-live slab 2 over waking idle slab 1.
    let reused = mgr.alloc_persistent(MIB, 1).unwrap();
    assert_eq!(reused, b1);
    assert_eq!(mgr.persistent_stats().idle_mapped_bytes, 2 * MIB);
    assert_eq!(mgr.persistent_stats().mapping_reuses, 0);
    assert_eq!(mgr.trim_fast().unwrap(), 2 * MIB);
    assert_eq!(backend.allocated_bytes(), 2 * MIB);

    mgr.free_persistent(reused, 1).unwrap();
    mgr.free_persistent(b2, 1).unwrap();
    assert_eq!(mgr.trim_fast().unwrap(), 2 * MIB);
    assert_eq!(backend.allocated_bytes(), 0);
}

#[test]
fn warm_reclaim_checks_physical_progress_between_sessions() {
    for (target, pending) in [(MIB, false), (3 * MIB, false), (MIB, true), (3 * MIB, true)] {
        let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        backend.set_events_start_pending(pending);
        let ptr = mgr.alloc_persistent(2 * MIB, 1).unwrap();
        let owner = Arc::clone(&mgr);
        let _first = mgr.register_hook(Arc::new(FnReclaimHook::new(
            "first",
            HookPriority::WarmCache,
            move |_| {
                owner.free_persistent(ptr, 1).unwrap();
                0 // Only the pool can confirm that this backing was released.
            },
        )));
        let seen = Arc::new(AtomicUsize::new(0));
        let request = Arc::clone(&seen);
        let _second = mgr.register_hook(Arc::new(FnReclaimHook::new(
            "second",
            HookPriority::WarmCache,
            move |bytes| {
                request.store(bytes, Ordering::Relaxed);
                0
            },
        )));
        let report = mgr.reclaim(target).unwrap();
        assert_eq!(seen.load(Ordering::Relaxed), target.saturating_sub(2 * MIB));
        assert_eq!(report.reclaimed_bytes, 2 * MIB);
        assert_eq!(backend.allocated_bytes(), 0);
    }
}

#[test]
fn idle_small_slot_cannot_satisfy_a_physical_deficit_by_itself() {
    struct PartialOwner {
        mgr: Arc<GpuMemoryManager>,
        buffers: Mutex<Vec<u64>>,
    }
    impl ReclaimHook for PartialOwner {
        fn name(&self) -> &str { "partial" }
        fn priority(&self) -> HookPriority { HookPriority::WarmCache }
        fn reclaimable_bytes(&self) -> usize { self.buffers.lock().unwrap().len() * MIB }
        fn reclaim(&self, _: usize) -> usize {
            if let Some(ptr) = self.buffers.lock().unwrap().pop() {
                self.mgr.free_persistent(ptr, 1).unwrap();
            }
            0
        }
    }
    for pending in [false, true] {
        let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        backend.set_events_start_pending(pending);
        let live = mgr.alloc_persistent(MIB, 1).unwrap();
        let slot = mgr.alloc_persistent(MIB, 1).unwrap();
        let slab = mgr.alloc_persistent(2 * MIB, 1).unwrap();
        let _guard = mgr.register_hook(Arc::new(PartialOwner {
            mgr: Arc::clone(&mgr),
            buffers: Mutex::new(vec![slab, slot]),
        }));
        let report = mgr.reclaim(MIB).unwrap();
        assert_eq!(report.reclaimed_bytes, 2 * MIB);
        assert_eq!(backend.allocated_bytes(), 2 * MIB);
        mgr.free_persistent(live, 1).unwrap();
    }
}

#[test]
fn freed_memory_and_what_other_owners_would_give_back_is_not_in_use() {
    struct Cache(u64, usize);
    impl ReclaimHook for Cache {
        fn name(&self) -> &str { "cache" }
        fn priority(&self) -> HookPriority { HookPriority::WarmCache }
        fn owner_id(&self) -> Option<u64> { Some(self.0) }
        fn reclaimable_bytes(&self) -> usize { self.1 }
        fn reclaim(&self, _: usize) -> usize { 0 }
    }
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    let (own, other) = (mgr.register_owner("own"), mgr.register_owner("other"));
    let [_live, idle, pending] = [16, 4, 8].map(|n| mgr.alloc_persistent(n * MIB, 1).unwrap());
    assert_eq!(mgr.bytes_in_use_for(Some(own.id())), 28 * MIB);
    mgr.free_persistent(idle, 1).unwrap();
    backend.set_events_start_pending(true);
    mgr.free_persistent(pending, 1).unwrap();
    assert_eq!(mgr.tracked_resident_bytes(), 28 * MIB);
    assert_eq!(mgr.bytes_in_use_for(Some(own.id())), 16 * MIB);
    let _own = mgr.register_hook(Arc::new(Cache(own.id(), 2 * MIB)));
    let _other = mgr.register_hook(Arc::new(Cache(other.id(), 6 * MIB)));
    assert_eq!(mgr.bytes_in_use_for(Some(own.id())), 10 * MIB);
}

#[test]
fn pending_small_slot_does_not_starve_large_pending_buffer_behind_it() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    backend.set_events_start_pending(true);

    // One partially-live 2 MiB slab (1 MiB live + 1 MiB dropped first) followed by a 4 MiB large
    // buffer dropped in the SAME WarmCache reclaim call, mirroring CudaExecState::trim_scratch.
    let live = mgr.alloc_persistent(MIB, 1).unwrap();
    let slot = mgr.alloc_persistent(MIB, 1).unwrap();
    let large = mgr.alloc_persistent(4 * MIB, 1).unwrap();

    // Unpinned WeightRegion with a pending consumer fence (skipped by Rung 2; only evicted in
    // Rung 4 Step C if persistent fence sync fails to satisfy `target`).
    let src = Arc::new(MockWeightSource::new(0x42));
    let cold = mgr
        .weight_region(2 * MIB, src, Some("cold-pending-region"), None)
        .unwrap();
    #[allow(unsafe_code)]
    let pin = unsafe { cold.use_on(1) }.unwrap();
    // Attach a pending consumer fence on stream 1 so Rung 2 skips `cold`, leaving it eligible
    // ONLY in Rung 4 Step C if persistent fence sync fails to satisfy `target`.
    #[allow(unsafe_code)]
    let _ = unsafe { pin.try_into_fenced_region(&[1]) }.unwrap();

    let owner = Arc::clone(&mgr);
    let dropped = Arc::new(AtomicBool::new(false));
    let dropped_flag = Arc::clone(&dropped);
    let _first = mgr.register_hook(Arc::new(FnReclaimHook::new(
        "first_mixed_scratch",
        HookPriority::WarmCache,
        move |_| {
            if !dropped_flag.swap(true, Ordering::AcqRel) {
                owner.free_persistent(slot, 1).unwrap();
                owner.free_persistent(large, 1).unwrap();
            }
            0
        },
    )));

    let second_calls = Arc::new(AtomicUsize::new(0));
    let second_calls_hook = Arc::clone(&second_calls);
    let _second = mgr.register_hook(Arc::new(FnReclaimHook::new(
        "second_innocent_session",
        HookPriority::WarmCache,
        move |_| {
            second_calls_hook.fetch_add(1, Ordering::AcqRel);
            0
        },
    )));

    let report = mgr.reclaim(MIB).unwrap();
    assert!(
        report.reclaimed_bytes >= 2 * MIB,
        "large pending buffer behind partially-live small slot must be synced & unmapped, got {}",
        report.reclaimed_bytes
    );
    assert_eq!(report.reclaimed_bytes, 4 * MIB);
    assert_eq!(
        second_calls.load(Ordering::Acquire),
        0,
        "second WarmCache hook must not be invoked when first hook's large buffer satisfies target"
    );
    assert_eq!(
        report.evicted_regions, 0,
        "cold WeightRegion must not be evicted when pending large buffer satisfies target"
    );
    assert!(cold.holds_contents());
    assert_eq!(backend.allocated_bytes(), 4 * MIB);
    mgr.free_persistent(live, 1).unwrap();
}

#[test]
fn warm_reclaim_watermark_handles_preexisting_completions_and_excluded_capture_drops() {
    // (a) Pre-existing larger pending fences completing during the hook/poll window must not mask
    //     a smaller newly-dropped pending buffer (which previously caused `pending_fence_bytes >
    //     pending` to evaluate false and unnecessarily invoke the second WarmCache hook).
    {
        let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        backend.set_events_start_pending(true);

        // 3 partially-live 2 MiB slabs -> 3 MiB of pre-existing pending_fence_bytes whose
        // completion frees 0 physical bytes.
        let mut lives = Vec::new();
        for _ in 0..3 {
            let live = mgr.alloc_persistent(MIB, 1).unwrap();
            let pending_slot = mgr.alloc_persistent(MIB, 1).unwrap();
            mgr.free_persistent(pending_slot, 1).unwrap();
            lives.push(live);
        }
        assert_eq!(mgr.persistent_stats().pending_fence_bytes, 3 * MIB);

        let target_buf = mgr.alloc_persistent(2 * MIB, 1).unwrap();
        let owner = Arc::clone(&mgr);
        let be = Arc::clone(&backend);
        let fired = Arc::new(AtomicBool::new(false));
        let fired_flag = Arc::clone(&fired);
        let _first = mgr.register_hook(Arc::new(FnReclaimHook::new(
            "first_owner",
            HookPriority::WarmCache,
            move |_| {
                if !fired_flag.swap(true, Ordering::AcqRel) {
                    // Complete the 3 MiB of pre-existing pending slots before dropping 2 MiB so
                    // global `pending_fence_bytes` shrinks (3 MiB -> 2 MiB).
                    be.complete_all_pending_events();
                    owner.free_persistent(target_buf, 1).unwrap();
                }
                0
            },
        )));

        let second_calls = Arc::new(AtomicUsize::new(0));
        let second_calls_hook = Arc::clone(&second_calls);
        let _second = mgr.register_hook(Arc::new(FnReclaimHook::new(
            "second_owner",
            HookPriority::WarmCache,
            move |_| {
                second_calls_hook.fetch_add(1, Ordering::AcqRel);
                0
            },
        )));

        let report = mgr.reclaim(MIB).unwrap();
        assert_eq!(report.reclaimed_bytes, 2 * MIB);
        assert_eq!(
            second_calls.load(Ordering::Acquire),
            0,
            "newly dropped 2 MiB pending buffer must be waited on in Rung 4 before touching second owner"
        );
        for live in lives {
            mgr.free_persistent(live, 1).unwrap();
        }
    }

    // (b) A concurrent drop on an excluded capturing stream is deferred (not waitable) and must
    //     not falsely abort Rung 3 before reaching the next WarmCache hook on a non-capturing stream.
    {
        let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
        backend.set_events_start_pending(false);

        let cap_buf = mgr.alloc_persistent(2 * MIB, 2).unwrap();
        let ready_buf = mgr.alloc_persistent(2 * MIB, 1).unwrap();
        let _cap_guard = mgr.enter_capture(2).unwrap();

        let owner1 = Arc::clone(&mgr);
        let _first = mgr.register_hook(Arc::new(FnReclaimHook::new(
            "capturing_stream_dropper",
            HookPriority::WarmCache,
            move |_| {
                owner1.free_persistent(cap_buf, 2).unwrap();
                0
            },
        )));

        let owner2 = Arc::clone(&mgr);
        let _second = mgr.register_hook(Arc::new(FnReclaimHook::new(
            "ready_stream_dropper",
            HookPriority::WarmCache,
            move |_| {
                owner2.free_persistent(ready_buf, 1).unwrap();
                0
            },
        )));

        let report = mgr
            .reclaim_on_stream(2 * MIB, 1, ReclaimProtect::NONE)
            .unwrap();
        assert_eq!(report.reclaimed_bytes, 2 * MIB);
        assert_eq!(
            report.rung_reached, 3,
            "excluded capturing-stream drop must not force premature Rung 4 escalation"
        );
    }
}

#[test]
fn prefix_request_fills_nonmonotonic_budget_and_varena_redecides() {
    // #5295's live request puts a shared region larger than the blocks first. The old scan
    // stopped at k = 0 (window 2 x 10 MiB > 18 MiB) although three regions fit.
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend, 0);
    let shared = mgr
        .weight_region(10 * MIB, Arc::new(MockWeightSource::new(0)), None, None)
        .unwrap();
    let (_, blocks) = mock_loop_blocks(&mgr, 40);
    let ids: Vec<RegionId> = std::iter::once(shared.id())
        .chain(blocks.iter().map(|r| r.id()))
        .collect();
    let summary = mgr.pin_loop_prefix_with_stream_slots(&ids, 18 * MIB, 2);
    assert_eq!(
        summary.pinned_count, 3,
        "shared + 2 blocks + 2 x 2 MiB slots fill 18 MiB"
    );

    // A request, not an override: varena's own plan re-decides from live state (80 MiB of
    // blocks on a 64 MiB device). The explicit pin kept the request's 2 blocks.
    let plan = LoopPlan::new_on_manager(Arc::clone(&mgr), vec![("denoise".into(), blocks.clone())])
        .unwrap();
    plan.activate("denoise").unwrap();
    let prefix = blocks
        .iter()
        .take_while(|r| r.pin_class() == crate::regime::PinClass::LoopPrefix)
        .count();
    assert!(prefix >= 30, "varena's own prefix: {prefix}");
}

// ---------------------------------------------------------------------------
// Opt-in VRAM zero-on-free & scrub_free_vram() tests (`var-052`)
// ---------------------------------------------------------------------------

#[test]
fn zero_vram_on_free_disabled_performs_zero_memsets() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    assert!(!mgr.is_zero_vram_on_free());

    let small = mgr.alloc_persistent(4096, 1).unwrap();
    mgr.free_persistent(small, 1).unwrap();
    let large = mgr.alloc_persistent_to_grow(2 * MIB, 8 * MIB, 1).unwrap();
    assert!(mgr.grow_persistent(large, 4 * MIB, 1).unwrap());
    mgr.free_persistent(large, 1).unwrap();
    mgr.trim_fast().unwrap();

    let arena = mgr.scratch_arena_on_stream(16 * MIB, 2).unwrap();
    assert!(arena.ensure_mapped(4 * MIB).unwrap());
    assert_eq!(arena.trim_tail(2 * MIB).unwrap(), 2 * MIB);
    drop(arena);

    let region = mgr
        .weight_region(4 * MIB, Arc::new(MockWeightSource::new(1)), Some("w"), None)
        .unwrap();
    #[allow(unsafe_code)]
    let pin = unsafe { region.use_on(1) }.unwrap();
    drop(pin);
    assert_eq!(region.evict_idle(true).unwrap(), 4 * MIB);
    drop(region);

    assert!(
        backend.memset_calls().is_empty(),
        "default zero_vram_on_free=false must issue 0 memset calls"
    );
    assert!(
        backend.stream_sync_calls().is_empty(),
        "default zero_vram_on_free=false must issue 0 extra stream syncs"
    );
}

#[test]
fn zero_vram_on_free_zeroes_freed_mutable_ranges_with_exact_offsets_and_stream_ordering() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_reserve_and_config(
        backend.clone(),
        0,
        crate::MemoryManagerConfig::default().with_zero_vram_on_free(true),
    );
    assert!(mgr.is_zero_vram_on_free());
    backend.set_events_start_pending(true);

    // 1. Small persistent slot: async zero on its owning stream, zero host stall.
    let small = mgr.alloc_persistent(3000, 7).unwrap();
    mgr.free_persistent(small, 7).unwrap();
    assert_eq!(backend.sync_event_calls(), 0);
    assert!(backend.stream_sync_calls().is_empty());
    assert_eq!(
        backend.memset_calls(),
        vec![crate::backend::mock::MemsetRecord {
            dst_va: small,
            value: 0,
            bytes: 4096,
            stream: 7,
        }]
    );

    // 2. Grown large allocation with extra consumer stream: orders primary stream behind extra
    //    stream via stream_wait_event and zeroes exact mapped 6 MiB (never unmapped reserved tail).
    backend.clear_memset_calls();
    let large = mgr.alloc_persistent_to_grow(2 * MIB, 8 * MIB, 9).unwrap();
    assert!(mgr.grow_persistent(large, 6 * MIB, 9).unwrap());
    mgr.record_stream_persistent(large, 11).unwrap();
    mgr.free_persistent(large, 9).unwrap();
    assert_eq!(backend.sync_event_calls(), 0);
    assert!(backend.stream_sync_calls().is_empty());
    assert!(
        backend.stream_wait_events().iter().any(|&(s, _)| s == 9),
        "primary stream 9 must wait on extra stream 11 event before zeroing"
    );
    assert_eq!(
        backend.memset_calls(),
        vec![crate::backend::mock::MemsetRecord {
            dst_va: large,
            value: 0,
            bytes: 6 * MIB,
            stream: 9,
        }]
    );

    // Syncing pending fences unmaps both slabs cleanly with ZERO redundant second memset
    // (MockBackend verifies post-memset event completed before unmap!).
    backend.clear_memset_calls();
    let freed = mgr.sync_pending_persistent_fences().unwrap();
    assert_eq!(freed, 8 * MIB); // 2 MiB small slab + 6 MiB large range
    assert!(
        backend.memset_calls().is_empty(),
        "already-zeroed allocations must not be zeroed a second time on release"
    );

    // 3. ScratchArena tail-trim & Drop: zero + stream_synchronize before unmap.
    backend.clear_memset_calls();
    let arena = mgr.scratch_arena_on_stream(16 * MIB, 13).unwrap();
    let base_va = arena.base_va();
    assert!(arena.ensure_mapped(6 * MIB).unwrap());
    assert_eq!(arena.trim_tail(2 * MIB).unwrap(), 4 * MIB);
    assert_eq!(
        backend.memset_calls(),
        vec![crate::backend::mock::MemsetRecord {
            dst_va: base_va + (2 * MIB) as u64,
            value: 0,
            bytes: 4 * MIB,
            stream: 13,
        }]
    );
    assert_eq!(backend.stream_sync_calls(), vec![13]);

    backend.clear_memset_calls();
    drop(arena);
    assert_eq!(
        backend.memset_calls(),
        vec![crate::backend::mock::MemsetRecord {
            dst_va: base_va,
            value: 0,
            bytes: 2 * MIB,
            stream: 13,
        }]
    );
    assert_eq!(backend.stream_sync_calls(), vec![13, 13]);
    assert_eq!(backend.allocated_bytes(), 0);
}

#[test]
fn zero_vram_on_free_defers_zero_fill_during_capture_and_flushes_after_exit() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_reserve_and_config(
        backend.clone(),
        0,
        crate::MemoryManagerConfig::default().with_zero_vram_on_free(true),
    );

    let buf = mgr.alloc_persistent(2 * MIB, 5).unwrap();
    let cap = mgr.enter_capture(5).unwrap();
    mgr.free_persistent(buf, 5).unwrap();
    assert!(
        backend.memset_calls().is_empty(),
        "must not enqueue memset onto a capturing stream"
    );
    assert!(!mgr.is_poisoned());

    drop(cap);
    assert_eq!(
        backend.memset_calls(),
        vec![crate::backend::mock::MemsetRecord {
            dst_va: buf,
            value: 0,
            bytes: 2 * MIB,
            stream: 5,
        }]
    );
    assert_eq!(mgr.trim_fast().unwrap(), 2 * MIB);
    assert_eq!(backend.allocated_bytes(), 0);
}

#[test]
fn zero_vram_on_free_weight_regions_preserve_shared_aliases_and_zero_sole_owner_on_evict() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_reserve_and_config(
        backend.clone(),
        0,
        crate::MemoryManagerConfig::default().with_zero_vram_on_free(true),
    );
    let shared_sha: ChunkSha256 = [0x42; 32];
    let reg_a = mgr
        .weight_region(
            4 * MIB,
            Arc::new(MockWeightSource::new(1)),
            Some("shared_a"),
            Some(shared_sha),
        )
        .unwrap();
    let reg_b = mgr
        .weight_region(
            4 * MIB,
            Arc::new(MockWeightSource::new(1)),
            Some("shared_b"),
            Some(shared_sha),
        )
        .unwrap();
    let reg_c = mgr
        .weight_region(2 * MIB, Arc::new(MockWeightSource::new(2)), Some("owned_c"), None)
        .unwrap();

    #[allow(unsafe_code)]
    let pin_a = unsafe { reg_a.use_on(1) }.unwrap();
    #[allow(unsafe_code)]
    let pin_b = unsafe { reg_b.use_on(1) }.unwrap();
    #[allow(unsafe_code)]
    let pin_c = unsafe { reg_c.use_on(1) }.unwrap();
    assert!(
        backend.memset_calls().is_empty(),
        "live weight slabs must never be zeroed"
    );

    // Evicting reg_a while reg_b still aliases the shared physical slab MUST NOT zero it!
    drop(pin_a);
    assert_eq!(reg_a.evict_idle(true).unwrap(), 0);
    assert!(
        backend.memset_calls().is_empty(),
        "shared physical slab must not be zeroed while live alias reg_b remains"
    );

    // Once reg_b unpins and evicts, it is the sole owner -> zero + sync before unmap!
    drop(pin_b);
    assert_eq!(reg_b.evict_idle(true).unwrap(), 4 * MIB);
    assert_eq!(
        backend.memset_calls(),
        vec![crate::backend::mock::MemsetRecord {
            dst_va: reg_b.ptr(),
            value: 0,
            bytes: 4 * MIB,
            stream: 0,
        }]
    );

    // Owned weight region C zeroes on eviction too.
    backend.clear_memset_calls();
    drop(pin_c);
    assert_eq!(reg_c.evict_idle(true).unwrap(), 2 * MIB);
    assert_eq!(
        backend.memset_calls(),
        vec![crate::backend::mock::MemsetRecord {
            dst_va: reg_c.ptr(),
            value: 0,
            bytes: 2 * MIB,
            stream: 0,
        }]
    );
    assert_eq!(backend.allocated_bytes(), 0);
}

#[test]
fn scrub_free_vram_zeroes_cached_dirty_blocks_and_reports_exact_stats_off_lock() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    // Intentionally disabled during run so allocations leave dirty cached free blocks!
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    assert!(!mgr.is_zero_vram_on_free());

    let mgr_for_stream = Arc::clone(&mgr);
    let stream_sync_saw_unlocked = Arc::new(AtomicBool::new(false));
    let stream_flag = Arc::clone(&stream_sync_saw_unlocked);
    backend.set_on_stream_sync(move |_| {
        assert!(
            mgr_for_stream.state_is_unlocked(),
            "stream_synchronize during scrub_free_vram MUST run off-lock"
        );
        stream_flag.store(true, Ordering::Release);
    });

    let mgr_for_event = Arc::clone(&mgr);
    backend.set_on_sync_event(move |_| {
        assert!(
            mgr_for_event.state_is_unlocked(),
            "sync_event during scrub_free_vram MUST run off-lock"
        );
    });

    // 1. Partially-live small slab: live_slot stays live, dirty_slot freed without zeroing.
    let live_slot = mgr.alloc_persistent(4096, 1).unwrap();
    let dirty_slot = mgr.alloc_persistent(4096, 1).unwrap();
    mgr.free_persistent(dirty_slot, 1).unwrap();

    // 2. Pending-fence large range (2 MiB).
    backend.set_events_start_pending(true);
    let large_buf = mgr.alloc_persistent(2 * MIB, 2).unwrap();
    mgr.free_persistent(large_buf, 2).unwrap();

    // 3. Idle ScratchArena (4 MiB on stream 3).
    let arena = mgr.scratch_arena_on_stream(16 * MIB, 3).unwrap();
    let arena_va = arena.base_va();
    assert!(arena.ensure_mapped(4 * MIB).unwrap());

    // 4. One unpinned WeightRegion (2 MiB) and one pinned WeightRegion (2 MiB).
    let cold_w = mgr
        .weight_region(2 * MIB, Arc::new(MockWeightSource::new(7)), Some("cold"), None)
        .unwrap();
    let live_w = mgr
        .weight_region(2 * MIB, Arc::new(MockWeightSource::new(8)), Some("live"), None)
        .unwrap();
    #[allow(unsafe_code)]
    let cold_pin = unsafe { cold_w.use_on(1) }.unwrap();
    #[allow(unsafe_code)]
    let _live_pin = unsafe { live_w.use_on(1) }.unwrap();
    drop(cold_pin);

    // Verify 0 zero-fills happened before explicit scrub.
    assert!(backend.memset_calls().is_empty());

    // While capturing, scrub_free_vram fails closed with CaptureMap.
    {
        let _cap = mgr.enter_capture(4).unwrap();
        assert!(matches!(
            mgr.scrub_free_vram(),
            Err(Error::CaptureMap { .. })
        ));
    }

    // Explicit scrub zeroes ALL free/reclaimable ranges and releases unpinned physical slabs.
    let stats = mgr.scrub_free_vram().unwrap();
    assert_eq!(
        stats,
        crate::ScrubStats {
            bytes_zeroed: 4096 + 2 * MIB + 4 * MIB + 2 * MIB,
            bytes_released: 2 * MIB + 4 * MIB + 2 * MIB,
            ranges_zeroed: 4,
            regions_evicted: 1,
        }
    );
    assert!(stream_sync_saw_unlocked.load(Ordering::Acquire));

    let calls = backend.memset_calls();
    assert_eq!(calls.len(), 4);
    assert!(calls.iter().any(|c| c.dst_va == arena_va && c.bytes == 4 * MIB && c.value == 0));
    assert!(calls.iter().any(|c| c.dst_va == cold_w.ptr() && c.bytes == 2 * MIB && c.value == 0));
    assert!(calls.iter().any(|c| c.dst_va == large_buf && c.bytes == 2 * MIB && c.value == 0));
    assert!(calls.iter().any(|c| c.dst_va == dirty_slot && c.bytes == 4096 && c.value == 0));
    assert!(
        !calls.iter().any(|c| c.dst_va == live_slot || c.dst_va == live_w.ptr()),
        "live slot and pinned weight region must never be zeroed"
    );
    assert_eq!(cold_w.state(), RegionState::Unmapped);
    assert_eq!(live_w.state(), RegionState::Pinned);
    assert_eq!(arena.mapped_bytes(), 0);
    // Remaining physical VRAM is strictly the partially-live 2 MiB small slab + 2 MiB pinned weight.
    assert_eq!(backend.allocated_bytes(), 4 * MIB);

    // Calling scrub_free_vram() a second time is an exact no-op (nothing dirty/reclaimable left).
    backend.clear_memset_calls();
    let second = mgr.scrub_free_vram().unwrap();
    assert_eq!(second, crate::ScrubStats::default());
    assert!(backend.memset_calls().is_empty());

    // Freeing live_slot now frees the last slot of the small slab; a final scrub zeroes & releases it.
    mgr.free_persistent(live_slot, 1).unwrap();
    let third = mgr.scrub_free_vram().unwrap();
    assert_eq!(third.bytes_zeroed, 2 * MIB);
    assert_eq!(third.bytes_released, 2 * MIB);
    assert_eq!(third.ranges_zeroed, 1);
    assert_eq!(backend.allocated_bytes(), 2 * MIB); // only `_live_pin` remains
}

#[test]
fn zero_vram_on_free_memset_failure_quarantines_without_unmap() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_reserve_and_config(
        backend.clone(),
        0,
        crate::MemoryManagerConfig::default().with_zero_vram_on_free(true),
    );
    let ptr = mgr.alloc_persistent(2 * MIB, 1).unwrap();
    backend.set_fail_next_memset(Some(Error::DeviceFault {
        operation: "cuMemsetD8Async",
        code: 700,
    }));

    let err = mgr.free_persistent(ptr, 1).unwrap_err();
    assert!(matches!(err, Error::DeviceFault { code: 700, .. }));
    assert!(mgr.is_poisoned());
    assert_eq!(mgr.persistent_stats().quarantined_count, 1);
    assert_eq!(mgr.persistent_stats().quarantined_bytes, 2 * MIB);
    assert!(
        backend.is_mapped(ptr),
        "faulted allocation must stay mapped and quarantined rather than unmapped"
    );

    // Stream synchronization failure during scrub_free_vram also quarantines without unmapping.
    let backend2 = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr2 = GpuMemoryManager::with_backend_and_reserve(backend2.clone(), 0);
    let ptr2 = mgr2.alloc_persistent(2 * MIB, 1).unwrap();
    mgr2.free_persistent(ptr2, 1).unwrap();
    backend2.set_fail_next_stream_sync(Some(Error::DeviceFault {
        operation: "cuStreamSynchronize",
        code: 719,
    }));
    let err2 = mgr2.scrub_free_vram().unwrap_err();
    assert!(matches!(err2, Error::DeviceFault { code: 719, .. }));
    assert!(mgr2.is_poisoned());
    assert_eq!(mgr2.persistent_stats().quarantined_count, 1);
    assert!(
        backend2.is_mapped(ptr2),
        "range whose post-memset stream_synchronize failed must never be unmapped"
    );
}

#[test]
fn scratch_arena_drop_and_trim_sync_failure_quarantine_off_lock_without_unmap_or_free_va() {
    // Part A: `ScratchArenaCore::drop` sync failure quarantines without unmap/release/free_va (P0-1).
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_reserve_and_config(
        backend.clone(),
        0,
        crate::MemoryManagerConfig::default().with_zero_vram_on_free(true),
    );
    let arena = mgr.scratch_arena_on_stream(16 * MIB, 15).unwrap();
    let base_va = arena.base_va();
    assert!(arena.ensure_mapped(4 * MIB).unwrap());
    backend.set_fail_next_stream_sync(Some(Error::DeviceFault {
        operation: "cuStreamSynchronize",
        code: 719,
    }));
    drop(arena);
    assert!(mgr.is_poisoned());
    assert_eq!(backend.total_unmap_calls(), 0);
    assert_eq!(backend.total_release_physical_calls(), 0);
    assert_eq!(backend.total_free_va_calls(), 0);
    assert!(backend.is_mapped(base_va));

    // Part B: `trim_tail` runs `stream_synchronize` strictly off-lock (`inner` unlocked, P1-5)
    // and marks `quarantined` on failure so a subsequent `drop` also skips unmap/free_va.
    let backend2 = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr2 = GpuMemoryManager::with_backend_reserve_and_config(
        backend2.clone(),
        0,
        crate::MemoryManagerConfig::default().with_zero_vram_on_free(true),
    );
    let arena2 = Arc::new(mgr2.scratch_arena_on_stream(16 * MIB, 16).unwrap());
    let base_va2 = arena2.base_va();
    assert!(arena2.ensure_mapped(4 * MIB).unwrap());
    let arena2_probe = Arc::clone(&arena2);
    let saw_inner_unlocked = Arc::new(AtomicBool::new(false));
    let saw_flag = Arc::clone(&saw_inner_unlocked);
    backend2.set_on_stream_sync(move |_| {
        // `high_water_mapped_bytes()` locks `arena2.core.inner`; succeeding here proves `inner`
        // is NOT held across blocking `stream_synchronize`!
        let _ = arena2_probe.high_water_mapped_bytes();
        saw_flag.store(true, Ordering::Release);
    });
    backend2.set_fail_next_stream_sync(Some(Error::DeviceFault {
        operation: "cuStreamSynchronize",
        code: 719,
    }));
    let err = arena2.trim_tail(0).unwrap_err();
    assert!(matches!(err, Error::DeviceFault { code: 719, .. }));
    assert!(saw_inner_unlocked.load(Ordering::Acquire));
    assert!(mgr2.is_poisoned());
    drop(arena2);
    assert_eq!(backend2.total_unmap_calls(), 0);
    assert_eq!(backend2.total_free_va_calls(), 0);
    assert!(backend2.is_mapped(base_va2));
}

#[test]
fn tracked_event_stream_wait_capture_error_defers_cleanly_and_flushes_after_exit() {
    // P0-2: transient `CUDA_ERROR_CAPTURED_EVENT` (901) from `stream_wait_event` must NOT latch
    // `TrackedEvent::failed = true`; the free defers cleanly and zeroes/unmaps on next flush.
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_reserve_and_config(
        backend.clone(),
        0,
        crate::MemoryManagerConfig::default().with_zero_vram_on_free(true),
    );
    let ptr = mgr.alloc_persistent(2 * MIB, 7).unwrap();
    mgr.record_stream_persistent(ptr, 8).unwrap();
    backend.set_fail_next_stream_wait(Some(Error::Cuda {
        operation: "cuStreamWaitEvent",
        code: 901,
    }));

    mgr.free_persistent(ptr, 7).unwrap();
    assert!(!mgr.is_poisoned());
    assert_eq!(mgr.persistent_stats().quarantined_count, 0);
    assert!(
        backend.memset_calls().is_empty(),
        "deferred free must not zero while capture rejected stream_wait_event"
    );

    // Next flush retries `stream_wait_event` cleanly, zeroes on stream 7, and releases 2 MiB.
    let freed = mgr.trim_fast().unwrap();
    assert_eq!(freed, 2 * MIB);
    assert!(!mgr.is_poisoned());
    assert_eq!(mgr.persistent_stats().quarantined_count, 0);
    assert_eq!(
        backend.memset_calls(),
        vec![crate::backend::mock::MemsetRecord {
            dst_va: ptr,
            value: 0,
            bytes: 2 * MIB,
            stream: 7,
        }]
    );
    assert_eq!(backend.allocated_bytes(), 0);
}

#[test]
fn default_stream_zero_scratch_trim_blocked_during_sibling_capture() {
    // P0-3: legacy default stream `0` has implicit synchronization with capturing streams and
    // must fail closed with `CaptureMap` (and be skipped by sibling-stream reclaim) while any
    // sibling stream is capturing.
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_reserve_and_config(
        backend.clone(),
        0,
        crate::MemoryManagerConfig::default().with_zero_vram_on_free(true),
    );
    let arena = mgr.scratch_arena(16 * MIB).unwrap();
    assert_eq!(arena.stream(), 0);
    assert!(arena.ensure_mapped(4 * MIB).unwrap());

    let cap = mgr.enter_capture(5).unwrap();
    assert!(matches!(arena.trim_tail(0), Err(Error::CaptureMap { .. })));
    let rep = mgr
        .reclaim_on_stream(4 * MIB, 6, ReclaimProtect::NONE)
        .unwrap();
    assert_eq!(rep.reclaimed_bytes, 0);
    assert_eq!(arena.mapped_bytes(), 4 * MIB);
    assert!(
        backend.memset_calls().is_empty(),
        "must not enqueue memset on default stream 0 while stream 5 is capturing"
    );

    drop(cap);
    assert_eq!(arena.trim_tail(0).unwrap(), 4 * MIB);
    assert_eq!(backend.memset_calls().len(), 1);
    assert_eq!(backend.allocated_bytes(), 0);
}

#[test]
fn weight_region_drop_failure_skips_free_va_and_deferred_consumer_streams_quarantine() {
    // P0-4 Part A: `WeightRegion::drop` zero/sync failure poisons manager and skips unmap/free_va.
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_reserve_and_config(
        backend.clone(),
        0,
        crate::MemoryManagerConfig::default().with_zero_vram_on_free(true),
    );
    let region = mgr
        .weight_region(2 * MIB, Arc::new(MockWeightSource::new(1)), Some("drop_fail"), None)
        .unwrap();
    let va = region.ptr();
    #[allow(unsafe_code)]
    let pin = unsafe { region.use_on(1) }.unwrap();
    drop(pin);
    backend.set_fail_next_stream_sync(Some(Error::DeviceFault {
        operation: "cuStreamSynchronize",
        code: 719,
    }));
    drop(region);
    assert!(mgr.is_poisoned());
    assert_eq!(backend.total_unmap_calls(), 0);
    assert_eq!(backend.total_free_va_calls(), 0);
    assert!(backend.is_mapped(va));

    // P0-4 Part B: `WeightRegion::drop` with still-capturing `deferred_consumer_streams`
    // quarantines slabs rather than zeroing/unmapping while consumer stream may still read.
    let backend2 = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr2 = GpuMemoryManager::with_backend_reserve_and_config(
        backend2.clone(),
        0,
        crate::MemoryManagerConfig::default().with_zero_vram_on_free(true),
    );
    let region2 = mgr2
        .weight_region(2 * MIB, Arc::new(MockWeightSource::new(2)), Some("deferred_drop"), None)
        .unwrap();
    let va2 = region2.ptr();
    #[allow(unsafe_code)]
    let pin2 = unsafe { region2.use_on(1) }.unwrap();
    let _cap = mgr2.enter_capture(5).unwrap();
    #[allow(unsafe_code)]
    let region2 = unsafe { pin2.try_into_fenced_region(&[5]) }.unwrap();
    drop(region2);
    assert!(backend2.memset_calls().is_empty());
    assert_eq!(backend2.total_unmap_calls(), 0);
    assert_eq!(backend2.total_free_va_calls(), 0);
    assert!(backend2.is_mapped(va2));
}

#[test]
fn shared_weight_scrub_requested_survives_non_zeroing_peer_eviction() {
    // P2-10: if `scrub_free_vram` (force_zero=true) evicts one alias of a shared slab while a
    // peer alias is still pinned, the peer's later non-zeroing eviction MUST still zero before unmap.
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    assert!(!mgr.is_zero_vram_on_free());

    let shared_sha: ChunkSha256 = [0x99; 32];
    let reg_a = mgr
        .weight_region(4 * MIB, Arc::new(MockWeightSource::new(1)), Some("a"), Some(shared_sha))
        .unwrap();
    let reg_b = mgr
        .weight_region(4 * MIB, Arc::new(MockWeightSource::new(1)), Some("b"), Some(shared_sha))
        .unwrap();

    #[allow(unsafe_code)]
    let pin_a = unsafe { reg_a.use_on(1) }.unwrap();
    #[allow(unsafe_code)]
    let pin_b = unsafe { reg_b.use_on(1) }.unwrap();
    drop(pin_a);

    // Scrub evicts reg_a while reg_b is pinned -> latches `scrub_requested`, 0 memsets while live.
    let stats = mgr.scrub_free_vram().unwrap();
    assert_eq!(stats.regions_evicted, 1);
    assert_eq!(stats.bytes_zeroed, 0);
    assert!(backend.memset_calls().is_empty());

    // Now unpin reg_b and evict via ordinary non-zeroing path -> MUST zero before unmap!
    drop(pin_b);
    assert_eq!(reg_b.evict_idle(true).unwrap(), 4 * MIB);
    assert_eq!(
        backend.memset_calls(),
        vec![crate::backend::mock::MemsetRecord {
            dst_va: reg_b.ptr(),
            value: 0,
            bytes: 4 * MIB,
            stream: 0,
        }]
    );
    assert_eq!(backend.allocated_bytes(), 0);
}

#[test]
fn scratch_arena_concurrent_acquire_use_waits_for_trim_and_rejects_after_quarantine() {
    use std::sync::Barrier;

    // P0-2 Part A: TWO concurrent `acquire_use` callers (`prev == 0` AND `prev > 0`) MUST both
    // block on `trim_done` until an off-lock `trim_tail` completes!
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_reserve_and_config(
        backend.clone(),
        0,
        crate::MemoryManagerConfig::default().with_zero_vram_on_free(true),
    );
    let arena = Arc::new(mgr.scratch_arena_on_stream(16 * MIB, 19).unwrap());
    assert!(arena.ensure_mapped(4 * MIB).unwrap());

    let in_sync = Arc::new(Barrier::new(2));
    let release_sync = Arc::new(Barrier::new(2));
    let in_sync_cb = Arc::clone(&in_sync);
    let release_sync_cb = Arc::clone(&release_sync);
    backend.set_on_stream_sync(move |_| {
        in_sync_cb.wait();
        release_sync_cb.wait();
    });

    let arena_trim = Arc::clone(&arena);
    let trim_thread = std::thread::spawn(move || arena_trim.trim_tail(0));

    // Wait until `trim_tail` is parked inside off-lock `stream_synchronize`.
    in_sync.wait();

    // Spawn TWO concurrent `acquire_use` waiters (`prev == 0` and `prev == 1`).
    let acquired_count = Arc::new(AtomicUsize::new(0));
    let mut waiters = Vec::new();
    for _ in 0..2 {
        let a = Arc::clone(&arena);
        let cnt = Arc::clone(&acquired_count);
        waiters.push(std::thread::spawn(move || {
            let g = a.acquire_use();
            cnt.fetch_add(1, Ordering::AcqRel);
            g
        }));
    }

    // Give both waiter threads time to increment `in_use` and block on `trim_done`.
    for _ in 0..50 {
        if arena.is_in_use() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    assert_eq!(
        acquired_count.load(Ordering::Acquire),
        0,
        "neither the first (prev==0) nor second (prev>0) acquire_use may return while off-lock trim is in flight"
    );

    // Let `trim_tail` finish -> both waiters unblock cleanly and observe `mapped_bytes() == 0`.
    release_sync.wait();
    assert_eq!(trim_thread.join().unwrap().unwrap(), 4 * MIB);
    for w in waiters {
        let guard = w.join().unwrap();
        assert_eq!(arena.mapped_bytes(), 0);
        drop(guard);
    }
    assert_eq!(acquired_count.load(Ordering::Acquire), 2);

    // P0-2 Part B: `ensure_mapped_leased` fast path MUST reject a quarantined/poisoned arena
    // even when `mapped_bytes() >= target`!
    let backend2 = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr2 = GpuMemoryManager::with_backend_reserve_and_config(
        backend2.clone(),
        0,
        crate::MemoryManagerConfig::default().with_zero_vram_on_free(true),
    );
    let arena2 = mgr2.scratch_arena_on_stream(16 * MIB, 20).unwrap();
    assert!(arena2.ensure_mapped(4 * MIB).unwrap());
    backend2.set_fail_next_stream_sync(Some(Error::DeviceFault {
        operation: "cuStreamSynchronize",
        code: 719,
    }));
    assert!(arena2.trim_tail(0).is_err());
    assert_eq!(arena2.mapped_bytes(), 4 * MIB);
    // Requesting <= 4 MiB (fast path!) MUST fail closed with `Error::Poisoned`!
    assert!(matches!(
        arena2.ensure_mapped_leased(2 * MIB),
        Err(Error::Poisoned(_))
    ));
    assert!(matches!(
        arena2.ensure_mapped_leased(0),
        Err(Error::Poisoned(_))
    ));

    // P1-3: dropping an unpinned WeightRegion during a sibling stream's capture when
    // `zero_vram_on_free == false` MUST still release its VRAM (zero leak).
    let backend3 = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr3 = GpuMemoryManager::with_backend_and_reserve(backend3.clone(), 0);
    let region3 = mgr3
        .weight_region(2 * MIB, Arc::new(MockWeightSource::new(3)), Some("w3"), None)
        .unwrap();
    #[allow(unsafe_code)]
    let pin3 = unsafe { region3.use_on(1) }.unwrap();
    drop(pin3);
    let _cap3 = mgr3.enter_capture(5).unwrap();
    drop(region3);
    assert_eq!(
        backend3.allocated_bytes(),
        0,
        "non-zeroing WeightRegion::drop during sibling capture must not leak VRAM"
    );
    assert!(backend3.memset_calls().is_empty());
}
