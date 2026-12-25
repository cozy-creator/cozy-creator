//! Comprehensive CPU-mock unit test suite for `varena::GpuMemoryManager` (`var-043`).
#![allow(unsafe_code)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::backend::mock::MockBackend;
use crate::backend::{
    NvmlDeviceSelector, SLAB_GRANULARITY, format_cuda_uuid, resolve_visible_device_selector,
};
use crate::error::{Error, Result};
use crate::hooks::{FnReclaimHook, HookGuard, HookPriority, ReclaimHook};
use crate::host_cache::{PinnedHostBudget, compute_host_cache_limit_bytes};
use crate::manager::{AdaptiveOp, ExternalVramKind, GpuMemoryManager, ReclaimProtect, WorkingScope};
use crate::regime::{
    ExecutionRegime, FALLBACK_PHYSICAL_RESERVE_BYTES, MEASURED_BASELINE_SLACK_BYTES, RegimeInput,
    measured_usable_vram_bytes, select_regime,
};

const MIB: usize = 1024 * 1024;
const GIB: usize = 1024 * 1024 * 1024;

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

/// What an owner keeps for its next run: its `WarmCache` hook gives up the oldest first.
struct IdleCache {
    mgr: Arc<GpuMemoryManager>,
    ptrs: Mutex<Vec<u64>>,
    bytes: usize,
    stream: u64,
}

impl IdleCache {
    fn fill(
        mgr: &Arc<GpuMemoryManager>,
        count: usize,
        bytes: usize,
        stream: u64,
    ) -> (Arc<Self>, HookGuard) {
        let ptrs = (0..count).map(|_| mgr.alloc_persistent(bytes, stream).unwrap()).collect();
        let cache = Arc::new(Self {
            mgr: Arc::clone(mgr),
            ptrs: Mutex::new(ptrs),
            bytes,
            stream,
        });
        let hook = mgr.register_hook(cache.clone());
        (cache, hook)
    }

    fn kept(&self) -> usize {
        self.ptrs.lock().unwrap().len()
    }
}

impl ReclaimHook for IdleCache {
    fn name(&self) -> &str {
        "idle_cache"
    }

    fn priority(&self) -> HookPriority {
        HookPriority::WarmCache
    }

    fn reclaimable_bytes(&self) -> usize {
        self.kept() * self.bytes
    }

    fn reclaim(&self, _target_bytes: usize) -> usize {
        let mut ptrs = self.ptrs.lock().unwrap();
        if !ptrs.is_empty() {
            self.mgr.free_persistent(ptrs.remove(0), self.stream).unwrap();
        }
        0 // Only the pool can confirm that this backing was released.
    }
}

#[test]
fn three_rung_reclaim_ordering_and_off_lock_invariants() {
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
    let _guards = [
        ("rung1_zero_cost", HookPriority::ZeroCost, 2 * MIB),
        ("rung2_warm_cache", HookPriority::WarmCache, 2 * MIB),
        ("rung3_last_resort", HookPriority::LastResort, 4 * MIB),
    ]
    .map(|(name, priority, freed_per_call)| {
        mgr.register_hook(Arc::new(RecordingHook {
            name,
            priority,
            freed_per_call,
            log: Arc::clone(&log),
            manager: Arc::clone(&mgr),
            calls: AtomicUsize::new(0),
        }))
    });

    // A retired allocation with a pending fence: rung 3 waits for its event off-lock.
    backend.set_events_start_pending(true);
    let p_large = mgr.alloc_persistent(2 * MIB, 1).unwrap();
    mgr.free_persistent(p_large, 1).unwrap();

    // More than all rungs together can give.
    let report = mgr.reclaim(20 * MIB).unwrap();
    assert_eq!(report.rung_reached, 3);
    assert_eq!(report.rung1_bytes, 2 * MIB);
    assert_eq!(report.rung2_bytes, 2 * MIB);
    assert_eq!(report.rung3_bytes, 6 * MIB); // The retired 2 MiB and the last resort's 4.
    assert_eq!(report.reclaimed_bytes, 10 * MIB);
    assert_eq!(
        *log.lock().unwrap(),
        vec!["rung1_zero_cost", "rung2_warm_cache", "rung3_last_resort"]
    );
    // Built-in cuDeviceGraphMemTrim ZeroCost hook also ran in Rung 1.
    assert!(backend.graph_mem_trim_calls() >= 1);
    assert!(sync_saw_unlocked.load(Ordering::Acquire));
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
    let _g3 = mgr.register_hook(Arc::new(RecordingHook {
        name: "rung3",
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
    assert_eq!(*log.lock().unwrap(), vec!["rung1"]);
}

#[test]
fn capture_depth_fails_closed_with_capture_map() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend, 0);
    const STREAM_A: u64 = 1;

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

    // 2. PersistentPool on STREAM_A: existing small slab free slot succeeds; new 2 MiB slab fails closed!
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
    assert_ne!(mgr.alloc_persistent(4 * MIB, STREAM_A).unwrap(), 0);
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
fn bug2_warm_cache_hook_and_recursive_reclaim_guard_zero_deadlock() {
    // 1. An allocation that finds no room runs the hooks; one that enters allocation or reclaim
    //    again MUST fail loudly and immediately rather than deadlocking or recursing infinitely!
    let backend = Arc::new(MockBackend::new(0, 4 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend, 0);
    let _live = mgr.alloc_persistent(4 * MIB, 1).unwrap();

    let mgr_for_hook = Arc::clone(&mgr);
    let recursive_alloc_rejected = Arc::new(AtomicBool::new(false));
    let recursive_alloc_rejected_c = Arc::clone(&recursive_alloc_rejected);
    let _hook_guard = mgr.register_hook(Arc::new(FnReclaimHook::new(
        "test_warm_cache_callback",
        HookPriority::WarmCache,
        move |_| {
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
    assert!(mgr.alloc_persistent(2 * MIB, 1).unwrap_err().is_oom());
    assert!(
        recursive_alloc_rejected.load(Ordering::Acquire),
        "recursive allocation/reclaim inside ReclaimHook MUST fail loudly with Error::Invalid"
    );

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

#[test]
fn bug9_failed_reservation_leaves_the_accounting_as_it_was() {
    // 4 MiB persistent alloc with only 2 MiB cap room MUST fail cleanly with 0 leaked accounting.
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

    // (c) `sync_event` error during Rung 3 of `reclaim()`: quarantines pending slab (never unmapped!),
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
// and var-048 (per-stream capture scope, device-wide cap,
// measured baseline, foreign-process typed wait).
// ---------------------------------------------------------------------------

#[test]
fn var047_nccl_registered_pages_immune_to_reclaim_trim_and_pause() {
    let backend = Arc::new(MockBackend::new(0, 64 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    let (cache, _hook) = IdleCache::fill(&mgr, 1, 4 * MIB, 1);

    // `free_persistent` MUST refuse a buffer registered with NCCL with `Error::NcclPinned`!
    let comm_buf = mgr.alloc_persistent(2 * MIB, 1).unwrap();
    let comm_pin_id = mgr.register_nccl_pinned_range(comm_buf, 2 * MIB).unwrap();
    assert!(matches!(
        mgr.free_persistent(comm_buf, 1),
        Err(Error::NcclPinned { .. })
    ));

    // A full reclaim takes the idle 4 MiB and leaves the registered buffer mapped.
    assert_eq!(mgr.reclaim(usize::MAX).unwrap().reclaimed_bytes, 4 * MIB);
    assert_eq!(cache.kept(), 0);
    assert_eq!(mgr.trim_fast().unwrap(), 0);
    assert!(backend.is_mapped(comm_buf));
    assert_eq!(backend.unmap_count(comm_buf), 0);

    // Deregistered, it goes like any other.
    assert!(mgr.unregister_nccl_pinned_range(comm_pin_id));
    mgr.free_persistent(comm_buf, 1).unwrap();
    assert_eq!(mgr.reclaim(usize::MAX).unwrap().reclaimed_bytes, 2 * MIB);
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
fn var048_run_adaptive_shortfall_reclaim_preserves_other_resident_models() {
    let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend, 0);
    mgr.set_vram_cap(Some(16 * MIB));

    let owner_vae = mgr.register_owner("vae-decode");

    // 3 independent 4 MiB resident models (12 MiB total, leaving 4 MiB free).
    let (models, _hook) = IdleCache::fill(&mgr, 3, 4 * MIB, 1);
    assert_eq!(mgr.free_bytes(), 4 * MIB);

    // VAE adaptive op:
    // - Level 2 (Full): needs 10 MiB -> OOMs (`Exhausted { requested: 10 MiB, available: 4 MiB }`)
    // - Level 1 (Tiled): needs 6 MiB (estimated_bytes(1) == 6 MiB -> shortfall is ONLY 2 MiB,
    //   rounded to 2 MiB -> evicts ONLY ONE 4 MiB model, leaving the two others resident!)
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
    // The oldest model was evicted (freeing 4 MiB -> 8 MiB free >= 6 MiB), the two others SURVIVED!
    assert_eq!(models.kept(), 2);
}

#[test]
fn var048_per_stream_capture_isolation_and_toctou_close() {
    use std::sync::Barrier;

    const STREAM_A: u64 = 101; // DiT lane capturing
    const STREAM_B: u64 = 202; // TE lane running concurrently

    // Part 1: while STREAM_A captures, STREAM_B allocates (even triggering reclaim!) without
    // `CaptureMap`, while STREAM_A fails closed with `CaptureMap`.
    {
        let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
        let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);

        let a = mgr.alloc_persistent(2 * MIB, STREAM_A).unwrap();
        let (donor, _hook) = IdleCache::fill(&mgr, 1, 4 * MIB, STREAM_B);

        // Enter capture ONLY on STREAM_A.
        let cap_a = mgr.enter_capture(STREAM_A).unwrap();
        assert!(mgr.is_stream_capturing(STREAM_A));
        assert!(!mgr.is_stream_capturing(STREAM_B));

        assert!(matches!(
            mgr.alloc_persistent(2 * MIB, STREAM_A),
            Err(Error::CaptureMap { .. })
        ));

        // 2 + 4 + 12 MiB don't fit in 16: what STREAM_B's lane kept goes, STREAM_A's stays.
        let b = mgr.alloc_persistent(12 * MIB, STREAM_B).unwrap();
        assert_eq!(donor.kept(), 0);
        assert!(backend.is_mapped(a));

        mgr.free_persistent(b, STREAM_B).unwrap();
        drop(cap_a);
        assert!(!mgr.is_stream_capturing(STREAM_A));
    }

    // Part 2: TOCTOU closure — an in-flight VMM `create_physical`/`map` on STREAM_A delays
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

        let (cache, _hook) = IdleCache::fill(&mgr, 3, 4 * MIB, 1);
        // 12 MiB resident under 16 MiB cap -> cap_remaining = 4 MiB, while raw driver free > 23 GiB!
        assert_eq!(mgr.free_bytes(), 4 * MIB);
        let (raw_free, _) = mgr.raw_mem_info().unwrap();
        assert!(raw_free > 20 * GIB);

        // `ensure_free_vram(8 MiB)` MUST NOT bypass the cap using raw_free > 20 GiB:
        // it must reclaim the 4 MiB shortfall so `free_bytes()` reaches 8 MiB!
        let freed = mgr.ensure_free_vram(8 * MIB).unwrap();
        assert_eq!(freed, 4 * MIB);
        assert_eq!(mgr.free_bytes(), 8 * MIB);
        assert_eq!(cache.kept(), 2);
    }
}

#[test]
fn var048_shared_gpu_foreign_pressure_surfaces_typed_wait_not_oom() {
    let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 0);
    mgr.set_shared(true);
    mgr.set_vram_cap(Some(12 * MIB));
    assert!(mgr.is_shared());

    // 6 MiB of our own are in use (`cap_remaining = 6 MiB`); what is idle would go first, see
    // `p1_shared_gpu_reclaims_what_it_keeps_idle_before_foreign_pressure`.
    let _in_use = mgr.alloc_persistent(6 * MIB, 1).unwrap();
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

    // 2. `run_adaptive` MUST propagate `ForeignMemoryPressure` immediately without stepping down!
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
    assert_eq!(mgr.tracked_resident_bytes(), 6 * MIB);

    // Once foreign process releases its 8 MiB, the exact same allocation succeeds!
    backend.set_foreign_used_bytes(0);
    let ptr = mgr.alloc_persistent(4 * MIB, 1).unwrap();
    mgr.free_persistent(ptr, 1).unwrap();
    assert_eq!(mgr.trim_fast().unwrap(), 4 * MIB);
}

// ---------------------------------------------------------------------------
// Deterministic P0/P1 regression tests (event-race, capture-safe free,
// non-sticky poison guard, shared-GPU reclaim-first).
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
}

type EventHook = Arc<dyn Fn(u64) + Send + Sync>;
type MemInfoHook = Arc<dyn Fn() + Send + Sync>;

/// Strict CUDA event/capture/VMM backend wrapper detecting use-after-destroy,
/// concurrent destroy-during-sync, and captured-event recording.
struct StrictEventBackend {
    inner: MockBackend,
    events_start_pending: AtomicBool,
    use_after_destroy: AtomicUsize,
    captured_event_records: AtomicUsize,
    state: Mutex<StrictEventState>,
    on_sync_enter: Mutex<Option<EventHook>>,
    fail_next_sync_event: Mutex<Option<Error>>,
    on_mem_info: Mutex<Option<MemInfoHook>>,
}

impl StrictEventBackend {
    fn new(total_capacity: usize) -> Self {
        Self {
            inner: MockBackend::new(0, total_capacity, 0),
            events_start_pending: AtomicBool::new(false),
            use_after_destroy: AtomicUsize::new(0),
            captured_event_records: AtomicUsize::new(0),
            state: Mutex::new(StrictEventState { next_event: 1, ..Default::default() }),
            on_sync_enter: Mutex::new(None),
            fail_next_sync_event: Mutex::new(None),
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
    fn nvml_free_bytes(&self) -> Option<u64> { self.inner.nvml_free_bytes() }
    fn nvml_process_used_bytes(&self, pid: u32) -> Option<u64> { self.inner.nvml_process_used_bytes(pid) }
    fn device_graph_mem_trim(&self) -> Result<()> { self.inner.device_graph_mem_trim() }
    fn mem_info(&self) -> Result<(usize, usize)> {
        let hook = self.on_mem_info.lock().unwrap().clone();
        if let Some(f) = hook { f(); }
        self.inner.mem_info()
    }
    fn map(&self, va: u64, b: usize, h: u64) -> Result<()> { self.inner.map(va, b, h) }
    fn unmap(&self, va: u64, b: usize) -> Result<()> { self.inner.unmap(va, b) }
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
    // Rung 3's off-lock sync_event vs alloc_persistent -> poll_and_unmap_free.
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
fn p1_shared_gpu_reclaims_what_it_keeps_idle_before_foreign_pressure() {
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

    let (cache, hook) = IdleCache::fill(&mgr, 2, 4 * MIB, 1);
    backend.inner.set_foreign_used_bytes(6 * MIB); // driver_free = 2 MiB, cap_remaining = 4 MiB

    let p = mgr
        .alloc_persistent(4 * MIB, 1)
        .expect("shared GPU must reclaim what it keeps idle before ForeignMemoryPressure");
    assert!(saw_unlocked.load(Ordering::Acquire));
    assert_eq!(cache.kept(), 1);

    // With nothing left to give back, ForeignMemoryPressure surfaces cleanly.
    drop(hook);
    let err = mgr.alloc_persistent(4 * MIB, 1).expect_err("expected ForeignMemoryPressure");
    assert!(err.is_foreign_pressure() && !err.is_oom());
    mgr.free_persistent(p, 1).unwrap();
    assert_eq!(mgr.trim_fast().unwrap(), 4 * MIB);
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
    fn stream_is_capturing(&self, stream: u64) -> Result<bool> {
        self.inner.stream_is_capturing(stream)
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
fn finding7_per_stream_trim_fast_and_acquire_with_reclaim() {
    const STREAM_A: u64 = 101;
    const STREAM_B: u64 = 202;

    let backend = Arc::new(MockBackend::new(0, 16 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend, 0);

    // What lane B keeps idle, plus completed persistent frees on STREAM_A and STREAM_B.
    let (cache_b, _hook) = IdleCache::fill(&mgr, 2, 4 * MIB, STREAM_B);
    let p_a = mgr.alloc_persistent(2 * MIB, STREAM_A).unwrap();
    let p_b = mgr.alloc_persistent(2 * MIB, STREAM_B).unwrap();
    mgr.free_persistent(p_a, STREAM_A).unwrap();
    mgr.free_persistent(p_b, STREAM_B).unwrap();

    // Enter capture strictly on STREAM_A.
    let _cap_a = mgr.enter_capture(STREAM_A).unwrap();

    // Global & STREAM_A-scoped calls MUST fail closed with `CaptureMap`.
    assert!(matches!(mgr.trim_fast(), Err(Error::CaptureMap { .. })));
    assert!(matches!(
        mgr.trim_fast_on_stream(STREAM_A),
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

    // 2. `acquire_with_reclaim_on_stream(..., STREAM_B)` reclaims on OOM and retries!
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
    assert_eq!(cache_b.kept(), 1);

    // 3. `ensure_free_vram_on_stream` frees the last one for STREAM_B.
    let freed_hdr = mgr.ensure_free_vram_on_stream(14 * MIB, STREAM_B).unwrap();
    assert_eq!(freed_hdr, 4 * MIB);
    assert_eq!(cache_b.kept(), 0);

    // Once STREAM_A exits capture, STREAM_A's skipped 2 MiB slab reclaims cleanly.
    drop(_cap_a);
    assert_eq!(mgr.trim_fast().unwrap(), 2 * MIB);
}

#[test]
fn kogorou_overceiling_deficit_alloc_evicts_two_and_succeeds() {
    const DEFICIT: usize = 320 * 1024; // 385,875,968 - 385,548,288
    let backend = Arc::new(MockBackend::new(0, 18 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 2 * MIB);
    assert!(!mgr.is_shared());
    let (cache, _hook) = IdleCache::fill(&mgr, 4, 4 * MIB, 1);
    backend.set_extra_driver_used_bytes(DEFICIT);
    assert_eq!(mgr.free_bytes(), 0);
    assert_eq!(mgr.usable_capacity_bytes(), 16 * MIB - DEFICIT);

    mgr.alloc_persistent(4 * MIB, 1)
        .expect("an allocation must cover over-ceiling deficit + request by evicting 2");
    assert_eq!(cache.kept(), 2);
    assert!(mgr.tracked_resident_bytes() <= mgr.usable_capacity_bytes());
}

#[test]
fn ensure_free_vram_reclaims_overceiling_deficit_plus_target() {
    const DEFICIT: usize = 320 * 1024;
    let backend = Arc::new(MockBackend::new(0, 18 * MIB, 0));
    let mgr = GpuMemoryManager::with_backend_and_reserve(backend.clone(), 2 * MIB);
    let (_cache, _hook) = IdleCache::fill(&mgr, 4, 4 * MIB, 1);
    backend.set_extra_driver_used_bytes(DEFICIT);
    assert_eq!(mgr.free_bytes(), 0);

    assert_eq!(mgr.ensure_free_vram(4 * MIB).unwrap(), 8 * MIB);
    assert_eq!(mgr.free_bytes(), 8 * MIB - DEFICIT);
}

#[test]
fn reserve_vram_with_reclaim_all_live_genuine_oom_and_last_resort_ceiling_refresh() {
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
    let live: Vec<_> = (0..4).map(|_| mgr.alloc_persistent(4 * MIB, 1).unwrap()).collect();
    let err = mgr.alloc_persistent(4 * MIB, 1).expect_err("expected Exhausted");
    assert!(matches!(err, Error::Exhausted { requested_bytes, available_bytes: 0 } if requested_bytes == 4 * MIB));
    assert_eq!(calls.load(Ordering::Acquire), 1, "genuine OOM must not spin");
    drop(guard);
    for ptr in live {
        mgr.free_persistent(ptr, 1).unwrap();
    }
    assert_eq!(mgr.trim_fast().unwrap(), 16 * MIB);

    // Part B: LastResort hook freeing external driver VRAM refreshes ceiling before retry.
    backend.set_extra_driver_used_bytes(4 * MIB);
    assert_eq!(mgr.free_bytes(), 12 * MIB);
    for _ in 0..3 {
        mgr.alloc_persistent(4 * MIB, 1).unwrap();
    }
    let b_hook = Arc::clone(&backend);
    let _lr = mgr.register_hook(Arc::new(FnReclaimHook::new(
        "release-driver-exec",
        HookPriority::LastResort,
        move |_| {
            b_hook.set_extra_driver_used_bytes(0);
            4 * MIB
        },
    )));
    mgr.alloc_persistent(4 * MIB, 1).expect("LastResort ceiling refresh must allow retry");
    assert_eq!(mgr.usable_capacity_bytes(), 16 * MIB);
}

#[test]
fn sync_pending_persistent_fences_unmaps_slabs_without_running_warm_hooks() {
    // 1. Happy path: pending `PersistentPool` retirement unmaps directly off-lock while
    //    `HookPriority::WarmCache` stays intact.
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
        assert_eq!(backend.sync_event_calls() > 0, pending);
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
            "newly dropped 2 MiB pending buffer must be waited on in Rung 3 before touching second owner"
        );
        for live in lives {
            mgr.free_persistent(live, 1).unwrap();
        }
    }

    // (b) A concurrent drop on an excluded capturing stream is deferred (not waitable) and must
    //     not falsely abort Rung 2 before reaching the next WarmCache hook on a non-capturing stream.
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
            report.rung_reached, 2,
            "excluded capturing-stream drop must not force premature Rung 3 escalation"
        );
    }
}
