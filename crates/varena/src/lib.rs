//! Single-authority GPU memory manager (`varena::GpuMemoryManager`) with 2 MiB VMM physical
//! slabs, `PersistentPool`, `ReclaimHook`s, ONE 3-rung `reclaim()` ladder, deterministic 4-regime
//! `select_regime()`, and host-RAM `PinnedHostBudget`.
#![deny(unsafe_code)]

/// Typed `varena` errors and result alias.
pub mod error;
pub use error::{Error, Result};

/// Pure-CPU host-RAM budget & legacy cross-process ledger (available without `cuda`).
pub mod ledger;

/// Pinned host-RAM budget authority bounded by `min(70% RAM, RAM - os_floor)` and live
/// `MemAvailable`/cgroup admission.
pub mod host_cache;
pub use host_cache::{
    PinnedHostBudget, PinnedHostReservation, compute_host_cache_limit_bytes,
    detect_total_host_ram_bytes, global_pinned_host_budget, host_admission_allows,
    live_host_admission_allows,
};

/// Deterministic 4-regime execution selector (`FullResident` / `DoubleBuffered` / `SingleBlock` /
/// `TiledFallback`) and physical-fit check.
pub mod regime;
pub use regime::{
    ExecutionRegime, FALLBACK_PHYSICAL_RESERVE_BYTES, MEASURED_BASELINE_SLACK_BYTES,
    PhysicalFloor, RegimeDecision, RegimeInput, check_physical_fit_against,
    measured_usable_vram_bytes, select_regime,
};

/// External VRAM reclaim hook registry (`HookPriority::{ZeroCost, WarmCache, LastResort}`).
pub mod hooks;
pub use hooks::{FnReclaimHook, HookGuard, HookPriority, ReclaimHook};

/// Apple Silicon Metal unified-memory buffer pool (`MTLResourceStorageModeShared`).
#[cfg(feature = "metal")]
pub mod metal;

/// CUDA VMM hardware backend + CPU mock backend.
#[cfg(feature = "cuda")]
pub mod backend;
#[cfg(feature = "cuda")]
pub use backend::{
    SLAB_GRANULARITY, VmmBackend, format_cuda_uuid, query_nvml_free_bytes, query_nvml_total_bytes,
};

/// What stands last on each CUDA stream, for kernels that may start early.
#[cfg(feature = "cuda")]
pub mod stream_tail;

/// 2 MiB VMM size-classed & dedicated persistent pool with stream-fenced `drop_on_stream`.
#[cfg(feature = "cuda")]
pub mod persistent;
#[cfg(feature = "cuda")]
pub use persistent::{PersistentPoolStats, SIZE_CLASSES};

/// Single-authority per-GPU `GpuMemoryManager`, 3-rung `reclaim()`, capture/replay guards,
/// `OwnerHandle`, and `AdaptiveOp`.
#[cfg(feature = "cuda")]
pub mod manager;
#[cfg(feature = "cuda")]
pub use manager::{
    AdaptiveOp, CaptureGuard, ExternalVramKind, GpuMemoryManager, NcclPinnedRangeGuard,
    OwnerHandle, ReclaimProtect, ReclaimProtectGuard, ReclaimReport, ReplayGuard, Stats,
    WorkingScope, device_free_bytes, device_stats, nvml_process_used_bytes, run_adaptive,
};

#[cfg(all(test, feature = "cuda"))]
mod tests;
