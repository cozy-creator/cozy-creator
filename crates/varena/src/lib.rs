//! Single-authority GPU memory manager (`varena::GpuMemoryManager`) with 2 MiB VMM physical
//! slabs, fixed-VA `ScratchArena`, `PersistentPool`, `ReclaimHook`s, ONE 4-rung `reclaim()`
//! ladder, deterministic 4-regime `select_regime()`, and host-RAM `PinnedHostBudget`.
#![deny(unsafe_code)]

/// Typed `varena` errors and result alias.
pub mod error;
pub use error::{Error, Result};

/// Pure-CPU host-RAM budget & legacy cross-process ledger (available without `cuda`).
pub mod ledger;

/// Content-addressed SHA-256 physical VRAM & host-RAM slab deduplication.
pub mod chunk_slab;

/// Pinned host-RAM budget authority bounded by `min(70% RAM, RAM - os_floor)` and live
/// `MemAvailable`/cgroup admission.
pub mod host_cache;
pub use host_cache::{
    PinnedHostBudget, PinnedHostReservation, compute_host_cache_limit_bytes,
    detect_total_host_ram_bytes, global_pinned_host_budget, host_admission_allows,
    live_host_admission_allows, live_host_ram_suffices, live_host_shortage, most_pinned_bytes, most_pinned_host_bytes,
};

/// Deterministic 4-regime execution selector (`FullResident` / `DoubleBuffered` / `SingleBlock` /
/// `TiledFallback`), physical-fit check, and lookahead residency classes (`PinClass` /
/// `PrefixPinSummary`).
pub mod regime;
pub use regime::{
    DRIVER_ROOM_BYTES, ExecutionRegime, FALLBACK_PHYSICAL_RESERVE_BYTES, MEASURED_BASELINE_SLACK_BYTES,
    PhysicalFloor, PinClass, PrefixPinSummary, RegimeDecision, RegimeInput, ResidencyPriority,
    check_physical_fit_against, measured_usable_vram_bytes, select_regime,
};

/// External VRAM reclaim hook registry (`HookPriority::{ZeroCost, WarmCache, LastResort}`).
pub mod hooks;
pub use hooks::{FnReclaimHook, HookGuard, HookPriority, ReclaimHook};

/// Opt-in GPU memory sanitization configuration and scrub reporting (`var-052`).
pub mod scrub;
pub use scrub::{
    ENV_ZERO_VRAM_ON_FREE, MemoryManagerConfig, ScrubStats, parse_zero_vram_on_free_env,
    zero_vram_on_free_from_env,
};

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

/// Fixed-VA 2 MiB VMM scratch arena per lane.
#[cfg(feature = "cuda")]
pub mod scratch;
#[cfg(feature = "cuda")]
pub use scratch::{
    DEFAULT_SCRATCH_WINDOW_BYTES, ScratchArena, ScratchFreezeGuard, ScratchUseGuard,
};

/// 2 MiB VMM size-classed & dedicated persistent pool with stream-fenced `drop_on_stream`.
#[cfg(feature = "cuda")]
pub mod persistent;
#[cfg(feature = "cuda")]
pub use persistent::{PersistentPoolStats, SIZE_CLASSES};

/// 2 MiB VMM weight regions, 3-state machine (`Unmapped | Mapped | Pinned`), `Source`, `Pin`,
/// `Fill`, async `FillSession`, and Belady `LoopPlan`.
#[cfg(feature = "cuda")]
pub mod weights;
#[cfg(feature = "cuda")]
pub use weights::{
    Fill, FillDestination, FillOwners, FillResource, FillRetirement, FillSession, FillTicket,
    LoopPlan, Pin, Region, RegionState, Source, WeightRegion,
};

/// Single-authority per-GPU `GpuMemoryManager`, 4-rung `reclaim()`, capture/replay guards,
/// `OwnerHandle`, and `AdaptiveOp`.
#[cfg(feature = "cuda")]
pub mod manager;
#[cfg(feature = "cuda")]
pub use manager::{
    AdaptiveOp, CaptureGuard, ExternalVramKind, GpuMemoryManager, NcclPinnedRangeGuard,
    OwnerHandle, ProtectedRegionsGuard, ReclaimProtect, ReclaimProtectGuard, ReclaimReport,
    ReclaimRung, RegionId, ReplayGuard, Stats, WorkingScope, device_free_bytes, device_stats,
    nvml_process_used_bytes, protect_reclaim_regions, run_adaptive,
};

#[cfg(all(test, feature = "cuda"))]
mod tests;
