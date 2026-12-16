//! Process-local CUDA memory. TensorFS supplies weight bytes; [`working`] supplies ordinary
//! allocations and prepared graph pools alongside stable-address weight residency.
//!
//! Every foreign storage must retain its [`Pin`] until the final alias is destroyed. Raw addresses
//! are not ownership. Kernels may finish after the final storage disappears, so reclamation joins
//! the primary CUDA context before unmapping unless every pin was released by a native integration
//! after checked completion, or with last-consumer events on its declared streams, which reclaim
//! waits on instead. Capture/replay roots retain pins for their lifetime by default.
//! Allocation paths import no GPU memory and invoke no Python callbacks. The optional Linux
//! `ledger` module coordinates host metadata only; it performs no CUDA or allocator work.
#![deny(unsafe_code)]

/// Pure-CPU cross-process GPU and host memory ledger (available without `cuda`).
pub mod ledger;

/// Content-addressed physical VRAM & host-RAM slab deduplication keyed by immutable TensorFS
/// chunk SHA-256 (`#4301`, Part 2 of `#4300`).
pub mod chunk_slab;

/// Apple Silicon Metal unified-memory buffer pool (`MTLResourceStorageModeShared`) with
/// working-set budgeting and content-addressed SHA-256 deduplication.
#[cfg(feature = "metal")]
pub mod metal;

/// CUDA virtual-memory residency and declarative memory-authority facade.
#[cfg(feature = "cuda")]
mod cuda_vmm;

#[cfg(feature = "cuda")]
pub use cuda_vmm::*;

#[cfg(feature = "cuda")]
#[allow(unused_imports)]
pub(crate) use cuda_vmm::{
    AllocationFailure, AllocationResult, Completion, Contents, DEVICES, Entry, Gate, MAX_DEVICES,
    PROCESS, Packs, PlanPhase, Preparation, ReclaimReason, async_fill, check_process,
    check_process_pid, consumer_streams, cuda, enter_retirement, fence, gate, gpu, host_admit,
    next_identity, poison, reclaim, reclaim_completed, retirement, taking_room, tensor_consumers,
};

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub(crate) use cuda_vmm::cooperative;
