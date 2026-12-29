//! Deterministic 4-regime execution selector (`select_regime`) and physical-fit validation.
//!
//! Replaces scattered GPU-size magic cliffs (`<= 40 GiB`, `<= 12 GiB`, etc.) with ONE pure,
//! deterministic calculation derived from:
//! - Measured usable VRAM on `GpuMemoryManager`:
//!   `min(vram_cap, nvml_free_at_open) - measured_library_baseline - safety_slack - external_vram`
//!   where `measured_library_baseline` is measured after eager CUDA/cuBLAS/cuDNN init (`var-048`),
//!   with `MEASURED_BASELINE_SLACK_BYTES = 192 MiB` once measured (and `FALLBACK_PHYSICAL_RESERVE_BYTES`
//!   only on mock/non-CUDA builds or before eager init measurement).
//! - Model weight footprint (`total_weight_bytes`, `pinned_weight_bytes`, `max_block_bytes`).
//! - Activation / scratch working-set footprint (`peak_activation_bytes`, `tiled_activation_bytes`).
#![forbid(unsafe_code)]

use crate::error::{Error, Result};

/// Fixed safety slack (`192 MiB`) applied on top of measured CUDA/cuBLAS/cuDNN baseline overhead
/// once `GpuMemoryManager::measure_baseline_overhead()` / `record_baseline_overhead()` has run.
pub const MEASURED_BASELINE_SLACK_BYTES: usize = 192 * 1024 * 1024;

/// What stays free for the driver at least. At a kernel's first launch it loads the kernel's code and may enlarge local memory,
/// and a launch that finds no memory for that ends the whole context (`CUDA_ERROR_UNKNOWN`). Captured graphs may have the
/// rest of the slack.
pub const DRIVER_ROOM_BYTES: usize = 64 * 1024 * 1024;

/// Conservative fallback physical reserve (`384 MiB`) used ONLY on non-CUDA / unmeasured builds
/// before eager library init baseline overhead has been recorded.
pub const FALLBACK_PHYSICAL_RESERVE_BYTES: usize = 384 * 1024 * 1024;

/// Compute measured usable VRAM:
/// `min(vram_cap, nvml_free_at_open) - measured_baseline_overhead - reserve_bytes`.
#[inline]
pub fn measured_usable_vram_bytes(
    nvml_free_at_open: usize,
    measured_baseline_overhead: usize,
    reserve_bytes: usize,
    vram_cap: Option<usize>,
) -> usize {
    let physical_usable = nvml_free_at_open
        .saturating_sub(measured_baseline_overhead)
        .saturating_sub(reserve_bytes);
    match vram_cap.filter(|&cap| cap > 0) {
        Some(cap) => {
            let cap_usable = cap
                .saturating_sub(measured_baseline_overhead)
                .saturating_sub(reserve_bytes);
            physical_usable.min(cap_usable)
        }
        None => physical_usable,
    }
}

/// The 4 deterministic execution regimes selected by [`select_regime`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExecutionRegime {
    /// All model weights + full untiled activations fit simultaneously in usable VRAM.
    FullResident,
    /// Two consecutive blocks + pinned shared weights + full activations fit (async prefetch/evict overlap).
    DoubleBuffered,
    /// One block + pinned shared weights + full activations fit (demand streaming, zero double-buffer).
    SingleBlock,
    /// One block + pinned shared weights require tiled/chunked activations (`AdaptiveOp` step-down).
    TiledFallback,
}

/// Inputs to [`select_regime`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegimeInput {
    /// Usable GPU VRAM budget in bytes (already subtracting ctx overhead & 384 MiB reserve, and clamped by `--vram-cap`).
    pub usable_vram_bytes: usize,
    /// Total bytes of all streamable + pinned weight regions in the model.
    pub total_weight_bytes: usize,
    /// Always-resident shared weights (norms, embeddings, projections, KV floor).
    pub pinned_weight_bytes: usize,
    /// Largest single indivisible streamable block (`max_i |block_i|`).
    pub max_block_bytes: usize,
    /// Peak untiled activation + scratch working memory.
    pub peak_activation_bytes: usize,
    /// Minimum tiled/chunked activation + scratch working memory (smallest atomic tile).
    pub tiled_activation_bytes: usize,
}

/// Output of [`select_regime`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegimeDecision {
    pub regime: ExecutionRegime,
    /// Effective VRAM required for the chosen regime.
    pub required_bytes: usize,
    /// Usable VRAM budget evaluated against.
    pub usable_vram_bytes: usize,
    /// Whether the chosen regime fits within `usable_vram_bytes` (false only when even
    /// `TiledFallback` exceeds physical capacity).
    pub fits: bool,
}

/// Deterministically select one of the 4 execution regimes:
///
/// 1. [`ExecutionRegime::FullResident`]:
///    `total_weight_bytes + peak_activation_bytes <= usable_vram_bytes`
/// 2. [`ExecutionRegime::DoubleBuffered`]:
///    `pinned_weight_bytes + 2 * max_block_bytes + peak_activation_bytes <= usable_vram_bytes`
/// 3. [`ExecutionRegime::SingleBlock`]:
///    `pinned_weight_bytes + max_block_bytes + peak_activation_bytes <= usable_vram_bytes`
/// 4. [`ExecutionRegime::TiledFallback`]:
///    `pinned_weight_bytes + max_block_bytes + tiled_activation_bytes` (with `fits` indicating
///    whether the minimum atomic tiled floor fits in `usable_vram_bytes`).
pub fn select_regime(input: RegimeInput) -> RegimeDecision {
    let full_need = input
        .total_weight_bytes
        .saturating_add(input.peak_activation_bytes);
    if full_need <= input.usable_vram_bytes {
        return RegimeDecision {
            regime: ExecutionRegime::FullResident,
            required_bytes: full_need,
            usable_vram_bytes: input.usable_vram_bytes,
            fits: true,
        };
    }

    let double_buf_need = input
        .pinned_weight_bytes
        .saturating_add(input.max_block_bytes.saturating_mul(2))
        .saturating_add(input.peak_activation_bytes);
    if double_buf_need <= input.usable_vram_bytes {
        return RegimeDecision {
            regime: ExecutionRegime::DoubleBuffered,
            required_bytes: double_buf_need,
            usable_vram_bytes: input.usable_vram_bytes,
            fits: true,
        };
    }

    let single_block_need = input
        .pinned_weight_bytes
        .saturating_add(input.max_block_bytes)
        .saturating_add(input.peak_activation_bytes);
    if single_block_need <= input.usable_vram_bytes {
        return RegimeDecision {
            regime: ExecutionRegime::SingleBlock,
            required_bytes: single_block_need,
            usable_vram_bytes: input.usable_vram_bytes,
            fits: true,
        };
    }

    let tiled_need = input
        .pinned_weight_bytes
        .saturating_add(input.max_block_bytes)
        .saturating_add(input.tiled_activation_bytes);
    RegimeDecision {
        regime: ExecutionRegime::TiledFallback,
        required_bytes: tiled_need,
        usable_vram_bytes: input.usable_vram_bytes,
        fits: tiled_need <= input.usable_vram_bytes,
    }
}

/// Physical impossibility check input — the ONLY upfront refusal condition in `varena`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalFloor {
    /// Largest single indivisible weight unit (`max_i |block_i|`) pinned concurrently.
    pub max_atomic_weight_bytes: usize,
    /// Peak working memory of 1 minimum atomic tile/chunk (`AdaptiveOp::step_down == None`).
    pub min_atomic_working_bytes: usize,
    /// Minimum fixed pinned state held concurrently during an atomic op (e.g. 1 KV slice / latent).
    pub min_pinned_state_bytes: usize,
}

impl PhysicalFloor {
    /// Checked sum of the three minimum concurrent atomic footprints (`None` on `usize` overflow).
    pub const fn total_required_bytes(self) -> Option<usize> {
        match self
            .max_atomic_weight_bytes
            .checked_add(self.min_atomic_working_bytes)
        {
            Some(sum) => sum.checked_add(self.min_pinned_state_bytes),
            None => None,
        }
    }
}

/// Pure physical-fit validation against known `effective_vram_bytes` and `driver_reserve_bytes`.
///
/// Refuses with [`Error::InsufficientPhysicalVram`] if and only if
/// `max_atomic_weight + min_atomic_working + min_pinned_state + driver_reserve > effective_vram`.
pub fn check_physical_fit_against(
    effective_vram_bytes: usize,
    driver_reserve_bytes: usize,
    floor: PhysicalFloor,
) -> Result<()> {
    let Some(required) = floor
        .total_required_bytes()
        .and_then(|base| base.checked_add(driver_reserve_bytes))
    else {
        return Err(Error::InsufficientPhysicalVram {
            required_bytes: usize::MAX,
            available_bytes: effective_vram_bytes,
        });
    };
    if required > effective_vram_bytes {
        return Err(Error::InsufficientPhysicalVram {
            required_bytes: required,
            available_bytes: effective_vram_bytes,
        });
    }
    Ok(())
}

/// Persistent residency priority class assigned to a weight region inside `varena`.
///
/// Stored directly on each region so Belady-optimal prefix retention and tail ring eviction
/// remain active even when no `LoopPlan` is armed (for example during warmup, CUDA Graph capture,
/// or warm Request #2 after downstream VAE decode).
///
/// A class ranks only while its region is in the live working set: the active plan's phase or
/// the loop group of the region requesting memory. Other regions are idle cache: they stay
/// resident until something live needs the room, then go first, by LRU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum PinClass {
    /// Standard cold/unclassified region: evicted first (before `StreamTail` and `LoopPrefix`),
    /// ordered by `upcoming_region_positions` (furthest ahead first) or LRU.
    #[default]
    Evictable = 0,
    /// Streaming tail block (`K..B` of a cyclic loop exceeding VRAM capacity): evicted in
    /// furthest-next-use / MRU ring order BEFORE ever touching `LoopPrefix` blocks.
    StreamTail = 1,
    /// Permanently resident loop prefix block (`0..K` of a cyclic loop) or pinned shared weight:
    /// immune to intra-run eviction from sibling `StreamTail` fills (evicted only on cross-model
    /// switch, explicit `reclaim_regions` / `OwnerHandle::demote_to_host`, or back-to-front in
    /// Rung 2 Pass 2 once no other weight can go, before Rung 3 touches scratch or ephemera).
    LoopPrefix = 2,
}

impl PinClass {
    /// Decode from atomic `u8` representation.
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::StreamTail,
            2 => Self::LoopPrefix,
            _ => Self::Evictable,
        }
    }
}

/// Alias for [`PinClass`] for callers preferring residency-priority naming.
pub type ResidencyPriority = PinClass;

/// Summary returned by `GpuMemoryManager::pin_loop_prefix` describing how a block sequence was
/// partitioned into permanently resident [`PinClass::LoopPrefix`] blocks (`0..pinned_count`) and
/// ring-streamed [`PinClass::StreamTail`] blocks (`pinned_count..total_regions`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixPinSummary {
    /// Total distinct live regions evaluated in the sequence.
    pub total_regions: usize,
    /// Number of prefix regions (`0..pinned_count`) pinned as [`PinClass::LoopPrefix`].
    pub pinned_count: usize,
    /// Number of tail regions (`pinned_count..total_regions`) classified as [`PinClass::StreamTail`].
    pub streamed_count: usize,
    /// Total rounded physical bytes across `LoopPrefix` regions (`0..pinned_count`).
    pub prefix_pinned_bytes: usize,
    /// Total rounded physical bytes across `StreamTail` regions (`pinned_count..total_regions`).
    pub tail_streamed_bytes: usize,
    /// Streaming working window reserved inside `budget_bytes` when `streamed_count > 0`.
    pub reserved_stream_window_bytes: usize,
    /// `true` when the entire sequence fit inside `budget_bytes` (`streamed_count == 0`).
    pub full_resident: bool,
}
