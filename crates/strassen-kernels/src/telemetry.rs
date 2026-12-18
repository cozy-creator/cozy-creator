//! Automatic kernel dispatch & fallback telemetry for `strassen-kernels` (`xs-257`).
//!
//! Records dispatched kernel tier (`Shim`, `Adapted`, `Custom`, `Vendor`), target SM architecture,
//! and fallback events using lock-free relaxed atomics so setup/capture dispatch visibility adds
//! zero overhead inside CUDA Graph replay.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::catalog::SmArch;

/// Implementation tier of a dispatched GPU kernel (`xs-257` directory taxonomy).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelTier {
    /// Unmodified SHA-pinned upstream wrapper (`csrc/shims/`).
    Shim,
    /// Upstream-derived kernel with documented delta (`csrc/adapted/`).
    Adapted,
    /// Cozy-owned Rule-17-gated CUDA/Metal kernel (`csrc/custom/`, `csrc/metal/`).
    Custom,
    /// Vendor runtime library (`cuBLASLt`, `cuDNN`, `MPS`).
    Vendor,
}

/// Snapshot of cumulative tier-level kernel dispatches and fallbacks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierDispatchSnapshot {
    pub shim_dispatches: u64,
    pub adapted_dispatches: u64,
    pub custom_dispatches: u64,
    pub vendor_dispatches: u64,
    pub fallback_events: u64,
}

impl TierDispatchSnapshot {
    /// Element-wise saturating difference (`self - earlier`) for per-run attribution.
    #[inline]
    pub const fn saturating_sub(self, earlier: Self) -> Self {
        Self {
            shim_dispatches: self.shim_dispatches.saturating_sub(earlier.shim_dispatches),
            adapted_dispatches: self
                .adapted_dispatches
                .saturating_sub(earlier.adapted_dispatches),
            custom_dispatches: self
                .custom_dispatches
                .saturating_sub(earlier.custom_dispatches),
            vendor_dispatches: self
                .vendor_dispatches
                .saturating_sub(earlier.vendor_dispatches),
            fallback_events: self.fallback_events.saturating_sub(earlier.fallback_events),
        }
    }

    /// Total recorded dispatches across all four tiers.
    #[inline]
    pub const fn total_dispatches(self) -> u64 {
        self.shim_dispatches
            + self.adapted_dispatches
            + self.custom_dispatches
            + self.vendor_dispatches
    }
}

static SHIM_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static ADAPTED_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static CUSTOM_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static VENDOR_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static FALLBACK_EVENTS: AtomicU64 = AtomicU64::new(0);

/// Record a kernel dispatch event for a given tier.
#[inline]
pub fn record_dispatch(tier: KernelTier, symbol: &'static str, arch: SmArch, dtype: &'static str) {
    match tier {
        KernelTier::Shim => {
            SHIM_DISPATCHES.fetch_add(1, Ordering::Relaxed);
        }
        KernelTier::Adapted => {
            ADAPTED_DISPATCHES.fetch_add(1, Ordering::Relaxed);
        }
        KernelTier::Custom => {
            CUSTOM_DISPATCHES.fetch_add(1, Ordering::Relaxed);
        }
        KernelTier::Vendor => {
            VENDOR_DISPATCHES.fetch_add(1, Ordering::Relaxed);
        }
    }
    tracing::trace!(
        target: "strassen_kernels::telemetry",
        ?tier,
        symbol,
        arch = arch.as_str(),
        dtype,
        "kernel dispatch"
    );
}

/// Record a fallback from a preferred kernel to a fallback path so slow-path fallbacks
/// remain visible in structured run logs and telemetry snapshots.
#[inline]
pub fn record_fallback(
    preferred: &'static str,
    fallback: &'static str,
    arch: SmArch,
    reason: &'static str,
) {
    FALLBACK_EVENTS.fetch_add(1, Ordering::Relaxed);
    tracing::debug!(
        target: "strassen_kernels::telemetry",
        preferred,
        fallback,
        arch = arch.as_str(),
        reason,
        "kernel dispatch fallback"
    );
}

/// Capture a point-in-time snapshot of tier dispatch and fallback counters.
#[inline]
pub fn snapshot() -> TierDispatchSnapshot {
    TierDispatchSnapshot {
        shim_dispatches: SHIM_DISPATCHES.load(Ordering::Relaxed),
        adapted_dispatches: ADAPTED_DISPATCHES.load(Ordering::Relaxed),
        custom_dispatches: CUSTOM_DISPATCHES.load(Ordering::Relaxed),
        vendor_dispatches: VENDOR_DISPATCHES.load(Ordering::Relaxed),
        fallback_events: FALLBACK_EVENTS.load(Ordering::Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_dispatch_snapshot_tracks_deltas_and_fallbacks() {
        let before = snapshot();
        record_dispatch(KernelTier::Custom, "attention_int8_mma", SmArch::Sm120, "bf16");
        record_dispatch(KernelTier::Adapted, "gemm_int8_mma", SmArch::Sm120, "bf16");
        record_dispatch(KernelTier::Shim, "cudnn_sdpa", SmArch::Sm120, "bf16");
        record_dispatch(KernelTier::Vendor, "cublaslt_bf16", SmArch::Sm120, "bf16");
        record_fallback(
            "gemm_int8_tma",
            "gemm_int8_mma",
            SmArch::Sm120,
            "tma_unavailable",
        );
        let delta = snapshot().saturating_sub(before);
        assert!(delta.custom_dispatches >= 1);
        assert!(delta.adapted_dispatches >= 1);
        assert!(delta.shim_dispatches >= 1);
        assert!(delta.vendor_dispatches >= 1);
        assert!(delta.fallback_events >= 1);
        assert!(delta.total_dispatches() >= 4);
    }
}
