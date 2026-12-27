//! Opt-in GPU memory sanitization configuration and scrub reporting (`var-052`).
//!
//! Available unconditionally (both CUDA and pure-CPU builds) so engine and runtime
//! configurations can reference [`MemoryManagerConfig`], [`ScrubStats`], and
//! [`ENV_ZERO_VRAM_ON_FREE`] without feature-gating their public signatures.
#![forbid(unsafe_code)]

/// Environment variable opting into asynchronous zero-on-free GPU memory sanitization.
///
/// Recognized truthy values: `"1"` or `"true"` (ASCII case-insensitive, whitespace trimmed).
/// Unset, `"0"`, `"false"`, or any other value leaves zero-on-free disabled (default `false`).
pub const ENV_ZERO_VRAM_ON_FREE: &str = "COZY_ZERO_VRAM_ON_FREE";

/// Parse a raw [`ENV_ZERO_VRAM_ON_FREE`] environment value.
#[inline]
pub fn parse_zero_vram_on_free_env(raw: Option<&str>) -> bool {
    let Some(val) = raw else {
        return false;
    };
    let trimmed = val.trim();
    trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
}

/// Read [`ENV_ZERO_VRAM_ON_FREE`] from the current process environment.
#[inline]
pub fn zero_vram_on_free_from_env() -> bool {
    let val = std::env::var(ENV_ZERO_VRAM_ON_FREE).ok();
    parse_zero_vram_on_free_env(val.as_deref())
}

/// Configuration for `GpuMemoryManager`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryManagerConfig {
    /// Opt-in GPU memory sanitization on free/reclaim.
    ///
    /// - When `false` (default): zero extra driver calls and zero runtime overhead.
    /// - When `true`: freed mutable allocations (`PersistentPool` slots/ranges) are
    ///   asynchronously zero-filled (`cuMemsetD8Async`) on their stream before fencing,
    ///   and physical slabs being unmapped/released back to the GPU driver (`ScratchArena`
    ///   trims, idle pool slabs, and evicted unshared `WeightRegion` slabs) are zero-filled
    ///   and synchronized before unmapping.
    pub zero_vram_on_free: bool,
}

impl MemoryManagerConfig {
    /// Construct configuration populated from process environment variables
    /// (`COZY_ZERO_VRAM_ON_FREE=1|true`).
    #[inline]
    pub fn from_env() -> Self {
        Self {
            zero_vram_on_free: zero_vram_on_free_from_env(),
        }
    }

    /// Enable or disable opt-in GPU memory zero-on-free sanitization.
    #[inline]
    pub const fn with_zero_vram_on_free(mut self, enabled: bool) -> Self {
        self.zero_vram_on_free = enabled;
        self
    }
}

/// Accounting summary returned by `GpuMemoryManager::scrub_free_vram`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScrubStats {
    /// Exact device bytes overwritten with zeroes (`cuMemsetD8Async`) during this scrub call.
    pub bytes_zeroed: usize,
    /// Exact physical VRAM bytes unmapped and released back to the GPU driver during this scrub.
    pub bytes_released: usize,
    /// Number of contiguous device ranges zero-filled during this scrub call.
    pub ranges_zeroed: usize,
    /// Number of idle `WeightRegion`s evicted during this scrub call.
    pub regions_evicted: usize,
}

impl ScrubStats {
    /// Accumulate another [`ScrubStats`] into `self` with saturating addition.
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.bytes_zeroed = self.bytes_zeroed.saturating_add(other.bytes_zeroed);
        self.bytes_released = self.bytes_released.saturating_add(other.bytes_released);
        self.ranges_zeroed = self.ranges_zeroed.saturating_add(other.ranges_zeroed);
        self.regions_evicted = self.regions_evicted.saturating_add(other.regions_evicted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_zero_vram_on_free_env_values() {
        assert!(!parse_zero_vram_on_free_env(None));
        assert!(!parse_zero_vram_on_free_env(Some("")));
        assert!(!parse_zero_vram_on_free_env(Some("   ")));
        assert!(!parse_zero_vram_on_free_env(Some("0")));
        assert!(!parse_zero_vram_on_free_env(Some("false")));
        assert!(!parse_zero_vram_on_free_env(Some("FALSE")));
        assert!(!parse_zero_vram_on_free_env(Some("yes")));
        assert!(!parse_zero_vram_on_free_env(Some("2")));
        assert!(!parse_zero_vram_on_free_env(Some("true1")));

        assert!(parse_zero_vram_on_free_env(Some("1")));
        assert!(parse_zero_vram_on_free_env(Some(" 1 ")));
        assert!(parse_zero_vram_on_free_env(Some("true")));
        assert!(parse_zero_vram_on_free_env(Some("TRUE")));
        assert!(parse_zero_vram_on_free_env(Some(" True \n")));
    }

    #[test]
    fn memory_manager_config_defaults_disabled() {
        let cfg = MemoryManagerConfig::default();
        assert!(!cfg.zero_vram_on_free);
        assert!(cfg.with_zero_vram_on_free(true).zero_vram_on_free);
    }
}
