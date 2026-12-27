//! Configuration and summary statistics for opt-in GPU VRAM sanitization (`var-052`).
//!
//! Available unconditionally on both CUDA and CPU builds so higher-level crates (`strassen`,
//! `cozy-runtime`, `api`) can construct [`MemoryManagerConfig`] and handle [`ScrubStats`]
//! uniformly without feature-gating boilerplate.
#![forbid(unsafe_code)]

/// Configuration options for `GpuMemoryManager`.
///
/// Configured explicitly by callers (never read from ambient environment variables inside
/// `varena`). Defaults to zero-overhead standard operation (`zero_vram_on_free = false`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryManagerConfig {
    /// When `true`, asynchronously zero freed mutable persistent GPU memory ranges before reuse
    /// or unmapping (`var-052`). Defaults to `false` (zero extra CUDA driver calls, exact
    /// single-lock pool path).
    pub zero_vram_on_free: bool,
}

impl MemoryManagerConfig {
    /// Builder setter for [`Self::zero_vram_on_free`].
    #[must_use]
    pub const fn with_zero_vram_on_free(mut self, enabled: bool) -> Self {
        self.zero_vram_on_free = enabled;
        self
    }
}

/// Summary statistics returned by `GpuMemoryManager::scrub_free_vram` (`var-052` / `cr-721`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScrubStats {
    /// Total device bytes explicitly zero-filled during this scrub pass.
    pub bytes_zeroed: usize,
    /// Total physical VRAM bytes unmapped and released back to the GPU driver.
    pub bytes_freed: usize,
    /// Number of distinct device memory ranges zero-filled during this scrub pass.
    pub ranges_zeroed: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_manager_config_defaults_disabled() {
        let cfg = MemoryManagerConfig::default();
        assert!(!cfg.zero_vram_on_free);
        assert!(cfg.with_zero_vram_on_free(true).zero_vram_on_free);
        assert!(!cfg.with_zero_vram_on_free(true).with_zero_vram_on_free(false).zero_vram_on_free);
    }
}
