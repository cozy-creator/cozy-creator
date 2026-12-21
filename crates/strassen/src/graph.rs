//! Live `varena` lookahead heuristic, WDDM TDR safety guard, and CUDA graph runtime re-export.

/// Windows WDDM TDR safety budget per single `CUgraphExec` launch (well below 2,000 ms TDR).
pub const WDDM_TDR_GUARD_MS: f64 = 250.0;

/// VRAM cap threshold (`6.25 GiB`) below which large DiT blocks (`> 512 MiB`, e.g., FLUX.2
/// `klein-9b`'s 910 MiB double blocks) automatically switch to strict single-slot demand
/// eviction (`lookahead_depth = 1`) so exact `--vram-gib 6.0` runs stay strictly under cap.
pub const STRICT_SINGLE_SLOT_VRAM_CAP_BYTES: u64 = 6_710_886_400; // 6.25 GiB

/// Largest-block threshold (`512 MiB`) paired with [`STRICT_SINGLE_SLOT_VRAM_CAP_BYTES`].
pub const STRICT_SINGLE_SLOT_BLOCK_BYTES: u64 = 512 * 1024 * 1024;

/// Recommended `varena` lookahead/prefetch depth for live GPU streaming given an optional
/// VRAM cap and the largest DiT block size.
///
/// Returns `1` (strict single-slot demand eviction; background `varena-ahead` lookahead
/// disabled) when `vram_limit_bytes <= 6.25 GiB` and `max_block_bytes > 512 MiB`, otherwise
/// `2` (overlapped double-buffered lookahead).
pub fn recommended_varena_lookahead_depth(
    vram_limit_bytes: Option<u64>,
    max_block_bytes: u64,
) -> usize {
    match vram_limit_bytes {
        Some(limit)
            if limit <= STRICT_SINGLE_SLOT_VRAM_CAP_BYTES
                && max_block_bytes > STRICT_SINGLE_SLOT_BLOCK_BYTES =>
        {
            1
        }
        _ => 2,
    }
}

#[cfg(feature = "cuda")]
pub mod cuda_runtime {
    //! Live CUDA Driver `CUgraphExec` capture/launch + `copy_stream`/`compute_stream` holder
    //! (implemented in `cuda_ffi` so all `unsafe` CUDA FFI remains strictly isolated there).

    pub use crate::cuda_ffi::CudaBlockGraphRuntime;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn klein_9b_at_exact_6gib_selects_strict_single_slot_lookahead_depth_1() {
        let mib = 1024 * 1024_u64;
        let gib = 1024 * mib;
        // klein-9b double blocks (~910 MiB) at exact 6.0 GiB cap -> depth 1 (strict demand eviction).
        assert_eq!(recommended_varena_lookahead_depth(Some(6 * gib), 910 * mib), 1);
        // At 6.25 GiB boundary -> still depth 1.
        assert_eq!(
            recommended_varena_lookahead_depth(Some(STRICT_SINGLE_SLOT_VRAM_CAP_BYTES), 910 * mib),
            1
        );
        // At 6.5 GiB or 8.0 GiB -> depth 2 (overlapped double-buffered lookahead).
        assert_eq!(
            recommended_varena_lookahead_depth(Some(6 * gib + 512 * mib), 910 * mib),
            2
        );
        assert_eq!(recommended_varena_lookahead_depth(Some(8 * gib), 910 * mib), 2);
        // Smaller blocks (<= 512 MiB, e.g. klein-4b ~350 MiB) at 6.0 GiB -> depth 2.
        assert_eq!(recommended_varena_lookahead_depth(Some(6 * gib), 512 * mib), 2);
        // Uncapped -> depth 2.
        assert_eq!(recommended_varena_lookahead_depth(None, 910 * mib), 2);
    }
}
