//! Minimum CPU placement of a single LLM load. The caller supplies current
//! host headroom after OS/cgroup and in-flight reservations.
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlmHostShortfall {
    pub cpu_weights: u64,
    pub overhead: u64,
    pub available: u64,
}

impl fmt::Display for LlmHostShortfall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const MIB: u64 = 1 << 20;
        write!(
            f,
            "LLM CPU offload needs {} MiB of host RAM ({} MiB of weights plus {} MiB of staging and context headroom), but only {} MiB is available under the host/cgroup limit. Select a smaller quant (for example Q4_K_M instead of Q8_0), reduce the model size, or increase available RAM or the GPU limit.",
            self.cpu_weights.saturating_add(self.overhead).div_ceil(MIB),
            self.cpu_weights.div_ceil(MIB),
            self.overhead.div_ceil(MIB),
            self.available / MIB
        )
    }
}

impl std::error::Error for LlmHostShortfall {}

/// Before spawn, credit at most the effective GPU cap. In the loader, credit
/// only tensors assigned to the GPU on *this* attempt. A full GPU fit adds
/// no offload requirement. The safety allowance follows the existing LLM
/// host planning policy (25%, minimum 2 GiB), applied only to CPU weights.
pub fn admit_llm_offload(
    weights: u64,
    gpu_weights: u64,
    available: i64,
) -> Result<(), LlmHostShortfall> {
    let cpu_weights = weights.saturating_sub(gpu_weights);
    if cpu_weights == 0 {
        return Ok(());
    }
    let overhead = (cpu_weights / 4).max(2 << 30);
    let available = available.max(0) as u64;
    if cpu_weights.saturating_add(overhead) > available {
        return Err(LlmHostShortfall {
            cpu_weights,
            overhead,
            available,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    #[test]
    fn pro46_cached_q8_does_not_fit_a_32_gib_container_under_a_six_gib_cap() {
        for gpu_mib in [6144, 5459, 4034] {
            let short = admit_llm_offload(34_000_000_000, gpu_mib * MIB, (32 * GIB) as i64)
                .expect_err("refuse before starting an oversized model load");
            assert_eq!(short.cpu_weights, 34_000_000_000 - gpu_mib * MIB);
            assert!(short.to_string().contains("Q4_K_M"));
        }
    }

    #[test]
    fn pro46_rechecks_actual_placement_after_gpu_step_down() {
        let room = (20 * GIB) as i64;
        assert!(admit_llm_offload(22 * GIB, 6 * GIB, room).is_ok());
        assert!(admit_llm_offload(22 * GIB, 6 * GIB - 1, room).is_err());
        assert!(admit_llm_offload(22 * GIB, 4 * GIB, room).is_err());
        assert!(admit_llm_offload(22 * GIB, 22 * GIB, -1).is_ok());
        assert!(admit_llm_offload(22 * GIB, 0, -1).is_err());
        assert!(admit_llm_offload(22 * GIB, 6 * GIB, (24 * GIB) as i64).is_ok());
        assert!(admit_llm_offload(u64::MAX, 0, i64::MAX).is_err());
    }
}
