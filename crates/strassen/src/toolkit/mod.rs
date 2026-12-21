//! Model-agnostic Strassen v1 developer toolkit (`strassen::toolkit`).
//!
//! Strictly `#![forbid(unsafe_code)]` with ZERO hardcoded Cozy model names:
//! - [`noise`]: Exact PyTorch CPU `MT19937` + Box-Muller `torch.randn` (`Noise::torch_cpu`),
//!   Philox4x32-10 (`Noise::philox`), and explicit legacy SplitMix64 (`Noise::splitmix64`).
//! - [`diffusion`]: Model-agnostic immutable [`diffusion::TimestepSchedule`], unified schedule
//!   specs ([`diffusion::SigmaScheduleSpec`] / [`diffusion::SchedulerSpec`]), unified solvers
//!   ([`diffusion::SolverKind`] / [`diffusion::DiffusionSolver`], `FlowMatchEuler`, `FlowMatchShift`,
//!   `Euler`, `EulerAncestral`, `DpmPlusPlus2M`, `Ddim`, `UniPc`, `FlashSampler`), compile-time-safe
//!   named [`diffusion::CfgArgs`] + F32/BF16 [`diffusion::cfg_blend_f32_or_bf16`], and exact
//!   F32-preserving [`diffusion::img2img_init`].
//! - [`graph_cache`]: Complete structural [`graph_cache::GraphKey`] and bounded-LRU RAII
//!   [`graph_cache::GraphCache`] (`cr-416`) whose owner handles immediately release slots on drop.
//! - [`quant_cache`]: Write-versioned 8-slot inline [`quant_cache::QuantActCache`] (`cr-416`)
//!   wired live into `StepCtx` and `Linear` for shared quantized activations.

#![forbid(unsafe_code)]

/// Physical VMM allocation granularity (2 MiB, matching CUDA `cuMemGetAllocationGranularity`).
pub const VMM_PAGE_GRANULARITY_BYTES: u64 = 2 * 1024 * 1024;

/// Round `bytes` up to a multiple of [`VMM_PAGE_GRANULARITY_BYTES`] (`0 -> 0`).
#[inline]
pub const fn round_up_vmm_page(bytes: u64) -> u64 {
    if bytes == 0 {
        return 0;
    }
    let rem = bytes % VMM_PAGE_GRANULARITY_BYTES;
    if rem == 0 {
        bytes
    } else {
        bytes.saturating_add(VMM_PAGE_GRANULARITY_BYTES - rem)
    }
}

pub mod diffusion;
pub mod graph_cache;
pub mod noise;
pub mod quant_cache;
