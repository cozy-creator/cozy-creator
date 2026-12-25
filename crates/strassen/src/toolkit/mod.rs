//! Model-agnostic developer toolkit (`strassen::toolkit`).
//!
//! Strictly `#![forbid(unsafe_code)]` with ZERO hardcoded Cozy model names:
//! - [`noise`]: A port of PyTorch's CPU `MT19937` + Box-Muller `torch.randn` (`Noise::torch_cpu`).
//! - [`diffusion`]: Model-agnostic immutable [`diffusion::TimestepSchedule`], unified schedule
//!   specs ([`diffusion::SigmaScheduleSpec`] / [`diffusion::SchedulerSpec`]), unified solvers
//!   ([`diffusion::SolverKind`] / [`diffusion::DiffusionSolver`], `FlowMatchEuler`, `FlowMatchShift`,
//!   `Euler`, `EulerAncestral`, `DpmPlusPlus2M`, `Ddim`, `UniPc`, `FlashSampler`), compile-time-safe
//!   named [`diffusion::CfgArgs`], and exact F32-preserving [`diffusion::img2img_init`].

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
pub mod noise;
