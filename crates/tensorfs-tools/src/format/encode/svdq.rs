//! `svdq.nvfp4`'s producer strategy. TensorFS has no SVDQ fitter, so quantization refuses it.

/// The SVDQuant producer: a rank-32 branch fitted over an NVFP4 residual.
pub const SVDQ_FIT_STRATEGY: &str = "svdq-nvfp4-r32-faer/1";
