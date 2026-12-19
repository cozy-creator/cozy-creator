//! `svdq.nvfp4`'s producer: SVDQuant's fit (`svdq` feature).

/// The SVDQuant producer: a rank-32 branch fitted with faer over an NVFP4 residual.
pub const SVDQ_FIT_STRATEGY: &str = "svdq-nvfp4-r32-faer/1";

#[cfg(feature = "svdq")]
#[path = "svdq_fit.rs"]
mod fit;
#[cfg(feature = "svdq")]
pub use fit::{svdq_fit, svdq_fit_workspace};
