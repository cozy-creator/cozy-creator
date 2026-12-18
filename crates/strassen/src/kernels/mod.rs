//! Compatibility re-export of [`strassen_kernels`] (`xs-257`).
//!
//! All CUDA/Metal kernel sources, per-SM sidecar build scripts, C-ABI symbol loaders, SM
//! capability catalog, bounded cuDNN plan cache, and dispatch telemetry live in
//! `crates/strassen-kernels/`. This module preserves `strassen::internal::kernels::*` paths.

pub use strassen_kernels::*;
