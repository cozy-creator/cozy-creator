//! Pure `#![forbid(unsafe_code)]` SeedVR2 7B one-step diffusion restoration & upscaling
//! package (`_/seedvr2`, `bytedance-seed/seedvr2-7b@0.1.1`) on `strassen::prelude::*` +
//! `#[entrypoint]` + `TypedEntrypointPackage`.

#![forbid(unsafe_code)]

pub mod color;
pub mod config;
pub mod dit;
pub mod entrypoints;
pub mod pipeline;
pub mod vae;

#[cfg(test)]
mod tests;

pub use config::{
    ARCHITECTURE_NAME, CONDITIONING_COMPONENT_NAME, DEFAULT_MODEL_ID, DIT_COMPONENT_NAME,
    SEEDVR2_DIT_EXPECTED_TENSOR_COUNT, SEEDVR2_VAE_EXPECTED_TENSOR_COUNT, SeedVr2Config,
    SeedVr2DitConfig, SeedVr2VaeConfig, VAE_COMPONENT_NAME,
};
pub use entrypoints::{mount_seedvr2_checkpoints, package, populate_synthetic_seedvr2_weights};
