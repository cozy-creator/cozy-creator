//! Shared cross-model neural VAE components for Cozy's Rust model runtimes over [`strassen`]
//! and [`strassen_media`].
//!
//! Strictly `#![forbid(unsafe_code)]` and `#![deny(unreachable_pub)]`:
//! - Diffusion schedules, sinusoidal timestep embeddings, masked ancestral Euler, and `f16`/`bf16`
//!   byte conversion utilities live in [`strassen::diffusion`] (canonical single source of truth).
//! - Deterministic CPU Gaussian RNGs (`TorchCpuRng`, `DeterministicNormalRng`) live in
//!   [`strassen::noise`].
//! - [`vae`]: Shared stateless `Ops` VAEs: Conv2d `AutoencoderKL` / `AutoencoderKLFlux2`
//!   ([`vae::autoencoder_kl_net`]) and `AutoencoderKLQwenImage21` / `AutoencoderKLQwenImage`
//!   ([`vae::qwen_image_net`]).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod vae;

/// Crate-wide result alias unified with [`strassen::Result`].
pub type Result<T> = strassen::Result<T>;

/// Crate-wide error type unified with [`strassen::Error`].
pub type Error = strassen::Error;
