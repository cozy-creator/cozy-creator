//! Shared cross-model neural, manifest, budget, media, and deterministic fixture components
//! for Cozy's Rust model runtimes over [`strassen`] and [`strassen_media`].
//!
//! Strictly `#![forbid(unsafe_code)]` and `#![deny(unreachable_pub)]`:
//! - [`budgets`]: Shared token/context budget defaults for image/multimodal text encoders.
//! - [`manifest`]: `cozytensors/1` [`manifest::ComponentInspector`] config/shape inspection and
//!   unified [`manifest::parse_quant_policy`] lane parsing.
//! - [`fixture`]: Deterministic xorshift64* / SplitMix64+Box-Muller fixture generators, IEEE-754
//!   `f16`/`bf16`/`f32` byte converters, and rectified-flow start-latent noising helpers.
//! - Diffusion schedules, sinusoidal timestep embeddings, and masked ancestral Euler live in
//!   [`strassen::diffusion`] (canonical single source of truth).
//! - [`media`]: Canonical shared image codec & pixel conversion helpers over [`strassen_media`].
//! - [`vae`]: Shared stateless `Ops` VAEs: Conv2d `AutoencoderKL` / `AutoencoderKLFlux2`
//!   ([`vae::autoencoder_kl_net`]) and `AutoencoderKLQwenImage21` / `AutoencoderKLQwenImage`
//!   ([`vae::qwen_image_net`]).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod budgets;
pub mod fixture;
pub mod manifest;
pub mod media;
pub mod vae;

/// Crate-wide result alias unified with [`strassen::Result`].
pub type Result<T> = strassen::Result<T>;

/// Crate-wide error type unified with [`strassen::Error`].
pub type Error = strassen::Error;
