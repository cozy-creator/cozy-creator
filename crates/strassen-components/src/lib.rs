//! Shared cross-model neural, scheduler, manifest, RoPE, and deterministic fixture components
//! for Cozy's Rust model runtimes over [`strassen`] and [`strassen_media`].
//!
//! Strictly `#![forbid(unsafe_code)]` and `#![deny(unreachable_pub)]`:
//! - [`manifest`]: `cozytensors/1` [`manifest::ComponentInspector`] config/shape inspection and
//!   unified [`manifest::parse_quant_policy`] lane parsing.
//! - [`fixture`]: Deterministic xorshift64* / SplitMix64+Box-Muller fixture generators, IEEE-754
//!   `f16`/`bf16`/`f32` byte converters, and rectified-flow start-latent noising helpers.
//! - [`schedule`]: Re-exports [`strassen::scheduler`] plus Diffusers-style sinusoidal timestep
//!   embeddings ([`schedule::SinusoidalTimestepConfig`]), sequence-length shift helpers, and
//!   strict-FP32 masked ancestral Euler stepping.
//! - [`rope`]: Shared 3D `(t, h, w)` RoPE grid builders, named 4D position builders (FLUX.2,
//!   FLUX.3 Klein, MOSS-Image), persistent [`strassen::nn::RopeTable`] cloning, and aliasing checks.
//! - [`hires`]: Native high-resolution (2–4 MP) hires-fix & tiled MultiDiffusion primitives:
//!   inverse-shift Pass-2 sub-schedules, NTK-by-parts 2D RoPE frequency ramps, HiFlow-Lite
//!   low-frequency velocity anchoring / HF acceleration, and raised-cosine tile weights.
//! - [`vae`]: Shared Conv2d `AutoencoderKL` / `AutoencoderKLFlux2` ([`vae::autoencoder_kl`]) and
//!   `AutoencoderKLQwenImage21` / `AutoencoderKLQwenImage` ([`vae::qwen_image`]) VAEs.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod budgets;
pub mod clip;
pub mod fixture;
pub mod hires;
pub mod manifest;
pub mod media;
pub mod rope;
pub mod schedule;
pub mod vae;

/// Crate-wide result alias unified with [`strassen::Result`].
pub type Result<T> = strassen::Result<T>;

/// Crate-wide error type unified with [`strassen::Error`].
pub type Error = strassen::Error;
