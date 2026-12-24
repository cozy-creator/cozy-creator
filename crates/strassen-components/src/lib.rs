//! Shared cross-model neural, scheduler, manifest, RoPE, and deterministic fixture components
//! for Cozy's Rust model runtimes over [`strassen`] and [`strassen_media`].
//!
//! Strictly `#![forbid(unsafe_code)]` and `#![deny(unreachable_pub)]`:
//! - [`manifest`]: `cozytensors/1` [`manifest::ComponentInspector`] config/shape inspection and
//!   unified [`manifest::parse_quant_policy`] lane parsing.
//! - [`fixture`]: Deterministic xorshift64* / SplitMix64+Box-Muller fixture generators, IEEE-754
//!   `f16`/`bf16`/`f32` byte converters, and rectified-flow start-latent noising helpers.
//! - Diffusion schedules, sinusoidal timestep embeddings, and masked ancestral Euler live in
//!   [`strassen::diffusion`] (canonical single source of truth).
//! - [`rope`]: Named 4D RoPE position builders (FLUX.2,
//!   FLUX.3 Klein, MOSS-Image).
//! - [`hires`]: Native high-resolution (2–4 MP) hires-fix & tiled MultiDiffusion primitives:
//!   inverse-shift Pass-2 sub-schedules, NTK-by-parts 2D RoPE frequency ramps, HiFlow-Lite
//!   low-frequency velocity anchoring / HF acceleration, and raised-cosine tile weights.
//! - [`vae`]: Shared Conv2d `AutoencoderKL` / `AutoencoderKLFlux2` ([`vae::autoencoder_kl_net`]),
//!   `AutoencoderKLQwenImage21` / `AutoencoderKLQwenImage` ([`vae::qwen_image_net`]), 3D Hunyuan
//!   ([`vae::video_3d_net`]) and audio ([`vae::audio_net`]) VAEs.
//! - [`bigvgan`]: BigVGAN v1/v2 audio vocoder configuration.
//! - [`clip`]: CLIP BPE tokenizer, encoder configuration and image preprocessing; [`clip_net`] is
//!   the network.
//! - [`vision`]: `SigLIP2-NaFlex` configuration and image preprocessing; [`vision_net`] is the
//!   network.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod audio_dsp;
pub mod bigvgan;
pub mod budgets;
pub mod clip;
pub mod clip_net;
pub mod fixture;
pub mod hires;
pub mod manifest;
pub mod media;
pub mod rope;
pub mod vae;
pub mod vision;
pub mod vision_net;

/// Crate-wide result alias unified with [`strassen::Result`].
pub type Result<T> = strassen::Result<T>;

/// Crate-wide error type unified with [`strassen::Error`].
pub type Error = strassen::Error;
