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
//! - [`rope`]: Shared 3D `(t, h, w)` RoPE grid builders, named 4D position builders (FLUX.2,
//!   FLUX.3 Klein, MOSS-Image), persistent [`strassen::nn::RopeTable`] cloning, and aliasing checks.
//! - [`hires`]: Native high-resolution (2–4 MP) hires-fix & tiled MultiDiffusion primitives:
//!   inverse-shift Pass-2 sub-schedules, NTK-by-parts 2D RoPE frequency ramps, HiFlow-Lite
//!   low-frequency velocity anchoring / HF acceleration, and raised-cosine tile weights.
//! - [`vae`]: Shared Conv2d `AutoencoderKL` / `AutoencoderKLFlux2` ([`vae::autoencoder_kl`]),
//!   `AutoencoderKLQwenImage21` / `AutoencoderKLQwenImage` ([`vae::qwen_image`]), unified 3D
//!   Hunyuan VAEs ([`vae::hunyuan3d`]), and `DC-AE-V` 3D video VAE ([`vae::dcae`]).
//! - [`bigvgan`]: Shared strict-FP32 BigVGAN v1/v2 audio vocoder blocks (`SnakeBeta`, `AmpBlock1`,
//!   `BigVganVocoder`).
//! - [`clip`]: Shared CLIP BPE tokenizer, `ClipTextEncoder` (CLIP-L/14, OpenCLIP-G/14, Kandinsky
//!   CLIP-L), and `ClipVisionEncoder` (ViT-H/14, ViT-L/14).
//! - [`vision`]: Shared `SigLIP2-NaFlex` vision encoder tower (`Siglip2VisionTower`).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod bigvgan;
pub mod budgets;
pub mod clip;
pub mod fixture;
pub mod hires;
pub mod manifest;
pub mod media;
pub mod rope;
/// Transitional compatibility shim for untouched `plugin.rs` callers (`flux-2`, `moss-image`).
/// New code must use [`strassen::diffusion`] directly.
#[deprecated(note = "use `strassen::diffusion` instead of `strassen_components::schedule`")]
pub mod schedule {
    pub use strassen::diffusion::truncate_schedule_for_denoise;
}
pub mod vae;
pub mod vision;

/// Crate-wide result alias unified with [`strassen::Result`].
pub type Result<T> = strassen::Result<T>;

/// Crate-wide error type unified with [`strassen::Error`].
pub type Error = strassen::Error;
