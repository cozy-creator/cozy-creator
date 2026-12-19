//! Shared canonical text-token budget constants (`cr-419` Wave 0).
//!
//! Replaces cross-model imports such as `flux_2::FLUX2_MAX_TEXT_TOKENS` across `cozy-runtime`
//! and model crates with one model-agnostic home. Canonical default image megapixels (`4.0`)
//! lives exclusively in `strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS`.

#![forbid(unsafe_code)]

/// Standard 512-token text prompt budget for single-image DiT conditioning & memory quotes.
pub const DEFAULT_TEXT_TOKEN_BUDGET: u32 = 512;
