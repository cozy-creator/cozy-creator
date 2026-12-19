//! Shared canonical text-token and image-canvas budget constants (`cr-419` Wave 0).
//!
//! Replaces cross-model imports such as `flux_2::FLUX2_MAX_TEXT_TOKENS` across `cozy-runtime`
//! and Waves 1–4 model crates with one model-agnostic home.

#![forbid(unsafe_code)]

/// Standard 512-token text prompt budget for single-image DiT conditioning & memory quotes.
pub const DEFAULT_TEXT_TOKEN_BUDGET: u32 = 512;

/// Extended 1,280-token text prompt budget for long-caption image & video models.
pub const EXTENDED_TEXT_TOKEN_BUDGET: u32 = 1280;

/// Long-context 2,048-token prompt budget.
pub const LONG_TEXT_TOKEN_BUDGET: u32 = 2048;

/// Maximum 4,096-token multimodal / long-context prompt budget.
pub const MAX_CONTEXT_TEXT_TOKEN_BUDGET: u32 = 4096;

/// Canonical default image generation target area in megapixels (`1.0 MP`).
pub const DEFAULT_IMAGE_MEGAPIXELS: f64 = 1.0;

/// Declarative per-model text-token budget & sequence-padding policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TokenBudget {
    pub default_tokens: usize,
    pub max_tokens: usize,
    pub pad_alignment: usize,
}

impl TokenBudget {
    pub const fn new(default_tokens: usize, max_tokens: usize, pad_alignment: usize) -> Self {
        Self {
            default_tokens,
            max_tokens,
            pad_alignment,
        }
    }

    /// Standard 512-token image DiT budget with 64-token alignment.
    pub const STANDARD_512: Self = Self::new(DEFAULT_TEXT_TOKEN_BUDGET as usize, 512, 64);

    /// Round `raw_tokens` up to `pad_alignment` and clamp to `max_tokens` (`0 -> 0`).
    pub fn padded_len(&self, raw_tokens: usize) -> usize {
        if raw_tokens == 0 {
            return 0;
        }
        let align = self.pad_alignment.max(1);
        let rem = raw_tokens % align;
        let rounded = if rem == 0 {
            raw_tokens
        } else {
            raw_tokens.saturating_add(align - rem)
        };
        rounded.min(self.max_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_budget_padding_and_clamping_behaves_deterministically() {
        let b = TokenBudget::STANDARD_512;
        assert_eq!(b.padded_len(0), 0);
        assert_eq!(b.padded_len(1), 64);
        assert_eq!(b.padded_len(64), 64);
        assert_eq!(b.padded_len(65), 128);
        assert_eq!(b.padded_len(900), 512);
    }
}
