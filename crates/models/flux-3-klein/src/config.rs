//! FLUX.3 Image Klein domain configuration, `D8` 4081->4096 prompt padding,
//! and quantization lane policy (`flux-3-klein`).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use tensorfs::format::{COZY_ARCH_FLUX3_KLEIN_DIT, Component, Header, V2_REQUIRED_ERROR};

pub const FLUX3_PATCH_PX: u32 = 16;
pub const FLUX3_DEFAULT_ALPHA: f64 = 16.0;
pub const FLUX3_ALPHA: f64 = FLUX3_DEFAULT_ALPHA;
pub const FLUX3_IMAGE_ROPE_SCALE: f32 = 0.5;
pub const FLUX3_ROPE_THETA: f64 = 10_000.0;
pub const FLUX3_ROPE_AXES_DIMS: [usize; 4] = [32, 32, 32, 32];
pub const FLUX3_NORM_EPS: f32 = 1e-6;
pub const FLUX3_TEXT_LAYERS: [usize; 8] = [4, 8, 12, 16, 20, 24, 28, 32];
pub const FLUX3_TEXT_MAX_LAYER: usize = 32;
pub const FLUX3_PAD_MULTIPLE: usize = 80;
pub const FLUX3_MAX_TEXT_TOKENS: usize = 4096;
pub const FLUX3_BASE_DEFAULT_STEPS: usize = 50;
pub const FLUX3_BASE_MAX_STEPS: usize = 200;
pub const FLUX3_TURBO_DEFAULT_STEPS: usize = 16;
pub const FLUX3_TURBO_MAX_STEPS: usize = 100;
pub const FLUX3_BASE_DEFAULT_GUIDANCE: f32 = 4.0;
pub const FLUX3_MAX_GUIDANCE: f32 = 20.0;
pub const FLUX3_UPSCALE_DEFAULT_DENOISE: f64 = 0.6;
pub const FLUX3_MIN_SIDE: u32 = 64;
pub const FLUX3_MAX_SIDE: u32 = 4096;
pub const FLUX3_MATCH_MAX_PIXELS: u64 = 4 * 1024 * 1024;
pub const FLUX3_MULTI_REFERENCE_MAX_PIXELS: u64 = 1024 * 1024;
/// The most the picture to edit goes in at beside other references.
pub const FLUX3_EDITED_BESIDE_REFERENCES_MAX_PIXELS: u64 = 2 * 1024 * 1024;
pub const FLUX3_MAX_REFERENCES: usize = 10;

/// Exact FLUX.3 Klein prompt token padding length (`D8`):
/// rounds `real_tokens` upward to a multiple of [`FLUX3_PAD_MULTIPLE`] (80), capped at
/// [`FLUX3_MAX_TEXT_TOKENS`] (4096) so `4081..=4096 -> 4096`.
#[inline]
pub fn padded_text_token_len(real_tokens: usize) -> usize {
    if real_tokens == 0 {
        return FLUX3_PAD_MULTIPLE;
    }
    real_tokens
        .div_ceil(FLUX3_PAD_MULTIPLE)
        .saturating_mul(FLUX3_PAD_MULTIPLE)
        .min(FLUX3_MAX_TEXT_TOKENS)
}

/// Exact structural hyperparameters of `Flux3Transformer2DModel`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Flux3KleinConfig {
    pub dim: usize, pub num_heads: usize, pub head_dim: usize, pub mlp_ratio: f32,
    pub in_channels: usize, pub cond_in_channels: usize, pub out_channels: usize,
    pub joint_attention_dim: usize, pub timestep_channels: usize,
    pub num_mode_blocks: usize, pub num_single_blocks: usize,
    pub eps: f32, pub rope_theta: f64, pub axes_dims_rope: [usize; 4], pub flow_map: bool,
}

impl Flux3KleinConfig {
    pub fn distilled() -> Self {
        Self {
            dim: 3072, num_heads: 24, head_dim: 128, mlp_ratio: 3.0,
            in_channels: 128, cond_in_channels: 128, out_channels: 128,
            joint_attention_dim: 20_480, timestep_channels: 256,
            num_mode_blocks: 5, num_single_blocks: 28, eps: FLUX3_NORM_EPS,
            rope_theta: FLUX3_ROPE_THETA, axes_dims_rope: FLUX3_ROPE_AXES_DIMS, flow_map: true,
        }
    }
    pub fn base() -> Self { Self { flow_map: false, ..Self::distilled() } }
    #[inline]
    pub fn ff_inner_dim(&self) -> usize {
        if !self.mlp_ratio.is_finite() || self.mlp_ratio <= 0.0 { 0 } else { ((self.dim as f64) * f64::from(self.mlp_ratio)).round() as usize }
    }
    #[inline]
    pub fn total_blocks(&self) -> usize { 3 * self.num_mode_blocks + self.num_single_blocks }

    pub fn validate(&self) -> strassen::Result<()> {
        let check = |ok: bool, msg: &str| if ok { Ok(()) } else { Err(strassen::Error::Config(msg.to_owned())) };
        check(self.dim > 0 && self.num_heads > 0 && self.head_dim > 0 && self.num_heads.checked_mul(self.head_dim) == Some(self.dim), "invalid Flux3KleinConfig dim/num_heads/head_dim")?;
        check(self.mlp_ratio.is_finite() && self.mlp_ratio > 0.0 && self.ff_inner_dim() > 0, "invalid Flux3KleinConfig mlp_ratio")?;
        check(self.in_channels > 0 && self.cond_in_channels > 0 && self.out_channels > 0 && self.joint_attention_dim > 0, "invalid Flux3KleinConfig channel/context dims")?;
        check(self.timestep_channels > 0 && self.timestep_channels.is_multiple_of(2), "invalid Flux3KleinConfig timestep_channels")?;
        check(self.num_mode_blocks > 0 && self.num_single_blocks > 0, "invalid Flux3KleinConfig block counts")?;
        check(self.eps.is_finite() && self.eps > 0.0 && self.rope_theta.is_finite() && self.rope_theta > 0.0, "invalid Flux3KleinConfig eps/rope_theta")?;
        check(self.axes_dims_rope.iter().all(|&d| d > 0 && d.is_multiple_of(2)) && self.axes_dims_rope.iter().sum::<usize>() == self.head_dim, "invalid Flux3KleinConfig axes_dims_rope")
    }

    fn matches_canonical_dims(&self) -> bool {
        let c = Self::distilled();
        (self.dim, self.num_heads, self.head_dim, self.in_channels, self.cond_in_channels, self.out_channels)
            == (c.dim, c.num_heads, c.head_dim, c.in_channels, c.cond_in_channels, c.out_channels)
            && (self.joint_attention_dim, self.timestep_channels, self.num_mode_blocks, self.num_single_blocks, self.axes_dims_rope)
                == (c.joint_attention_dim, c.timestep_channels, c.num_mode_blocks, c.num_single_blocks, c.axes_dims_rope)
            && (self.mlp_ratio - c.mlp_ratio).abs() < 1e-5
    }

    /// Canonical variant label for this validated configuration.
    pub fn variant_name(&self) -> String {
        if self.matches_canonical_dims() {
            if self.flow_map { "flux-3-klein-distilled".into() } else { "flux-3-klein-base".into() }
        } else {
            format!("flux-3-klein-custom-{}m-{}s-d{}-{}", self.num_mode_blocks, self.num_single_blocks, self.dim, if self.flow_map { "flow" } else { "base" })
        }
    }

    /// Deserialize and validate [`Flux3KleinConfig`] directly from a `cozytensors/2` component's
    /// canonical typed `config` JSON (zero tensor-shape heuristics, `tfs-324` Phase 3).
    pub fn from_config(component: &Component) -> strassen::Result<Self> {
        let cfg: Self = component.config_as().map_err(|e| {
            strassen::Error::Config(format!(
                "invalid Flux3KleinConfig in cozytensors/2 component {:?}: {e}",
                component.name
            ))
        })?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate a `cozytensors/2` header's `arch` tag (`cozy.flux_3_klein.dit/1`) and deserialize
    /// [`Flux3KleinConfig`] from `component_name`.
    pub fn from_v2_header(header: &Header, component_name: &str) -> strassen::Result<Self> {
        if !header.is_v2() {
            return Err(strassen::Error::Weights(V2_REQUIRED_ERROR.to_owned()));
        }
        let arch = header.component_arch(component_name);
        if arch != Some(COZY_ARCH_FLUX3_KLEIN_DIT) {
            return Err(strassen::Error::Config(format!(
                "component {component_name:?}: expected arch {COZY_ARCH_FLUX3_KLEIN_DIT:?}, found {arch:?}"
            )));
        }
        let comp = header.component(component_name).ok_or_else(|| {
            strassen::Error::Weights(format!("missing component {component_name:?}"))
        })?;
        Self::from_config(comp)
    }
}

/// Whether a FLUX.3 Klein tensor key is a quantizable linear weight.
pub(crate) fn is_quantizable_block_linear(key: &str) -> bool {
    ((key.starts_with("mode_blocks.")
        || key.starts_with("txt_mode_blocks.")
        || key.starts_with("single_transformer_blocks."))
        && !key.contains(".norm_"))
        || key.starts_with("early_stream_modulations.")
        || key.starts_with("single_stream_modulations.")
        || key == "context_embedder.weight"
        || key == "norm_out.linear.weight"
}

pub fn default_steps(variant: &str, turbo: bool) -> usize {
    if turbo || variant.contains("distilled") || variant.contains("turbo") { FLUX3_TURBO_DEFAULT_STEPS } else { FLUX3_BASE_DEFAULT_STEPS }
}

pub fn default_guidance(variant: &str, turbo: bool) -> f32 {
    if turbo || variant.contains("distilled") || variant.contains("turbo") { 1.0 } else { FLUX3_BASE_DEFAULT_GUIDANCE }
}
