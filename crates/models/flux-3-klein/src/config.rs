//! FLUX.3 Image Klein domain configuration, `DitArchitecture`, `D8` 4081->4096 prompt padding,
//! quantization lane expert policy, and alpha-shifted sampling regime resolution (`flux-3-klein`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen::kernels::QuantLane;
use strassen::models::{BlockGroupSpec, DitArchitecture, ExpectedTensor};
use strassen_components::manifest::ComponentInspector;
use tensorfs::format::Component;

use crate::model::derive_manifest_from_author_forward;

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

/// Exact FLUX.3 Klein alpha-shifted schedule (`alpha * t / (1 + (alpha - 1) * t)` over
/// `linspace(1.0, 0.0, steps + 1)`).
pub fn alpha_shift_schedule(steps: usize, alpha: f64) -> Vec<f64> {
    strassen::diffusion::TimestepSchedule::shifted_rational(steps, alpha).into_sigmas()
}

/// Reusable FLUX.3 alpha-shifted timestep schedule builder (`alpha = 16.0` by default).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Flux3AlphaSchedule {
    pub alpha: f64,
}

impl Default for Flux3AlphaSchedule {
    fn default() -> Self {
        Self { alpha: FLUX3_DEFAULT_ALPHA }
    }
}

impl Flux3AlphaSchedule {
    pub fn new(alpha: f64) -> Self { Self { alpha } }
    pub fn sigmas(&self, steps: usize) -> Vec<f64> { alpha_shift_schedule(steps, self.alpha) }
}

/// Exact structural hyperparameters of `Flux3Transformer2DModel`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Flux3KleinConfig {
    pub dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub mlp_ratio: f32,
    pub in_channels: usize,
    pub cond_in_channels: usize,
    pub out_channels: usize,
    pub joint_attention_dim: usize,
    pub timestep_channels: usize,
    pub num_mode_blocks: usize,
    pub num_single_blocks: usize,
    pub eps: f32,
    pub rope_theta: f64,
    pub axes_dims_rope: [usize; 4],
    pub flow_map: bool,
}

impl Flux3KleinConfig {
    pub fn distilled() -> Self {
        Self {
            dim: 3072,
            num_heads: 24,
            head_dim: 128,
            mlp_ratio: 3.0,
            in_channels: 128,
            cond_in_channels: 128,
            out_channels: 128,
            joint_attention_dim: 20_480,
            timestep_channels: 256,
            num_mode_blocks: 5,
            num_single_blocks: 28,
            eps: FLUX3_NORM_EPS,
            rope_theta: FLUX3_ROPE_THETA,
            axes_dims_rope: FLUX3_ROPE_AXES_DIMS,
            flow_map: true,
        }
    }

    pub fn base() -> Self {
        Self { flow_map: false, ..Self::distilled() }
    }

    #[inline]
    pub fn ff_inner_dim(&self) -> usize {
        if !self.mlp_ratio.is_finite() || self.mlp_ratio <= 0.0 {
            return 0;
        }
        ((self.dim as f64) * f64::from(self.mlp_ratio)).round() as usize
    }

    #[inline]
    pub fn total_blocks(&self) -> usize {
        3 * self.num_mode_blocks + self.num_single_blocks
    }

    pub fn validate(&self) -> strassen::Result<()> {
        let err = |msg: String| Err(strassen::Error::Config(msg));
        if self.dim == 0 || self.num_heads == 0 || self.head_dim == 0 {
            return err(format!("Flux3KleinConfig dim/heads/head_dim must be non-zero ({}/{}/{})", self.dim, self.num_heads, self.head_dim));
        }
        if self.num_heads.checked_mul(self.head_dim) != Some(self.dim) {
            return err(format!("Flux3KleinConfig dim ({}) != num_heads ({}) * head_dim ({})", self.dim, self.num_heads, self.head_dim));
        }
        if !self.mlp_ratio.is_finite() || self.mlp_ratio <= 0.0 || self.ff_inner_dim() == 0 {
            return err(format!("Flux3KleinConfig mlp_ratio ({}) must be finite and positive", self.mlp_ratio));
        }
        if self.in_channels == 0 || self.cond_in_channels == 0 || self.out_channels == 0 || self.joint_attention_dim == 0 {
            return err("Flux3KleinConfig channel/context dims must be non-zero".into());
        }
        if self.timestep_channels == 0 || !self.timestep_channels.is_multiple_of(2) {
            return err(format!("Flux3KleinConfig timestep_channels ({}) must be even and non-zero", self.timestep_channels));
        }
        if self.num_mode_blocks == 0 || self.num_single_blocks == 0 {
            return err("Flux3KleinConfig block counts must be non-zero".into());
        }
        if !self.eps.is_finite() || self.eps <= 0.0 || !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return err("Flux3KleinConfig eps and rope_theta must be finite and positive".into());
        }
        if self.axes_dims_rope.iter().any(|&d| d == 0 || !d.is_multiple_of(2))
            || self.axes_dims_rope.iter().sum::<usize>() != self.head_dim
        {
            return err(format!("Flux3KleinConfig axes_dims_rope {:?} invalid for head_dim {}", self.axes_dims_rope, self.head_dim));
        }
        Ok(())
    }

    fn matches_canonical_dims(&self) -> bool {
        let c = Self::distilled();
        (self.dim, self.num_heads, self.head_dim, self.in_channels, self.cond_in_channels, self.out_channels)
            == (c.dim, c.num_heads, c.head_dim, c.in_channels, c.cond_in_channels, c.out_channels)
            && (self.joint_attention_dim, self.timestep_channels, self.num_mode_blocks, self.num_single_blocks, self.axes_dims_rope)
                == (c.joint_attention_dim, c.timestep_channels, c.num_mode_blocks, c.num_single_blocks, c.axes_dims_rope)
            && (self.mlp_ratio - c.mlp_ratio).abs() < 1e-5
    }

    /// Infer exact [`Flux3KleinConfig`] from a `tensorfs::format::Component` regardless of tensor order.
    pub fn from_component(component: &Component) -> strassen::Result<Self> {
        let mut cfg = Self::base();
        let insp = ComponentInspector::new(component);
        let img_m = insp.count_indexed_prefix("mode_blocks.image.");
        let cond_m = insp.count_indexed_prefix("mode_blocks.image_cond.");
        let txt_m = insp.count_indexed_prefix("txt_mode_blocks.");
        let single_n = insp.count_indexed_prefix("single_transformer_blocks.");

        let mut inferred_dim = None;
        if let Some((d, ic)) = insp.shape_2d("x_embedders.image.weight") { inferred_dim = Some(d); cfg.in_channels = ic; }
        if let Some((d, cc)) = insp.shape_2d("x_embedders.image_cond.weight") { inferred_dim.get_or_insert(d); cfg.cond_in_channels = cc; }
        if let Some((oc, d)) = insp.shape_2d("proj_out.weight") { cfg.out_channels = oc; inferred_dim.get_or_insert(d); }
        if let Some((d, jad)) = insp.shape_2d("context_embedder.weight") { inferred_dim.get_or_insert(d); cfg.joint_attention_dim = jad; }
        if let Some((d, td)) = insp.shape_2d("timestep_embedder.linear_1.weight") { inferred_dim.get_or_insert(d); cfg.timestep_channels = td; }
        let inferred_hd = insp
            .shape_1d("mode_blocks.image.0.attn.norm_q.weight")
            .or_else(|| insp.shape_1d("single_transformer_blocks.0.attn.norm_q.weight"));
        let inferred_ff = insp
            .shape_2d("mode_blocks.image.0.ff.linear_out.weight")
            .or_else(|| insp.shape_2d("single_transformer_blocks.0.ff.linear_out.weight"))
            .map(|(d, ff)| { inferred_dim.get_or_insert(d); ff });

        if let Some(v) = insp.get_usize("in_channels") { cfg.in_channels = v; }
        if let Some(v) = insp.get_usize("cond_in_channels") { cfg.cond_in_channels = v; }
        if let Some(v) = insp.get_usize("out_channels") { cfg.out_channels = v; }
        if let Some(v) = insp.get_usize("joint_attention_dim") { cfg.joint_attention_dim = v; }
        if let Some(v) = insp.get_usize("timestep_channels").or_else(|| insp.get_usize("timestep_embed_dim")) { cfg.timestep_channels = v; }
        if let Some(v) = insp.get_usize("attention_head_dim").or(inferred_hd) { cfg.head_dim = v; }
        if let Some(v) = insp.get_usize("num_attention_heads").or_else(|| insp.get_usize("num_heads")) {
            cfg.num_heads = v;
            cfg.dim = insp.get_usize("dim").or(inferred_dim).unwrap_or_else(|| cfg.num_heads.saturating_mul(cfg.head_dim));
        } else if let Some(d) = insp.get_usize("dim").or(inferred_dim) {
            if cfg.head_dim == 0 || !d.is_multiple_of(cfg.head_dim) {
                return Err(strassen::Error::Config(format!("Flux3 dim ({d}) not divisible by head_dim ({})", cfg.head_dim)));
            }
            cfg.dim = d;
            cfg.num_heads = d / cfg.head_dim;
        }
        if let Some(v) = insp.get_f64("mlp_ratio") {
            cfg.mlp_ratio = v as f32;
        } else if let Some(ff) = inferred_ff {
            if cfg.dim == 0 { return Err(strassen::Error::Config("Flux3 inferred dim is zero".into())); }
            cfg.mlp_ratio = (ff as f64 / cfg.dim as f64) as f32;
        }
        if let Some(v) = insp.get_usize("num_mode_blocks").or_else(|| insp.get_usize("num_layers")).or(img_m).or(cond_m).or(txt_m) {
            cfg.num_mode_blocks = v;
        }
        if let Some(v) = insp.get_usize("num_single_blocks").or_else(|| insp.get_usize("num_single_layers")).or(single_n) {
            cfg.num_single_blocks = v;
        }
        if let Some(v) = insp.get_f64("eps") { cfg.eps = v as f32; }
        if let Some(v) = insp.get_f64("rope_theta") { cfg.rope_theta = v; }
        if let Some(arr) = insp.config_json().get("axes_dims_rope").and_then(serde_json::Value::as_array) {
            if arr.len() != 4 {
                return Err(strassen::Error::Config(format!("axes_dims_rope must have 4 entries, got {}", arr.len())));
            }
            for (i, item) in arr.iter().enumerate() {
                cfg.axes_dims_rope[i] = item.as_u64().ok_or_else(|| strassen::Error::Config(format!("axes_dims_rope[{i}] must be integer")))? as usize;
            }
        } else if cfg.head_dim != FLUX3_ROPE_AXES_DIMS.iter().sum::<usize>() {
            let per = (cfg.head_dim / 4) & !1;
            cfg.axes_dims_rope = [per, per, per, cfg.head_dim.saturating_sub(per * 3)];
        }
        cfg.flow_map = insp.get_bool("flow_map").unwrap_or_else(|| insp.has_prefix("target_timestep_embedder."));
        if img_m.is_some() && cond_m.is_some() && txt_m.is_some() && (img_m != cond_m || img_m != txt_m) {
            return Err(strassen::Error::Config(format!("inconsistent FLUX.3 mode block counts: image={img_m:?}, image_cond={cond_m:?}, txt={txt_m:?}")));
        }
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Quick structural detector identifying a FLUX.3 Klein transformer component.
pub fn looks_like_flux3_klein_component(component: &Component) -> bool {
    let insp = ComponentInspector::new(component);
    insp.has_tensor("mode_blocks.image.0.attn.to_q.weight")
        && insp.has_tensor("mode_blocks.image_cond.0.attn.to_q.weight")
        && insp.has_tensor("txt_mode_blocks.0.attn.to_q.weight")
        && insp.has_tensor("early_stream_modulations.image.linear.weight")
        && insp.has_tensor("single_stream_modulations.image.linear.weight")
        && insp.has_tensor("single_transformer_blocks.0.attn.to_q.weight")
}

/// FLUX.3 Klein quantization expert policy (`quantize.py`):
/// - `x_embedders.*`, `timestep_embedder.*`, `target_timestep_embedder.*`, `proj_out`, and Q/K norms stay BF16.
/// - 4-bit lanes apply to the 43 DiT block linears; shared modulations/`context_embedder`/`norm_out` stay INT8.
pub fn flux3_klein_tensor_lane(checkpoint_lane: QuantLane, key: &str) -> QuantLane {
    if matches!(checkpoint_lane, QuantLane::Bf16 | QuantLane::Fp16) {
        return checkpoint_lane;
    }
    if (key.starts_with("mode_blocks.")
        || key.starts_with("txt_mode_blocks.")
        || key.starts_with("single_transformer_blocks."))
        && !key.contains(".norm_")
    {
        return checkpoint_lane;
    }
    if key.starts_with("early_stream_modulations.")
        || key.starts_with("single_stream_modulations.")
        || key == "context_embedder.weight"
        || key == "norm_out.linear.weight"
    {
        return match checkpoint_lane {
            QuantLane::Nvfp4 | QuantLane::SvdqNvfp4 | QuantLane::W4A8ConvRot => QuantLane::Int8ConvRot,
            other => other,
        };
    }
    QuantLane::Bf16
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Flux3KleinRegime { Base, Distilled }

impl Flux3KleinRegime {
    #[inline] pub const fn from_config(cfg: &Flux3KleinConfig) -> Self { if cfg.flow_map { Self::Distilled } else { Self::Base } }
    #[inline] pub const fn default_steps(self) -> usize { match self { Self::Base => FLUX3_BASE_DEFAULT_STEPS, Self::Distilled => FLUX3_TURBO_DEFAULT_STEPS } }
    #[inline] pub const fn max_steps(self) -> usize { match self { Self::Base => FLUX3_BASE_MAX_STEPS, Self::Distilled => FLUX3_TURBO_MAX_STEPS } }
    #[inline] pub const fn default_guidance(self) -> Option<f32> { match self { Self::Base => Some(FLUX3_BASE_DEFAULT_GUIDANCE), Self::Distilled => None } }
}

pub fn default_steps(variant: &str, turbo: bool) -> usize {
    if turbo || variant.contains("distilled") || variant.contains("turbo") { FLUX3_TURBO_DEFAULT_STEPS } else { FLUX3_BASE_DEFAULT_STEPS }
}

pub fn default_guidance(variant: &str, turbo: bool) -> f32 {
    if turbo || variant.contains("distilled") || variant.contains("turbo") { 1.0 } else { FLUX3_BASE_DEFAULT_GUIDANCE }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Flux3KleinEndpoint { Generate, GenerateTurbo, Image, Upscale }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Flux3KleinSamplingPlan {
    pub regime: Flux3KleinRegime,
    pub steps: usize,
    pub guidance: Option<f32>,
    pub use_cfg: bool,
    pub use_condition_cache: bool,
    pub use_flow_map: bool,
    pub warnings: Vec<String>,
}

pub fn resolve_sampling_plan(
    cfg: &Flux3KleinConfig,
    steps_override: Option<usize>,
    guidance_override: Option<f32>,
) -> Flux3KleinSamplingPlan {
    let regime = Flux3KleinRegime::from_config(cfg);
    let mut warnings = Vec::new();
    let steps = match steps_override {
        Some(s) => {
            let clamped = s.clamp(1, regime.max_steps());
            if clamped != s {
                warnings.push(format!("steps clamped from {s} to {clamped} (valid range 1..={})", regime.max_steps()));
            }
            clamped
        }
        None => regime.default_steps(),
    };
    let guidance = match regime {
        Flux3KleinRegime::Distilled => {
            if guidance_override.is_some() {
                warnings.push("ignored: FLUX.3 Klein distilled flow-map takes no guidance".into());
            }
            None
        }
        Flux3KleinRegime::Base => {
            let raw = guidance_override.unwrap_or(FLUX3_BASE_DEFAULT_GUIDANCE);
            let clamped = if raw.is_finite() { raw.clamp(1.0, FLUX3_MAX_GUIDANCE) } else { FLUX3_BASE_DEFAULT_GUIDANCE };
            if (clamped - raw).abs() > f32::EPSILON || !raw.is_finite() {
                warnings.push(format!("guidance clamped from {raw} to {clamped} (valid range 1.0..={FLUX3_MAX_GUIDANCE})"));
            }
            Some(clamped)
        }
    };
    Flux3KleinSamplingPlan {
        regime,
        steps,
        guidance,
        use_cfg: matches!(regime, Flux3KleinRegime::Base) && guidance.is_some_and(|g| g > 1.0),
        use_condition_cache: !cfg.flow_map,
        use_flow_map: cfg.flow_map,
        warnings,
    }
}

pub fn truncate_schedule_for_denoise(timesteps: &[f64], denoise: f64) -> strassen::Result<Vec<f64>> {
    strassen::diffusion::truncate_schedule_for_denoise(timesteps, denoise)
}

pub fn verify_manifest_bijection(
    model: &Flux3KleinModel,
    canonical: &BTreeMap<String, Vec<u64>>,
) -> strassen::Result<()> {
    strassen::weights::verify_manifest_bijection(
        "FLUX.3 Klein",
        &model.expected_tensors(),
        canonical.iter().map(|(k, s)| (k.as_str(), s.as_slice())),
    )?;
    Ok(())
}

pub fn parse_family_manifest_json(
    family_json_str: &str,
    flow_map: bool,
) -> strassen::Result<BTreeMap<String, Vec<u64>>> {
    let mut out = strassen::weights::parse_family_component_keys(family_json_str, "transformer")?;
    if !flow_map {
        let doc: serde_json::Value = serde_json::from_str(family_json_str)?;
        if let Some(arr) = doc["components"]["transformer"]["optional"].as_array() {
            for k in arr.iter().filter_map(serde_json::Value::as_str) {
                out.remove(k);
            }
        }
    }
    Ok(out)
}

/// FLUX.3 Klein `DitArchitecture` descriptor whose manifest & block groups derive directly from
/// one recording of [`crate::model::flux3_klein_forward`].
#[derive(Debug, Clone)]
pub struct Flux3KleinModel {
    pub config: Flux3KleinConfig,
}

impl Flux3KleinModel {
    pub fn new(config: Flux3KleinConfig) -> strassen::Result<Self> { config.validate()?; Ok(Self { config }) }
    pub fn distilled() -> Self { Self { config: Flux3KleinConfig::distilled() } }
    pub fn base() -> Self { Self { config: Flux3KleinConfig::base() } }
    pub fn from_component(component: &Component) -> strassen::Result<Self> { Self::new(Flux3KleinConfig::from_component(component)?) }

    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        derive_manifest_from_author_forward(&self.config).expect("validated Flux3KleinConfig").0
    }

    pub fn block_groups(&self) -> Vec<BlockGroupSpec> {
        derive_manifest_from_author_forward(&self.config).expect("validated Flux3KleinConfig").1
    }

    pub fn variant_name(&self) -> String {
        if self.config.matches_canonical_dims() {
            if self.config.flow_map { "flux-3-klein-distilled".into() } else { "flux-3-klein-base".into() }
        } else {
            format!(
                "flux-3-klein-custom-{}m-{}s-d{}-{}",
                self.config.num_mode_blocks,
                self.config.num_single_blocks,
                self.config.dim,
                if self.config.flow_map { "flow" } else { "base" }
            )
        }
    }

    pub fn component_name(&self) -> &'static str { "transformer" }
}

impl DitArchitecture for Flux3KleinModel {
    fn family(&self) -> &'static str { "flux3-klein" }
    fn variant_name(&self) -> String { Flux3KleinModel::variant_name(self) }
    fn component_name(&self) -> &'static str { Flux3KleinModel::component_name(self) }
    fn expected_tensors(&self) -> Vec<ExpectedTensor> { Flux3KleinModel::expected_tensors(self) }
    fn block_groups(&self) -> Vec<BlockGroupSpec> { Flux3KleinModel::block_groups(self) }
}
