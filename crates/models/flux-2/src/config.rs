//! FLUX.2 configuration, variant recipes, sampling plans, quantization policy, LoRA helpers,
//! and [`Flux2Model`] (`DitArchitecture`) backed by `strassen::author::Net`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet, LoraTensorRole, parse_lora_key};
use strassen::kernels::QuantLane;
use strassen::models::{BlockGroupKind, BlockGroupSpec, DitArchitecture, ExpectedTensor};
use strassen_components::fixture::{convert_bytes_to_f32, f32_to_bf16_bytes};
use tensorfs::format::Component;
use tensorfs::store::Checkpoint;

use crate::model::derive_manifest_from_author_forward;

/// fal's FLUX.2 `[dev]` Turbo sigma schedule (`packages/flux-2/flux_2/model.py::TURBO_SIGMAS`).
/// Time-shifted by `strassen::diffusion::empirical_shift_mu(tokens, steps)` like any FLUX.2 schedule.
pub const FLUX2_TURBO_SIGMAS: [f64; 8] = [
    1.0, 0.6509, 0.4374, 0.2932, 0.1893, 0.1108, 0.0495, 0.00031,
];

/// Exact FLUX.2 timestep schedule (`packages/flux-2/flux_2/model.py::schedule`):
/// `steps` linear points from `1.0` to `0.0` (or explicit `sigmas` + trailing `0.0`),
/// time-shifted by `strassen::diffusion::empirical_shift_mu(tokens, steps)`.
pub fn flux2_schedule(steps: usize, image_tokens: usize, sigmas: Option<&[f64]>) -> Vec<f64> {
    strassen::diffusion::TimestepSchedule::empirical_mu(steps, image_tokens, sigmas).into_sigmas()
}

/// Pixels per packed latent token (VAE 8× spatial downsample × 2×2 patchify).
pub const FLUX2_PATCH_PX: u32 = 16;
/// Reference image time step spacing (`packages/flux-2/flux_2/model.py::REFERENCE_TIME`).
pub const FLUX2_REFERENCE_TIME_STEP: u32 = 10;
/// 4D RoPE base frequency (`theta`) and per-axis rotary dimensions `(t, h, w, l)`.
pub const FLUX2_ROPE_THETA: f64 = 2000.0;
pub const FLUX2_ROPE_AXES_DIMS: [usize; 4] = [32, 32, 32, 32];
/// Max prompt token count (`packages/flux-2/flux_2/model.py::MAX_TOKENS`).
pub const FLUX2_MAX_TEXT_TOKENS: u32 = strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET;
/// Canonical repo identifier for fal's rank-256 FLUX.2 `[dev]` Turbo LoRA.
pub const FLUX2_TURBO_LORA_REPO: &str = "fal/flux-2-dev-turbo@0.2.0";
/// Default denoising steps per FLUX.2 regime (cm-003 / Owner decision 2026-12-16):
/// - FLUX.2 `[dev]` (non-turbo): 28 steps (BFL card stated quality/speed trade-off; never 50).
/// - FLUX.2 `[dev]` Turbo (`fal/flux-2-dev-turbo@0.2.0`): 8 steps.
/// - FLUX.2 `[klein]` 9B / 4B (step- & guidance-distilled): 4 steps.
/// - Unshipped Klein Base (research / fine-tuning): 50 steps.
pub const FLUX2_DEV_DEFAULT_STEPS: usize = 28;
pub const FLUX2_TURBO_DEFAULT_STEPS: usize = 8;
pub const FLUX2_KLEIN_BASE_DEFAULT_STEPS: usize = 50;
pub const FLUX2_KLEIN_DISTILLED_DEFAULT_STEPS: usize = 4;
/// Default guidance scales per FLUX.2 regime.
pub const FLUX2_DEV_DEFAULT_GUIDANCE: f32 = 4.0;
pub const FLUX2_TURBO_DEFAULT_GUIDANCE: f32 = 2.5;
pub const FLUX2_KLEIN_BASE_DEFAULT_GUIDANCE: f32 = 4.0;
pub const FLUX2_KLEIN_DISTILLED_DEFAULT_GUIDANCE: f32 = 1.0;
/// Default `upscale` start denoise level (`packages/flux-2/flux_2/__init__.py::UpscaleInput`).
pub const FLUX2_UPSCALE_DEFAULT_DENOISE: f64 = 0.6;
/// Normalization epsilon across all FLUX.2 LayerNorm and Q/K RMSNorm layers.
pub const FLUX2_NORM_EPS: f32 = 1e-6;

/// Typed error surface for `flux-2`.
#[derive(Debug, thiserror::Error)]
pub enum Flux2Error {
    #[error("invalid FLUX.2 configuration: {0}")]
    Config(String),
}

/// Crate-wide result alias for `flux-2`.
pub type Result<T> = std::result::Result<T, Flux2Error>;

/// Expected tensor declaration in a FLUX.2 `cozytensors/1` transformer component.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Flux2ExpectedTensor {
    pub key: String,
    pub shape: Vec<u64>,
    pub quantizable: bool,
    pub optional: bool,
}

/// Whether a weight group stays permanently resident or streams per-block via Strassen's planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Flux2BlockGroupKind {
    PinnedShared,
    StreamedBlock,
}

/// Logical grouping of FLUX.2 tensors into a pinned or streamed weight region.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Flux2BlockGroup {
    pub name: String,
    pub kind: Flux2BlockGroupKind,
    pub tensor_keys: Vec<String>,
}

/// FLUX.2 model checkpoint variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Flux2Variant {
    Dev,
    Klein9B,
    Klein4B,
    Custom,
}

impl Flux2Variant {
    /// Map the canonical variant identifier emitted by [`Flux2Model::variant_name`] back to its
    /// declared [`Flux2Variant`] enum (used as the lookup key into [`FLUX2_AUTHOR_RECIPES`]).
    #[inline]
    pub fn from_variant_name(name: &str) -> Self {
        match name {
            "flux-2-dev" => Self::Dev,
            "flux-2-klein-9b" => Self::Klein9B,
            "flux-2-klein-4b" => Self::Klein4B,
            _ => Self::Custom,
        }
    }

    /// Whether this declared checkpoint variant is a step- & guidance-distilled FLUX.2 Klein
    /// release (9B or 4B), which always runs its authors' 4-step schedule without a Turbo LoRA.
    #[inline]
    pub const fn is_distilled_klein(self) -> bool {
        matches!(self, Self::Klein9B | Self::Klein4B)
    }
}

/// Declarative authors' sampling recipe for a shipped FLUX.2 checkpoint (`cm-003`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Flux2AuthorRecipe {
    pub variant: Flux2Variant,
    pub turbo: bool,
    pub steps: usize,
    pub guidance: f32,
    pub uses_turbo_lora: bool,
    pub source_card: &'static str,
}

/// Canonical table of FLUX.2 authors' recipes (`cm-003`, Owner decision 2026-12-16).
pub const FLUX2_AUTHOR_RECIPES: &[Flux2AuthorRecipe] = &[
    Flux2AuthorRecipe {
        variant: Flux2Variant::Klein9B,
        turbo: false,
        steps: FLUX2_KLEIN_DISTILLED_DEFAULT_STEPS,
        guidance: FLUX2_KLEIN_DISTILLED_DEFAULT_GUIDANCE,
        uses_turbo_lora: false,
        source_card: "black-forest-labs/FLUX.2-klein-9B (4-step step+guidance distilled)",
    },
    Flux2AuthorRecipe {
        variant: Flux2Variant::Klein4B,
        turbo: false,
        steps: FLUX2_KLEIN_DISTILLED_DEFAULT_STEPS,
        guidance: FLUX2_KLEIN_DISTILLED_DEFAULT_GUIDANCE,
        uses_turbo_lora: false,
        source_card: "black-forest-labs/FLUX.2-klein-4B (4-step step+guidance distilled)",
    },
    Flux2AuthorRecipe {
        variant: Flux2Variant::Dev,
        turbo: true,
        steps: FLUX2_TURBO_DEFAULT_STEPS,
        guidance: FLUX2_TURBO_DEFAULT_GUIDANCE,
        uses_turbo_lora: true,
        source_card: "fal/flux-2-dev-turbo@0.2.0 (8-step Turbo LoRA over FLUX.2 [dev])",
    },
    Flux2AuthorRecipe {
        variant: Flux2Variant::Dev,
        turbo: false,
        steps: FLUX2_DEV_DEFAULT_STEPS,
        guidance: FLUX2_DEV_DEFAULT_GUIDANCE,
        uses_turbo_lora: false,
        source_card: "black-forest-labs/FLUX.2-dev (28-step card trade-off; never 50)",
    },
];

/// Look up the authors' sampling recipe for `variant` and requested `turbo` mode (`cm-003`).
pub fn flux2_author_recipe(variant: Flux2Variant, turbo: bool) -> Flux2AuthorRecipe {
    let lookup_variant = match variant {
        Flux2Variant::Custom => Flux2Variant::Dev,
        other => other,
    };
    let lookup_turbo = if lookup_variant.is_distilled_klein() {
        false
    } else {
        turbo
    };
    FLUX2_AUTHOR_RECIPES
        .iter()
        .copied()
        .find(|r| r.variant == lookup_variant && r.turbo == lookup_turbo)
        .expect("FLUX2_AUTHOR_RECIPES covers all Flux2Variant/turbo combinations")
}

/// Exact structural hyperparameters of a `Flux2Transformer2DModel`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Flux2Config {
    pub variant: Flux2Variant,
    pub in_channels: u64,
    pub out_channels: u64,
    pub num_attention_heads: u64,
    pub attention_head_dim: u64,
    pub num_layers: usize,
    pub num_single_layers: usize,
    pub joint_attention_dim: u64,
    pub timestep_embed_dim: u64,
    pub mlp_ratio: u64,
    pub guidance_embeds: bool,
}

impl Flux2Config {
    pub fn dev() -> Self {
        Self {
            variant: Flux2Variant::Dev,
            in_channels: 128,
            out_channels: 128,
            num_attention_heads: 48,
            attention_head_dim: 128,
            num_layers: 8,
            num_single_layers: 48,
            joint_attention_dim: 15360,
            timestep_embed_dim: 256,
            mlp_ratio: 3,
            guidance_embeds: true,
        }
    }

    pub fn klein_9b() -> Self {
        Self {
            variant: Flux2Variant::Klein9B,
            in_channels: 128,
            out_channels: 128,
            num_attention_heads: 32,
            attention_head_dim: 128,
            num_layers: 8,
            num_single_layers: 24,
            joint_attention_dim: 12288,
            timestep_embed_dim: 256,
            mlp_ratio: 3,
            guidance_embeds: false,
        }
    }

    pub fn klein_4b() -> Self {
        Self {
            variant: Flux2Variant::Klein4B,
            in_channels: 128,
            out_channels: 128,
            num_attention_heads: 24,
            attention_head_dim: 128,
            num_layers: 5,
            num_single_layers: 20,
            joint_attention_dim: 7680,
            timestep_embed_dim: 256,
            mlp_ratio: 3,
            guidance_embeds: false,
        }
    }

    #[inline]
    pub fn hidden_dim(&self) -> u64 {
        self.num_attention_heads * self.attention_head_dim
    }

    #[inline]
    pub fn ff_inner_dim(&self) -> u64 {
        self.hidden_dim() * self.mlp_ratio
    }

    #[inline]
    pub fn total_blocks(&self) -> usize {
        self.num_layers + self.num_single_layers
    }

    /// Validate all structural dimensions required by FLUX.2 forward execution and 4D RoPE.
    pub fn validate(&self) -> strassen::Result<()> {
        if self.in_channels == 0 || self.out_channels == 0 {
            return Err(strassen::Error::Config(
                "FLUX.2 in_channels and out_channels must be non-zero".into(),
            ));
        }
        if self.num_attention_heads == 0 || self.attention_head_dim == 0 {
            return Err(strassen::Error::Config(
                "FLUX.2 num_attention_heads and attention_head_dim must be non-zero".into(),
            ));
        }
        if !self.attention_head_dim.is_multiple_of(8) {
            return Err(strassen::Error::Config(format!(
                "FLUX.2 attention_head_dim ({}) must be a multiple of 8 for 4D RoPE",
                self.attention_head_dim
            )));
        }
        if self.num_layers == 0 || self.num_single_layers == 0 {
            return Err(strassen::Error::Config(
                "FLUX.2 num_layers and num_single_layers must be non-zero".into(),
            ));
        }
        if self.joint_attention_dim == 0 || self.mlp_ratio == 0 {
            return Err(strassen::Error::Config(
                "FLUX.2 joint_attention_dim and mlp_ratio must be non-zero".into(),
            ));
        }
        if self.timestep_embed_dim == 0 || !self.timestep_embed_dim.is_multiple_of(2) {
            return Err(strassen::Error::Config(format!(
                "FLUX.2 timestep_embed_dim ({}) must be positive and even",
                self.timestep_embed_dim
            )));
        }
        Ok(())
    }

    fn matches_architecture(&self, other: &Self) -> bool {
        self.in_channels == other.in_channels
            && self.out_channels == other.out_channels
            && self.num_attention_heads == other.num_attention_heads
            && self.attention_head_dim == other.attention_head_dim
            && self.num_layers == other.num_layers
            && self.num_single_layers == other.num_single_layers
            && self.joint_attention_dim == other.joint_attention_dim
            && self.timestep_embed_dim == other.timestep_embed_dim
            && self.mlp_ratio == other.mlp_ratio
            && self.guidance_embeds == other.guidance_embeds
    }

    /// Infer exact `Flux2Config` from a `tensorfs::format::Component`.
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::dev();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let get_u64 = |k: &str| json.get(k).and_then(serde_json::Value::as_u64);
        let get_bool = |k: &str| json.get(k).and_then(serde_json::Value::as_bool);

        let (mut max_d, mut max_s, mut has_g) = (None, None, false);
        let (mut x_hidden, mut proj_out_c) = (None, None);
        for t in &component.tensors {
            let key = strassen::weights::canonical_component_tensor_key(component, &t.key);
            let key: &str = &key;
            if let Some(idx) = key
                .strip_prefix("transformer_blocks.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(s, _)| s.parse::<usize>().ok())
            {
                max_d = Some(max_d.map_or(idx, |m: usize| m.max(idx)));
            } else if let Some(idx) = key
                .strip_prefix("single_transformer_blocks.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(s, _)| s.parse::<usize>().ok())
            {
                max_s = Some(max_s.map_or(idx, |m: usize| m.max(idx)));
            }
            if key.starts_with("time_guidance_embed.guidance_embedder.") {
                has_g = true;
            }
            match (key, t.shape.as_slice()) {
                ("x_embedder.weight", &[h, ic]) => {
                    cfg.in_channels = ic;
                    cfg.out_channels = ic;
                    x_hidden = Some(h);
                }
                ("proj_out.weight", &[oc, _]) => proj_out_c = Some(oc),
                ("context_embedder.weight", &[_, jad]) => cfg.joint_attention_dim = jad,
                ("time_guidance_embed.timestep_embedder.linear_1.weight", &[_, td]) => {
                    cfg.timestep_embed_dim = td;
                }
                ("transformer_blocks.0.attn.norm_q.weight", &[hd]) => cfg.attention_head_dim = hd,
                ("transformer_blocks.0.ff.linear_out.weight", &[d, ff])
                    if d > 0 && ff.is_multiple_of(d) =>
                {
                    cfg.mlp_ratio = ff / d;
                }
                _ => {}
            }
        }

        if let Some(v) = get_u64("in_channels") {
            cfg.in_channels = v;
        }
        if let Some(v) = get_u64("out_channels").or(proj_out_c) {
            cfg.out_channels = v;
        }
        if let Some(v) = get_u64("attention_head_dim") {
            cfg.attention_head_dim = v;
        }
        if let Some(v) = get_u64("num_attention_heads") {
            cfg.num_attention_heads = v;
        } else if let Some(hidden) = x_hidden {
            if cfg.attention_head_dim == 0 || !hidden.is_multiple_of(cfg.attention_head_dim) {
                return Err(Flux2Error::Config(format!(
                    "x_embedder hidden_dim ({hidden}) not divisible by attention_head_dim ({})",
                    cfg.attention_head_dim
                )));
            }
            cfg.num_attention_heads = hidden / cfg.attention_head_dim;
        }
        if let Some(v) = get_u64("joint_attention_dim") {
            cfg.joint_attention_dim = v;
        }
        if let Some(v) = get_u64("timestep_embed_dim") {
            cfg.timestep_embed_dim = v;
        }
        if let Some(v) = get_u64("mlp_ratio") {
            cfg.mlp_ratio = v;
        }
        if let Some(v) = get_u64("num_layers") {
            cfg.num_layers = v as usize;
        } else if let Some(m) = max_d {
            cfg.num_layers = m + 1;
        }
        if let Some(v) = get_u64("num_single_layers") {
            cfg.num_single_layers = v as usize;
        } else if let Some(m) = max_s {
            cfg.num_single_layers = m + 1;
        }
        cfg.guidance_embeds = get_bool("guidance_embeds").unwrap_or(has_g);

        if cfg.num_layers == 0 || cfg.num_single_layers == 0 || cfg.hidden_dim() == 0 {
            return Err(Flux2Error::Config(
                "invalid Flux2Transformer2DModel dimensions in checkpoint".into(),
            ));
        }
        cfg.variant = if cfg.matches_architecture(&Self::dev()) {
            Flux2Variant::Dev
        } else if cfg.matches_architecture(&Self::klein_9b()) {
            Flux2Variant::Klein9B
        } else if cfg.matches_architecture(&Self::klein_4b()) {
            Flux2Variant::Klein4B
        } else {
            Flux2Variant::Custom
        };
        Ok(cfg)
    }
}

/// Quick structural heuristic identifying a FLUX.2 transformer component.
pub fn looks_like_flux2_component(component: &Component) -> bool {
    let has = |k: &str| strassen::weights::resolve_component_tensor(component, k).is_some();
    has("double_stream_modulation_img.linear.weight")
        && has("single_stream_modulation.linear.weight")
        && has("single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight")
}

/// Exact FLUX.2 quantization policy: embedders/modulations/norms stay BF16 when quantizing fresh
/// checkpoints; NVFP4 keeps double-block text attention (`add_*_proj`, `to_add_out`) in `int8.convrot`.
pub fn flux2_tensor_lane(checkpoint_lane: QuantLane, key: &str) -> QuantLane {
    let is_block_linear = (key.starts_with("transformer_blocks.")
        || key.starts_with("single_transformer_blocks."))
        && !key.contains(".norm_");
    if !is_block_linear {
        return QuantLane::Bf16;
    }
    match checkpoint_lane {
        QuantLane::Nvfp4 | QuantLane::SvdqNvfp4
            if key.starts_with("transformer_blocks.")
                && (key.contains(".attn.add_") || key.ends_with(".attn.to_add_out.weight")) =>
        {
            QuantLane::Int8ConvRot
        }
        other => other,
    }
}

/// Whether a FLUX.2 tensor key accepts quantized checkpoint encodings (e.g. `flux-2-dev@0.1.0`
/// `Int8ConvRot` quantizes `context_embedder`, shared modulations, `norm_out.linear`, and all
/// block linears, while keeping timestep/guidance embedders, `x_embedder`, `proj_out`, and norms BF16).
pub fn flux2_tensor_is_quantizable(key: &str) -> bool {
    !(key.contains(".norm_")
        || key.starts_with("time_guidance_embed.")
        || key == "x_embedder.weight"
        || key == "proj_out.weight")
}

/// Reference image time coordinate (`10 * (1 + index)`).
#[inline]
pub fn reference_time_index(reference_idx: u32) -> u32 {
    FLUX2_REFERENCE_TIME_STEP * (1 + reference_idx)
}

// ============================================================================
// FLUX.2 Regimes, Schedule Truncation, Turbo LoRA & Noise Helpers
// ============================================================================

/// The four FLUX.2 execution regimes (`cm-003` / BFL authors' cards).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Flux2Regime {
    /// FLUX.2 `[dev]` Base: 28 steps (BFL card trade-off; never 50), embedded `guidance = 4.0`, no CFG.
    DevBase,
    /// FLUX.2 `[dev]` Turbo (`fal/flux-2-dev-turbo@0.2.0`): 8 `FLUX2_TURBO_SIGMAS`, embedded
    /// `guidance = 2.5`, rank-256 PEFT LoRA, no CFG.
    DevTurbo,
    /// FLUX.2 `[klein]` Base (unshipped research checkpoint): 50 steps, CFG
    /// `uncond + guidance * (cond - uncond)` (`guidance = 4.0`), `guidance_embeds = false`.
    KleinBase,
    /// FLUX.2 `[klein]` Distilled (9B / 4B): 4 steps, no CFG, no guidance (warns if passed).
    KleinDistilled,
}

impl Flux2Regime {
    /// Resolve the FLUX.2 regime from model architecture (`guidance_embeds`) and `turbo` mode.
    #[inline]
    pub fn from_config_and_turbo(cfg: &Flux2Config, turbo: bool) -> Self {
        if cfg.guidance_embeds {
            if turbo { Self::DevTurbo } else { Self::DevBase }
        } else if turbo {
            Self::KleinDistilled
        } else {
            Self::KleinBase
        }
    }

    #[inline]
    pub const fn default_steps(self) -> usize {
        match self {
            Self::DevBase => FLUX2_DEV_DEFAULT_STEPS,
            Self::DevTurbo => FLUX2_TURBO_DEFAULT_STEPS,
            Self::KleinBase => FLUX2_KLEIN_BASE_DEFAULT_STEPS,
            Self::KleinDistilled => FLUX2_KLEIN_DISTILLED_DEFAULT_STEPS,
        }
    }

    #[inline]
    pub const fn default_guidance(self) -> Option<f32> {
        match self {
            Self::DevBase => Some(FLUX2_DEV_DEFAULT_GUIDANCE),
            Self::DevTurbo => Some(FLUX2_TURBO_DEFAULT_GUIDANCE),
            Self::KleinBase => Some(FLUX2_KLEIN_BASE_DEFAULT_GUIDANCE),
            Self::KleinDistilled => None,
        }
    }
}

/// Resolved FLUX.2 sampling plan across all 4 regimes, including adjustment warnings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Flux2SamplingPlan {
    pub regime: Flux2Regime,
    pub steps: usize,
    pub guidance: Option<f32>,
    pub use_cfg: bool,
    pub use_embedded_guidance: bool,
    pub use_turbo_sigmas: bool,
    pub warnings: Vec<String>,
}

/// Resolve exact FLUX.2 sampling parameters across all 4 regimes.
pub fn resolve_sampling_plan(
    cfg: &Flux2Config,
    turbo: bool,
    steps_override: Option<usize>,
    guidance_override: Option<f32>,
) -> Flux2SamplingPlan {
    let regime = Flux2Regime::from_config_and_turbo(cfg, turbo);
    let mut warnings = Vec::new();

    let steps = match (regime, steps_override) {
        (Flux2Regime::DevTurbo, Some(s)) if s != FLUX2_TURBO_DEFAULT_STEPS => {
            warnings.push(format!(
                "steps={s} ignored for FLUX.2 [dev] Turbo: using fal's {FLUX2_TURBO_DEFAULT_STEPS}-step Turbo sigma schedule"
            ));
            FLUX2_TURBO_DEFAULT_STEPS
        }
        (_, Some(s)) => {
            let clamped = s.clamp(1, 100);
            if clamped != s {
                warnings.push(format!("steps clamped from {s} to {clamped} (valid range 1..=100)"));
            }
            clamped
        }
        (_, None) => regime.default_steps(),
    };

    let guidance = match regime {
        Flux2Regime::KleinDistilled => {
            if guidance_override.is_some() {
                warnings.push("ignored: FLUX.2 [klein] distilled takes no guidance".into());
            }
            None
        }
        Flux2Regime::DevBase | Flux2Regime::DevTurbo | Flux2Regime::KleinBase => {
            let raw = guidance_override.unwrap_or_else(|| regime.default_guidance().unwrap_or(4.0));
            let clamped = if raw.is_finite() {
                raw.clamp(1.0, 20.0)
            } else {
                regime.default_guidance().unwrap_or(4.0)
            };
            if (clamped - raw).abs() > f32::EPSILON || !raw.is_finite() {
                warnings.push(format!(
                    "guidance clamped from {raw} to {clamped} (valid range 1.0..=20.0)"
                ));
            }
            Some(clamped)
        }
    };

    let use_embedded_guidance = cfg.guidance_embeds && guidance.is_some();
    let use_cfg = !cfg.guidance_embeds && guidance.is_some_and(|g| g > 1.0);
    let use_turbo_sigmas = matches!(regime, Flux2Regime::DevTurbo);

    Flux2SamplingPlan {
        regime,
        steps,
        guidance,
        use_cfg,
        use_embedded_guidance,
        use_turbo_sigmas,
        warnings,
    }
}

/// Truncate a FLUX.2 timestep schedule for img2img / `upscale` start noising.
pub fn truncate_schedule_for_denoise(timesteps: &[f64], denoise: f64) -> Result<Vec<f64>> {
    strassen::diffusion::truncate_schedule_for_denoise(timesteps, denoise)
        .map_err(|e| Flux2Error::Config(e.to_string()))
}

/// Guard matching `packages/flux-2/flux_2/turbo.py::Flux2TurboLoRA.applied`:
/// fal's Turbo LoRA adapts FLUX.2 `[dev]` (`guidance_embeds == true`) only.
pub fn validate_turbo_lora_target(cfg: &Flux2Config) -> strassen::Result<()> {
    if !cfg.guidance_embeds {
        return Err(strassen::Error::Config(
            "the Turbo LoRA adapts FLUX.2 [dev] only".into(),
        ));
    }
    Ok(())
}

/// Load fal's FLUX.2 `[dev]` Turbo PEFT LoRA from a TensorFS [`Checkpoint`]'s `"transformer"`
/// or `"model"` component (`flux2.lora`).
pub fn load_flux2_turbo_lora_from_checkpoint(
    checkpoint: &Checkpoint,
    strength: f32,
) -> strassen::Result<LoraAdapter> {
    if !strength.is_finite() {
        return Err(strassen::Error::Weights(format!(
            "{FLUX2_TURBO_LORA_REPO}: non-finite strength {strength}"
        )));
    }
    let (comp_name, comp) = if let Ok(c) = checkpoint.component("transformer")
        && c.tensors.iter().any(|t| parse_lora_key(&t.key).is_some())
    {
        ("transformer", c)
    } else if let Ok(c) = checkpoint.component("model")
        && c.tensors.iter().any(|t| parse_lora_key(&t.key).is_some())
    {
        ("model", c)
    } else if let Ok(c) = checkpoint.component("transformer") {
        ("transformer", c)
    } else if let Ok(c) = checkpoint.component("model") {
        ("model", c)
    } else {
        return Err(strassen::Error::Weights(
            "Turbo LoRA missing 'transformer' or 'model' component".into(),
        ));
    };
    let cfg_json: serde_json::Value =
        serde_json::from_slice(&tensorfs::format::config_json(&comp.config))
            .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
    let config_alpha = cfg_json
        .get("lora_alpha")
        .and_then(serde_json::Value::as_f64)
        .map(|v| v as f32);

    struct Partial {
        down: Option<(Vec<usize>, Vec<f32>)>,
        up: Option<(Vec<usize>, Vec<f32>)>,
        alpha: Option<f32>,
    }

    let mut partials: BTreeMap<String, Partial> = BTreeMap::new();
    for t in &comp.tensors {
        let Some(parsed) = parse_lora_key(&t.key) else {
            continue;
        };
        let raw = checkpoint
            .read(comp_name, &t.key)
            .map_err(|e| strassen::Error::Weights(format!("read {}: {e}", t.key)))?;
        let vals = convert_bytes_to_f32(t.dtype.name(), &raw)
            .map_err(|e| strassen::Error::Weights(format!("decode {}: {e}", t.key)))?;
        let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        let entry = partials.entry(parsed.target_module).or_insert(Partial {
            down: None,
            up: None,
            alpha: None,
        });
        match parsed.role {
            LoraTensorRole::Down => entry.down = Some((shape, vals)),
            LoraTensorRole::Up => entry.up = Some((shape, vals)),
            LoraTensorRole::Alpha if vals.len() == 1 => entry.alpha = Some(vals[0]),
            _ => {}
        }
    }

    if partials.is_empty() {
        return Err(strassen::Error::Weights(format!(
            "{FLUX2_TURBO_LORA_REPO}: checkpoint '{comp_name}' component has no LoRA factors"
        )));
    }

    let mut layers = Vec::with_capacity(partials.len());
    for (target, p) in partials {
        let (down_shape, down) = p.down.ok_or_else(|| {
            strassen::Error::Weights(format!(
                "the Turbo LoRA's {target} has no stored lora_A factor"
            ))
        })?;
        let (up_shape, up) = p.up.ok_or_else(|| {
            strassen::Error::Weights(format!(
                "the Turbo LoRA's {target} has no stored lora_B factor"
            ))
        })?;
        if down_shape.len() != 2 || up_shape.len() != 2 || down_shape[0] != up_shape[1] {
            return Err(strassen::Error::Weights(format!(
                "the Turbo LoRA's {target} has invalid factor shapes down={down_shape:?} up={up_shape:?}"
            )));
        }
        let (rank, in_features) = (down_shape[0], down_shape[1]);
        let out_features = up_shape[0];
        let alpha = p.alpha.or(config_alpha).unwrap_or(rank as f32);
        layers.push(LoraLayerDelta::new(
            target,
            in_features,
            out_features,
            rank,
            alpha,
            down,
            up,
            None,
            LoraFormat::DiffusersLora,
        )?);
    }

    Ok(LoraAdapter::from_layers(
        FLUX2_TURBO_LORA_REPO,
        LoraFormat::DiffusersLora,
        strength,
        layers,
    ))
}

/// Eagerly bake all matching adapters in `loras` into a host BF16 FLUX.2 weight map
/// (`W_baked = W_base + sum_k (alpha_k / r_k) * s_k * (B_k @ A_k)`).
pub fn bake_flux2_lora_into_bf16_weights(
    cfg: &Flux2Config,
    loras: &LoraSet,
    weights: &BTreeMap<String, Vec<u8>>,
) -> strassen::Result<BTreeMap<String, Vec<u8>>> {
    if loras.is_empty() {
        return Ok(weights.clone());
    }
    let shapes: BTreeMap<String, Vec<u64>> = Flux2Model::new(cfg.clone())
        .expected_tensors()
        .into_iter()
        .map(|t| (t.key, t.shape))
        .collect();
    let mut baked = BTreeMap::new();
    for (key, raw) in weights {
        if let Some(shape) = shapes.get(key)
            && shape.len() == 2
        {
            let out_features = shape[0] as usize;
            let in_features = shape[1] as usize;
            let merged = loras.bake_bf16_weight(key, raw, out_features, in_features)?;
            baked.insert(key.clone(), merged);
        } else {
            baked.insert(key.clone(), raw.clone());
        }
    }
    Ok(baked)
}

/// Generate standard-normal `N(0, 1)` BF16 initial latent noise using [`strassen::noise::Noise`]
/// (`Noise::torch_cpu`, matching PyTorch CPU `MT19937` + ATen Box-Muller).
pub fn gaussian_latent_bf16(seed: u64, elems: usize) -> Vec<u8> {
    let mut noise = strassen::noise::Noise::torch_cpu(seed);
    let vals = noise.randn_f32(elems);
    f32_to_bf16_bytes(&vals)
}

// ============================================================================
// Flux2Model Topology & DitArchitecture (Derived from `strassen::author::Net`)
// ============================================================================

/// FLUX.2 DiT architecture descriptor (`Flux2Transformer2DModel`).
#[derive(Debug, Clone)]
pub struct Flux2Model {
    pub config: Flux2Config,
}

impl Flux2Model {
    pub fn new(config: Flux2Config) -> Self {
        Self { config }
    }

    pub fn dev() -> Self {
        Self::new(Flux2Config::dev())
    }

    pub fn klein_9b() -> Self {
        Self::new(Flux2Config::klein_9b())
    }

    pub fn klein_4b() -> Self {
        Self::new(Flux2Config::klein_4b())
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        Ok(Self::new(Flux2Config::from_component(component)?))
    }

    pub fn variant_name(&self) -> String {
        match self.config.variant {
            Flux2Variant::Dev => "flux-2-dev".into(),
            Flux2Variant::Klein9B => "flux-2-klein-9b".into(),
            Flux2Variant::Klein4B => "flux-2-klein-4b".into(),
            Flux2Variant::Custom => format!(
                "flux-2-custom-{}d-{}s-h{}",
                self.config.num_layers,
                self.config.num_single_layers,
                self.config.hidden_dim()
            ),
        }
    }

    pub fn component_name(&self) -> &'static str {
        "transformer"
    }

    /// Every expected tensor key and logical shape in the FLUX.2 transformer component,
    /// derived directly from ONE recording of [`crate::model::flux2_forward`].
    pub fn expected_tensors(&self) -> Vec<Flux2ExpectedTensor> {
        derive_manifest_from_author_forward(&self.config)
            .expect("valid Flux2Config author manifest")
            .0
            .into_iter()
            .map(|t| Flux2ExpectedTensor {
                key: t.key,
                shape: t.shape,
                quantizable: t.quantizable,
                optional: t.optional,
            })
            .collect()
    }

    /// Partition of all tensors into 1 pinned shared region + streamed per-block regions,
    /// derived directly from ONE recording of [`crate::model::flux2_forward`].
    pub fn block_groups(&self) -> Vec<Flux2BlockGroup> {
        derive_manifest_from_author_forward(&self.config)
            .expect("valid Flux2Config author manifest")
            .1
            .into_iter()
            .map(|g| Flux2BlockGroup {
                name: g.name,
                kind: match g.kind {
                    BlockGroupKind::PinnedShared => Flux2BlockGroupKind::PinnedShared,
                    BlockGroupKind::StreamedBlock => Flux2BlockGroupKind::StreamedBlock,
                },
                tensor_keys: g.tensor_keys,
            })
            .collect()
    }
}

impl DitArchitecture for Flux2Model {
    fn family(&self) -> &'static str {
        "flux2"
    }

    fn variant_name(&self) -> String {
        Flux2Model::variant_name(self)
    }

    fn component_name(&self) -> &'static str {
        Flux2Model::component_name(self)
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        derive_manifest_from_author_forward(&self.config)
            .expect("valid Flux2Config author manifest")
            .0
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        derive_manifest_from_author_forward(&self.config)
            .expect("valid Flux2Config author manifest")
            .1
    }
}
