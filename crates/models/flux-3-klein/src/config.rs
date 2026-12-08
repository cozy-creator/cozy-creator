//! FLUX.3 Image Klein configuration, `DitArchitecture`, manifest bijection helpers,
//! quantization policy, and sampling regime resolution (`flux-3-klein`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use strassen::graph::BlockGraphSpec;
use strassen::kernels::{BlockKernelOp, QuantLane};
use strassen::models::{BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor, ModelFamily};
use strassen::scheduler::{FLUX3_DEFAULT_ALPHA, FlowScheduleKind, Flux3AlphaSchedule, build_schedule};
use strassen::v1::weights::{WeightLoader, WeightManifest};
use tensorfs::format::Component;

use crate::model::Flux3Transformer2DModel;

/// Pixels per packed latent token (VAE 8× spatial downsample × 2×2 patchify).
pub const FLUX3_PATCH_PX: u32 = 16;
/// BFL FLUX.3 Klein constant alpha time shift (`packages/flux-3-klein/flux_3_klein/klein.py::ALPHA`).
pub const FLUX3_ALPHA: f64 = FLUX3_DEFAULT_ALPHA;
/// Image spatial RoPE half-step coordinate scale (`IMAGE_ROPE_SCALE = 0.5`).
pub const FLUX3_IMAGE_ROPE_SCALE: f32 = 0.5;
/// 4D RoPE base frequency (`theta = 10000.0`).
pub const FLUX3_ROPE_THETA: f64 = 10_000.0;
/// 4D RoPE per-axis rotary dimensions `(t, h, w, l)`.
pub const FLUX3_ROPE_AXES_DIMS: [usize; 4] = [32, 32, 32, 32];
/// Default LayerNorm / RMSNorm epsilon (`1e-6`).
pub const FLUX3_NORM_EPS: f32 = 1e-6;
/// Qwen3-VL conditioning hidden-state layer indices (`TEXT_LAYERS`, 8 layers × 2560 = 20480).
pub const FLUX3_TEXT_LAYERS: [usize; 8] = [4, 8, 12, 16, 20, 24, 28, 32];
/// Prompt token padding multiple (`PAD_MULTIPLE = 80`).
pub const FLUX3_PAD_MULTIPLE: usize = 80;
/// Maximum prompt token count (`MAX_TOKENS = 4096`).
pub const FLUX3_MAX_TEXT_TOKENS: usize = 4096;
/// Default and max denoising steps for Base (`generate`, CFG 4.0) and Distilled (`generate_turbo`, flow-map).
pub const FLUX3_BASE_DEFAULT_STEPS: usize = 50;
pub const FLUX3_BASE_MAX_STEPS: usize = 200;
pub const FLUX3_TURBO_DEFAULT_STEPS: usize = 16;
pub const FLUX3_TURBO_MAX_STEPS: usize = 100;
/// Default and max CFG scale for Base (`generate`).
pub const FLUX3_BASE_DEFAULT_GUIDANCE: f32 = 4.0;
pub const FLUX3_MAX_GUIDANCE: f32 = 20.0;
/// Default `upscale` start denoise level.
pub const FLUX3_UPSCALE_DEFAULT_DENOISE: f64 = 0.6;
/// Canvas / reference pixel limits matching `packages/flux-3-klein/flux_3_klein/klein.py`.
pub const FLUX3_MIN_SIDE: u32 = 64;
pub const FLUX3_MAX_SIDE: u32 = 4096;
pub const FLUX3_MATCH_MAX_PIXELS: u64 = 4 * 1024 * 1024;
pub const FLUX3_MULTI_REFERENCE_MAX_PIXELS: u64 = 1024 * 1024;
pub const FLUX3_MAX_REFERENCES: usize = 10;

/// Exact structural hyperparameters of `Flux3Transformer2DModel`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Flux3KleinConfig {
    /// Model hidden width (`3072`).
    pub dim: usize,
    /// Number of attention heads (`24`).
    pub num_heads: usize,
    /// Per-head dimension (`128`, `dim == num_heads * head_dim`).
    pub head_dim: usize,
    /// SwiGLU FFN expansion ratio (`3.0` -> `inner = 9216`, `linear_in` = `2 * inner = 18432`).
    pub mlp_ratio: f32,
    /// Packed image latent channels (`128`).
    pub in_channels: usize,
    /// Packed reference image latent channels (`128`).
    pub cond_in_channels: usize,
    /// Output velocity channels (`128`).
    pub out_channels: usize,
    /// Prompt conditioning width (`20480` = `8 * 2560` from Qwen3-VL layers 4..=32).
    pub joint_attention_dim: usize,
    /// Sinusoidal timestep projection channels (`256`).
    pub timestep_channels: usize,
    /// Per-mode early parallel blocks for each of `image`, `image_cond`, and `txt` (`5` each = 15).
    pub num_mode_blocks: usize,
    /// Joint parallel blocks over `[image, txt, image_cond]` (`28`).
    pub num_single_blocks: usize,
    /// Normalization epsilon (`1e-6`).
    pub eps: f32,
    /// 4D RoPE theta (`10000.0`).
    pub rope_theta: f64,
    /// 4D RoPE per-axis rotary dimensions `(t, h, w, l)` (`[32, 32, 32, 32]`).
    pub axes_dims_rope: [usize; 4],
    /// `true` for distilled flow-map checkpoints (359 tensors, has `target_timestep_embedder`);
    /// `false` for base CFG checkpoints (357 tensors, condition caching across steps).
    pub flow_map: bool,
}

impl Flux3KleinConfig {
    /// Canonical FLUX.3 Klein distilled flow-map configuration (359 tensors, 16-step `generate_turbo`).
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

    /// Canonical FLUX.3 Klein base CFG configuration (357 tensors, 50-step CFG 4.0 `generate`).
    pub fn base() -> Self {
        Self {
            flow_map: false,
            ..Self::distilled()
        }
    }

    /// SwiGLU inner width (`dim * mlp_ratio`, `9216` for canonical Klein).
    #[inline]
    pub fn ff_inner_dim(&self) -> usize {
        if !self.mlp_ratio.is_finite() || self.mlp_ratio <= 0.0 {
            return 0;
        }
        ((self.dim as f64) * f64::from(self.mlp_ratio)).round() as usize
    }

    /// Total uniform parallel blocks: `3 * num_mode_blocks + num_single_blocks` (`43` canonical).
    #[inline]
    pub fn total_blocks(&self) -> usize {
        3 * self.num_mode_blocks + self.num_single_blocks
    }

    /// Validate all structural invariants; rejects zero dims or invalid shapes with [`strassen::Error::Config`].
    pub fn validate(&self) -> strassen::Result<()> {
        if self.dim == 0 {
            return Err(strassen::Error::Config(
                "Flux3KleinConfig dim must be non-zero".into(),
            ));
        }
        if self.num_heads == 0 || self.head_dim == 0 {
            return Err(strassen::Error::Config(format!(
                "Flux3KleinConfig num_heads ({}) and head_dim ({}) must be non-zero",
                self.num_heads, self.head_dim
            )));
        }
        if self.num_heads.checked_mul(self.head_dim) != Some(self.dim) {
            return Err(strassen::Error::Config(format!(
                "Flux3KleinConfig dim ({}) != num_heads ({}) * head_dim ({})",
                self.dim, self.num_heads, self.head_dim
            )));
        }
        if !self.mlp_ratio.is_finite() || self.mlp_ratio <= 0.0 || self.ff_inner_dim() == 0 {
            return Err(strassen::Error::Config(format!(
                "Flux3KleinConfig mlp_ratio ({}) must be finite and positive",
                self.mlp_ratio
            )));
        }
        if self.in_channels == 0 || self.cond_in_channels == 0 || self.out_channels == 0 {
            return Err(strassen::Error::Config(format!(
                "Flux3KleinConfig channels must be non-zero (in={}, cond_in={}, out={})",
                self.in_channels, self.cond_in_channels, self.out_channels
            )));
        }
        if self.joint_attention_dim == 0 {
            return Err(strassen::Error::Config(
                "Flux3KleinConfig joint_attention_dim must be non-zero".into(),
            ));
        }
        if self.timestep_channels == 0 || !self.timestep_channels.is_multiple_of(2) {
            return Err(strassen::Error::Config(format!(
                "Flux3KleinConfig timestep_channels ({}) must be even and non-zero",
                self.timestep_channels
            )));
        }
        if self.num_mode_blocks == 0 || self.num_single_blocks == 0 {
            return Err(strassen::Error::Config(format!(
                "Flux3KleinConfig num_mode_blocks ({}) and num_single_blocks ({}) must be non-zero",
                self.num_mode_blocks, self.num_single_blocks
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(strassen::Error::Config(format!(
                "Flux3KleinConfig eps ({}) must be finite and positive",
                self.eps
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(strassen::Error::Config(format!(
                "Flux3KleinConfig rope_theta ({}) must be finite and positive",
                self.rope_theta
            )));
        }
        for (ax, &d) in self.axes_dims_rope.iter().enumerate() {
            if d == 0 || !d.is_multiple_of(2) {
                return Err(strassen::Error::Config(format!(
                    "Flux3KleinConfig axes_dims_rope[{ax}] ({d}) must be even and non-zero"
                )));
            }
        }
        let rope_sum: usize = self.axes_dims_rope.iter().sum();
        if rope_sum != self.head_dim {
            return Err(strassen::Error::Config(format!(
                "Flux3KleinConfig axes_dims_rope sum ({rope_sum}) != head_dim ({})",
                self.head_dim
            )));
        }
        Ok(())
    }

    fn matches_canonical_dims(&self) -> bool {
        let canon = Self::distilled();
        self.dim == canon.dim
            && self.num_heads == canon.num_heads
            && self.head_dim == canon.head_dim
            && (self.mlp_ratio - canon.mlp_ratio).abs() < 1e-5
            && self.in_channels == canon.in_channels
            && self.cond_in_channels == canon.cond_in_channels
            && self.out_channels == canon.out_channels
            && self.joint_attention_dim == canon.joint_attention_dim
            && self.timestep_channels == canon.timestep_channels
            && self.num_mode_blocks == canon.num_mode_blocks
            && self.num_single_blocks == canon.num_single_blocks
            && self.axes_dims_rope == canon.axes_dims_rope
    }

    /// Infer exact [`Flux3KleinConfig`] from a `tensorfs::format::Component` regardless of tensor order.
    pub fn from_component(component: &Component) -> strassen::Result<Self> {
        let mut cfg = Self::base();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let get_usize = |k: &str| json.get(k).and_then(serde_json::Value::as_u64).map(|v| v as usize);
        let get_f64 = |k: &str| json.get(k).and_then(serde_json::Value::as_f64);
        let get_bool = |k: &str| json.get(k).and_then(serde_json::Value::as_bool);

        let mut max_img_mode: Option<usize> = None;
        let mut max_cond_mode: Option<usize> = None;
        let mut max_txt_mode: Option<usize> = None;
        let mut max_single: Option<usize> = None;
        let mut has_target_timestep = false;
        let mut inferred_dim: Option<usize> = None;
        let mut inferred_head_dim: Option<usize> = None;
        let mut inferred_ff_inner: Option<usize> = None;

        for t in &component.tensors {
            if let Some(idx) = parse_block_index(&t.key, "mode_blocks.image.") {
                max_img_mode = Some(max_img_mode.map_or(idx, |m| m.max(idx)));
            } else if let Some(idx) = parse_block_index(&t.key, "mode_blocks.image_cond.") {
                max_cond_mode = Some(max_cond_mode.map_or(idx, |m| m.max(idx)));
            } else if let Some(idx) = parse_block_index(&t.key, "txt_mode_blocks.") {
                max_txt_mode = Some(max_txt_mode.map_or(idx, |m| m.max(idx)));
            } else if let Some(idx) = parse_block_index(&t.key, "single_transformer_blocks.") {
                max_single = Some(max_single.map_or(idx, |m| m.max(idx)));
            }

            if t.key.starts_with("target_timestep_embedder.") {
                has_target_timestep = true;
            }

            match (t.key.as_str(), t.shape.as_slice()) {
                ("x_embedders.image.weight", &[d, ic]) => {
                    inferred_dim = Some(d as usize);
                    cfg.in_channels = ic as usize;
                }
                ("x_embedders.image_cond.weight", &[d, cc]) => {
                    inferred_dim.get_or_insert(d as usize);
                    cfg.cond_in_channels = cc as usize;
                }
                ("proj_out.weight", &[oc, d]) => {
                    cfg.out_channels = oc as usize;
                    inferred_dim.get_or_insert(d as usize);
                }
                ("context_embedder.weight", &[d, jad]) => {
                    inferred_dim.get_or_insert(d as usize);
                    cfg.joint_attention_dim = jad as usize;
                }
                ("timestep_embedder.linear_1.weight", &[d, td]) => {
                    inferred_dim.get_or_insert(d as usize);
                    cfg.timestep_channels = td as usize;
                }
                ("mode_blocks.image.0.attn.norm_q.weight", &[hd])
                | ("single_transformer_blocks.0.attn.norm_q.weight", &[hd]) => {
                    inferred_head_dim = Some(hd as usize);
                }
                ("mode_blocks.image.0.ff.linear_out.weight", &[d, ff])
                | ("single_transformer_blocks.0.ff.linear_out.weight", &[d, ff]) => {
                    inferred_dim.get_or_insert(d as usize);
                    inferred_ff_inner = Some(ff as usize);
                }
                _ => {}
            }
        }

        if let Some(v) = get_usize("in_channels") {
            cfg.in_channels = v;
        }
        if let Some(v) = get_usize("cond_in_channels") {
            cfg.cond_in_channels = v;
        }
        if let Some(v) = get_usize("out_channels") {
            cfg.out_channels = v;
        }
        if let Some(v) = get_usize("joint_attention_dim") {
            cfg.joint_attention_dim = v;
        }
        if let Some(v) = get_usize("timestep_channels").or_else(|| get_usize("timestep_embed_dim")) {
            cfg.timestep_channels = v;
        }
        if let Some(v) = get_usize("attention_head_dim").or(inferred_head_dim) {
            cfg.head_dim = v;
        }
        if let Some(v) = get_usize("num_attention_heads").or_else(|| get_usize("num_heads")) {
            cfg.num_heads = v;
            cfg.dim = get_usize("dim")
                .or(inferred_dim)
                .unwrap_or_else(|| cfg.num_heads.saturating_mul(cfg.head_dim));
        } else if let Some(d) = get_usize("dim").or(inferred_dim) {
            if cfg.head_dim == 0 || !d.is_multiple_of(cfg.head_dim) {
                return Err(strassen::Error::Config(format!(
                    "Flux3Transformer2DModel dim ({d}) is not divisible by head_dim ({})",
                    cfg.head_dim
                )));
            }
            cfg.dim = d;
            cfg.num_heads = d / cfg.head_dim;
        }

        if let Some(v) = get_f64("mlp_ratio") {
            cfg.mlp_ratio = v as f32;
        } else if let Some(ff) = inferred_ff_inner {
            if cfg.dim == 0 {
                return Err(strassen::Error::Config(
                    "Flux3Transformer2DModel inferred dim is zero".into(),
                ));
            }
            cfg.mlp_ratio = (ff as f64 / cfg.dim as f64) as f32;
        }

        if let Some(v) = get_usize("num_mode_blocks").or_else(|| get_usize("num_layers")) {
            cfg.num_mode_blocks = v;
        } else if let Some(m) = max_img_mode.or(max_cond_mode).or(max_txt_mode) {
            cfg.num_mode_blocks = m + 1;
        }

        if let Some(v) = get_usize("num_single_blocks").or_else(|| get_usize("num_single_layers")) {
            cfg.num_single_blocks = v;
        } else if let Some(m) = max_single {
            cfg.num_single_blocks = m + 1;
        }

        if let Some(v) = get_f64("eps") {
            cfg.eps = v as f32;
        }
        if let Some(v) = get_f64("rope_theta") {
            cfg.rope_theta = v;
        }
        if let Some(arr) = json.get("axes_dims_rope").and_then(serde_json::Value::as_array) {
            if arr.len() != 4 {
                return Err(strassen::Error::Config(format!(
                    "Flux3KleinConfig axes_dims_rope must have 4 entries, got {}",
                    arr.len()
                )));
            }
            let mut axes = [0usize; 4];
            for (i, item) in arr.iter().enumerate() {
                axes[i] = item.as_u64().ok_or_else(|| {
                    strassen::Error::Config(format!(
                        "Flux3KleinConfig axes_dims_rope[{i}] must be an integer"
                    ))
                })? as usize;
            }
            cfg.axes_dims_rope = axes;
        } else if cfg.head_dim != FLUX3_ROPE_AXES_DIMS.iter().sum::<usize>() {
            let per = (cfg.head_dim / 4) & !1;
            let rem = cfg.head_dim.saturating_sub(per * 3);
            cfg.axes_dims_rope = [per, per, per, rem];
        }

        cfg.flow_map = get_bool("flow_map").unwrap_or(has_target_timestep);

        if max_img_mode.is_some()
            && max_cond_mode.is_some()
            && max_txt_mode.is_some()
            && (max_img_mode != max_cond_mode || max_img_mode != max_txt_mode)
        {
            return Err(strassen::Error::Config(format!(
                "inconsistent FLUX.3 mode block counts: image={:?}, image_cond={:?}, txt={:?}",
                max_img_mode, max_cond_mode, max_txt_mode
            )));
        }

        cfg.validate()?;
        Ok(cfg)
    }
}

fn parse_block_index(key: &str, prefix: &str) -> Option<usize> {
    key.strip_prefix(prefix)?
        .split_once('.')?
        .0
        .parse::<usize>()
        .ok()
}

/// Quick structural heuristic identifying a FLUX.3 Klein transformer component.
pub fn looks_like_flux3_klein_component(component: &Component) -> bool {
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    has("mode_blocks.image.0.attn.to_q.weight")
        && has("mode_blocks.image_cond.0.attn.to_q.weight")
        && has("txt_mode_blocks.0.attn.to_q.weight")
        && has("early_stream_modulations.image.linear.weight")
        && has("single_stream_modulations.image.linear.weight")
        && has("single_transformer_blocks.0.attn.to_q.weight")
}

/// Exact FLUX.3 Klein quantization policy matching `packages/flux-3-klein/flux_3_klein/quantize.py`:
/// - `x_embedders.*`, `timestep_embedder.*`, `target_timestep_embedder.*`, `proj_out`, and
///   Q/K RMSNorm weights always stay BF16.
/// - `INT8` (`int8.convrot`): all 43 block linears + 6 modulation heads + `context_embedder` + `norm_out`.
/// - 4-bit lanes (`nvfp4`, `svdq-nvfp4`, `w4a8.convrot`): the 43 DiT blocks take the 4-bit lane;
///   the 6 modulation heads, `context_embedder`, and `norm_out` stay `int8.convrot`.
pub fn flux3_klein_tensor_lane(checkpoint_lane: QuantLane, key: &str) -> QuantLane {
    if matches!(checkpoint_lane, QuantLane::Bf16 | QuantLane::Fp16) {
        return checkpoint_lane;
    }

    let is_block_linear = (key.starts_with("mode_blocks.")
        || key.starts_with("txt_mode_blocks.")
        || key.starts_with("single_transformer_blocks."))
        && !key.contains(".norm_");
    if is_block_linear {
        return checkpoint_lane;
    }

    let is_shared_int8 = key.starts_with("early_stream_modulations.")
        || key.starts_with("single_stream_modulations.")
        || key == "context_embedder.weight"
        || key == "norm_out.linear.weight";
    if is_shared_int8 {
        return match checkpoint_lane {
            QuantLane::Nvfp4 | QuantLane::SvdqNvfp4 | QuantLane::W4A8ConvRot => {
                QuantLane::Int8ConvRot
            }
            other => other,
        };
    }

    QuantLane::Bf16
}

/// FLUX.3 Klein sampling regime (`Base` CFG vs `Distilled` flow-map).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Flux3KleinRegime {
    /// Klein Base (`flow_map = false`): 50 steps, CFG 4.0, condition caching across steps.
    Base,
    /// Klein Distilled (`flow_map = true`): 16 steps, flow-map `target_timestep_embedder`, no CFG.
    Distilled,
}

impl Flux3KleinRegime {
    #[inline]
    pub const fn from_config(cfg: &Flux3KleinConfig) -> Self {
        if cfg.flow_map {
            Self::Distilled
        } else {
            Self::Base
        }
    }

    #[inline]
    pub const fn default_steps(self) -> usize {
        match self {
            Self::Base => FLUX3_BASE_DEFAULT_STEPS,
            Self::Distilled => FLUX3_TURBO_DEFAULT_STEPS,
        }
    }

    #[inline]
    pub const fn max_steps(self) -> usize {
        match self {
            Self::Base => FLUX3_BASE_MAX_STEPS,
            Self::Distilled => FLUX3_TURBO_MAX_STEPS,
        }
    }

    #[inline]
    pub const fn default_guidance(self) -> Option<f32> {
        match self {
            Self::Base => Some(FLUX3_BASE_DEFAULT_GUIDANCE),
            Self::Distilled => None,
        }
    }
}

/// FLUX.3 Klein high-level endpoints (`generate`, `generate_turbo`, `image`, `upscale`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Flux3KleinEndpoint {
    Generate,
    GenerateTurbo,
    Image,
    Upscale,
}

/// Resolved FLUX.3 Klein sampling plan.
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

/// Resolve FLUX.3 Klein sampling parameters matching `packages/flux-3-klein/flux_3_klein/__init__.py`.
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
                warnings.push(format!(
                    "steps clamped from {s} to {clamped} (valid range 1..={})",
                    regime.max_steps()
                ));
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
            let clamped = if raw.is_finite() {
                raw.clamp(1.0, FLUX3_MAX_GUIDANCE)
            } else {
                FLUX3_BASE_DEFAULT_GUIDANCE
            };
            if (clamped - raw).abs() > f32::EPSILON || !raw.is_finite() {
                warnings.push(format!(
                    "guidance clamped from {raw} to {clamped} (valid range 1.0..={FLUX3_MAX_GUIDANCE})"
                ));
            }
            Some(clamped)
        }
    };

    let use_cfg = matches!(regime, Flux3KleinRegime::Base) && guidance.is_some_and(|g| g > 1.0);
    Flux3KleinSamplingPlan {
        regime,
        steps,
        guidance,
        use_cfg,
        use_condition_cache: !cfg.flow_map,
        use_flow_map: cfg.flow_map,
        warnings,
    }
}

/// Truncate a FLUX.3 alpha schedule for `image` / `upscale` start noising (`0 < denoise <= 1`).
pub fn truncate_schedule_for_denoise(timesteps: &[f64], denoise: f64) -> strassen::Result<Vec<f64>> {
    if !denoise.is_finite() || denoise <= 0.0 || denoise > 1.0 {
        return Err(strassen::Error::Config(format!(
            "denoise must be finite and in (0, 1], got {denoise}"
        )));
    }
    if timesteps.len() < 2 {
        return Err(strassen::Error::Config(format!(
            "timestep schedule must contain at least 2 entries, got {}",
            timesteps.len()
        )));
    }
    if denoise >= 1.0 {
        return Ok(timesteps.to_vec());
    }
    let mut truncated = Vec::with_capacity(timesteps.len());
    truncated.push(denoise);
    truncated.extend(timesteps.iter().copied().filter(|&t| t < denoise));
    if truncated.len() < 2 {
        truncated.push(0.0);
    }
    Ok(truncated)
}

/// Exact manifest bijection verification helper against a canonical key/shape map
/// (e.g. `crates/tensorfs/families/flux-3-klein.json`).
pub fn verify_manifest_bijection(
    model: &Flux3KleinModel,
    canonical: &BTreeMap<String, Vec<u64>>,
) -> strassen::Result<()> {
    let expected = model.expected_tensors();
    let rust_map: BTreeMap<String, Vec<u64>> = expected
        .into_iter()
        .map(|t| (t.key, t.shape))
        .collect();

    let missing: Vec<&String> = canonical
        .keys()
        .filter(|k| !rust_map.contains_key(*k))
        .collect();
    let extra: Vec<&String> = rust_map
        .keys()
        .filter(|k| !canonical.contains_key(*k))
        .collect();
    let mismatched: Vec<String> = rust_map
        .iter()
        .filter_map(|(k, s)| {
            canonical
                .get(k)
                .filter(|cs| *cs != s)
                .map(|cs| format!("{k}: rust={s:?} != canonical={cs:?}"))
        })
        .collect();

    if !missing.is_empty() || !extra.is_empty() || !mismatched.is_empty() {
        return Err(strassen::Error::Config(format!(
            "FLUX.3 Klein manifest bijection failed: missing={} ({missing:?}), extra={} ({extra:?}), mismatched={} ({mismatched:?})",
            missing.len(),
            extra.len(),
            mismatched.len(),
        )));
    }
    Ok(())
}

/// Parse `crates/tensorfs/families/flux-3-klein.json` transformer keys into a `(key -> shape)` map,
/// optionally omitting `optional` keys (`target_timestep_embedder.*`) when `flow_map == false`.
pub fn parse_family_manifest_json(
    family_json_str: &str,
    flow_map: bool,
) -> strassen::Result<BTreeMap<String, Vec<u64>>> {
    let doc: serde_json::Value = serde_json::from_str(family_json_str)?;
    let tf = &doc["components"]["transformer"];
    let keys_arr = tf["keys"].as_array().ok_or_else(|| {
        strassen::Error::Config("family JSON missing components.transformer.keys array".into())
    })?;
    let optional: Vec<&str> = tf["optional"]
        .as_array()
        .map(|arr| arr.iter().filter_map(serde_json::Value::as_str).collect())
        .unwrap_or_default();

    let mut out = BTreeMap::new();
    for entry in keys_arr {
        let pair = entry.as_array().ok_or_else(|| {
            strassen::Error::Config("family JSON tensor entry must be [key, shape]".into())
        })?;
        if pair.len() != 2 {
            return Err(strassen::Error::Config(
                "family JSON tensor entry must have length 2".into(),
            ));
        }
        let key = pair[0]
            .as_str()
            .ok_or_else(|| strassen::Error::Config("family JSON tensor key must be a string".into()))?
            .to_owned();
        if !flow_map && optional.contains(&key.as_str()) {
            continue;
        }
        let shape = pair[1]
            .as_array()
            .ok_or_else(|| strassen::Error::Config(format!("shape for {key} must be an array")))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .ok_or_else(|| strassen::Error::Config(format!("non-u64 dim in {key}")))
            })
            .collect::<strassen::Result<Vec<u64>>>()?;
        out.insert(key, shape);
    }
    Ok(out)
}

/// FLUX.3 Klein DiT architecture descriptor (`Flux3Transformer2DModel`), implementing
/// [`strassen::models::DitArchitecture`] with single-source-of-truth manifest generation
/// driven directly by [`Flux3Transformer2DModel::load`].
#[derive(Debug, Clone)]
pub struct Flux3KleinModel {
    pub config: Flux3KleinConfig,
}

impl Flux3KleinModel {
    pub fn new(config: Flux3KleinConfig) -> strassen::Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn distilled() -> Self {
        Self {
            config: Flux3KleinConfig::distilled(),
        }
    }

    pub fn base() -> Self {
        Self {
            config: Flux3KleinConfig::base(),
        }
    }

    pub fn from_component(component: &Component) -> strassen::Result<Self> {
        Self::new(Flux3KleinConfig::from_component(component)?)
    }

    /// Single-source-of-truth manifest derived directly from [`Flux3Transformer2DModel::load`].
    pub fn weight_manifest(&self) -> WeightManifest {
        let loader = WeightLoader::manifest();
        Flux3Transformer2DModel::load(self.config.clone(), &loader)
            .expect("validated Flux3KleinConfig manifest dry-run")
            .manifest
    }

    /// Expected tensor declarations (`359` for `flow_map=true`, `357` for `flow_map=false`).
    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.weight_manifest().to_expected_tensors()
    }

    /// Partition of all tensors into 1 pinned shared group + 43 streamed uniform parallel blocks.
    pub fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.weight_manifest().to_block_group_specs()
    }

    pub fn variant_name(&self) -> String {
        if self.config.matches_canonical_dims() {
            if self.config.flow_map {
                "flux-3-klein-distilled".into()
            } else {
                "flux-3-klein-base".into()
            }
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

    pub fn component_name(&self) -> &'static str {
        "transformer"
    }

    pub fn class_names(&self) -> &'static [&'static str] {
        &["Flux3Transformer2DModel"]
    }

    pub fn estimate_activation_bytes(&self, batch: u32, total_seq_tokens: usize) -> u64 {
        let token_elems = u64::from(batch.max(1)) * (total_seq_tokens as u64);
        let d = self.config.dim as u64;
        let ff = self.config.ff_inner_dim() as u64;
        // Bounded parallel block scratch: normed + QKV/attn or 2*ff SwiGLU (never both live at once).
        let peak_per_tok = (4 * d).max(2 * d + 2 * ff);
        token_elems * peak_per_tok * 2 + 64 * 1024 * 1024
    }

    /// Ordered kernel capture plan for streamed block `block_index` (`0..43`).
    pub fn block_graph_spec_for_seq(
        &self,
        block_index: usize,
        seq_len: usize,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let n_mode = self.config.num_mode_blocks;
        let (prefix, est_ms) = if block_index < n_mode {
            (format!("mode_blocks.image.{block_index}"), 3.5)
        } else if block_index < 2 * n_mode {
            (format!("mode_blocks.image_cond.{}", block_index - n_mode), 3.0)
        } else if block_index < 3 * n_mode {
            (format!("txt_mode_blocks.{}", block_index - 2 * n_mode), 2.5)
        } else {
            (
                format!("single_transformer_blocks.{}", block_index - 3 * n_mode),
                4.5,
            )
        };

        let d = self.config.dim;
        let ff = self.config.ff_inner_dim();
        let heads = self.config.num_heads;
        let head_dim = self.config.head_dim;
        let fused_quant = !matches!(lane, QuantLane::Bf16 | QuantLane::Fp16);

        let lin = |label: &str, key: String, i: usize, o: usize| BlockKernelOp::Linear {
            label: label.into(),
            lane: flux3_klein_tensor_lane(lane, &key),
            weight_key: key,
            in_features: i,
            out_features: o,
        };

        BlockGraphSpec {
            block_index,
            name: prefix.clone(),
            region_bytes: 0,
            estimated_ms: est_ms,
            ops: vec![
                BlockKernelOp::ModulatedNorm {
                    label: "adaln_layernorm".into(),
                    hidden_dim: d,
                    fused_with_quant: fused_quant,
                },
                lin("to_q", format!("{prefix}.attn.to_q.weight"), d, d),
                lin("to_k", format!("{prefix}.attn.to_k.weight"), d, d),
                lin("to_v", format!("{prefix}.attn.to_v.weight"), d, d),
                BlockKernelOp::QkRmsNormRope {
                    label: "qk_rmsnorm_rope_4d_fp32".into(),
                    heads,
                    head_dim,
                    interleaved: true,
                },
                BlockKernelOp::Attention {
                    label: "sdpa".into(),
                    heads,
                    head_dim,
                    seq_len,
                },
                lin("to_out", format!("{prefix}.attn.to_out.0.weight"), d, d),
                lin("ff_in", format!("{prefix}.ff.linear_in.weight"), d, 2 * ff),
                BlockKernelOp::GatedMlpResidual {
                    label: "parallel_swiglu_residual".into(),
                    hidden_dim: d,
                    ff_dim: ff,
                },
                lin("ff_out", format!("{prefix}.ff.linear_out.weight"), ff, d),
            ],
        }
    }
}

impl DitArchitecture for Flux3KleinModel {
    fn family(&self) -> ModelFamily {
        ModelFamily::Flux3Klein
    }

    fn variant_name(&self) -> String {
        Flux3KleinModel::variant_name(self)
    }

    fn component_name(&self) -> &'static str {
        Flux3KleinModel::component_name(self)
    }

    fn class_names(&self) -> &'static [&'static str] {
        Flux3KleinModel::class_names(self)
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        Flux3KleinModel::expected_tensors(self)
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        Flux3KleinModel::block_groups(self)
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        Flux3KleinModel::estimate_activation_bytes(
            self,
            geom.batch,
            geom.total_sequence_tokens(FLUX3_PATCH_PX),
        )
    }

    fn default_schedule(&self, _geom: &DenoiseGeometry, steps: usize, _turbo: bool) -> Vec<f64> {
        let _ = Flux3AlphaSchedule::default();
        build_schedule(
            FlowScheduleKind::Flux3Alpha { alpha: FLUX3_ALPHA },
            steps,
        )
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let n_mode = self.config.num_mode_blocks;
        let seq_len = if block_index < n_mode {
            geom.latent_tokens(FLUX3_PATCH_PX)
        } else if block_index < 2 * n_mode {
            (geom.reference_tokens as usize).max(1)
        } else if block_index < 3 * n_mode {
            geom.text_tokens as usize
        } else {
            geom.total_sequence_tokens(FLUX3_PATCH_PX)
        };
        self.block_graph_spec_for_seq(block_index, seq_len, lane)
    }
}
