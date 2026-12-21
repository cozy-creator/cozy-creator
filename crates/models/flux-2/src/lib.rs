//! FLUX.2 flagship DiT topology (`Flux2Transformer2DModel` — `[dev]`, `[klein] 9B`,
//! and `[klein] 4B`) built cleanly on `strassen::v1` (`#![forbid(unsafe_code)]`).
//!
//! Single source of truth: [`Flux2Transformer::load`] drives both live execution
//! (CPU & CUDA with automatic VMM streaming and per-block `StepGraph` capture/replay)
//! and offline checkpoint manifests ([`Flux2Model::expected_tensors`] / [`Flux2Model::block_groups`]).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod embed;
pub mod plugin;
pub mod reference;

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen_components::fixture::{convert_bytes_to_f32, f32_to_bf16_bytes};
#[cfg(test)]
use strassen_components::fixture::DeterministicNormalRng;
pub use strassen_components::fixture::{noise_start_latent_bf16, noise_start_latent_f32_to_bf16};
pub use strassen_components::rope::{
    flux2_grid_positions as grid_position_ids, flux2_text_positions as text_position_ids,
};
pub use strassen_components::vae::autoencoder_kl::{
    DecodedFlux2Image, EncodedReferences, Flux2Vae,
};
use strassen_model::SlotPool;
use tensorfs::format::Component;
use tensorfs::store::Checkpoint;

use strassen::ctx::StepCtx;
use strassen::graph::BlockGraphSpec;
use strassen::kernels::{BlockKernelOp, QuantLane};
use strassen::models::{
    BlockGroupKind, BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor,
};
use strassen::nn::{
    self, AttnSpec, Attention, GateMode, LayerNorm, Linear, LinearPrologue, RMSNorm, RopeTable,
};
use strassen::adapter::{
    LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet, LoraTensorRole, parse_lora_key,
};
use strassen::graph::{StepGraph, geometry_hash};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightManifest};

pub use crate::plugin::{
    Flux2GenerateInputs, Flux2GenerateTurboInputs, Flux2Plugin, Flux2Session,
    default_flux2_guidance, flux2_text_encode_request, resolve_flux2_effective_sampling,
    resolve_flux2_guidance_for_variant,
};
pub use crate::reference::{
    MAX_PIXELS, MAX_REFERENCE_ASPECT, MAX_REFERENCES, MAX_SIDE, MIN_PIXELS, MIN_SIDE,
    MULTI_REFERENCE_PIXELS, ReferencePrepPlan, SINGLE_REFERENCE_PIXELS, UPSCALE_PROMPT,
    center_crop_rgb, fit_canvas_size, plan_reference_prep, prepare_reference_rgb,
    prepare_reference_size, resize_rgb_lanczos, validate_canvas_size,
};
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

const NORM_EPS: f32 = 1e-6;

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

/// Whether a weight group stays permanently resident or streams per-block via VMM.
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

/// Per-block kernel capture plan produced by [`Flux2Model::block_kernel_plan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Flux2BlockPlan {
    pub block_index: usize,
    pub name: String,
    pub estimated_ms: f64,
    pub ops: Vec<BlockKernelOp>,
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
///
/// Keyed by the checkpoint's declared [`Flux2Variant`] (derived from its tensor/config shape,
/// never a loose name substring):
/// - `black-forest-labs/FLUX.2-klein-9B` & `4B`: step- and guidance-distilled to **4 steps** at
///   guidance `1.0` (no Turbo LoRA; `turbo: false` is ignored with one warning).
/// - `black-forest-labs/FLUX.2-dev` + `fal/flux-2-dev-turbo@0.2.0`: **8 steps** at guidance `2.5`
///   with fal's Turbo LoRA (default whenever `turbo_lora` is available).
/// - `black-forest-labs/FLUX.2-dev` (without Turbo LoRA or `turbo: false`): **28 steps** at
///   guidance `4.0` (authors' card stated trade-off; never 50).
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
///
/// Klein 9B/4B always resolve to their distilled 4-step / guidance 1.0 recipe regardless of
/// `turbo`. FLUX.2 `[dev]` defaults to Turbo (8 steps, guidance 2.5) when `turbo == true`, else
/// 28 steps at guidance 4.0.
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
    let has = |k: &str| {
        strassen::weights::resolve_component_tensor(component, k).is_some()
    };
    has("double_stream_modulation_img.linear.weight")
        && has("single_stream_modulation.linear.weight")
        && has("single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight")
}

/// Exact FLUX.2 quantization policy: embedders/modulations/norms stay BF16; NVFP4 keeps
/// double-block text attention (`add_*_proj`, `to_add_out`) in `int8.convrot`.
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

/// Reference image time coordinate (`10 * (1 + index)`).
#[inline]
pub fn reference_time_index(reference_idx: u32) -> u32 {
    FLUX2_REFERENCE_TIME_STEP * (1 + reference_idx)
}

// ============================================================================
// Strassen v1 declarative FLUX.2 modules (single source of truth!)
// ============================================================================

/// Pinned shared embedders, modulation heads, and final projection.
#[derive(Debug)]
pub struct Flux2Embedders {
    pub context_embedder: Linear,
    pub mod_img: Linear,
    pub mod_txt: Linear,
    pub mod_single: Linear,
    pub timestep_1: Linear,
    pub timestep_2: Linear,
    pub x_embedder: Linear,
    pub norm_out: Linear,
    pub proj_out: Linear,
    pub guidance: Option<(Linear, Linear)>,
}

impl Flux2Embedders {
    pub fn load(cfg: &Flux2Config, w: &WeightLoader) -> strassen::Result<Self> {
        let d = cfg.hidden_dim() as usize;
        let td = cfg.timestep_embed_dim as usize;
        let tg = w.pp("time_guidance_embed");
        let ts = tg.pp("timestep_embedder");
        let guidance = if cfg.guidance_embeds {
            let g = tg.pp("guidance_embedder");
            Some((g.linear_no_quant("linear_1", td, d)?, g.linear_no_quant("linear_2", d, d)?))
        } else {
            None
        };
        Ok(Self {
            context_embedder: w.linear("context_embedder", cfg.joint_attention_dim as usize, d)?,
            mod_img: w.pp("double_stream_modulation_img").linear("linear", d, 6 * d)?,
            mod_txt: w.pp("double_stream_modulation_txt").linear("linear", d, 6 * d)?,
            mod_single: w.pp("single_stream_modulation").linear("linear", d, 3 * d)?,
            timestep_1: ts.linear_no_quant("linear_1", td, d)?,
            timestep_2: ts.linear_no_quant("linear_2", d, d)?,
            x_embedder: w.linear_no_quant("x_embedder", cfg.in_channels as usize, d)?,
            norm_out: w.pp("norm_out").linear("linear", d, 2 * d)?,
            proj_out: w.linear_no_quant("proj_out", d, cfg.out_channels as usize)?,
            guidance,
        })
    }
}

/// FLUX.2 double-stream MMDiT block (`transformer_blocks.{i}`).
#[derive(Debug)]
pub struct Flux2DoubleBlock {
    pub add_k: Linear,
    pub add_q: Linear,
    pub add_v: Linear,
    pub norm_added_k: RMSNorm,
    pub norm_added_q: RMSNorm,
    pub norm_k: RMSNorm,
    pub norm_q: RMSNorm,
    pub to_add_out: Linear,
    pub to_k: Linear,
    pub to_out: Linear,
    pub to_q: Linear,
    pub to_v: Linear,
    pub ff_in: Linear,
    pub ff_out: Linear,
    pub ff_ctx_in: Linear,
    pub ff_ctx_out: Linear,
    pub attn: Attention,
    pub hidden_dim: usize,
}

impl Flux2DoubleBlock {
    pub fn load(cfg: &Flux2Config, w: &WeightLoader) -> strassen::Result<Self> {
        let d = cfg.hidden_dim() as usize;
        let hd = cfg.attention_head_dim as usize;
        let ff = cfg.ff_inner_dim() as usize;
        let a = w.pp("attn");
        let f = w.pp("ff");
        let fc = w.pp("ff_context");
        Ok(Self {
            add_k: a.linear("add_k_proj", d, d)?,
            add_q: a.linear("add_q_proj", d, d)?,
            add_v: a.linear("add_v_proj", d, d)?,
            norm_added_k: a.rms_norm("norm_added_k", hd, NORM_EPS)?,
            norm_added_q: a.rms_norm("norm_added_q", hd, NORM_EPS)?,
            norm_k: a.rms_norm("norm_k", hd, NORM_EPS)?,
            norm_q: a.rms_norm("norm_q", hd, NORM_EPS)?,
            to_add_out: a.linear("to_add_out", d, d)?,
            to_k: a.linear("to_k", d, d)?,
            to_out: a.pp("to_out").linear("0", d, d)?,
            to_q: a.linear("to_q", d, d)?,
            to_v: a.linear("to_v", d, d)?,
            ff_in: f.linear("linear_in", d, 2 * ff)?,
            ff_out: f.linear("linear_out", ff, d)?,
            ff_ctx_in: fc.linear("linear_in", d, 2 * ff)?,
            ff_ctx_out: fc.linear("linear_out", ff, d)?,
            attn: Attention::new(cfg.num_attention_heads as usize, hd),
            hidden_dim: d,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ctx: &StepCtx,
        joint_hidden: &mut Tensor,
        mod_img: &Tensor,
        mod_txt: &Tensor,
        rope_txt: &RopeTable,
        rope_img: &RopeTable,
        txt_tokens: usize,
        img_tokens: usize,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        let d = self.hidden_dim;
        let s_total = txt_tokens + img_tokens;
        let (h, hd) = (self.attn.heads, self.attn.head_dim);
        let ln = LayerNorm::no_affine(d, NORM_EPS);

        let im = mod_img.chunk(6, 1)?;
        let tm = mod_txt.chunk(6, 1)?;
        let mut txt = joint_hidden.narrow(0, 0, txt_tokens)?;
        let mut img = joint_hidden.narrow(0, txt_tokens, img_tokens)?;

        ctx.scope(|s| {
            let q_j = s.alloc([s_total, d], joint_hidden.dtype())?;
            let k_j = s.alloc([s_total, d], joint_hidden.dtype())?;
            let v_j = s.alloc([s_total, d], joint_hidden.dtype())?;

            // Image QKV + fused QK-RMSNorm + 4D RoPE
            s.scope(|in_s| {
                let x = ln.forward_adaln(in_s, &img, &im[0], &im[1])?;
                let mut iq = q_j.narrow(0, txt_tokens, img_tokens)?;
                let mut ik = k_j.narrow(0, txt_tokens, img_tokens)?;
                let mut iv = v_j.narrow(0, txt_tokens, img_tokens)?;
                self.to_q.forward_into(in_s, &x, &mut iq)?;
                self.to_k.forward_into(in_s, &x, &mut ik)?;
                self.to_v.forward_into(in_s, &x, &mut iv)?;
                let mut iq4 = iq.view([1, img_tokens, h, hd])?;
                let mut ik4 = ik.view([1, img_tokens, h, hd])?;
                rope_img.apply_qk_in_place(in_s, &mut iq4, &mut ik4, Some(&self.norm_q), Some(&self.norm_k))
            })?;

            // Text QKV + fused QK-RMSNorm + 4D RoPE
            s.scope(|in_s| {
                let x = ln.forward_adaln(in_s, &txt, &tm[0], &tm[1])?;
                let mut tq = q_j.narrow(0, 0, txt_tokens)?;
                let mut tk = k_j.narrow(0, 0, txt_tokens)?;
                let mut tv = v_j.narrow(0, 0, txt_tokens)?;
                self.add_q.forward_into(in_s, &x, &mut tq)?;
                self.add_k.forward_into(in_s, &x, &mut tk)?;
                self.add_v.forward_into(in_s, &x, &mut tv)?;
                let mut tq4 = tq.view([1, txt_tokens, h, hd])?;
                let mut tk4 = tk.view([1, txt_tokens, h, hd])?;
                rope_txt.apply_qk_in_place(
                    in_s,
                    &mut tq4,
                    &mut tk4,
                    Some(&self.norm_added_q),
                    Some(&self.norm_added_k),
                )
            })?;

            // Joint attention -> image/text out projections + gated residuals
            let attn_out = self
                .attn
                .forward(
                    s,
                    &q_j.view([1, s_total, h, hd])?,
                    &k_j.view([1, s_total, h, hd])?,
                    &v_j.view([1, s_total, h, hd])?,
                    AttnSpec::new()
                        .with_layer(layer_idx)
                        .with_step(step_idx)
                        .with_total_steps(total_steps),
                )?
                .view([s_total, d])?;

            s.scope(|in_s| {
                self.to_out.forward_residual_gate_into(
                    in_s,
                    &attn_out.narrow(0, txt_tokens, img_tokens)?,
                    Some(&im[2]),
                    GateMode::Linear,
                    &mut img,
                )?;
                self.to_add_out.forward_residual_gate_into(
                    in_s,
                    &attn_out.narrow(0, 0, txt_tokens)?,
                    Some(&tm[2]),
                    GateMode::Linear,
                    &mut txt,
                )
            })
        })?;

        // Image & text SwiGLU MLPs (Flux2SwiGLU: gate_first = true)
        ctx.scope(|s| {
            let h_img = self.ff_in.forward_with_prologue(
                s,
                &img,
                LinearPrologue::AdaLnLayerNorm {
                    shift: &im[3],
                    scale: &im[4],
                    eps: NORM_EPS,
                },
            )?;
            self.ff_out.forward_with_prologue_residual_gate_into(
                s,
                &h_img,
                LinearPrologue::SwiGlu { gate_first: true },
                Some(&im[5]),
                GateMode::Linear,
                &mut img,
            )
        })?;
        ctx.scope(|s| {
            let h_txt = self.ff_ctx_in.forward_with_prologue(
                s,
                &txt,
                LinearPrologue::AdaLnLayerNorm {
                    shift: &tm[3],
                    scale: &tm[4],
                    eps: NORM_EPS,
                },
            )?;
            self.ff_ctx_out.forward_with_prologue_residual_gate_into(
                s,
                &h_txt,
                LinearPrologue::SwiGlu { gate_first: true },
                Some(&tm[5]),
                GateMode::Linear,
                &mut txt,
            )
        })
    }
}

/// FLUX.2 single-stream fused QKV+MLP block (`single_transformer_blocks.{i}`).
#[derive(Debug)]
pub struct Flux2SingleBlock {
    pub norm_k: RMSNorm,
    pub norm_q: RMSNorm,
    pub to_out: Linear,
    pub to_qkv_mlp_proj: Linear,
    pub attn: Attention,
    pub hidden_dim: usize,
    pub ff_inner_dim: usize,
}

impl Flux2SingleBlock {
    pub fn load(cfg: &Flux2Config, w: &WeightLoader) -> strassen::Result<Self> {
        let d = cfg.hidden_dim() as usize;
        let hd = cfg.attention_head_dim as usize;
        let ff = cfg.ff_inner_dim() as usize;
        let a = w.pp("attn");
        Ok(Self {
            norm_k: a.rms_norm("norm_k", hd, NORM_EPS)?,
            norm_q: a.rms_norm("norm_q", hd, NORM_EPS)?,
            to_out: a.linear("to_out", d + ff, d)?,
            to_qkv_mlp_proj: a.linear("to_qkv_mlp_proj", d, 3 * d + 2 * ff)?,
            attn: Attention::new(cfg.num_attention_heads as usize, hd),
            hidden_dim: d,
            ff_inner_dim: ff,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ctx: &StepCtx,
        joint_hidden: &mut Tensor,
        mod_single: &Tensor,
        rope: &RopeTable,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        let (d, ff) = (self.hidden_dim, self.ff_inner_dim);
        let (h, hd) = (self.attn.heads, self.attn.head_dim);
        let seq = joint_hidden.dim(0)?;
        let sm = mod_single.chunk(3, 1)?;

        ctx.scope(|s| {
            let qkv_mlp = self.to_qkv_mlp_proj.forward_with_prologue(
                s,
                joint_hidden,
                LinearPrologue::AdaLnLayerNorm {
                    shift: &sm[0],
                    scale: &sm[1],
                    eps: NORM_EPS,
                },
            )?;
            // Allocate `[seq, d + ff]` once and write both `attn` (strided 2D copy) and
            // `swiglu(qkv_mlp[:, 3*d..], gate_first=true)` (zero-copy strided `silu_mul_bf16`)
            // directly into their output halves, avoiding both the 340 MB `qkv_mlp` slice copy
            // and the 226 MB `Tensor::cat` copy across all 48 single-stream blocks.
            let concat = s.alloc([seq, d + ff], joint_hidden.dtype())?;
            s.scope(|in_s| {
                let mut q = qkv_mlp.narrow(1, 0, d)?.contiguous(in_s)?.view([1, seq, h, hd])?;
                let mut k = qkv_mlp.narrow(1, d, d)?.contiguous(in_s)?.view([1, seq, h, hd])?;
                let v = qkv_mlp.narrow(1, 2 * d, d)?.contiguous(in_s)?.view([1, seq, h, hd])?;
                rope.apply_qk_in_place(
                    in_s,
                    &mut q,
                    &mut k,
                    Some(&self.norm_q),
                    Some(&self.norm_k),
                )?;
                let attn = self
                    .attn
                    .forward(
                        in_s,
                        &q,
                        &k,
                        &v,
                        AttnSpec::new()
                            .with_layer(layer_idx)
                            .with_step(step_idx)
                            .with_total_steps(total_steps),
                    )?
                    .view([seq, d])?;
                let mut attn_dst = concat.narrow(1, 0, d)?;
                nn::copy_into(in_s, &attn, &mut attn_dst)
            })?;
            let mut mlp_dst = concat.narrow(1, d, ff)?;
            nn::swiglu_into(s, &qkv_mlp.narrow(1, 3 * d, 2 * ff)?, true, &mut mlp_dst)?;
            self.to_out.forward_residual_gate_into(
                s,
                &concat,
                Some(&sm[2]),
                GateMode::Linear,
                joint_hidden,
            )
        })
    }
}

/// Unified streamed block enum so all `num_layers + num_single_layers` blocks share one
/// sequential [`StreamedBlocks`] schedule and one collision-free [`StepGraph`].
#[derive(Debug)]
pub enum Flux2Block {
    Double(Box<Flux2DoubleBlock>),
    Single(Box<Flux2SingleBlock>),
}

// ============================================================================
// FLUX.2 Regimes, Schedule Truncation, Img2Img Start Noising, & Turbo LoRA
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

/// Resolve exact FLUX.2 sampling parameters matching `packages/flux-2/flux_2/__init__.py::_generate`:
/// - `[dev]` Base: 50 steps, embedded `guidance = 4.0`, no CFG.
/// - `[dev]` Turbo: 8 `FLUX2_TURBO_SIGMAS`, embedded `guidance = 2.5`, no CFG.
/// - `[klein]` Base: 50 steps, CFG `guidance = 4.0` (`guidance_embeds = false`).
/// - `[klein]` Distilled: 4 steps, no CFG, no guidance (emits warning if `guidance_override` is passed).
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

/// Truncate a FLUX.2 timestep schedule for img2img / `upscale` start noising
/// (`packages/flux-2/flux_2/__init__.py::upscale`):
/// returns `[denoise, *(t for t in timesteps if t < denoise)]` when `0 < denoise < 1`,
/// or the unmodified schedule when `denoise == 1.0`.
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
/// or `"model"` component (`flux2.lora`, `packages/flux-2/flux_2/turbo.py::TurboGraph`).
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

/// Persistent fixed-VA step buffers so [`StepGraph`] captures once and replays cleanly.
#[derive(Debug)]
pub struct Flux2StepState {
    pub latent_x: Tensor,
    pub pred_out: Tensor,
    pub text_embeds: Tensor,
    pub joint_hidden: Tensor,
    pub t_sin: Tensor,
    pub g_sin: Option<Tensor>,
    pub mod_img: Tensor,
    pub mod_txt: Tensor,
    pub mod_single: Tensor,
    pub mod_final: Tensor,
    pub rope: RopeTable,
    pub img_tokens: usize,
    pub txt_tokens: usize,
    /// Optional frozen reference image tokens (`[ref_tokens, in_channels]`, never mutated across steps).
    pub ref_latents: Option<Tensor>,
    /// Number of reference tokens concatenated after `img_tokens` (`0` for text-to-image).
    pub ref_tokens: usize,
    /// Optional unconditional text embeddings (`[txt_tokens, joint_attention_dim]`) for Klein Base CFG.
    pub text_embeds_uncond: Option<Tensor>,
    /// Optional unconditional velocity buffer (`[img_tokens, out_channels]`) for Klein Base CFG.
    pub pred_uncond: Option<Tensor>,
}

impl Flux2StepState {
    pub fn allocate(
        ctx: &StepCtx,
        cfg: &Flux2Config,
        img_tokens: usize,
        txt_tokens: usize,
        rope: RopeTable,
    ) -> strassen::Result<Self> {
        Self::allocate_full(ctx, cfg, img_tokens, 0, txt_tokens, false, rope)
    }

    /// Allocate step state with optional multi-reference token buffers (`ref_tokens > 0`).
    pub fn allocate_with_references(
        ctx: &StepCtx,
        cfg: &Flux2Config,
        img_tokens: usize,
        ref_tokens: usize,
        txt_tokens: usize,
        rope: RopeTable,
    ) -> strassen::Result<Self> {
        Self::allocate_full(ctx, cfg, img_tokens, ref_tokens, txt_tokens, false, rope)
    }

    /// Allocate full step state supporting both multi-reference conditioning and 2-pass Klein Base CFG.
    pub fn allocate_full(
        ctx: &StepCtx,
        cfg: &Flux2Config,
        img_tokens: usize,
        ref_tokens: usize,
        txt_tokens: usize,
        with_cfg: bool,
        rope: RopeTable,
    ) -> strassen::Result<Self> {
        let d = cfg.hidden_dim() as usize;
        let td = cfg.timestep_embed_dim as usize;
        let total_img_tokens = img_tokens + ref_tokens;
        let s_total = total_img_tokens + txt_tokens;
        Ok(Self {
            latent_x: ctx.alloc_persistent([img_tokens, cfg.in_channels as usize], DType::Bf16)?,
            pred_out: ctx.alloc_persistent([img_tokens, cfg.out_channels as usize], DType::Bf16)?,
            text_embeds: ctx.alloc_persistent(
                [txt_tokens, cfg.joint_attention_dim as usize],
                DType::Bf16,
            )?,
            joint_hidden: ctx.alloc_persistent([s_total, d], DType::Bf16)?,
            t_sin: ctx.alloc_persistent([1, td], DType::Bf16)?,
            g_sin: if cfg.guidance_embeds {
                Some(ctx.alloc_persistent([1, td], DType::Bf16)?)
            } else {
                None
            },
            mod_img: ctx.alloc_persistent([1, 6 * d], DType::Bf16)?,
            mod_txt: ctx.alloc_persistent([1, 6 * d], DType::Bf16)?,
            mod_single: ctx.alloc_persistent([1, 3 * d], DType::Bf16)?,
            mod_final: ctx.alloc_persistent([1, 2 * d], DType::Bf16)?,
            rope,
            img_tokens,
            txt_tokens,
            ref_latents: if ref_tokens > 0 {
                Some(ctx.alloc_persistent([ref_tokens, cfg.in_channels as usize], DType::Bf16)?)
            } else {
                None
            },
            ref_tokens,
            text_embeds_uncond: if with_cfg {
                Some(ctx.alloc_persistent(
                    [txt_tokens, cfg.joint_attention_dim as usize],
                    DType::Bf16,
                )?)
            } else {
                None
            },
            pred_uncond: if with_cfg {
                Some(ctx.alloc_persistent([img_tokens, cfg.out_channels as usize], DType::Bf16)?)
            } else {
                None
            },
        })
    }

    /// Total image stream token count (`target_img_tokens + ref_tokens`).
    #[inline]
    pub fn total_img_tokens(&self) -> usize {
        self.img_tokens + self.ref_tokens
    }
}

/// Canonical [`SlotPool`] buffer names for fixed-VA FLUX.2 execution (`cr-406`).
pub const SLOT_LATENT_X: &str = "flux2.latent_x";
pub const SLOT_PRED_OUT: &str = "flux2.pred_out";
pub const SLOT_TEXT_EMBEDS: &str = "flux2.text_embeds";
pub const SLOT_JOINT_HIDDEN: &str = "flux2.joint_hidden";
pub const SLOT_T_SIN: &str = "flux2.t_sin";
pub const SLOT_G_SIN: &str = "flux2.g_sin";
pub const SLOT_MOD_IMG: &str = "flux2.mod_img";
pub const SLOT_MOD_TXT: &str = "flux2.mod_txt";
pub const SLOT_MOD_SINGLE: &str = "flux2.mod_single";
pub const SLOT_MOD_FINAL: &str = "flux2.mod_final";
pub const SLOT_REF_LATENTS: &str = "flux2.ref_latents";
pub const SLOT_TEXT_EMBEDS_UNCOND: &str = "flux2.text_embeds_uncond";
pub const SLOT_PRED_UNCOND: &str = "flux2.pred_uncond";

fn require_slot(slots: &SlotPool, name: &str) -> strassen::Result<Tensor> {
    slots
        .get(name)
        .cloned()
        .ok_or_else(|| strassen::Error::Config(format!("FLUX.2 SlotPool missing `{name}`")))
}

/// Geometry descriptor & RoPE table paired with a fixed-VA [`SlotPool`] for FLUX.2 denoising.
#[derive(Debug)]
pub struct Flux2StepLayout {
    pub rope: RopeTable,
    pub img_tokens: usize,
    pub ref_tokens: usize,
    pub txt_tokens: usize,
    pub with_cfg: bool,
    pub guidance_embeds: bool,
}

impl Flux2StepLayout {
    /// Allocate or reuse every persistent FLUX.2 step buffer in `slots` at fixed device VA.
    ///
    /// Returns `(layout, any_reallocated)` where `any_reallocated == true` signals that callers
    /// must invalidate captured `StepGraph` handles because at least one tensor VA changed.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        slots: &mut SlotPool,
        ctx: &StepCtx,
        cfg: &Flux2Config,
        img_tokens: usize,
        ref_tokens: usize,
        txt_tokens: usize,
        with_cfg: bool,
        rope: RopeTable,
    ) -> strassen_model::Result<(Self, bool)> {
        let d = cfg.hidden_dim() as usize;
        let td = cfg.timestep_embed_dim as usize;
        let total_img_tokens = img_tokens + ref_tokens;
        let s_total = total_img_tokens + txt_tokens;
        let mut any_reallocated = false;

        let mut ensure = |name: &str, shape: &[usize]| -> strassen_model::Result<()> {
            let (_, reused) = slots.allocate_or_reuse(ctx, name, shape, DType::Bf16)?;
            if !reused {
                any_reallocated = true;
            }
            Ok(())
        };

        ensure(SLOT_LATENT_X, &[img_tokens, cfg.in_channels as usize])?;
        ensure(SLOT_PRED_OUT, &[img_tokens, cfg.out_channels as usize])?;
        ensure(SLOT_TEXT_EMBEDS, &[txt_tokens, cfg.joint_attention_dim as usize])?;
        ensure(SLOT_JOINT_HIDDEN, &[s_total, d])?;
        ensure(SLOT_T_SIN, &[1, td])?;
        if cfg.guidance_embeds {
            ensure(SLOT_G_SIN, &[1, td])?;
        }
        ensure(SLOT_MOD_IMG, &[1, 6 * d])?;
        ensure(SLOT_MOD_TXT, &[1, 6 * d])?;
        ensure(SLOT_MOD_SINGLE, &[1, 3 * d])?;
        ensure(SLOT_MOD_FINAL, &[1, 2 * d])?;
        if ref_tokens > 0 {
            ensure(SLOT_REF_LATENTS, &[ref_tokens, cfg.in_channels as usize])?;
        }
        if with_cfg {
            ensure(
                SLOT_TEXT_EMBEDS_UNCOND,
                &[txt_tokens, cfg.joint_attention_dim as usize],
            )?;
            ensure(SLOT_PRED_UNCOND, &[img_tokens, cfg.out_channels as usize])?;
        }

        Ok((
            Self {
                rope,
                img_tokens,
                ref_tokens,
                txt_tokens,
                with_cfg,
                guidance_embeds: cfg.guidance_embeds,
            },
            any_reallocated,
        ))
    }

    /// Total image stream token count (`target_img_tokens + ref_tokens`).
    #[inline]
    pub const fn total_img_tokens(&self) -> usize {
        self.img_tokens + self.ref_tokens
    }
}

/// Generate standard-normal `N(0, 1)` BF16 initial latent noise using [`strassen::noise::Noise`]
/// (`Noise::torch_cpu`, matching PyTorch CPU `MT19937` + ATen Box-Muller).
pub fn gaussian_latent_bf16(seed: u64, elems: usize) -> Vec<u8> {
    let mut noise = strassen::noise::Noise::torch_cpu(seed);
    let vals = noise.randn_f32(elems);
    f32_to_bf16_bytes(&vals)
}

fn flux2_attn_policy_fingerprint(ctx: &StepCtx) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let repr = format!("{:?}", ctx.attn_policy());
    let mut h = FNV_OFFSET;
    for &b in repr.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[allow(clippy::too_many_arguments)]
fn flux2_step_geometry_hash(
    ctx: &StepCtx,
    target_img_tokens: usize,
    ref_tokens: usize,
    txt_tokens: usize,
    d: usize,
    with_cfg: bool,
    slot_epoch: u64,
    rope: &RopeTable,
    joint_hidden: &Tensor,
    mod_img: &Tensor,
    mod_txt: &Tensor,
    mod_single: &Tensor,
) -> u64 {
    let lora_fp = ctx.loras().fingerprint();
    let attn_fp = flux2_attn_policy_fingerprint(ctx);
    let r_cos = rope.cos().storage_va_fingerprint();
    let r_sin = rope.sin().storage_va_fingerprint();
    let jh = joint_hidden.storage_va_fingerprint();
    let mi = mod_img.storage_va_fingerprint();
    let mt = mod_txt.storage_va_fingerprint();
    let ms = mod_single.storage_va_fingerprint();
    geometry_hash(&[
        target_img_tokens,
        ref_tokens,
        txt_tokens,
        d,
        usize::from(with_cfg),
        (slot_epoch & 0xffff_ffff) as usize,
        (slot_epoch >> 32) as usize,
        ctx.loras().len(),
        (lora_fp & 0xffff_ffff) as usize,
        (lora_fp >> 32) as usize,
        (attn_fp & 0xffff_ffff) as usize,
        (attn_fp >> 32) as usize,
        (r_cos & 0xffff_ffff) as usize,
        (r_cos >> 32) as usize,
        (r_sin & 0xffff_ffff) as usize,
        (r_sin >> 32) as usize,
        (jh & 0xffff_ffff) as usize,
        (jh >> 32) as usize,
        (mi & 0xffff_ffff) as usize,
        (mi >> 32) as usize,
        (mt & 0xffff_ffff) as usize,
        (mt >> 32) as usize,
        (ms & 0xffff_ffff) as usize,
        (ms >> 32) as usize,
    ])
}

/// Complete executable FLUX.2 DiT on `strassen::v1` (runs identically on CPU & CUDA).
#[derive(Debug)]
pub struct Flux2Transformer {
    pub config: Flux2Config,
    pub embedders: PinnedModule<Flux2Embedders>,
    pub blocks: StreamedBlocks<Flux2Block>,
    pub manifest: WeightManifest,
}

impl Flux2Transformer {
    pub fn load(config: Flux2Config, w: &WeightLoader) -> strassen::Result<Self> {
        let embedders = w.pinned_group("pinned_shared", |g| Flux2Embedders::load(&config, g))?;
        let n_double = config.num_layers;
        let total = config.total_blocks();
        let blocks = w.streamed_blocks(
            total,
            |i| {
                if i < n_double {
                    format!("transformer_blocks.{i}")
                } else {
                    format!("single_transformer_blocks.{}", i - n_double)
                }
            },
            |i, loader| {
                if i < n_double {
                    Ok(Flux2Block::Double(Box::new(Flux2DoubleBlock::load(
                        &config,
                        &loader.pp(format!("transformer_blocks.{i}")),
                    )?)))
                } else {
                    Ok(Flux2Block::Single(Box::new(Flux2SingleBlock::load(
                        &config,
                        &loader.pp(format!("single_transformer_blocks.{}", i - n_double)),
                    )?)))
                }
            },
        )?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config,
            embedders,
            blocks,
            manifest,
        })
    }

    /// Execute one real values-free FLUX.2 forward step on `Engine::dry_run` (`cr-415`).
    pub fn dry_run_step(
        cfg: &Flux2Config,
        ctx: &mut StepCtx,
        geom: &DenoiseGeometry,
        loader: &WeightLoader,
    ) -> strassen::Result<()> {
        let img_tokens = geom.latent_tokens(FLUX2_PATCH_PX).max(1);
        let ref_tokens = geom.reference_tokens as usize;
        let txt_tokens = (geom.text_tokens as usize).max(1);
        let rope = RopeTable::from_1d(
            ctx,
            txt_tokens + img_tokens + ref_tokens,
            cfg.attention_head_dim as usize,
            2000.0,
            nn::RopeLayout::Interleaved,
        )?;
        let mut state = Flux2StepState::allocate_with_references(
            ctx,
            cfg,
            img_tokens,
            ref_tokens,
            txt_tokens,
            rope,
        )?;
        let mut dit = Self::load(cfg.clone(), loader)?;
        dit.forward_velocity(
            ctx,
            &mut state,
            None,
            0.5,
            cfg.guidance_embeds.then_some(4.0),
            false,
            0,
            4,
        )
    }

    /// Execute one DiT forward pass predicting the target velocity into `state.pred_out`
    /// (`[:, :target_img_tokens]` sliced from `[txt_tokens; target_img_tokens; ref_0; ...; ref_{k-1}]`),
    /// leaving `state.latent_x` and `state.ref_latents` strictly untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_velocity(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut Flux2StepState,
        graphs: Option<&mut StepGraph>,
        timestep: f32,
        guidance: Option<f32>,
        use_uncond_text: bool,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        let d = self.config.hidden_dim() as usize;
        let td = self.config.timestep_embed_dim as usize;
        let target_img_tokens = state.img_tokens;
        let ref_tokens = state.ref_tokens;
        let total_img_tokens = target_img_tokens + ref_tokens;
        let txt_tokens = state.txt_tokens;
        let geom = flux2_step_geometry_hash(
            ctx,
            target_img_tokens,
            ref_tokens,
            txt_tokens,
            d,
            state.pred_uncond.is_some(),
            0,
            &state.rope,
            &state.joint_hidden,
            &state.mod_img,
            &state.mod_txt,
            &state.mod_single,
        );

        if ref_tokens > 0 && state.ref_latents.is_none() {
            return Err(strassen::Error::Config(
                "Flux2StepState has ref_tokens > 0 but ref_latents is None".into(),
            ));
        }

        ctx.begin_step();

        // 1. Pinned shared prefix: time/guidance embedders, shared AdaLN modulations, input projs.
        let t_bytes = embed::timestep_sinusoidal_bf16(timestep, td);
        ctx.upload_bf16_into(&mut state.t_sin, &t_bytes)?;
        if let (Some(g), Some(g_sin)) = (guidance, state.g_sin.as_mut()) {
            let g_bytes = embed::timestep_sinusoidal_bf16(g, td);
            ctx.upload_bf16_into(g_sin, &g_bytes)?;
        }

        let text_src = if use_uncond_text {
            state.text_embeds_uncond.as_ref().ok_or_else(|| {
                strassen::Error::Config(
                    "Flux2StepState missing text_embeds_uncond for unconditional CFG pass".into(),
                )
            })?
        } else {
            &state.text_embeds
        };

        self.embedders.with_pinned(ctx, |emb| {
            ctx.scope(|s| {
                let mut temb = emb.timestep_2.forward_with_prologue(
                    s,
                    &emb.timestep_1.forward(s, &state.t_sin)?,
                    LinearPrologue::Silu,
                )?;
                if let (Some((g1, g2)), Some(g_sin)) = (&emb.guidance, &state.g_sin)
                    && guidance.is_some()
                {
                    let g_emb =
                        g2.forward_with_prologue(s, &g1.forward(s, g_sin)?, LinearPrologue::Silu)?;
                    nn::add_in_place(s, &mut temb, &g_emb)?;
                }
                let temb_silu = nn::silu(s, &temb)?;
                emb.mod_img.forward_into(s, &temb_silu, &mut state.mod_img)?;
                emb.mod_txt.forward_into(s, &temb_silu, &mut state.mod_txt)?;
                emb.mod_single
                    .forward_into(s, &temb_silu, &mut state.mod_single)?;
                emb.norm_out
                    .forward_into(s, &temb_silu, &mut state.mod_final)?;

                let mut txt_dst = state.joint_hidden.narrow(0, 0, txt_tokens)?;
                let mut target_dst = state.joint_hidden.narrow(0, txt_tokens, target_img_tokens)?;
                emb.context_embedder.forward_into(s, text_src, &mut txt_dst)?;
                emb.x_embedder
                    .forward_into(s, &state.latent_x, &mut target_dst)?;
                if ref_tokens > 0
                    && let Some(ref ref_lat) = state.ref_latents
                {
                    let mut ref_dst = state
                        .joint_hidden
                        .narrow(0, txt_tokens + target_img_tokens, ref_tokens)?;
                    emb.x_embedder.forward_into(s, ref_lat, &mut ref_dst)?;
                }
                Ok(())
            })
        })?;

        // 2. All double-stream + single-stream blocks over full `[txt; target; ref_0; ...]`.
        let rope_txt = state.rope.slice(0..txt_tokens)?;
        let rope_img = state.rope.slice(txt_tokens..txt_tokens + total_img_tokens)?;
        let joint_hidden = &mut state.joint_hidden;
        let mod_img = &state.mod_img;
        let mod_txt = &state.mod_txt;
        let mod_single = &state.mod_single;
        let rope_all = &state.rope;
        self.blocks
            .for_each_with_geometry(ctx, geom, graphs, |c, idx, block| match block {
                Flux2Block::Double(dbl) => dbl.forward(
                    c,
                    joint_hidden,
                    mod_img,
                    mod_txt,
                    &rope_txt,
                    &rope_img,
                    txt_tokens,
                    total_img_tokens,
                    idx,
                    step_idx,
                    total_steps,
                ),
                Flux2Block::Single(sng) => sng.forward(
                    c,
                    joint_hidden,
                    mod_single,
                    rope_all,
                    idx,
                    step_idx,
                    total_steps,
                ),
            })?;

        // 3. Final head (`norm_out` + `proj_out`) strictly over target slice `[:, :target_img_tokens]`.
        self.embedders.with_pinned(ctx, |emb| {
            ctx.scope(|s| {
                let target_img = state.joint_hidden.narrow(0, txt_tokens, target_img_tokens)?;
                // Diffusers `AdaLayerNormContinuous` order is `(scale, shift)`.
                let final_scale = state.mod_final.narrow(1, 0, d)?;
                let final_shift = state.mod_final.narrow(1, d, d)?;
                emb.proj_out.forward_with_prologue_into(
                    s,
                    &target_img,
                    LinearPrologue::AdaLnLayerNorm {
                        shift: &final_shift,
                        scale: &final_scale,
                        eps: NORM_EPS,
                    },
                    &mut state.pred_out,
                )
            })
        })
    }

    /// Execute one complete FLUX.2 denoising step (prefix -> streamed blocks -> target slice + Euler).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut Flux2StepState,
        graphs: Option<&mut StepGraph>,
        timestep: f32,
        guidance: Option<f32>,
        dt: f32,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        self.forward_velocity(
            ctx,
            state,
            graphs,
            timestep,
            guidance,
            false,
            step_idx,
            total_steps,
        )?;
        ctx.scope(|s| nn::euler_step_in_place(s, &mut state.latent_x, &state.pred_out, dt))
    }

    /// Execute one FLUX.2 `[klein]` Base CFG denoising step:
    /// 2-pass `(uncond, cond)` with `guidance_embeds = false`, CFG velocity blend
    /// `pred = uncond + cfg_scale * (cond - uncond)` via `nn::cfg_blend`, then Euler update
    /// strictly over target tokens (leaving reference tokens frozen).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step_cfg(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut Flux2StepState,
        mut graphs: Option<&mut StepGraph>,
        timestep: f32,
        cfg_scale: f32,
        dt: f32,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        if state.text_embeds_uncond.is_none() || state.pred_uncond.is_none() {
            return Err(strassen::Error::Config(
                "Flux2Transformer::denoise_step_cfg requires Flux2StepState allocated with_cfg=true"
                    .into(),
            ));
        }

        // Pass 1: unconditional velocity -> state.pred_uncond
        self.forward_velocity(
            ctx,
            state,
            graphs.as_deref_mut(),
            timestep,
            None,
            true,
            step_idx,
            total_steps,
        )?;
        ctx.scope(|s| {
            let dst = state.pred_uncond.as_mut().expect("checked pred_uncond");
            nn::copy_into(s, &state.pred_out, dst)
        })?;

        // Pass 2: conditional velocity -> state.pred_out
        self.forward_velocity(
            ctx,
            state,
            graphs,
            timestep,
            None,
            false,
            step_idx,
            total_steps,
        )?;

        // Blend: pred = uncond + cfg_scale * (cond - uncond), then Euler update on target latent_x.
        ctx.scope(|s| {
            let uncond = state.pred_uncond.as_ref().expect("checked pred_uncond");
            let guided = nn::cfg_blend(s, uncond, &state.pred_out, cfg_scale)?;
            nn::copy_into(s, &guided, &mut state.pred_out)?;
            nn::euler_step_in_place(s, &mut state.latent_x, &state.pred_out, dt)
        })
    }

    /// Deactivate VMM streaming plans before yielding at a `StepYieldGate` boundary.
    pub fn suspend_vmm_plans(&mut self) {
        self.blocks.deactivate_plan();
    }

    /// Resume VMM streaming plans after returning from a `StepYieldGate` pause.
    pub fn resume_vmm_plans(
        &mut self,
        loras: &Arc<LoraSet>,
        allow_plan_activate: bool,
    ) -> strassen::Result<()> {
        self.blocks.resume_plan(loras, allow_plan_activate)
    }

    /// Execute one DiT forward pass against a fixed-VA [`SlotPool`], writing the target velocity
    /// into [`SLOT_PRED_OUT`] while leaving [`SLOT_LATENT_X`] and [`SLOT_REF_LATENTS`] untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_velocity_slots(
        &mut self,
        ctx: &mut StepCtx,
        slots: &SlotPool,
        layout: &Flux2StepLayout,
        graphs: Option<&mut StepGraph>,
        timestep: f32,
        guidance: Option<f32>,
        use_uncond_text: bool,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        let d = self.config.hidden_dim() as usize;
        let td = self.config.timestep_embed_dim as usize;
        let target_img_tokens = layout.img_tokens;
        let ref_tokens = layout.ref_tokens;
        let total_img_tokens = target_img_tokens + ref_tokens;
        let txt_tokens = layout.txt_tokens;
        let mut t_sin = require_slot(slots, SLOT_T_SIN)?;
        let mut g_sin = if layout.guidance_embeds {
            Some(require_slot(slots, SLOT_G_SIN)?)
        } else {
            None
        };
        let mut mod_img = require_slot(slots, SLOT_MOD_IMG)?;
        let mut mod_txt = require_slot(slots, SLOT_MOD_TXT)?;
        let mut mod_single = require_slot(slots, SLOT_MOD_SINGLE)?;
        let mut mod_final = require_slot(slots, SLOT_MOD_FINAL)?;
        let mut joint_hidden = require_slot(slots, SLOT_JOINT_HIDDEN)?;
        let latent_x = require_slot(slots, SLOT_LATENT_X)?;
        let mut pred_out = require_slot(slots, SLOT_PRED_OUT)?;
        let geom = flux2_step_geometry_hash(
            ctx,
            target_img_tokens,
            ref_tokens,
            txt_tokens,
            d,
            layout.with_cfg,
            slots.epoch(),
            &layout.rope,
            &joint_hidden,
            &mod_img,
            &mod_txt,
            &mod_single,
        );
        let ref_latents = if ref_tokens > 0 {
            Some(require_slot(slots, SLOT_REF_LATENTS)?)
        } else {
            None
        };
        let text_src = if use_uncond_text {
            require_slot(slots, SLOT_TEXT_EMBEDS_UNCOND)?
        } else {
            require_slot(slots, SLOT_TEXT_EMBEDS)?
        };

        ctx.begin_step();

        // 1. Pinned shared prefix: time/guidance embedders, shared AdaLN modulations, input projs.
        let t_bytes = embed::timestep_sinusoidal_bf16(timestep, td);
        ctx.upload_bf16_into(&mut t_sin, &t_bytes)?;
        if let (Some(g), Some(g_slot)) = (guidance, g_sin.as_mut()) {
            let g_bytes = embed::timestep_sinusoidal_bf16(g, td);
            ctx.upload_bf16_into(g_slot, &g_bytes)?;
        }

        self.embedders.with_pinned(ctx, |emb| {
            ctx.scope(|s| {
                let mut temb = emb.timestep_2.forward_with_prologue(
                    s,
                    &emb.timestep_1.forward(s, &t_sin)?,
                    LinearPrologue::Silu,
                )?;
                if let (Some((g1, g2)), Some(g_slot)) = (&emb.guidance, &g_sin)
                    && guidance.is_some()
                {
                    let g_emb =
                        g2.forward_with_prologue(s, &g1.forward(s, g_slot)?, LinearPrologue::Silu)?;
                    nn::add_in_place(s, &mut temb, &g_emb)?;
                }
                let temb_silu = nn::silu(s, &temb)?;
                emb.mod_img.forward_into(s, &temb_silu, &mut mod_img)?;
                emb.mod_txt.forward_into(s, &temb_silu, &mut mod_txt)?;
                emb.mod_single.forward_into(s, &temb_silu, &mut mod_single)?;
                emb.norm_out.forward_into(s, &temb_silu, &mut mod_final)?;

                let mut txt_dst = joint_hidden.narrow(0, 0, txt_tokens)?;
                let mut target_dst = joint_hidden.narrow(0, txt_tokens, target_img_tokens)?;
                emb.context_embedder.forward_into(s, &text_src, &mut txt_dst)?;
                emb.x_embedder.forward_into(s, &latent_x, &mut target_dst)?;
                if ref_tokens > 0
                    && let Some(ref ref_lat) = ref_latents
                {
                    let mut ref_dst =
                        joint_hidden.narrow(0, txt_tokens + target_img_tokens, ref_tokens)?;
                    emb.x_embedder.forward_into(s, ref_lat, &mut ref_dst)?;
                }
                Ok(())
            })
        })?;

        // 2. All double-stream + single-stream blocks over full `[txt; target; ref_0; ...]`.
        let rope_txt = layout.rope.slice(0..txt_tokens)?;
        let rope_img = layout.rope.slice(txt_tokens..txt_tokens + total_img_tokens)?;
        let rope_all = &layout.rope;
        self.blocks
            .for_each_with_geometry(ctx, geom, graphs, |c, idx, block| match block {
                Flux2Block::Double(dbl) => dbl.forward(
                    c,
                    &mut joint_hidden,
                    &mod_img,
                    &mod_txt,
                    &rope_txt,
                    &rope_img,
                    txt_tokens,
                    total_img_tokens,
                    idx,
                    step_idx,
                    total_steps,
                ),
                Flux2Block::Single(sng) => sng.forward(
                    c,
                    &mut joint_hidden,
                    &mod_single,
                    rope_all,
                    idx,
                    step_idx,
                    total_steps,
                ),
            })?;

        // 3. Final head (`norm_out` + `proj_out`) strictly over target slice `[:, :target_img_tokens]`.
        self.embedders.with_pinned(ctx, |emb| {
            ctx.scope(|s| {
                let target_img = joint_hidden.narrow(0, txt_tokens, target_img_tokens)?;
                let final_scale = mod_final.narrow(1, 0, d)?;
                let final_shift = mod_final.narrow(1, d, d)?;
                emb.proj_out.forward_with_prologue_into(
                    s,
                    &target_img,
                    LinearPrologue::AdaLnLayerNorm {
                        shift: &final_shift,
                        scale: &final_scale,
                        eps: NORM_EPS,
                    },
                    &mut pred_out,
                )
            })
        })
    }

    /// Execute one complete FLUX.2 denoising step against `slots` (optionally returning the
    /// predicted velocity on host FP32 for the `v.step0` parity tap).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step_slots(
        &mut self,
        ctx: &mut StepCtx,
        slots: &SlotPool,
        layout: &Flux2StepLayout,
        graphs: Option<&mut StepGraph>,
        timestep: f32,
        guidance: Option<f32>,
        dt: f32,
        step_idx: usize,
        total_steps: usize,
        capture_v0: bool,
    ) -> strassen::Result<Option<Vec<f32>>> {
        self.forward_velocity_slots(
            ctx,
            slots,
            layout,
            graphs,
            timestep,
            guidance,
            false,
            step_idx,
            total_steps,
        )?;
        let mut latent_x = require_slot(slots, SLOT_LATENT_X)?;
        let pred_out = require_slot(slots, SLOT_PRED_OUT)?;
        let v0 = if capture_v0 {
            Some(ctx.to_host_f32(&pred_out)?)
        } else {
            None
        };
        ctx.scope(|s| nn::euler_step_in_place(s, &mut latent_x, &pred_out, dt))?;
        Ok(v0)
    }

    /// Execute one FLUX.2 `[klein]` Base 2-pass CFG denoising step against `slots`.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step_cfg_slots(
        &mut self,
        ctx: &mut StepCtx,
        slots: &SlotPool,
        layout: &Flux2StepLayout,
        mut graphs: Option<&mut StepGraph>,
        timestep: f32,
        cfg_scale: f32,
        dt: f32,
        step_idx: usize,
        total_steps: usize,
        capture_v0: bool,
    ) -> strassen::Result<Option<Vec<f32>>> {
        if !layout.with_cfg {
            return Err(strassen::Error::Config(
                "Flux2Transformer::denoise_step_cfg_slots requires Flux2StepLayout with_cfg=true"
                    .into(),
            ));
        }

        self.forward_velocity_slots(
            ctx,
            slots,
            layout,
            graphs.as_deref_mut(),
            timestep,
            None,
            true,
            step_idx,
            total_steps,
        )?;
        let mut pred_uncond = require_slot(slots, SLOT_PRED_UNCOND)?;
        let mut pred_out = require_slot(slots, SLOT_PRED_OUT)?;
        ctx.scope(|s| nn::copy_into(s, &pred_out, &mut pred_uncond))?;

        self.forward_velocity_slots(
            ctx,
            slots,
            layout,
            graphs,
            timestep,
            None,
            false,
            step_idx,
            total_steps,
        )?;

        ctx.scope(|s| {
            let guided = nn::cfg_blend(s, &pred_uncond, &pred_out, cfg_scale)?;
            nn::copy_into(s, &guided, &mut pred_out)
        })?;
        let v0 = if capture_v0 {
            Some(ctx.to_host_f32(&pred_out)?)
        } else {
            None
        };
        let mut latent_x = require_slot(slots, SLOT_LATENT_X)?;
        ctx.scope(|s| nn::euler_step_in_place(s, &mut latent_x, &pred_out, dt))?;
        Ok(v0)
    }
}

#[cfg(test)]
pub(crate) fn deterministic_gaussian_bf16_vec(seed: u64, elems: usize) -> Vec<u8> {
    let vals = DeterministicNormalRng::new(seed).next_gaussian_vec(elems);
    f32_to_bf16_bytes(&vals)
}

#[cfg(test)]
mod noise_unit_tests {
    use strassen_components::fixture::bf16_bytes_to_f32;

    use super::*;

    #[test]
    fn initial_latent_noise_is_standard_normal_gaussian_not_uniform_half() {
        let count = 16_384;
        let bytes = deterministic_gaussian_bf16_vec(42, count);
        assert_eq!(bytes.len(), count * 2);
        assert_eq!(bytes, deterministic_gaussian_bf16_vec(42, count));
        assert_ne!(bytes, deterministic_gaussian_bf16_vec(43, count));

        let vals: Vec<f64> = bf16_bytes_to_f32(&bytes)
            .into_iter()
            .map(f64::from)
            .collect();
        let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
        let var = vals
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f64>()
            / (vals.len() as f64);
        let std = var.sqrt();
        let max_abs = vals.iter().map(|v| v.abs()).fold(0.0f64, f64::max);

        assert!(mean.abs() < 0.05, "expected N(0, 1) mean near 0, got {mean}");
        assert!(
            (std - 1.0).abs() < 0.05,
            "expected N(0, 1) std near 1.0 (not Uniform[-0.5, 0.5] std=0.289), got {std}"
        );
        assert!(
            max_abs > 2.0,
            "expected Gaussian tails > 2.0 (not bounded to [-0.5, 0.5]), got max_abs={max_abs}"
        );
    }
}

// ============================================================================
// Flux2Model topology & DitArchitecture (powered by WeightLoader::manifest())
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

    pub fn class_names(&self) -> &'static [&'static str] {
        &["Flux2Transformer2DModel"]
    }

    /// Single-source-of-truth manifest derived directly from [`Flux2Transformer::load`].
    pub fn weight_manifest(&self) -> WeightManifest {
        let loader = WeightLoader::manifest();
        Flux2Transformer::load(self.config.clone(), &loader)
            .expect("valid Flux2Config manifest dry-run")
            .manifest
    }

    /// Every expected tensor key and logical shape in the FLUX.2 transformer component.
    pub fn expected_tensors(&self) -> Vec<Flux2ExpectedTensor> {
        self.weight_manifest()
            .to_expected_tensors()
            .into_iter()
            .map(|t| Flux2ExpectedTensor {
                key: t.key,
                shape: t.shape,
                quantizable: t.quantizable,
                optional: t.optional,
            })
            .collect()
    }

    /// Partition of all tensors into 1 pinned shared region + streamed per-block regions.
    pub fn block_groups(&self) -> Vec<Flux2BlockGroup> {
        self.weight_manifest()
            .to_block_group_specs()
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

    /// Build the ordered kernel capture specification for streamed block `block_index`.
    pub fn block_kernel_plan(
        &self,
        block_index: usize,
        seq_len: usize,
        lane: QuantLane,
    ) -> Flux2BlockPlan {
        let (d, ff) = (self.config.hidden_dim() as usize, self.config.ff_inner_dim() as usize);
        let (heads, head_dim) = (
            self.config.num_attention_heads as usize,
            self.config.attention_head_dim as usize,
        );
        let fused_quant = !matches!(lane, QuantLane::Bf16 | QuantLane::Fp16);
        let lin = |label: &str, key: String, i: usize, o: usize| BlockKernelOp::Linear {
            label: label.into(),
            lane: flux2_tensor_lane(lane, &key),
            weight_key: key,
            in_features: i,
            out_features: o,
        };
        let norm = |label: &str| BlockKernelOp::ModulatedNorm {
            label: label.into(),
            hidden_dim: d,
            fused_with_quant: fused_quant,
        };

        if block_index < self.config.num_layers {
            let p = format!("transformer_blocks.{block_index}");
            Flux2BlockPlan {
                block_index,
                name: p.clone(),
                estimated_ms: 8.5,
                ops: vec![
                    norm("img_adaln_attn"),
                    lin("img_q", format!("{p}.attn.to_q.weight"), d, d),
                    lin("img_k", format!("{p}.attn.to_k.weight"), d, d),
                    lin("img_v", format!("{p}.attn.to_v.weight"), d, d),
                    norm("txt_adaln_attn"),
                    lin("txt_q", format!("{p}.attn.add_q_proj.weight"), d, d),
                    lin("txt_k", format!("{p}.attn.add_k_proj.weight"), d, d),
                    lin("txt_v", format!("{p}.attn.add_v_proj.weight"), d, d),
                    BlockKernelOp::QkRmsNormRope {
                        label: "joint_qk_rms_rope".into(),
                        heads,
                        head_dim,
                        interleaved: true,
                    },
                    BlockKernelOp::Attention {
                        label: "joint_attn".into(),
                        heads,
                        head_dim,
                        seq_len,
                    },
                    lin("img_out", format!("{p}.attn.to_out.0.weight"), d, d),
                    lin("txt_out", format!("{p}.attn.to_add_out.weight"), d, d),
                    norm("img_adaln_mlp"),
                    lin("img_ff_in", format!("{p}.ff.linear_in.weight"), d, 2 * ff),
                    BlockKernelOp::GatedMlpResidual {
                        label: "img_swiglu".into(),
                        hidden_dim: d,
                        ff_dim: ff,
                    },
                    lin("img_ff_out", format!("{p}.ff.linear_out.weight"), ff, d),
                    norm("txt_adaln_mlp"),
                    lin("txt_ff_in", format!("{p}.ff_context.linear_in.weight"), d, 2 * ff),
                    BlockKernelOp::GatedMlpResidual {
                        label: "txt_swiglu".into(),
                        hidden_dim: d,
                        ff_dim: ff,
                    },
                    lin("txt_ff_out", format!("{p}.ff_context.linear_out.weight"), ff, d),
                ],
            }
        } else {
            let p = format!("single_transformer_blocks.{}", block_index - self.config.num_layers);
            Flux2BlockPlan {
                block_index,
                name: p.clone(),
                estimated_ms: 5.0,
                ops: vec![
                    norm("single_adaln"),
                    lin("single_qkv_mlp", format!("{p}.attn.to_qkv_mlp_proj.weight"), d, 3 * d + 2 * ff),
                    BlockKernelOp::QkRmsNormRope {
                        label: "single_qk_rms_rope".into(),
                        heads,
                        head_dim,
                        interleaved: true,
                    },
                    BlockKernelOp::Attention {
                        label: "single_attn".into(),
                        heads,
                        head_dim,
                        seq_len,
                    },
                    BlockKernelOp::GatedMlpResidual {
                        label: "single_swiglu".into(),
                        hidden_dim: d,
                        ff_dim: ff,
                    },
                    lin("single_out", format!("{p}.attn.to_out.weight"), d + ff, d),
                ],
            }
        }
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

    fn class_names(&self) -> &'static [&'static str] {
        Flux2Model::class_names(self)
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.weight_manifest().to_expected_tensors()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.weight_manifest().to_block_group_specs()
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let plan = self.block_kernel_plan(
            block_index,
            geom.total_sequence_tokens(FLUX2_PATCH_PX),
            lane,
        );
        BlockGraphSpec {
            block_index: plan.block_index,
            name: plan.name,
            region_bytes: 0,
            estimated_ms: plan.estimated_ms,
            ops: plan.ops,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use strassen::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};

    use super::*;

    #[test]
    fn flux2_dev_keys_and_shapes_match_tensorfs_family_100_percent() {
        let family_json: serde_json::Value =
            serde_json::from_str(include_str!("../../../tensorfs-tools/families/flux-2.json"))
                .expect("valid flux-2.json family spec");
        let keys_arr = family_json["components"]["transformer"]["keys"]
            .as_array()
            .expect("transformer keys array");

        let mut canonical: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        for entry in keys_arr {
            let pair = entry.as_array().expect("key/shape pair");
            let name = pair[0].as_str().expect("key string").to_owned();
            let shape: Vec<u64> = pair[1]
                .as_array()
                .expect("shape array")
                .iter()
                .map(|v| v.as_u64().expect("dim u64"))
                .collect();
            canonical.insert(name, shape);
        }

        let model = Flux2Model::dev();
        let expected = model.expected_tensors();
        assert_eq!(expected.len(), 331, "FLUX.2 [dev] has exactly 331 transformer tensors");
        assert_eq!(canonical.len(), expected.len());

        let rust_map: BTreeMap<String, Vec<u64>> = expected
            .into_iter()
            .map(|t| (t.key, t.shape))
            .collect();
        assert_eq!(rust_map, canonical);

        let groups = model.block_groups();
        assert_eq!(groups.len(), 1 + 8 + 48);
        let grouped_count: usize = groups.iter().map(|g| g.tensor_keys.len()).sum();
        assert_eq!(grouped_count, 331);
    }

    #[test]
    fn flux2_quantize_policy_matches_packages_flux2_rules() {
        assert_eq!(flux2_tensor_lane(QuantLane::Nvfp4, "x_embedder.weight"), QuantLane::Bf16);
        assert_eq!(
            flux2_tensor_lane(QuantLane::Int8ConvRot, "double_stream_modulation_img.linear.weight"),
            QuantLane::Bf16
        );
        assert_eq!(
            flux2_tensor_lane(QuantLane::Nvfp4, "transformer_blocks.0.attn.norm_q.weight"),
            QuantLane::Bf16
        );
        assert_eq!(
            flux2_tensor_lane(QuantLane::Nvfp4, "transformer_blocks.3.attn.add_q_proj.weight"),
            QuantLane::Int8ConvRot
        );
        assert_eq!(
            flux2_tensor_lane(QuantLane::Nvfp4, "transformer_blocks.3.attn.to_add_out.weight"),
            QuantLane::Int8ConvRot
        );
        assert_eq!(
            flux2_tensor_lane(QuantLane::Nvfp4, "transformer_blocks.3.attn.to_q.weight"),
            QuantLane::Nvfp4
        );
        assert_eq!(
            flux2_tensor_lane(QuantLane::Nvfp4, "single_transformer_blocks.12.attn.to_qkv_mlp_proj.weight"),
            QuantLane::Nvfp4
        );
    }

    #[test]
    fn rope_position_ids_match_bfl_reference() {
        let grid = grid_position_ids(2, 3, 0);
        assert_eq!(
            grid,
            vec![
                [0, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 2, 0],
                [0, 1, 0, 0],
                [0, 1, 1, 0],
                [0, 1, 2, 0],
            ]
        );
        assert_eq!(grid_position_ids(1, 2, reference_time_index(0)), vec![[10, 0, 0, 0], [10, 0, 1, 0]]);
        assert_eq!(reference_time_index(1), 20);
        assert_eq!(text_position_ids(3), vec![[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 2]]);
    }

    fn component_from_config(cfg: &Flux2Config, reverse_tensors: bool) -> Component {
        use tensorfs::format::{Body, ClassRef, Config, Dtype, Location, Tensor as TfTensor};
        let model = Flux2Model::new(cfg.clone());
        let mut tensors: Vec<TfTensor> = model
            .expected_tensors()
            .into_iter()
            .map(|exp| {
                let len = Dtype::BF16.byte_len(&exp.shape).unwrap();
                TfTensor {
                    key: exp.key,
                    dtype: Dtype::BF16,
                    shape: exp.shape,
                    body: Body::Data(Location { chunk: 0, offset: 0, length: len }),
                }
            })
            .collect();
        if reverse_tensors {
            tensors.reverse();
        }
        Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.36.0", "Flux2Transformer2DModel"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        }
    }

    #[test]
    fn from_component_classifies_all_variants_regardless_of_tensor_order() {
        let custom = Flux2Config {
            variant: Flux2Variant::Custom,
            in_channels: 128,
            out_channels: 128,
            num_attention_heads: 32,
            attention_head_dim: 64,
            num_layers: 4,
            num_single_layers: 12,
            joint_attention_dim: 4096,
            timestep_embed_dim: 256,
            mlp_ratio: 4,
            guidance_embeds: true,
        };
        for expected in [Flux2Config::dev(), Flux2Config::klein_9b(), Flux2Config::klein_4b(), custom] {
            for reversed in [false, true] {
                let comp = component_from_config(&expected, reversed);
                let inferred = Flux2Config::from_component(&comp).unwrap();
                assert_eq!(inferred, expected, "mismatch for {:?} (reversed={reversed})", expected.variant);
            }
        }
    }

    #[test]
    fn from_component_resolves_heads_after_attention_head_dim_in_both_orders() {
        use tensorfs::format::{Body, ClassRef, Config, Dtype, Location, Tensor as TfTensor};
        let make = |key: &str, shape: Vec<u64>| TfTensor {
            key: key.into(),
            dtype: Dtype::BF16,
            shape,
            body: Body::Data(Location { chunk: 0, offset: 0, length: 0 }),
        };
        let base = vec![
            make("x_embedder.weight", vec![2048, 128]),
            make("transformer_blocks.0.attn.norm_q.weight", vec![64]),
            make("single_transformer_blocks.0.attn.norm_q.weight", vec![64]),
        ];
        for reversed in [false, true] {
            let mut tensors = base.clone();
            if reversed {
                tensors.reverse();
            }
            let comp = Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.36.0", "Flux2Transformer2DModel"),
                config: Config::new(),
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            };
            let inferred = Flux2Config::from_component(&comp).unwrap();
            assert_eq!(inferred.attention_head_dim, 64);
            assert_eq!(inferred.num_attention_heads, 32);
            assert_eq!(inferred.hidden_dim(), 2048);
            assert_eq!(inferred.variant, Flux2Variant::Custom);
        }
    }

    #[test]
    fn resolves_flux2_across_bf16_int8_fp8_and_nvfp4_with_256b_alignment() {
        use strassen::weights::{CheckpointResolver, VARENA_PART_ALIGN};
        use tensorfs::format::{
            Body, ClassRef, Config, Dtype, Encoding, Header, Location, Metadata, ObjectRef, Part,
            Tensor as TfTensor, Value,
        };
        fn align_chunk(offset: u64) -> u64 {
            let align = tensorfs::format::ALIGN;
            (offset + align - 1) & !(align - 1)
        }
        fn make_header(lane: QuantLane) -> Header {
            let model = Flux2Model::dev();
            let mut cursor = 0u64;
            let mut tensors = Vec::new();
            for exp in model.expected_tensors() {
                let eff = flux2_tensor_lane(lane, &exp.key);
                let tensor = match eff {
                    QuantLane::Bf16 | QuantLane::Fp16 => {
                        cursor = align_chunk(cursor);
                        let len = Dtype::BF16.byte_len(&exp.shape).unwrap();
                        let loc = Location { chunk: 0, offset: cursor, length: len };
                        cursor += len;
                        TfTensor { key: exp.key, dtype: Dtype::BF16, shape: exp.shape, body: Body::Data(loc) }
                    }
                    QuantLane::Int8ConvRot | QuantLane::Fp8Rowwise => {
                        let rows = exp.shape[0];
                        cursor = align_chunk(cursor);
                        let dt = if eff == QuantLane::Fp8Rowwise { Dtype::F8_E4M3 } else { Dtype::I8 };
                        let w_len = dt.byte_len(&exp.shape).unwrap();
                        let w_part = Part { role: "weight".into(), dtype: dt, shape: exp.shape.clone(), chunk: 0, offset: cursor, length: w_len };
                        cursor = align_chunk(cursor + w_len);
                        let s_len = Dtype::F32.byte_len(&[rows]).unwrap();
                        let s_part = Part { role: "scale".into(), dtype: Dtype::F32, shape: vec![rows], chunk: 0, offset: cursor, length: s_len };
                        cursor += s_len;
                        let mut params = Metadata::new();
                        if eff == QuantLane::Int8ConvRot {
                            params.insert("rotation".into(), Value::Str("kron_regular_h4".into()));
                            params.insert("rotation_size".into(), Value::Int(256));
                        }
                        TfTensor {
                            key: exp.key,
                            dtype: Dtype::BF16,
                            shape: exp.shape,
                            body: Body::Encoded {
                                encoding: Encoding { scheme: eff.scheme_name().unwrap().into(), params },
                                parts: vec![w_part, s_part],
                            },
                        }
                    }
                    QuantLane::Nvfp4 => {
                        let (rows, cols) = (exp.shape[0], exp.shape[1]);
                        cursor = align_chunk(cursor);
                        let w_len = Dtype::F4.byte_len(&exp.shape).unwrap();
                        let w_part = Part { role: "weight".into(), dtype: Dtype::F4, shape: exp.shape.clone(), chunk: 0, offset: cursor, length: w_len };
                        cursor = align_chunk(cursor + w_len);
                        let s_shape = vec![rows, cols / 16];
                        let s_len = Dtype::F8_E4M3.byte_len(&s_shape).unwrap();
                        let s_part = Part { role: "scale".into(), dtype: Dtype::F8_E4M3, shape: s_shape, chunk: 0, offset: cursor, length: s_len };
                        cursor = align_chunk(cursor + s_len);
                        let g_len = Dtype::F32.byte_len(&[1]).unwrap();
                        let g_part = Part { role: "scale_2".into(), dtype: Dtype::F32, shape: vec![1], chunk: 0, offset: cursor, length: g_len };
                        cursor += g_len;
                        let mut params = Metadata::new();
                        params.insert("block_size".into(), Value::Int(16));
                        params.insert("global_scale".into(), Value::Str("multiply".into()));
                        params.insert("nibble_order".into(), Value::Str("low_first".into()));
                        params.insert("scale_layout".into(), Value::Str("row_major".into()));
                        TfTensor {
                            key: exp.key,
                            dtype: Dtype::BF16,
                            shape: exp.shape,
                            body: Body::Encoded {
                                encoding: Encoding { scheme: "nvfp4".into(), params },
                                parts: vec![w_part, s_part, g_part],
                            },
                        }
                    }
                    other => unreachable!("unexpected test lane {other:?}"),
                };
                tensors.push(tensor);
            }
            cursor = align_chunk(cursor);
            let comp = Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.36.0", "Flux2Transformer2DModel"),
                config: Config::new(),
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            };
            Header::new(vec![ObjectRef { sha256: "a".repeat(64), length: cursor }], None, vec![comp], Metadata::new()).unwrap()
        }

        let model = Flux2Model::dev();
        for lane in [QuantLane::Bf16, QuantLane::Int8ConvRot, QuantLane::Fp8Rowwise, QuantLane::Nvfp4] {
            let resolved = CheckpointResolver::resolve(&make_header(lane), &model).unwrap();
            assert_eq!(resolved.total_tensors, 331);
            assert_eq!(resolved.blocks.len(), 56);
            assert_eq!(resolved.dominant_lane, lane);
            for region in std::iter::once(&resolved.pinned).chain(resolved.blocks.iter()) {
                assert_eq!(region.aligned_bytes % VARENA_PART_ALIGN, 0);
                for t in &region.tensors {
                    for p in &t.parts {
                        assert_eq!(p.region_offset % VARENA_PART_ALIGN, 0);
                    }
                }
            }
            if lane == QuantLane::Nvfp4 {
                assert!(resolved.total_stored_bytes * 3 < resolved.total_logical_bytes);
            }
        }
    }

    #[test]
    fn sampling_plan_covers_all_four_regimes_and_warns_on_klein_distilled_guidance() {
        let dev = Flux2Config::dev();
        let klein = Flux2Config::klein_9b();

        // 1. [dev] Base: 28 steps (cm-003 authors' trade-off; never 50), embedded guidance 4.0, no CFG.
        let p_dev = resolve_sampling_plan(&dev, false, None, None);
        assert_eq!(p_dev.regime, Flux2Regime::DevBase);
        assert_eq!(p_dev.steps, 28);
        assert_eq!(p_dev.guidance, Some(4.0));
        assert!(p_dev.use_embedded_guidance);
        assert!(!p_dev.use_cfg);
        assert!(!p_dev.use_turbo_sigmas);
        assert!(p_dev.warnings.is_empty());

        // Authors' recipe table (`cm-003` / Owner decision 2026-12-16):
        // Klein 9B & 4B always run 4 steps at guidance 1.0 even when `turbo == false`.
        for v in [Flux2Variant::Klein9B, Flux2Variant::Klein4B] {
            for turbo in [false, true] {
                let r = flux2_author_recipe(v, turbo);
                assert_eq!(r.steps, 4);
                assert_eq!(r.guidance, 1.0);
                assert!(!r.uses_turbo_lora);
            }
        }
        let r_dev_turbo = flux2_author_recipe(Flux2Variant::Dev, true);
        assert_eq!(r_dev_turbo.steps, 8);
        assert_eq!(r_dev_turbo.guidance, 2.5);
        assert!(r_dev_turbo.uses_turbo_lora);
        let r_dev_base = flux2_author_recipe(Flux2Variant::Dev, false);
        assert_eq!(r_dev_base.steps, 28);
        assert_eq!(r_dev_base.guidance, 4.0);
        assert!(!r_dev_base.uses_turbo_lora);

        // 2. [dev] Turbo: 8 TURBO_SIGMAS, embedded guidance 2.5, no CFG.
        let p_turbo = resolve_sampling_plan(&dev, true, None, None);
        assert_eq!(p_turbo.regime, Flux2Regime::DevTurbo);
        assert_eq!(p_turbo.steps, 8);
        assert_eq!(p_turbo.guidance, Some(2.5));
        assert!(p_turbo.use_embedded_guidance);
        assert!(!p_turbo.use_cfg);
        assert!(p_turbo.use_turbo_sigmas);
        assert!(p_turbo.warnings.is_empty());

        // 3. [klein] Base: 50 steps, CFG 4.0, guidance_embeds = false.
        let p_kb = resolve_sampling_plan(&klein, false, None, None);
        assert_eq!(p_kb.regime, Flux2Regime::KleinBase);
        assert_eq!(p_kb.steps, 50);
        assert_eq!(p_kb.guidance, Some(4.0));
        assert!(!p_kb.use_embedded_guidance);
        assert!(p_kb.use_cfg);
        assert!(!p_kb.use_turbo_sigmas);
        assert!(p_kb.warnings.is_empty());

        // 4. [klein] Distilled: 4 steps, no CFG, no guidance, warns if guidance passed!
        let p_kd = resolve_sampling_plan(&klein, true, None, None);
        assert_eq!(p_kd.regime, Flux2Regime::KleinDistilled);
        assert_eq!(p_kd.steps, 4);
        assert_eq!(p_kd.guidance, None);
        assert!(!p_kd.use_embedded_guidance);
        assert!(!p_kd.use_cfg);
        assert!(!p_kd.use_turbo_sigmas);
        assert!(p_kd.warnings.is_empty());

        let p_kd_warn = resolve_sampling_plan(&klein, true, None, Some(3.5));
        assert_eq!(p_kd_warn.guidance, None);
        assert!(!p_kd_warn.use_cfg);
        assert_eq!(p_kd_warn.warnings.len(), 1);
        assert!(p_kd_warn.warnings[0].contains("distilled takes no guidance"));
    }

    #[test]
    fn start_latent_noising_and_truncated_denoise_schedule_for_upscale() {
        let base_sched = flux2_schedule(50, 4096, None);
        assert_eq!(base_sched.len(), 51);
        assert_eq!(base_sched[0], 1.0);
        assert_eq!(*base_sched.last().unwrap(), 0.0);
        assert!(base_sched.windows(2).all(|w| w[0] > w[1] && w[1].is_finite()));

        let turbo_sched = flux2_schedule(
            FLUX2_TURBO_DEFAULT_STEPS,
            4096,
            Some(&FLUX2_TURBO_SIGMAS),
        );
        assert_eq!(turbo_sched.len(), 9);
        assert_eq!(turbo_sched[0], 1.0);
        assert_eq!(*turbo_sched.last().unwrap(), 0.0);
        assert!(turbo_sched.windows(2).all(|w| w[0] > w[1]));

        // denoise = 0.6 -> [0.6, *(t for t in timesteps if t < 0.6)]
        let trunc = truncate_schedule_for_denoise(&turbo_sched, 0.6).unwrap();
        assert_eq!(trunc[0], 0.6);
        assert_eq!(*trunc.last().unwrap(), 0.0);
        let expected_tail: Vec<f64> = turbo_sched.iter().copied().filter(|&t| t < 0.6).collect();
        assert_eq!(&trunc[1..], expected_tail.as_slice());
        assert!(trunc.len() < turbo_sched.len());
        for w in trunc.windows(2) {
            assert!(w[0] > w[1], "truncated schedule must strictly decrease");
        }

        // denoise = 1.0 preserves full schedule untouched.
        assert_eq!(
            truncate_schedule_for_denoise(&turbo_sched, 1.0).unwrap(),
            turbo_sched
        );
        // Invalid denoise rejected.
        assert!(truncate_schedule_for_denoise(&turbo_sched, 0.0).is_err());
        assert!(truncate_schedule_for_denoise(&turbo_sched, -0.2).is_err());
        assert!(truncate_schedule_for_denoise(&turbo_sched, 1.1).is_err());

        // Exact bf16((1 - t0) * start_f32 + t0 * noise_f32) arithmetic check.
        let start_vals = [1.0f32, -0.5, 2.0, 0.25];
        let noise_vals = [-1.0f32, 0.5, 0.0, -0.75];
        let to_bf16 = |vals: &[f32]| -> Vec<u8> {
            vals.iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect()
        };
        let start_b = to_bf16(&start_vals);
        let noise_b = to_bf16(&noise_vals);

        assert_eq!(noise_start_latent_bf16(&start_b, &noise_b, 0.0).unwrap(), start_b);
        assert_eq!(noise_start_latent_bf16(&start_b, &noise_b, 1.0).unwrap(), noise_b);

        let mixed_b = noise_start_latent_bf16(&start_b, &noise_b, 0.6).unwrap();
        let mixed_f32_b = noise_start_latent_f32_to_bf16(&start_vals, &noise_b, 0.6).unwrap();
        assert_eq!(mixed_b, mixed_f32_b);
        for (i, &chunk) in mixed_b.as_chunks::<2>().0.iter().enumerate() {
            let got = bf16_bits_to_f32(u16::from_le_bytes(chunk));
            let expected = bf16_bits_to_f32(f32_to_bf16_bits(
                0.4f32 * start_vals[i] + 0.6f32 * noise_vals[i],
            ));
            assert_eq!(got, expected, "mismatch at elem {i}");
        }
    }

    #[test]
    fn turbo_lora_target_refuses_klein_and_accepts_dev() {
        assert!(validate_turbo_lora_target(&Flux2Config::klein_9b()).is_err());
        assert!(validate_turbo_lora_target(&Flux2Config::klein_4b()).is_err());
        assert!(validate_turbo_lora_target(&Flux2Config::dev()).is_ok());
    }

    #[test]
    fn quantized_embedders_manifest_marks_embedders_and_modulations_quantizable() {
        let model = Flux2Model::dev();
        let expected = model.expected_tensors();

        for key in [
            "context_embedder.weight",
            "double_stream_modulation_img.linear.weight",
            "double_stream_modulation_txt.linear.weight",
            "single_stream_modulation.linear.weight",
            "norm_out.linear.weight",
        ] {
            let entry = expected
                .iter()
                .find(|t| t.key == key)
                .unwrap_or_else(|| panic!("missing expected tensor {key}"));
            assert!(
                entry.quantizable,
                "FLUX.2 {key} must accept quantized checkpoints (e.g. flux-2-dev@0.1.0 Int8ConvRot)"
            );
        }
    }

    #[test]
    fn synthetic_bf16_weights_pack_all_variants_cleanly() {
        use strassen::weights::CheckpointResolver;
        for (config, expected_blocks, expected_tensors) in [
            (Flux2Config::klein_4b(), 25, 9 + 5 * 16 + 20 * 4),
            (Flux2Config::klein_9b(), 32, 9 + 8 * 16 + 24 * 4),
            (Flux2Config::dev(), 56, 331),
        ] {
            let weights = CheckpointResolver::synthetic_bf16(&Flux2Model::new(config)).unwrap();
            assert_eq!(weights.blocks.len(), expected_blocks);
            assert_eq!(weights.total_tensors, expected_tensors);
            assert_eq!(weights.pinned.aligned_bytes % 256, 0);
            for b in &weights.blocks {
                assert_eq!(b.aligned_bytes % 256, 0);
            }
        }
    }

    #[test]
    fn synthetic_int8_convrot_cuts_stored_weight_bytes_by_nearly_half() {
        use strassen::weights::CheckpointResolver;
        let model = Flux2Model::klein_4b();
        let bf16 = CheckpointResolver::synthetic_bf16(&model).unwrap();
        let int8 = CheckpointResolver::synthetic_int8_convrot(&model).unwrap();
        assert_eq!(int8.blocks.len(), 25);
        assert_eq!(int8.dominant_lane, strassen::QuantLane::Int8ConvRot);
        assert!(int8.total_stored_bytes * 2 < bf16.total_stored_bytes * 11 / 10);
        for b in &int8.blocks {
            assert_eq!(b.aligned_bytes % 256, 0);
        }
    }
}
