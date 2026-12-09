//! FLUX.2 flagship DiT topology (`Flux2Transformer2DModel` — `[dev]`, `[klein] 9B`,
//! and `[klein] 4B`) built cleanly on `strassen::v1` (`#![forbid(unsafe_code)]`).
//!
//! Single source of truth: [`Flux2Transformer::load`] drives both live execution
//! (CPU & CUDA with automatic VMM streaming and per-block `StepGraph` capture/replay)
//! and offline checkpoint manifests ([`Flux2Model::expected_tensors`] / [`Flux2Model::block_groups`]).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod reference;
pub mod runner;

use std::collections::BTreeMap;
use std::sync::Arc;

use sdxl::png::{convert_bytes_to_bf16, convert_bytes_to_f32};
use sdxl::vae::{
    VaeConfig, VaeDecoder, VaeEncoder, VaeTileConfig, flux2_patchify_bn_f32,
    flux2_unpatchify_bn_f32,
};
use serde::{Deserialize, Serialize};
use strassen_media::image::{
    PixelIntegrityStats, check_finite_rgb, encode_png_rgb, f32_chw_to_rgb_u8,
};
use tensorfs::format::Component;
use tensorfs::store::Checkpoint;

#[cfg(feature = "cuda")]
use strassen::adapter::{AttentionBackend, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::graph::BlockGraphSpec;
use strassen::kernels::{BlockKernelOp, QuantLane};
use strassen::model::{
    GenerateOutput, GenerateRequest, Pipeline, ReferenceMedia, ReferenceRole, RunCallbacks,
    TaskKind,
};
use strassen::models::{
    BlockGroupKind, BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor, ModelFamily,
};
use strassen::nn::{
    self, AttnSpec, Attention, LayerNorm, Linear, LinearPrologue, RMSNorm, RopeLayout, RopeTable,
};
use strassen::scheduler::{
    FlowScheduleKind, bf16_bits_to_f32, build_schedule, f32_to_bf16_bits,
};
use strassen::v1::adapter::{
    LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet, LoraTensorRole, parse_lora_key,
};
use strassen::v1::graph::{StepGraph, geometry_hash};
use strassen::v1::tensor::{DType, Layout, Tensor};
use strassen::v1::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightManifest};

pub use crate::reference::{
    MAX_PIXELS, MAX_REFERENCE_ASPECT, MAX_REFERENCES, MAX_SIDE, MIN_PIXELS, MIN_SIDE,
    MULTI_REFERENCE_PIXELS, MentionRewriteResult, ReferencePrepPlan, SINGLE_REFERENCE_PIXELS,
    UPSCALE_PROMPT, center_crop_rgb, fit_canvas_size, plan_reference_prep, prepare_reference_rgb,
    prepare_reference_size, resize_rgb_lanczos, rewrite_prompt_mentions, validate_canvas_size,
};
pub use strassen::scheduler::FLUX2_TURBO_SIGMAS;

/// Pixels per packed latent token (VAE 8× spatial downsample × 2×2 patchify).
pub const FLUX2_PATCH_PX: u32 = 16;
/// Reference image time step spacing (`packages/flux-2/flux_2/model.py::REFERENCE_TIME`).
pub const FLUX2_REFERENCE_TIME_STEP: u32 = 10;
/// 4D RoPE base frequency (`theta`) and per-axis rotary dimensions `(t, h, w, l)`.
pub const FLUX2_ROPE_THETA: f64 = 2000.0;
pub const FLUX2_ROPE_AXES_DIMS: [usize; 4] = [32, 32, 32, 32];
/// Max prompt token count (`packages/flux-2/flux_2/model.py::MAX_TOKENS`).
pub const FLUX2_MAX_TEXT_TOKENS: u32 = 512;
/// Canonical repo identifier for fal's rank-256 FLUX.2 `[dev]` Turbo LoRA.
pub const FLUX2_TURBO_LORA_REPO: &str = "fal/flux-2-dev-turbo@0.2.0";
/// Default denoising steps per FLUX.2 regime (`packages/flux-2/flux_2/__init__.py::_generate`).
pub const FLUX2_DEV_DEFAULT_STEPS: usize = 50;
pub const FLUX2_TURBO_DEFAULT_STEPS: usize = 8;
pub const FLUX2_KLEIN_BASE_DEFAULT_STEPS: usize = 50;
pub const FLUX2_KLEIN_DISTILLED_DEFAULT_STEPS: usize = 4;
/// Default guidance scales per FLUX.2 regime.
pub const FLUX2_DEV_DEFAULT_GUIDANCE: f32 = 4.0;
pub const FLUX2_TURBO_DEFAULT_GUIDANCE: f32 = 2.5;
pub const FLUX2_KLEIN_BASE_DEFAULT_GUIDANCE: f32 = 4.0;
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
            if let Some(idx) = t
                .key
                .strip_prefix("transformer_blocks.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(s, _)| s.parse::<usize>().ok())
            {
                max_d = Some(max_d.map_or(idx, |m: usize| m.max(idx)));
            } else if let Some(idx) = t
                .key
                .strip_prefix("single_transformer_blocks.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(s, _)| s.parse::<usize>().ok())
            {
                max_s = Some(max_s.map_or(idx, |m: usize| m.max(idx)));
            }
            if t.key.starts_with("time_guidance_embed.guidance_embedder.") {
                has_g = true;
            }
            match (t.key.as_str(), t.shape.as_slice()) {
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
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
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

/// 4D RoPE position IDs `(t, h, w, l)` for a packed image latent grid.
pub fn grid_position_ids(rows: u32, cols: u32, time: u32) -> Vec<[u32; 4]> {
    let mut ids = Vec::with_capacity((rows as usize) * (cols as usize));
    for r in 0..rows {
        for c in 0..cols {
            ids.push([time, r, c, 0]);
        }
    }
    ids
}

/// 4D RoPE position IDs `(0, 0, 0, l)` for text conditioning tokens.
pub fn text_position_ids(length: u32) -> Vec<[u32; 4]> {
    (0..length).map(|l| [0, 0, 0, l]).collect()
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
                let io = self.to_out.forward(in_s, &attn_out.narrow(0, txt_tokens, img_tokens)?)?;
                nn::gate_residual_in_place(in_s, &mut img, &io, Some(&im[2]))?;
                let to = self.to_add_out.forward(in_s, &attn_out.narrow(0, 0, txt_tokens)?)?;
                nn::gate_residual_in_place(in_s, &mut txt, &to, Some(&tm[2]))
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
            let o_img = self.ff_out.forward_with_prologue(
                s,
                &h_img,
                LinearPrologue::SwiGlu { gate_first: true },
            )?;
            nn::gate_residual_in_place(s, &mut img, &o_img, Some(&im[5]))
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
            let o_txt = self.ff_ctx_out.forward_with_prologue(
                s,
                &h_txt,
                LinearPrologue::SwiGlu { gate_first: true },
            )?;
            nn::gate_residual_in_place(s, &mut txt, &o_txt, Some(&tm[5]))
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
            let attn_out = s.scoped_out([seq, d], DType::Bf16, |in_s, out| {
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
                nn::copy_into(in_s, &attn, out)
            })?;
            let mlp_act = nn::swiglu(s, &qkv_mlp.narrow(1, 3 * d, 2 * ff)?, true)?;
            let concat = Tensor::cat(s, &[&attn_out, &mlp_act], 1)?;
            let out = self.to_out.forward(s, &concat)?;
            nn::gate_residual_in_place(s, joint_hidden, &out, Some(&sm[2]))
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

/// The four FLUX.2 execution regimes (`packages/flux-2/flux_2/__init__.py::_generate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Flux2Regime {
    /// FLUX.2 `[dev]` Base: 50 steps, embedded `guidance = 4.0`, no CFG.
    DevBase,
    /// FLUX.2 `[dev]` Turbo (`fal/flux-2-dev-turbo@0.2.0`): 8 `FLUX2_TURBO_SIGMAS`, embedded
    /// `guidance = 2.5`, rank-256 PEFT LoRA, no CFG.
    DevTurbo,
    /// FLUX.2 `[klein]` Base (9B / 4B): 50 steps, CFG `uncond + guidance * (cond - uncond)`
    /// (`guidance = 4.0`), `guidance_embeds = false`.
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
    if !denoise.is_finite() || denoise <= 0.0 || denoise > 1.0 {
        return Err(Flux2Error::Config(format!(
            "denoise must be finite and in (0, 1], got {denoise}"
        )));
    }
    if timesteps.len() < 2 {
        return Err(Flux2Error::Config(format!(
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

/// Rectified-flow img2img / `upscale` start latent noising matching Python `Flux2.denoise`:
/// `x = bf16((1.0 - t0) * start_f32 + t0 * noise_f32)`.
pub fn noise_start_latent_bf16(
    start_bf16: &[u8],
    noise_bf16: &[u8],
    t0: f64,
) -> strassen::Result<Vec<u8>> {
    if !t0.is_finite() || !(0.0..=1.0).contains(&t0) {
        return Err(strassen::Error::Config(format!(
            "start noising timestep t0 must be in [0, 1], got {t0}"
        )));
    }
    if start_bf16.len() != noise_bf16.len() || !start_bf16.len().is_multiple_of(2) {
        return Err(strassen::Error::Config(format!(
            "start_bf16 ({} B) and noise_bf16 ({} B) must have equal even byte lengths",
            start_bf16.len(),
            noise_bf16.len()
        )));
    }
    let keep = (1.0 - t0) as f32;
    let add = t0 as f32;
    let mut out = Vec::with_capacity(start_bf16.len());
    for (&s_b, &n_b) in start_bf16
        .as_chunks::<2>()
        .0
        .iter()
        .zip(noise_bf16.as_chunks::<2>().0.iter())
    {
        let s = bf16_bits_to_f32(u16::from_le_bytes(s_b));
        let n = bf16_bits_to_f32(u16::from_le_bytes(n_b));
        out.extend_from_slice(&f32_to_bf16_bits(keep * s + add * n).to_le_bytes());
    }
    Ok(out)
}

/// Rectified-flow img2img / `upscale` start latent noising directly from f32 start latents
/// (`flux2_patchify_bn_f32`) and BF16 Gaussian noise: `x = bf16((1.0 - t0) * start_f32 + t0 * noise_f32)`.
pub fn noise_start_latent_f32_to_bf16(
    start_f32: &[f32],
    noise_bf16: &[u8],
    t0: f64,
) -> strassen::Result<Vec<u8>> {
    if !t0.is_finite() || !(0.0..=1.0).contains(&t0) {
        return Err(strassen::Error::Config(format!(
            "start noising timestep t0 must be in [0, 1], got {t0}"
        )));
    }
    if start_f32.len() * 2 != noise_bf16.len() {
        return Err(strassen::Error::Config(format!(
            "start_f32 ({} elems) does not match noise_bf16 ({} B)",
            start_f32.len(),
            noise_bf16.len()
        )));
    }
    let keep = (1.0 - t0) as f32;
    let add = t0 as f32;
    let mut out = Vec::with_capacity(noise_bf16.len());
    for (&s, &n_b) in start_f32.iter().zip(noise_bf16.as_chunks::<2>().0.iter()) {
        let n = bf16_bits_to_f32(u16::from_le_bytes(n_b));
        out.extend_from_slice(&f32_to_bf16_bits(keep * s + add * n).to_le_bytes());
    }
    Ok(out)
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

/// Load fal's FLUX.2 `[dev]` Turbo PEFT LoRA (`transformer.<path>.lora_A/B.weight`)
/// from a `.safetensors` byte buffer into a [`LoraAdapter`].
pub fn load_flux2_turbo_lora_from_safetensors(
    bytes: &[u8],
    strength: f32,
) -> strassen::Result<LoraAdapter> {
    let adapter = LoraAdapter::from_safetensors_bytes(FLUX2_TURBO_LORA_REPO, bytes, strength)?;
    if adapter.is_empty() {
        return Err(strassen::Error::Weights(format!(
            "{FLUX2_TURBO_LORA_REPO}: safetensors contained no LoRA layers"
        )));
    }
    Ok(adapter)
}

/// Load fal's FLUX.2 `[dev]` Turbo PEFT LoRA from a TensorFS [`Checkpoint`]'s `"transformer"`
/// component (`flux2.lora`, `packages/flux-2/flux_2/turbo.py::TurboGraph`).
pub fn load_flux2_turbo_lora_from_checkpoint(
    checkpoint: &Checkpoint,
    strength: f32,
) -> strassen::Result<LoraAdapter> {
    if !strength.is_finite() {
        return Err(strassen::Error::Weights(format!(
            "{FLUX2_TURBO_LORA_REPO}: non-finite strength {strength}"
        )));
    }
    let comp = checkpoint
        .component("transformer")
        .map_err(|e| strassen::Error::Weights(format!("Turbo LoRA missing 'transformer' component: {e}")))?;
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
            .read("transformer", &t.key)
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
            "{FLUX2_TURBO_LORA_REPO}: checkpoint 'transformer' component has no LoRA factors"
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

/// Validate `[dev]` target and eagerly bake fal's Turbo LoRA [`LoraSet`] into BF16 transformer
/// linear weights (`transformer.<path>.lora_A/B.weight`).
pub fn bake_flux2_turbo_lora_into_bf16_weights(
    cfg: &Flux2Config,
    loras: &LoraSet,
    weights: &BTreeMap<String, Vec<u8>>,
) -> strassen::Result<BTreeMap<String, Vec<u8>>> {
    validate_turbo_lora_target(cfg)?;
    bake_flux2_lora_into_bf16_weights(cfg, loras, weights)
}

// ============================================================================
// Wired AutoencoderKLFlux2 (sdxl::vae::{VaeEncoder, VaeDecoder, patchify/unpatchify, tiled})
// ============================================================================

/// Packed BF16 reference tokens and 4D RoPE `(t, h, w, l)` coordinates (`t = 10 * (1 + i)`).
#[derive(Debug, Clone)]
pub struct EncodedReferences {
    pub tokens_bf16: Vec<u8>,
    pub total_tokens: usize,
    pub position_ids: Vec<[u32; 4]>,
    pub per_ref_grids: Vec<(u32, u32)>,
}

/// Decoded FLUX.2 RGB8 image after [`check_finite_rgb`] integrity verification.
#[derive(Debug, Clone)]
pub struct DecodedFlux2Image {
    pub rgb8: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub stats: PixelIntegrityStats,
}

impl DecodedFlux2Image {
    /// Encode interleaved 8-bit RGB pixels into a standard PNG byte stream.
    pub fn to_png_bytes(&self) -> strassen::Result<Vec<u8>> {
        encode_png_rgb(&self.rgb8, self.width, self.height)
            .map_err(|e| strassen::Error::Kernel(e.to_string()))
    }
}

/// Wired `AutoencoderKLFlux2` encoder + tiled decoder + BN stats backed by `sdxl::vae`.
#[derive(Debug)]
pub struct Flux2Vae {
    pub config: VaeConfig,
    encoder: Option<VaeEncoder>,
    decoder: Option<VaeDecoder>,
    bn_mean: Option<Vec<f32>>,
    bn_var: Option<Vec<f32>>,
}

impl Flux2Vae {
    /// Construct a [`Flux2Vae`] from pre-loaded [`VaeEncoder`] / [`VaeDecoder`] and optional
    /// FLUX.2 BatchNorm `running_mean` / `running_var` statistics (`[packed_latent_channels]`).
    pub fn new(
        config: VaeConfig,
        encoder: Option<VaeEncoder>,
        decoder: Option<VaeDecoder>,
        bn_mean: Option<Vec<f32>>,
        bn_var: Option<Vec<f32>>,
    ) -> strassen::Result<Self> {
        let packed = config.packed_latent_channels() as usize;
        if let Some(ref m) = bn_mean
            && m.len() != packed
        {
            return Err(strassen::Error::Config(format!(
                "Flux2Vae bn_mean length {} != packed_latent_channels {packed}",
                m.len()
            )));
        }
        if let Some(ref v) = bn_var
            && v.len() != packed
        {
            return Err(strassen::Error::Config(format!(
                "Flux2Vae bn_var length {} != packed_latent_channels {packed}",
                v.len()
            )));
        }
        Ok(Self {
            config,
            encoder,
            decoder,
            bn_mean,
            bn_var,
        })
    }

    /// Load `AutoencoderKLFlux2` encoder, decoder, and `bn.running_{mean,var}` from a TensorFS
    /// [`Checkpoint`]'s `"vae"` component (runs on both CPU and CUDA).
    pub fn from_checkpoint(engine: Arc<Engine>, checkpoint: Arc<Checkpoint>) -> strassen::Result<Self> {
        Self::from_checkpoint_parts(engine, checkpoint, true, true)
    }

    /// Load only the `AutoencoderKLFlux2` encoder + `bn.running_{mean,var}` from a TensorFS
    /// [`Checkpoint`]'s `"vae"` component (skipping decoder weights when only encoding references).
    pub fn encoder_from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
    ) -> strassen::Result<Self> {
        Self::from_checkpoint_parts(engine, checkpoint, true, false)
    }

    fn from_checkpoint_parts(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        load_encoder: bool,
        load_decoder: bool,
    ) -> strassen::Result<Self> {
        let comp = checkpoint
            .component("vae")
            .map_err(|e| strassen::Error::Weights(format!("checkpoint missing 'vae' component: {e}")))?;
        let config = VaeConfig::from_component(comp)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;

        let mut bn_mean = None;
        let mut bn_var = None;
        if config.has_batch_norm {
            for (key, slot) in [
                ("bn.running_mean", &mut bn_mean),
                ("bn.running_var", &mut bn_var),
            ] {
                if let Some(t) = comp.tensors.iter().find(|t| t.key == key) {
                    let raw = checkpoint
                        .read("vae", key)
                        .map_err(|e| strassen::Error::Weights(format!("read vae.{key}: {e}")))?;
                    let vals = convert_bytes_to_f32(t.dtype.name(), &raw)
                        .map_err(|e| strassen::Error::Weights(format!("decode vae.{key}: {e}")))?;
                    *slot = Some(vals);
                }
            }
        }

        let has_encoder = load_encoder && comp.tensors.iter().any(|t| t.key.starts_with("encoder."));
        let has_decoder = load_decoder && comp.tensors.iter().any(|t| t.key.starts_with("decoder."));

        #[cfg(feature = "cuda")]
        if engine.is_cuda() {
            let encoder = if has_encoder {
                let l = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(&checkpoint),
                    "vae",
                    QuantPolicy::force_bf16(),
                )?;
                Some(VaeEncoder::load(config.clone(), &l)?)
            } else {
                None
            };
            let decoder = if has_decoder {
                let l = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(&checkpoint),
                    "vae",
                    QuantPolicy::force_bf16(),
                )?;
                Some(VaeDecoder::load(config.clone(), &l)?)
            } else {
                None
            };
            return Self::new(config, encoder, decoder, bn_mean, bn_var);
        }

        let mut host_map = BTreeMap::new();
        for t in &comp.tensors {
            let raw = checkpoint
                .read("vae", &t.key)
                .map_err(|e| strassen::Error::Weights(format!("read vae.{}: {e}", t.key)))?;
            let bytes = if t.key == "bn.num_batches_tracked" {
                raw
            } else if t.key == "bn.running_mean" || t.key == "bn.running_var" {
                let vals = convert_bytes_to_f32(t.dtype.name(), &raw)
                    .map_err(|e| strassen::Error::Weights(format!("convert vae.{}: {e}", t.key)))?;
                vals.into_iter().flat_map(f32::to_le_bytes).collect()
            } else {
                convert_bytes_to_bf16(t.dtype.name(), &raw)
                    .map_err(|e| strassen::Error::Weights(format!("convert vae.{}: {e}", t.key)))?
            };
            host_map.insert(t.key.clone(), bytes);
        }
        let encoder = if has_encoder {
            let l = WeightLoader::from_host_bytes_map_on_engine(
                Arc::clone(&engine),
                host_map.clone(),
                0,
            );
            Some(VaeEncoder::load(config.clone(), &l)?)
        } else {
            None
        };
        let decoder = if has_decoder {
            let l = WeightLoader::from_host_bytes_map_on_engine(engine, host_map, 0);
            Some(VaeDecoder::load(config.clone(), &l)?)
        } else {
            None
        };
        Self::new(config, encoder, decoder, bn_mean, bn_var)
    }

    /// Pixels per packed latent token (`spatial_scale_factor * patch_size`; `16` for production FLUX.2).
    #[inline]
    pub fn patch_px(&self) -> u32 {
        self.config.spatial_scale_factor() * (self.config.patch_size as u32)
    }

    #[inline]
    pub fn has_encoder(&self) -> bool {
        self.encoder.is_some()
    }

    #[inline]
    pub fn has_decoder(&self) -> bool {
        self.decoder.is_some()
    }

    /// Encode one interleaved RGB8 image (`[height, width, 3]`) through `AutoencoderKLFlux2`
    /// posterior mode + 2×2 patchify + BatchNorm normalization into packed BF16 tokens
    /// (`[rows * cols, z_channels * 4]`). Returns `(tokens_bf16, rows, cols)`.
    pub fn encode_rgb8_to_tokens(
        &self,
        ctx: &StepCtx,
        rgb8: &[u8],
        width: u32,
        height: u32,
    ) -> strassen::Result<(Vec<u8>, u32, u32)> {
        let encoder = self.encoder.as_ref().ok_or_else(|| {
            strassen::Error::Unsupported("Flux2Vae was loaded without an encoder".into())
        })?;
        let patch_px = self.patch_px();
        if width == 0
            || height == 0
            || !width.is_multiple_of(patch_px)
            || !height.is_multiple_of(patch_px)
        {
            return Err(strassen::Error::Config(format!(
                "Flux2Vae::encode_rgb8_to_tokens expects non-zero multiples of {patch_px}, got {width}x{height}"
            )));
        }
        let hw = (width as usize) * (height as usize);
        if rgb8.len() != hw * 3 {
            return Err(strassen::Error::Config(format!(
                "RGB8 buffer length {} != expected {} for {width}x{height}x3",
                rgb8.len(),
                hw * 3
            )));
        }

        // Interleaved RGB8 [H, W, 3] -> planar NCHW f32 in [-1.0, 1.0].
        let mut chw = vec![0.0_f32; 3 * hw];
        for p in 0..hw {
            chw[p] = f32::from(rgb8[p * 3]) / 127.5 - 1.0;
            chw[hw + p] = f32::from(rgb8[p * 3 + 1]) / 127.5 - 1.0;
            chw[2 * hw + p] = f32::from(rgb8[p * 3 + 2]) / 127.5 - 1.0;
        }

        let mean_f32 = ctx.scope(|s| {
            let rgb_t = s
                .from_host_f32_as_bf16(&chw, [1, 3, height as usize, width as usize])?
                .with_layout(Layout::Nchw);
            let lat_t = encoder.encode_nchw(s, &rgb_t, false)?;
            s.to_host_f32(&lat_t)
        })?;

        let rows = height / patch_px;
        let cols = width / patch_px;
        let packed_f32 = flux2_patchify_bn_f32(
            &mean_f32,
            self.bn_mean.as_deref(),
            self.bn_var.as_deref(),
            rows as usize,
            cols as usize,
            self.config.latent_channels as usize,
            self.config.batch_norm_eps,
        );
        let mut tokens_bf16 = Vec::with_capacity(packed_f32.len() * 2);
        for v in packed_f32 {
            tokens_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        Ok((tokens_bf16, rows, cols))
    }

    /// Encode up to [`MAX_REFERENCES`] RGB8 reference images into one concatenated BF16 token
    /// sequence with 4D RoPE coordinates placed at `t = 10 * (1 + i)` (`reference_time_index`).
    pub fn encode_references(
        &self,
        ctx: &StepCtx,
        references: &[(&[u8], u32, u32)],
        preprocess: bool,
    ) -> strassen::Result<EncodedReferences> {
        let count = references.len().min(MAX_REFERENCES);
        let mut tokens_bf16 = Vec::new();
        let mut position_ids = Vec::new();
        let mut per_ref_grids = Vec::with_capacity(count);
        let mut total_tokens = 0usize;

        for (idx, &(rgb, w, h)) in references.iter().take(count).enumerate() {
            let (prep_rgb, pw, ph) = if preprocess {
                prepare_reference_rgb(rgb, w, h, count)
                    .map_err(|e| strassen::Error::Config(e.to_string()))?
            } else {
                (rgb.to_vec(), w, h)
            };
            let (tok_bytes, rows, cols) = self.encode_rgb8_to_tokens(ctx, &prep_rgb, pw, ph)?;
            tokens_bf16.extend_from_slice(&tok_bytes);
            position_ids.extend(grid_position_ids(
                rows,
                cols,
                reference_time_index(idx as u32),
            ));
            per_ref_grids.push((rows, cols));
            total_tokens += (rows as usize) * (cols as usize);
        }

        Ok(EncodedReferences {
            tokens_bf16,
            total_tokens,
            position_ids,
            per_ref_grids,
        })
    }

    /// Decode packed BF16 tokens `[rows * cols, z_channels * 4]` via [`flux2_unpatchify_bn_f32`],
    /// [`VaeDecoder::decode_tiled`], and [`check_finite_rgb`] into verified interleaved RGB8 pixels.
    pub fn decode_tokens_to_rgb8(
        &self,
        ctx: &StepCtx,
        tokens_bf16: &[u8],
        rows: u32,
        cols: u32,
        tile: VaeTileConfig,
    ) -> strassen::Result<DecodedFlux2Image> {
        let decoder = self.decoder.as_ref().ok_or_else(|| {
            strassen::Error::Unsupported("Flux2Vae was loaded without a decoder".into())
        })?;
        let z_c = self.config.latent_channels as usize;
        let packed_c = self.config.packed_latent_channels() as usize;
        let expected_bytes = (rows as usize) * (cols as usize) * packed_c * 2;
        if rows == 0 || cols == 0 || tokens_bf16.len() != expected_bytes {
            return Err(strassen::Error::Config(format!(
                "Flux2Vae::decode_tokens_to_rgb8: got {} B, expected {expected_bytes} B for ({rows}x{cols}x{packed_c})",
                tokens_bf16.len()
            )));
        }

        let tokens_f32: Vec<f32> = tokens_bf16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect();
        let unpatched = flux2_unpatchify_bn_f32(
            &tokens_f32,
            self.bn_mean.as_deref(),
            self.bn_var.as_deref(),
            rows as usize,
            cols as usize,
            z_c,
            self.config.batch_norm_eps,
        );

        let h_lat = (rows as usize) * self.config.patch_size;
        let w_lat = (cols as usize) * self.config.patch_size;
        let rgb_f32 = ctx.scope(|s| {
            let z_t = s
                .from_host_f32_as_bf16(&unpatched, [1, z_c, h_lat, w_lat])?
                .with_layout(Layout::Nchw);
            let dec_t = decoder.decode_tiled(s, &z_t, false, tile)?;
            s.to_host_f32(&dec_t)
        })?;

        check_finite_rgb(&rgb_f32).map_err(|e| strassen::Error::Kernel(e.to_string()))?;

        let scale = self.config.decoder_spatial_scale_factor();
        let height = (h_lat as u32) * scale;
        let width = (w_lat as u32) * scale;
        let (rgb8, stats) = f32_chw_to_rgb_u8(&rgb_f32, width, height)
            .map_err(|e| strassen::Error::Kernel(e.to_string()))?;
        Ok(DecodedFlux2Image {
            rgb8,
            width,
            height,
            stats,
        })
    }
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
        let geom = geometry_hash(&[
            target_img_tokens,
            ref_tokens,
            txt_tokens,
            d,
            usize::from(state.pred_uncond.is_some()),
        ]);

        if ref_tokens > 0 && state.ref_latents.is_none() {
            return Err(strassen::Error::Config(
                "Flux2StepState has ref_tokens > 0 but ref_latents is None".into(),
            ));
        }

        ctx.begin_step();

        // 1. Pinned shared prefix: time/guidance embedders, shared AdaLN modulations, input projs.
        let t_bytes = runner::timestep_sinusoidal_bf16(timestep, td);
        ctx.upload_bf16_into(&mut state.t_sin, &t_bytes)?;
        if let (Some(g), Some(g_sin)) = (guidance, state.g_sin.as_mut()) {
            let g_bytes = runner::timestep_sinusoidal_bf16(g, td);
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
}

/// Standard [`strassen::model::Pipeline`] implementation for FLUX.2
/// (`TextToImage`, `ImageEdit`, and `Upscale`) with wired `AutoencoderKLFlux2` encoder/decoder,
/// multi-reference token concatenation, Klein Base CFG, and `[dev]` Turbo LoRA support.
pub struct Flux2Pipeline {
    engine: Arc<Engine>,
    transformer: Flux2Transformer,
    vae: Option<Flux2Vae>,
    tile_config: VaeTileConfig,
    loras: Arc<LoraSet>,
    turbo_lora: Option<LoraAdapter>,
    start_denoise_override: Option<f64>,
    variant_label: String,
    use_graphs: bool,
    rope_axes_dims: Vec<usize>,
}

impl Flux2Pipeline {
    pub fn new(engine: Arc<Engine>, transformer: Flux2Transformer, use_graphs: bool) -> Self {
        let variant_label = Flux2Model::new(transformer.config.clone()).variant_name();
        let hd = transformer.config.attention_head_dim as usize;
        let rope_axes_dims = if hd == FLUX2_ROPE_AXES_DIMS.iter().sum::<usize>() {
            FLUX2_ROPE_AXES_DIMS.to_vec()
        } else {
            let per = (hd / 4).max(2) & !1;
            let rem = hd.saturating_sub(per * 3);
            vec![per, per, per, rem]
        };
        Self {
            engine,
            transformer,
            vae: None,
            tile_config: VaeTileConfig::default(),
            loras: LoraSet::empty_arc(),
            turbo_lora: None,
            start_denoise_override: None,
            variant_label,
            use_graphs,
            rope_axes_dims,
        }
    }

    /// Attach a wired `AutoencoderKLFlux2` ([`Flux2Vae`]) for encoding reference/`start` images
    /// and tiled decoding + [`check_finite_rgb`] -> RGB8/PNG output.
    pub fn with_vae(mut self, vae: Flux2Vae) -> Self {
        self.vae = Some(vae);
        self
    }

    /// Configure spatial tiling for [`VaeDecoder::decode_tiled`].
    pub fn with_tile_config(mut self, tile_config: VaeTileConfig) -> Self {
        self.tile_config = tile_config;
        self
    }

    /// Attach a runtime [`LoraSet`] applied on every generation request.
    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.loras = loras;
        self
    }

    /// Attach fal's FLUX.2 `[dev]` Turbo LoRA (`fal/flux-2-dev-turbo@0.2.0`), armed automatically
    /// whenever `req.turbo == true`. Fails loudly if attached to a `[klein]` model.
    pub fn with_turbo_lora(mut self, adapter: LoraAdapter) -> strassen::Result<Self> {
        validate_turbo_lora_target(&self.transformer.config)?;
        self.turbo_lora = Some(adapter);
        Ok(self)
    }

    /// Override the `denoise` level (`(0, 1]`) used when a `StartFrame` is supplied.
    pub fn with_start_denoise(mut self, denoise: f64) -> Self {
        self.start_denoise_override = Some(denoise);
        self
    }

    pub fn transformer(&self) -> &Flux2Transformer {
        &self.transformer
    }

    pub fn vae(&self) -> Option<&Flux2Vae> {
        self.vae.as_ref()
    }

    /// Execute [`Pipeline::generate`] and encode the decoded RGB8 image into PNG bytes.
    pub fn generate_png(
        &mut self,
        req: &GenerateRequest,
        cb: &mut dyn RunCallbacks,
    ) -> strassen::Result<(GenerateOutput, Vec<u8>)> {
        let output = self.generate(req, cb)?;
        let img = output.images.first().ok_or_else(|| {
            strassen::Error::Unsupported(
                "Flux2Pipeline::generate_png requires a Flux2Vae with a decoder attached".into(),
            )
        })?;
        let shape = img.shape();
        if shape.len() != 3 || shape[2] != 3 || img.dtype() != DType::U8 {
            return Err(strassen::Error::Config(format!(
                "expected [H, W, 3] U8 decoded image, got shape={shape:?} dtype={}",
                img.dtype()
            )));
        }
        let ctx = StepCtx::with_engine(Arc::clone(&self.engine), 64 * 1024)?;
        let rgb = ctx.to_host_bytes(img)?;
        let png = encode_png_rgb(&rgb, shape[1] as u32, shape[0] as u32)
            .map_err(|e| strassen::Error::Kernel(e.to_string()))?;
        Ok((output, png))
    }

    fn effective_patch_px(&self) -> u32 {
        self.vae
            .as_ref()
            .map_or(FLUX2_PATCH_PX, Flux2Vae::patch_px)
    }

    fn build_effective_loras(
        &self,
        req: &GenerateRequest,
        regime: Flux2Regime,
    ) -> strassen::Result<Arc<LoraSet>> {
        let needs_turbo = matches!(regime, Flux2Regime::DevTurbo) && self.turbo_lora.is_some();
        if !needs_turbo && req.loras.is_empty() {
            return Ok(Arc::clone(&self.loras));
        }
        let mut combined = (*self.loras).clone();
        if needs_turbo && let Some(ref turbo) = self.turbo_lora {
            combined.push(turbo.clone());
        }
        for spec in &req.loras {
            if let Some(ref path) = spec.path {
                let bytes = std::fs::read(path).map_err(|e| {
                    strassen::Error::Weights(format!("read LoRA {} ({path}): {e}", spec.name))
                })?;
                let adapter = LoraAdapter::from_safetensors_bytes(&spec.name, &bytes, spec.strength)?;
                combined.push(adapter);
            }
        }
        Ok(Arc::new(combined))
    }

    fn encode_reference_media(
        &self,
        ctx: &StepCtx,
        media: &ReferenceMedia,
        num_refs: usize,
        patch_px: u32,
        in_channels: usize,
    ) -> strassen::Result<(Vec<u8>, u32, u32)> {
        let w = media.width.ok_or_else(|| {
            strassen::Error::Config("FLUX.2 reference media missing width".into())
        })?;
        let h = media.height.ok_or_else(|| {
            strassen::Error::Config("FLUX.2 reference media missing height".into())
        })?;
        let rgb_bytes = (w as usize) * (h as usize) * 3;
        if media.bytes.len() == rgb_bytes {
            let vae = self.vae.as_ref().ok_or_else(|| {
                strassen::Error::Unsupported(
                    "RGB8 reference media requires Flux2Vae encoder attached to Flux2Pipeline".into(),
                )
            })?;
            let (prep_rgb, pw, ph) = if patch_px == FLUX2_PATCH_PX {
                prepare_reference_rgb(&media.bytes, w, h, num_refs)
                    .map_err(|e| strassen::Error::Config(e.to_string()))?
            } else {
                (media.bytes.clone(), w, h)
            };
            return vae.encode_rgb8_to_tokens(ctx, &prep_rgb, pw, ph);
        }

        if w == 0
            || h == 0
            || !w.is_multiple_of(patch_px)
            || !h.is_multiple_of(patch_px)
        {
            return Err(strassen::Error::Config(format!(
                "packed latent reference dimensions {w}x{h} must be non-zero multiples of {patch_px}"
            )));
        }
        let rows = h / patch_px;
        let cols = w / patch_px;
        let expected_latent_bytes = (rows as usize) * (cols as usize) * in_channels * 2;
        if media.bytes.len() == expected_latent_bytes {
            return Ok((media.bytes.clone(), rows, cols));
        }

        Err(strassen::Error::Config(format!(
            "reference media bytes ({} B) match neither RGB8 ({rgb_bytes} B) nor packed BF16 latents ({expected_latent_bytes} B) for {w}x{h}",
            media.bytes.len()
        )))
    }

    fn encode_start_frame(
        &self,
        ctx: &StepCtx,
        media: &ReferenceMedia,
        target_w: u32,
        target_h: u32,
        img_tokens: usize,
        in_channels: usize,
    ) -> strassen::Result<Vec<u8>> {
        let expected_latent_bytes = img_tokens * in_channels * 2;
        if media.bytes.len() == expected_latent_bytes
            && media.width.unwrap_or(target_w) == target_w
            && media.height.unwrap_or(target_h) == target_h
        {
            return Ok(media.bytes.clone());
        }
        let w = media.width.unwrap_or(target_w);
        let h = media.height.unwrap_or(target_h);
        let rgb_bytes = (w as usize) * (h as usize) * 3;
        if media.bytes.len() == rgb_bytes {
            let vae = self.vae.as_ref().ok_or_else(|| {
                strassen::Error::Unsupported(
                    "RGB8 StartFrame requires Flux2Vae encoder attached to Flux2Pipeline".into(),
                )
            })?;
            let canvas = if w != target_w || h != target_h {
                resize_rgb_lanczos(&media.bytes, w, h, target_w, target_h)
                    .map_err(|e| strassen::Error::Config(e.to_string()))?
            } else {
                media.bytes.clone()
            };
            let (toks, _, _) = vae.encode_rgb8_to_tokens(ctx, &canvas, target_w, target_h)?;
            return Ok(toks);
        }
        Err(strassen::Error::Config(format!(
            "StartFrame bytes ({} B) match neither RGB8 ({rgb_bytes} B for {w}x{h}) nor packed BF16 latents ({expected_latent_bytes} B)",
            media.bytes.len()
        )))
    }
}

impl Pipeline for Flux2Pipeline {
    fn family(&self) -> ModelFamily {
        ModelFamily::Flux2
    }

    fn variant(&self) -> &str {
        &self.variant_label
    }

    fn supported_tasks(&self) -> &[TaskKind] {
        &[TaskKind::TextToImage, TaskKind::ImageEdit, TaskKind::Upscale]
    }

    fn generate(
        &mut self,
        req: &GenerateRequest,
        cb: &mut dyn RunCallbacks,
    ) -> strassen::Result<GenerateOutput> {
        if !self.supports_task(req.task) {
            return Err(strassen::Error::Unsupported(format!(
                "Flux2Pipeline does not support task {:?}",
                req.task
            )));
        }
        let patch_px = self.effective_patch_px();
        if req.width == 0
            || req.height == 0
            || !req.width.is_multiple_of(patch_px)
            || !req.height.is_multiple_of(patch_px)
        {
            return Err(strassen::Error::Config(format!(
                "FLUX.2 width ({}) and height ({}) must be non-zero multiples of {patch_px}",
                req.width, req.height
            )));
        }

        let rows = req.height / patch_px;
        let cols = req.width / patch_px;
        let img_tokens = (rows as usize) * (cols as usize);
        let cfg = self.transformer.config.clone();
        let txt_tokens = req
            .prompt_embeds
            .as_ref()
            .and_then(|t| t.dim(0).ok())
            .unwrap_or(FLUX2_MAX_TEXT_TOKENS as usize);

        let regime = Flux2Regime::from_config_and_turbo(&cfg, req.turbo);
        let use_cfg = matches!(regime, Flux2Regime::KleinBase)
            && req.neg_prompt_embeds.is_some()
            && req.guidance > 1.0;
        let embedded_guidance = match regime {
            Flux2Regime::DevBase | Flux2Regime::DevTurbo => Some(req.guidance),
            Flux2Regime::KleinBase | Flux2Regime::KleinDistilled => None,
        };
        let use_turbo_sigmas = matches!(regime, Flux2Regime::DevTurbo);
        let effective_loras = self.build_effective_loras(req, regime)?;

        let mut ctx = StepCtx::with_engine(Arc::clone(&self.engine), 64 * 1024 * 1024)?
            .with_quant_policy(req.quant_policy.clone())
            .with_attn_policy(req.attn_policy.clone())
            .with_loras(effective_loras)
            .with_cancel(cb.cancel_token());

        // Partition StartFrame (img2img / upscale) vs multi-reference conditioning images (max 10).
        let mut start_media: Option<&ReferenceMedia> = None;
        let mut cond_refs: Vec<&ReferenceMedia> = Vec::new();
        for media in &req.references {
            if media.role == ReferenceRole::StartFrame && start_media.is_none() {
                start_media = Some(media);
            } else if cond_refs.len() < MAX_REFERENCES {
                cond_refs.push(media);
            }
        }
        // Python `upscale`: Lanczos-resize picture to the target canvas once; use that canvas
        // both as Reference 0 (through `prepare_reference_rgb` when patch_px == 16) and, when
        // `denoise < 1.0`, directly as `start`.
        let mut upscale_canvas: Option<ReferenceMedia> = None;
        if req.task == TaskKind::Upscale
            && cond_refs.is_empty()
            && let Some(sm) = start_media
        {
            let sw = sm.width.unwrap_or(req.width);
            let sh = sm.height.unwrap_or(req.height);
            let is_rgb8 = sm.bytes.len() == (sw as usize) * (sh as usize) * 3;
            if is_rgb8 {
                let canvas_rgb = if sw != req.width || sh != req.height {
                    resize_rgb_lanczos(&sm.bytes, sw, sh, req.width, req.height)
                        .map_err(|e| strassen::Error::Config(e.to_string()))?
                } else {
                    sm.bytes.clone()
                };
                upscale_canvas = Some(ReferenceMedia::image(
                    ReferenceRole::Subject,
                    canvas_rgb,
                    req.width,
                    req.height,
                ));
            } else {
                cond_refs.push(sm);
            }
        }
        if let Some(ref canvas_media) = upscale_canvas {
            cond_refs.push(canvas_media);
        }

        let mut ref_tokens_bf16 = Vec::new();
        let mut ref_positions: Vec<[u32; 4]> = Vec::new();
        let mut total_ref_tokens = 0usize;
        if !cond_refs.is_empty() {
            ctx.begin_step();
            let count = cond_refs.len();
            for (idx, media) in cond_refs.iter().enumerate() {
                let (tok_bytes, r, c) = self.encode_reference_media(
                    &ctx,
                    media,
                    count,
                    patch_px,
                    cfg.in_channels as usize,
                )?;
                ref_tokens_bf16.extend_from_slice(&tok_bytes);
                ref_positions.extend(grid_position_ids(r, c, reference_time_index(idx as u32)));
                total_ref_tokens += (r as usize) * (c as usize);
            }
        }

        let mut timesteps = build_schedule(
            FlowScheduleKind::Flux2Empirical {
                image_tokens: img_tokens,
                turbo: use_turbo_sigmas,
            },
            req.steps.max(1),
        );

        let noise_bytes = deterministic_bf16_vec(
            req.seed ^ 0x464c_5558_3200_0001,
            img_tokens * (cfg.in_channels as usize),
            0.5,
        );
        let init_latent_bytes = if let Some(sm) = start_media {
            let denoise = self
                .start_denoise_override
                .unwrap_or_else(|| f64::from(sm.weight));
            if !denoise.is_finite() || denoise <= 0.0 || denoise > 1.0 {
                return Err(strassen::Error::Config(format!(
                    "FLUX.2 start denoise must be finite and in (0, 1], got {denoise}"
                )));
            }
            if denoise < 1.0 {
                ctx.begin_step();
                let start_bf16 = if let Some(ref canvas_media) = upscale_canvas {
                    let vae = self.vae.as_ref().ok_or_else(|| {
                        strassen::Error::Unsupported(
                            "RGB8 StartFrame requires Flux2Vae encoder attached to Flux2Pipeline"
                                .into(),
                        )
                    })?;
                    let (toks, _, _) = vae.encode_rgb8_to_tokens(
                        &ctx,
                        &canvas_media.bytes,
                        req.width,
                        req.height,
                    )?;
                    toks
                } else {
                    self.encode_start_frame(
                        &ctx,
                        sm,
                        req.width,
                        req.height,
                        img_tokens,
                        cfg.in_channels as usize,
                    )?
                };
                timesteps = truncate_schedule_for_denoise(&timesteps, denoise)
                    .map_err(|e| strassen::Error::Config(e.to_string()))?;
                noise_start_latent_bf16(&start_bf16, &noise_bytes, timesteps[0])?
            } else {
                noise_bytes
            }
        } else {
            noise_bytes
        };

        let mut positions: Vec<Vec<f32>> =
            Vec::with_capacity(txt_tokens + img_tokens + total_ref_tokens);
        for p in text_position_ids(txt_tokens as u32) {
            positions.push(vec![p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]);
        }
        for p in grid_position_ids(rows, cols, 0) {
            positions.push(vec![p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]);
        }
        for p in ref_positions {
            positions.push(vec![p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]);
        }
        let rope = RopeTable::from_nd_axes(
            &ctx,
            &positions,
            &self.rope_axes_dims,
            FLUX2_ROPE_THETA,
            RopeLayout::Interleaved,
        )?;
        let mut state = Flux2StepState::allocate_full(
            &ctx,
            &cfg,
            img_tokens,
            total_ref_tokens,
            txt_tokens,
            use_cfg,
            rope,
        )?;

        ctx.upload_bf16_into(&mut state.latent_x, &init_latent_bytes)?;
        if total_ref_tokens > 0
            && let Some(ref mut ref_dst) = state.ref_latents
        {
            ctx.upload_bf16_into(ref_dst, &ref_tokens_bf16)?;
        }
        if let Some(ref pe) = req.prompt_embeds {
            nn::copy_into(&ctx, pe, &mut state.text_embeds)?;
        } else {
            let txt_bytes = deterministic_bf16_vec(
                req.seed ^ 0x464c_5558_3200_0002,
                txt_tokens * (cfg.joint_attention_dim as usize),
                0.1,
            );
            ctx.upload_bf16_into(&mut state.text_embeds, &txt_bytes)?;
        }
        if use_cfg {
            let npe = req.neg_prompt_embeds.as_ref().expect("checked use_cfg");
            if npe.dim(0)? != txt_tokens || npe.dim(1)? != cfg.joint_attention_dim as usize {
                return Err(strassen::Error::Config(format!(
                    "neg_prompt_embeds shape {:?} does not match expected [{txt_tokens}, {}]",
                    npe.shape(),
                    cfg.joint_attention_dim
                )));
            }
            let dst = state.text_embeds_uncond.as_mut().expect("checked use_cfg");
            nn::copy_into(&ctx, npe, dst)?;
        }

        let total_steps = timesteps.len().saturating_sub(1);
        let mut graph = StepGraph::new(self.use_graphs && self.engine.is_cuda());

        for (step_idx, win) in timesteps.windows(2).enumerate() {
            ctx.check_cancelled()?;
            if use_cfg {
                self.transformer.denoise_step_cfg(
                    &mut ctx,
                    &mut state,
                    Some(&mut graph),
                    win[0] as f32,
                    req.guidance,
                    (win[1] - win[0]) as f32,
                    step_idx,
                    total_steps,
                )?;
            } else {
                self.transformer.denoise_step(
                    &mut ctx,
                    &mut state,
                    Some(&mut graph),
                    win[0] as f32,
                    embedded_guidance,
                    (win[1] - win[0]) as f32,
                    step_idx,
                    total_steps,
                )?;
            }
            cb.on_progress(step_idx + 1, total_steps, win[0]);
        }
        self.engine.sync_compute()?;
        let lat_out = ctx.to_host_bytes(&state.latent_x)?;
        let lat_tensor =
            Tensor::from_host_bf16(&lat_out, [img_tokens, cfg.out_channels as usize])?;

        let mut out = GenerateOutput::new(ctx.telemetry()).with_latents(lat_tensor);
        if let Some(ref vae) = self.vae
            && vae.has_decoder()
        {
            ctx.begin_step();
            let decoded =
                vae.decode_tokens_to_rgb8(&ctx, &lat_out, rows, cols, self.tile_config)?;
            let img_tensor = Tensor::from_host_bytes(
                decoded.rgb8,
                [decoded.height as usize, decoded.width as usize, 3],
                DType::U8,
            )?;
            out = out.with_image(img_tensor);
        }
        Ok(out)
    }
}

pub(crate) fn deterministic_bf16_vec(seed: u64, elems: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(elems * 2);
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    for _ in 0..elems {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let sample = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let unit = ((sample >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
        out.extend_from_slice(&f32_to_bf16_bits(unit * scale).to_le_bytes());
    }
    out
}

#[cfg(feature = "cuda")]
pub(crate) fn attn_backend_to_v1(b: runner::AttnBackend) -> AttentionBackend {
    match b {
        runner::AttnBackend::Auto => AttentionBackend::Auto,
        runner::AttnBackend::Cudnn => AttentionBackend::Cudnn9,
        runner::AttnBackend::Fa2 | runner::AttnBackend::Scalar => AttentionBackend::Fa2,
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

    /// Estimate peak working activation + attention scratch bytes for `(batch, total_seq_tokens)`.
    pub fn estimate_activation_bytes(&self, batch: u32, total_seq_tokens: usize) -> u64 {
        let token_elems = u64::from(batch.max(1)) * (total_seq_tokens as u64);
        let d = self.config.hidden_dim();
        let ff = self.config.ff_inner_dim();
        token_elems * (5 * d + 2 * ff) * 2 + 64 * 1024 * 1024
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
    fn family(&self) -> ModelFamily {
        ModelFamily::Flux2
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

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        Flux2Model::estimate_activation_bytes(
            self,
            geom.batch,
            geom.total_sequence_tokens(FLUX2_PATCH_PX),
        )
    }

    fn default_schedule(&self, geom: &DenoiseGeometry, steps: usize, turbo: bool) -> Vec<f64> {
        let image_tokens = geom.latent_tokens(FLUX2_PATCH_PX);
        build_schedule(
            FlowScheduleKind::Flux2Empirical {
                image_tokens,
                turbo,
            },
            steps,
        )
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
    use std::sync::atomic::{AtomicBool, Ordering};

    use strassen::kernels::SmArch;

    use super::*;

    #[test]
    fn flux2_dev_keys_and_shapes_match_tensorfs_family_100_percent() {
        let family_json: serde_json::Value =
            serde_json::from_str(include_str!("../../../tensorfs/families/flux-2.json"))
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
            let align = tensorfs::format::layout::ALIGN;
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

    fn mini_flux2_config(guidance: bool) -> Flux2Config {
        Flux2Config {
            variant: Flux2Variant::Custom,
            in_channels: 8,
            out_channels: 8,
            num_attention_heads: 2,
            attention_head_dim: 8,
            num_layers: 2,
            num_single_layers: 2,
            joint_attention_dim: 12,
            timestep_embed_dim: 8,
            mlp_ratio: 2,
            guidance_embeds: guidance,
        }
    }

    #[test]
    fn cpu_e2e_flux2_forward_step_graph_scratch_rewind_determinism_and_cancellation() {
        let cfg = mini_flux2_config(true);

        // 1. Manifest dry-run matches Flux2Model::expected_tensors & block_groups
        let manifest_loader = WeightLoader::manifest();
        let manifest_tf = Flux2Transformer::load(cfg.clone(), &manifest_loader).unwrap();
        let model = Flux2Model::new(cfg.clone());
        assert_eq!(manifest_tf.manifest.weights.len(), model.expected_tensors().len());
        assert_eq!(manifest_tf.manifest.groups.len(), 1 + 4);
        assert_eq!(manifest_tf.manifest.groups.len(), model.block_groups().len());

        // 2. Real CPU forward across 3 steps with StepGraph (Warmup -> Captured -> Replayed)
        let run_once = |seed: u64, graphs_on: bool| -> (Vec<f32>, u64, u64, u64, usize) {
            let engine = Engine::cpu(SmArch::Sm89);
            let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, seed);
            let mut tf = Flux2Transformer::load(cfg.clone(), &loader).unwrap();
            let mut ctx = StepCtx::with_engine(engine, 256 * 1024).unwrap();
            let positions: Vec<Vec<f32>> = text_position_ids(3)
                .into_iter()
                .chain(grid_position_ids(2, 2, 0))
                .map(|p| vec![p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32])
                .collect();
            let rope = RopeTable::from_nd_axes(&ctx, &positions, &[2, 2, 2, 2], FLUX2_ROPE_THETA, RopeLayout::Interleaved).unwrap();
            let mut state = Flux2StepState::allocate(&ctx, &cfg, 4, 3, rope).unwrap();
            ctx.upload_bf16_into(&mut state.latent_x, &deterministic_bf16_vec(seed, 4 * 8, 0.5)).unwrap();
            ctx.upload_bf16_into(&mut state.text_embeds, &deterministic_bf16_vec(seed ^ 7, 3 * 12, 0.2)).unwrap();
            let mut graph = StepGraph::new(graphs_on);
            for (s, &(t, dt)) in [(1.0f32, -0.35f32), (0.65, -0.35), (0.30, -0.30)].iter().enumerate() {
                tf.denoise_step(&mut ctx, &mut state, Some(&mut graph), t, Some(4.0), dt, s, 3).unwrap();
                assert_eq!(ctx.scratch().cursor(), 0, "0-byte scratch rewind after step {s}");
            }
            let out = ctx.to_host_f32(&state.latent_x).unwrap();
            let st = graph.stats();
            (out, st.warmups, st.captures, st.replays, ctx.scratch().cursor())
        };

        let (out_g, w, cap, rep, cursor) = run_once(123, true);
        assert_eq!((w, cap, rep, cursor), (4, 4, 4, 0));
        assert!(out_g.iter().all(|v| v.is_finite()));

        // Deterministic outputs across repeated eager CPU runs
        let (det_a, _, _, _, _) = run_once(999, false);
        let (det_b, _, _, _, _) = run_once(999, false);
        assert_eq!(det_a, det_b);
        assert!(det_a.iter().any(|&v| v.abs() > 1e-4));

        // 3. Flux2Pipeline contract + on_progress + cancel_token
        struct RecordingCb {
            steps: Vec<(usize, usize)>,
            cancel: Arc<AtomicBool>,
            cancel_after: Option<usize>,
        }
        impl RunCallbacks for RecordingCb {
            fn on_progress(&mut self, step: usize, total: usize, _sigma: f64) {
                self.steps.push((step, total));
                if self.cancel_after == Some(step) {
                    self.cancel.store(true, Ordering::Relaxed);
                }
            }
            fn cancel_token(&self) -> Arc<AtomicBool> {
                Arc::clone(&self.cancel)
            }
        }

        let engine = Engine::cpu(SmArch::Sm89);
        let loader_i8 = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Int8ConvRot, 42);
        let tf_i8 = Flux2Transformer::load(cfg.clone(), &loader_i8).unwrap();
        assert_eq!(tf_i8.manifest.dominant_lane(), QuantLane::Int8ConvRot);

        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
        let tf = Flux2Transformer::load(cfg.clone(), &loader).unwrap();
        assert_eq!(tf.manifest.dominant_lane(), QuantLane::Bf16);
        let mut pipe = Flux2Pipeline::new(engine, tf, false);
        assert_eq!(pipe.family(), ModelFamily::Flux2);
        assert!(pipe.supports_task(TaskKind::TextToImage));

        let pe = Tensor::from_host_bf16(&deterministic_bf16_vec(5, 3 * 12, 0.2), [3, 12]).unwrap();
        let req = GenerateRequest::text_to_image(32, 32, 2)
            .with_seed(42)
            .with_prompt_embeds(pe.clone());
        let mut cb = RecordingCb { steps: Vec::new(), cancel: Arc::new(AtomicBool::new(false)), cancel_after: None };
        let gen_out = pipe.generate(&req, &mut cb).unwrap();
        assert_eq!(cb.steps, vec![(1, 2), (2, 2)]);
        assert_eq!(gen_out.latents.as_ref().unwrap().shape(), &[4, 8]);

        // Cancel after step 1 -> step 2 fails cleanly with Schedule cancellation error
        let mut cb_cancel = RecordingCb { steps: Vec::new(), cancel: Arc::new(AtomicBool::new(false)), cancel_after: Some(1) };
        let err = pipe.generate(&req, &mut cb_cancel);
        assert!(err.is_err());
        assert_eq!(cb_cancel.steps, vec![(1, 2)]);
    }

    fn build_test_safetensors(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for &(name, shape, data) in tensors {
            let start = payload.len();
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn sampling_plan_covers_all_four_regimes_and_warns_on_klein_distilled_guidance() {
        let dev = Flux2Config::dev();
        let klein = Flux2Config::klein_9b();

        // 1. [dev] Base: 50 steps, embedded guidance 4.0, no CFG.
        let p_dev = resolve_sampling_plan(&dev, false, None, None);
        assert_eq!(p_dev.regime, Flux2Regime::DevBase);
        assert_eq!(p_dev.steps, 50);
        assert_eq!(p_dev.guidance, Some(4.0));
        assert!(p_dev.use_embedded_guidance);
        assert!(!p_dev.use_cfg);
        assert!(!p_dev.use_turbo_sigmas);
        assert!(p_dev.warnings.is_empty());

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
    fn multi_ref_token_concat_rope_time_ids_and_frozen_ref_invariance() {
        let cfg = mini_flux2_config(true);
        let txt_tokens = 3usize;
        let target_tokens = 4usize; // 2x2
        let ref0_tokens = 2usize; // 1x2 at t=10
        let ref1_tokens = 2usize; // 1x2 at t=20
        let total_ref_tokens = ref0_tokens + ref1_tokens;

        let run_multi_ref = |ref_seed: u64| -> (Vec<f32>, Vec<u8>, Vec<u8>, u64, u64, u64) {
            let engine = Engine::cpu(SmArch::Sm89);
            let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 77);
            let mut tf = Flux2Transformer::load(cfg.clone(), &loader).unwrap();
            let mut ctx = StepCtx::with_engine(engine, 512 * 1024).unwrap();

            let mut positions: Vec<Vec<f32>> = Vec::new();
            for p in text_position_ids(txt_tokens as u32) {
                positions.push(vec![p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]);
            }
            for p in grid_position_ids(2, 2, 0) {
                positions.push(vec![p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]);
            }
            for p in grid_position_ids(1, 2, reference_time_index(0)) {
                assert_eq!(p[0], 10);
                positions.push(vec![p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]);
            }
            for p in grid_position_ids(1, 2, reference_time_index(1)) {
                assert_eq!(p[0], 20);
                positions.push(vec![p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]);
            }
            let rope = RopeTable::from_nd_axes(
                &ctx,
                &positions,
                &[2, 2, 2, 2],
                FLUX2_ROPE_THETA,
                RopeLayout::Interleaved,
            )
            .unwrap();
            let mut state = Flux2StepState::allocate_with_references(
                &ctx,
                &cfg,
                target_tokens,
                total_ref_tokens,
                txt_tokens,
                rope,
            )
            .unwrap();
            assert_eq!(state.total_img_tokens(), target_tokens + total_ref_tokens);

            ctx.upload_bf16_into(
                &mut state.latent_x,
                &deterministic_bf16_vec(101, target_tokens * 8, 0.5),
            )
            .unwrap();
            ctx.upload_bf16_into(
                &mut state.text_embeds,
                &deterministic_bf16_vec(202, txt_tokens * 12, 0.2),
            )
            .unwrap();
            let ref_bytes_before = deterministic_bf16_vec(ref_seed, total_ref_tokens * 8, 0.4);
            ctx.upload_bf16_into(state.ref_latents.as_mut().unwrap(), &ref_bytes_before)
                .unwrap();

            let mut graph = StepGraph::new(true);
            for (s, &(t, dt)) in [(1.0f32, -0.35f32), (0.65, -0.35), (0.30, -0.30)]
                .iter()
                .enumerate()
            {
                tf.denoise_step(&mut ctx, &mut state, Some(&mut graph), t, Some(4.0), dt, s, 3)
                    .unwrap();
                assert_eq!(ctx.scratch().cursor(), 0, "0-byte scratch rewind step {s}");
            }
            let out_f32 = ctx.to_host_f32(&state.latent_x).unwrap();
            let ref_bytes_after = ctx
                .to_host_bytes(state.ref_latents.as_ref().unwrap())
                .unwrap();
            let st = graph.stats();
            (out_f32, ref_bytes_before, ref_bytes_after, st.warmups, st.captures, st.replays)
        };

        let (out_a, ref_before_a, ref_after_a, w, cap, rep) = run_multi_ref(303);
        assert_eq!(
            ref_before_a, ref_after_a,
            "reference tokens must stay bit-identically frozen across all denoising steps"
        );
        assert_eq!((w, cap, rep), (4, 4, 4));
        assert!(out_a.iter().all(|v| v.is_finite()));

        // Changing reference tokens must influence target latent prediction via joint attention.
        let (out_b, ref_before_b, ref_after_b, _, _, _) = run_multi_ref(909);
        assert_eq!(ref_before_b, ref_after_b);
        assert_ne!(
            out_a, out_b,
            "target output must attend to concatenated reference tokens"
        );
    }

    #[test]
    fn start_latent_noising_and_truncated_denoise_schedule_for_upscale() {
        let turbo_sched = build_schedule(
            FlowScheduleKind::Flux2Empirical {
                image_tokens: 4096,
                turbo: true,
            },
            FLUX2_TURBO_DEFAULT_STEPS,
        );
        assert_eq!(turbo_sched.len(), 9);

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
    fn klein_base_cfg_matches_exact_formula_and_dev_turbo_lora_bakes_over_8_steps() {
        // 1. Klein Base CFG exact numerical parity: pred = uncond + guidance * (cond - uncond).
        let klein_cfg = mini_flux2_config(false);
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 55);
        let mut tf_cfg = Flux2Transformer::load(klein_cfg.clone(), &loader).unwrap();
        let mut tf_ref = Flux2Transformer::load(
            klein_cfg.clone(),
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 55),
        )
        .unwrap();

        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 512 * 1024).unwrap();
        let positions: Vec<Vec<f32>> = text_position_ids(3)
            .into_iter()
            .chain(grid_position_ids(2, 2, 0))
            .map(|p| vec![p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32])
            .collect();
        let make_state = |c: &StepCtx, with_cfg: bool| {
            let rope = RopeTable::from_nd_axes(
                c,
                &positions,
                &[2, 2, 2, 2],
                FLUX2_ROPE_THETA,
                RopeLayout::Interleaved,
            )
            .unwrap();
            Flux2StepState::allocate_full(c, &klein_cfg, 4, 0, 3, with_cfg, rope).unwrap()
        };

        let lat0 = deterministic_bf16_vec(11, 4 * 8, 0.5);
        let cond_txt = deterministic_bf16_vec(22, 3 * 12, 0.25);
        let uncond_txt = deterministic_bf16_vec(33, 3 * 12, 0.15);

        let mut st_cfg = make_state(&ctx, true);
        ctx.upload_bf16_into(&mut st_cfg.latent_x, &lat0).unwrap();
        ctx.upload_bf16_into(&mut st_cfg.text_embeds, &cond_txt)
            .unwrap();
        ctx.upload_bf16_into(st_cfg.text_embeds_uncond.as_mut().unwrap(), &uncond_txt)
            .unwrap();

        let cfg_scale = 4.0f32;
        let dt = -0.25f32;
        let mut cfg_graph = StepGraph::new(true);
        tf_cfg
            .denoise_step_cfg(
                &mut ctx,
                &mut st_cfg,
                Some(&mut cfg_graph),
                1.0,
                cfg_scale,
                dt,
                0,
                2,
            )
            .unwrap();
        assert_eq!(ctx.scratch().cursor(), 0);
        let out_cfg = ctx.to_host_f32(&st_cfg.latent_x).unwrap();

        // Step 1 exercises CFG StepGraph Replay across both uncond and cond passes.
        tf_cfg
            .denoise_step_cfg(
                &mut ctx,
                &mut st_cfg,
                Some(&mut cfg_graph),
                0.75,
                cfg_scale,
                dt,
                1,
                2,
            )
            .unwrap();
        assert_eq!(ctx.scratch().cursor(), 0);
        let cfg_stats = cfg_graph.stats();
        assert_eq!(
            (cfg_stats.warmups, cfg_stats.captures, cfg_stats.replays),
            (4, 4, 8),
            "2-step CFG must Warmup -> Capture on step 0 and Replay both passes on step 1"
        );
        assert!(
            ctx.to_host_f32(&st_cfg.latent_x)
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );

        // Manual reference: uncond pass + cond pass + exact formula + Euler.
        let mut st_u = make_state(&ctx, false);
        ctx.upload_bf16_into(&mut st_u.latent_x, &lat0).unwrap();
        ctx.upload_bf16_into(&mut st_u.text_embeds, &uncond_txt)
            .unwrap();
        tf_ref
            .forward_velocity(&mut ctx, &mut st_u, None, 1.0, None, false, 0, 2)
            .unwrap();
        let pred_u = ctx.to_host_f32(&st_u.pred_out).unwrap();

        let mut st_c = make_state(&ctx, false);
        ctx.upload_bf16_into(&mut st_c.latent_x, &lat0).unwrap();
        ctx.upload_bf16_into(&mut st_c.text_embeds, &cond_txt)
            .unwrap();
        tf_ref
            .forward_velocity(&mut ctx, &mut st_c, None, 1.0, None, false, 0, 2)
            .unwrap();
        let pred_c = ctx.to_host_f32(&st_c.pred_out).unwrap();

        let x0_f32: Vec<f32> = lat0
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect();
        for i in 0..x0_f32.len() {
            let guided = bf16_bits_to_f32(f32_to_bf16_bits(
                pred_u[i] + cfg_scale * (pred_c[i] - pred_u[i]),
            ));
            let expected = bf16_bits_to_f32(f32_to_bf16_bits(x0_f32[i] + dt * guided));
            assert!(
                (out_cfg[i] - expected).abs() <= 1e-2,
                "CFG mismatch at {i}: got={} expected={expected}",
                out_cfg[i]
            );
        }

        // Verify Klein refuses Turbo LoRA loudly.
        assert!(validate_turbo_lora_target(&klein_cfg).is_err());

        // 2. [dev] Turbo 8-step LoRA baking vs runtime LoraSet parity!
        let dev_cfg = mini_flux2_config(true);
        let d = dev_cfg.hidden_dim() as usize; // 16
        let ff = dev_cfg.ff_inner_dim() as usize; // 32
        let rank = 4usize;
        let lora_a_q: Vec<f32> = (0..rank * d)
            .map(|i| ((i as f32) * 0.17).sin() * 0.5)
            .collect();
        let lora_b_q: Vec<f32> = (0..d * rank)
            .map(|i| ((i as f32) * 0.23).cos() * 0.5)
            .collect();
        let lora_a_s: Vec<f32> = (0..rank * (d + ff))
            .map(|i| ((i as f32) * 0.11).sin() * 0.5)
            .collect();
        let lora_b_s: Vec<f32> = (0..d * rank)
            .map(|i| ((i as f32) * 0.19).cos() * 0.5)
            .collect();
        let sf_bytes = build_test_safetensors(&[
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                &[rank, d],
                &lora_a_q,
            ),
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
                &[d, rank],
                &lora_b_q,
            ),
            (
                "transformer.single_transformer_blocks.0.attn.to_out.lora_A.weight",
                &[rank, d + ff],
                &lora_a_s,
            ),
            (
                "transformer.single_transformer_blocks.0.attn.to_out.lora_B.weight",
                &[d, rank],
                &lora_b_s,
            ),
        ]);
        let turbo_adapter = load_flux2_turbo_lora_from_safetensors(&sf_bytes, 1.0).unwrap();
        assert_eq!(turbo_adapter.len(), 2);

        // Klein pipeline must refuse Turbo LoRA.
        let klein_pipe = Flux2Pipeline::new(
            Arc::clone(&engine),
            Flux2Transformer::load(
                klein_cfg.clone(),
                &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 55),
            )
            .unwrap(),
            false,
        );
        let refuse = klein_pipe.with_turbo_lora(turbo_adapter.clone());
        assert!(refuse.is_err());
        assert!(
            refuse
                .err()
                .unwrap()
                .to_string()
                .contains("FLUX.2 [dev] only")
        );

        // Build deterministic host BF16 base weights for [dev] so we can compare:
        // (a) un-adapted [dev]
        // (b) runtime LoraSet attached via Flux2Pipeline::with_turbo_lora
        // (c) eagerly baked weights via bake_flux2_turbo_lora_into_bf16_weights
        let dev_model = Flux2Model::new(dev_cfg.clone());
        let mut base_weights = BTreeMap::new();
        for (idx, exp) in dev_model.expected_tensors().into_iter().enumerate() {
            let elems: usize = exp.shape.iter().copied().product::<u64>() as usize;
            let bytes = if exp.shape.len() == 1 {
                (0..elems)
                    .flat_map(|_| f32_to_bf16_bits(1.0).to_le_bytes())
                    .collect()
            } else {
                deterministic_bf16_vec(1000 + idx as u64, elems, 0.3)
            };
            base_weights.insert(exp.key, bytes);
        }
        let lora_set = LoraSet::empty().with_adapter(turbo_adapter.clone());
        let baked_weights =
            bake_flux2_turbo_lora_into_bf16_weights(&dev_cfg, &lora_set, &base_weights).unwrap();
        assert_ne!(
            baked_weights["transformer_blocks.0.attn.to_q.weight"],
            base_weights["transformer_blocks.0.attn.to_q.weight"]
        );

        let pe = Tensor::from_host_bf16(&deterministic_bf16_vec(5, 3 * 12, 0.2), [3, 12]).unwrap();
        let turbo_req = GenerateRequest::text_to_image(32, 32, FLUX2_TURBO_DEFAULT_STEPS)
            .with_seed(42)
            .with_turbo(true)
            .with_guidance(FLUX2_TURBO_DEFAULT_GUIDANCE)
            .with_prompt_embeds(pe);

        struct StepCounter(usize, Arc<AtomicBool>);
        impl RunCallbacks for StepCounter {
            fn on_progress(&mut self, _step: usize, _total: usize, _sigma: f64) {
                self.0 += 1;
            }
            fn cancel_token(&self) -> Arc<AtomicBool> {
                Arc::clone(&self.1)
            }
        }

        let tf_base = Flux2Transformer::load(
            dev_cfg.clone(),
            &WeightLoader::from_host_bytes_map_on_engine(
                Arc::clone(&engine),
                base_weights.clone(),
                0,
            ),
        )
        .unwrap();
        let mut pipe_base = Flux2Pipeline::new(Arc::clone(&engine), tf_base, false);
        let mut cb0 = StepCounter(0, Arc::new(AtomicBool::new(false)));
        let out_base = pipe_base.generate(&turbo_req, &mut cb0).unwrap();
        assert_eq!(cb0.0, 8, "[dev] Turbo must execute all 8 FLUX2_TURBO_SIGMAS steps");

        let tf_runtime = Flux2Transformer::load(
            dev_cfg.clone(),
            &WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), base_weights, 0),
        )
        .unwrap();
        let mut pipe_runtime = Flux2Pipeline::new(Arc::clone(&engine), tf_runtime, false)
            .with_turbo_lora(turbo_adapter)
            .unwrap();
        let mut cb1 = StepCounter(0, Arc::new(AtomicBool::new(false)));
        let out_runtime = pipe_runtime.generate(&turbo_req, &mut cb1).unwrap();
        assert_eq!(cb1.0, 8);

        let tf_baked = Flux2Transformer::load(
            dev_cfg,
            &WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), baked_weights, 0),
        )
        .unwrap();
        let mut pipe_baked = Flux2Pipeline::new(Arc::clone(&engine), tf_baked, false);
        let mut cb2 = StepCounter(0, Arc::new(AtomicBool::new(false)));
        let out_baked = pipe_baked.generate(&turbo_req, &mut cb2).unwrap();
        assert_eq!(cb2.0, 8);

        let lat_base = ctx.to_host_f32(out_base.latents.as_ref().unwrap()).unwrap();
        let lat_runtime = ctx
            .to_host_f32(out_runtime.latents.as_ref().unwrap())
            .unwrap();
        let lat_baked = ctx
            .to_host_f32(out_baked.latents.as_ref().unwrap())
            .unwrap();

        assert_ne!(lat_base, lat_baked, "Turbo LoRA must modify [dev] output");
        let max_diff = lat_runtime
            .iter()
            .zip(lat_baked.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 0.05,
            "eager baked Turbo LoRA and runtime LoraSet must closely match (max_diff={max_diff})"
        );
    }

    #[test]
    fn synthetic_e2e_flux2_pipeline_vae_encoder_multiref_dit_tiled_decoder_rgb8_png() {
        let engine = Engine::cpu(SmArch::Sm89);
        let dit_cfg = mini_flux2_config(true); // in_channels = out_channels = 8
        let vae_cfg = VaeConfig {
            block_out_channels: vec![4, 8], // 2 stages -> spatial_scale_factor = 2, patch_size = 2 -> patch_px = 4
            latent_channels: 2,             // packed_latent_channels = 2 * 4 = 8 == dit_cfg.in_channels!
            layers_per_block: 1,
            norm_num_groups: 2,
            ..VaeConfig::flux2()
        };
        assert_eq!(vae_cfg.packed_latent_channels(), dit_cfg.in_channels);

        let encoder = VaeEncoder::load(
            vae_cfg.clone(),
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 101),
        )
        .unwrap();
        let decoder = VaeDecoder::load(
            vae_cfg.clone(),
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 102),
        )
        .unwrap();
        let bn_mean = vec![0.05_f32; 8];
        let bn_var = vec![1.0_f32; 8];
        let vae = Flux2Vae::new(
            vae_cfg,
            Some(encoder),
            Some(decoder),
            Some(bn_mean),
            Some(bn_var),
        )
        .unwrap();
        assert_eq!(vae.patch_px(), 4);

        let tf = Flux2Transformer::load(
            dit_cfg,
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 103),
        )
        .unwrap();
        let mut pipe = Flux2Pipeline::new(Arc::clone(&engine), tf, false)
            .with_vae(vae)
            .with_tile_config(VaeTileConfig::new(2, 1).unwrap());

        assert!(pipe.supports_task(TaskKind::TextToImage));
        assert!(pipe.supports_task(TaskKind::ImageEdit));
        assert!(pipe.supports_task(TaskKind::Upscale));

        // 1. Multi-ref ImageEdit: RGB8 reference image (8x8x3) -> VaeEncoder -> multi-ref DiT ->
        //    VaeDecoder::decode_tiled -> check_finite_rgb -> RGB8 + valid PNG!
        let ref_rgb: Vec<u8> = (0..(8 * 8 * 3)).map(|i| ((i * 29) % 256) as u8).collect();
        let pe = Tensor::from_host_bf16(&deterministic_bf16_vec(7, 3 * 12, 0.2), [3, 12]).unwrap();
        let edit_req = GenerateRequest::text_to_image(8, 8, 2)
            .with_task(TaskKind::ImageEdit)
            .with_seed(77)
            .with_prompt_embeds(pe.clone())
            .with_reference(ReferenceMedia::image(ReferenceRole::Subject, ref_rgb.clone(), 8, 8));

        let mut cb = strassen::model::NoopCallbacks::new();
        let (out, png) = pipe.generate_png(&edit_req, &mut cb).unwrap();
        assert_eq!(out.latents.as_ref().unwrap().shape(), &[4, 8]);
        assert_eq!(out.images.len(), 1);
        assert_eq!(out.images[0].shape(), &[8, 8, 3]);
        assert_eq!(out.images[0].dtype(), DType::U8);
        assert!(png.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]), "valid PNG header");
        assert!(png.len() > 32);

        // 2. Upscale end-to-end: 4x4 RGB8 StartFrame Lanczos-upscaled to 8x8 -> encoded as both
        //    reference 0 (at canvas 8x8, not raw 4x4) and start latent -> truncated denoise=0.6!
        let small_rgb: Vec<u8> = (0..(4 * 4 * 3)).map(|i| ((i * 41) % 256) as u8).collect();
        let upscale_req = GenerateRequest::text_to_image(8, 8, FLUX2_TURBO_DEFAULT_STEPS)
            .with_task(TaskKind::Upscale)
            .with_turbo(true)
            .with_guidance(FLUX2_TURBO_DEFAULT_GUIDANCE)
            .with_seed(88)
            .with_prompt_embeds(pe.clone())
            .with_reference(
                ReferenceMedia::image(ReferenceRole::StartFrame, small_rgb.clone(), 4, 4)
                    .with_weight(FLUX2_UPSCALE_DEFAULT_DENOISE as f32),
            );
        let (up_out, up_png) = pipe.generate_png(&upscale_req, &mut cb).unwrap();
        assert_eq!(up_out.images.len(), 1);
        assert_eq!(up_out.images[0].shape(), &[8, 8, 3]);
        assert!(up_png.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]));

        // Verify Upscale Reference 0 equals explicitly passing the Lanczos-resized 8x8 canvas
        // as both Subject reference 0 and StartFrame (matching Python `upscale` verbatim).
        let canvas_8x8 = resize_rgb_lanczos(&small_rgb, 4, 4, 8, 8).unwrap();
        let explicit_upscale_req = GenerateRequest::text_to_image(8, 8, FLUX2_TURBO_DEFAULT_STEPS)
            .with_task(TaskKind::Upscale)
            .with_turbo(true)
            .with_guidance(FLUX2_TURBO_DEFAULT_GUIDANCE)
            .with_seed(88)
            .with_prompt_embeds(pe.clone())
            .with_reference(ReferenceMedia::image(
                ReferenceRole::Subject,
                canvas_8x8.clone(),
                8,
                8,
            ))
            .with_reference(
                ReferenceMedia::image(ReferenceRole::StartFrame, canvas_8x8, 8, 8)
                    .with_weight(FLUX2_UPSCALE_DEFAULT_DENOISE as f32),
            );
        let explicit_out = pipe.generate(&explicit_upscale_req, &mut cb).unwrap();
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 256 * 1024).unwrap();
        assert_eq!(
            ctx.to_host_bytes(up_out.latents.as_ref().unwrap()).unwrap(),
            ctx.to_host_bytes(explicit_out.latents.as_ref().unwrap()).unwrap(),
            "TaskKind::Upscale must condition Reference 0 on the Lanczos-resized canvas"
        );

        // Verify invalid denoise values (NaN, 0.0, > 1.0) fail loudly instead of falling back.
        for bad_weight in [f32::NAN, 0.0_f32, -0.5_f32, 1.5_f32] {
            let bad_req = GenerateRequest::text_to_image(8, 8, 2)
                .with_task(TaskKind::Upscale)
                .with_seed(88)
                .with_prompt_embeds(pe.clone())
                .with_reference(
                    ReferenceMedia::image(ReferenceRole::StartFrame, small_rgb.clone(), 4, 4)
                        .with_weight(bad_weight),
                );
            let err = pipe.generate(&bad_req, &mut cb).unwrap_err();
            assert!(
                err.to_string().contains("start denoise"),
                "expected explicit start denoise refusal for weight={bad_weight}, got: {err}"
            );
        }

        // 3. NaN integrity gate inside Flux2Vae::decode_tokens_to_rgb8 must refuse loudly.
        ctx.begin_step();
        let mut bad_tokens = vec![0u8; 4 * 8 * 2];
        let nan_bits = f32_to_bf16_bits(f32::NAN).to_le_bytes();
        bad_tokens[0] = nan_bits[0];
        bad_tokens[1] = nan_bits[1];
        let nan_err = pipe
            .vae()
            .unwrap()
            .decode_tokens_to_rgb8(&ctx, &bad_tokens, 2, 2, VaeTileConfig::new(2, 1).unwrap())
            .unwrap_err();
        assert!(
            nan_err.to_string().contains("non-finite"),
            "expected non-finite integrity refusal, got: {nan_err}"
        );
    }

    #[test]
    fn production_16px_grid_preprocesses_small_non_grid_rgb8_reference() {
        let engine = Engine::cpu(SmArch::Sm89);
        let dit_cfg = mini_flux2_config(true); // in_channels = 8
        // 4-stage VAE -> spatial_scale_factor = 8, patch_size = 2 -> patch_px = 16 (FLUX2_PATCH_PX).
        let vae_cfg = VaeConfig {
            block_out_channels: vec![4, 4, 8, 8],
            latent_channels: 2, // packed_latent_channels = 8
            layers_per_block: 1,
            norm_num_groups: 2,
            ..VaeConfig::flux2()
        };
        let encoder = VaeEncoder::load(
            vae_cfg.clone(),
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 201),
        )
        .unwrap();
        let vae = Flux2Vae::new(
            vae_cfg,
            Some(encoder),
            None,
            Some(vec![0.0_f32; 8]),
            Some(vec![1.0_f32; 8]),
        )
        .unwrap();
        assert_eq!(vae.patch_px(), FLUX2_PATCH_PX);

        let tf = Flux2Transformer::load(
            dit_cfg,
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 202),
        )
        .unwrap();
        let mut pipe = Flux2Pipeline::new(Arc::clone(&engine), tf, false).with_vae(vae);

        // Small non-16-multiple RGB8 reference (20x30 < MIN_SIDE 64) MUST pass through
        // `prepare_reference_rgb` -> 64x96 (4x6 = 24 latent tokens) cleanly!
        let small_ref: Vec<u8> = (0..(20 * 30 * 3)).map(|i| ((i * 17) % 256) as u8).collect();
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 1024 * 1024).unwrap();
        ctx.begin_step();
        let ref_media = ReferenceMedia::image(ReferenceRole::Subject, small_ref.clone(), 20, 30);
        let (toks, rows, cols) = pipe
            .encode_reference_media(&ctx, &ref_media, 1, FLUX2_PATCH_PX, 8)
            .unwrap();
        assert_eq!((rows, cols), (6, 4), "20x30 -> prepare_reference_rgb -> 64x96 -> 6 rows x 4 cols");
        assert_eq!(toks.len(), 6 * 4 * 8 * 2);

        // Full ImageEdit generate on 32x32 target with 20x30 small RGB8 reference succeeds.
        let pe = Tensor::from_host_bf16(&deterministic_bf16_vec(9, 3 * 12, 0.2), [3, 12]).unwrap();
        let req = GenerateRequest::text_to_image(32, 32, 1)
            .with_task(TaskKind::ImageEdit)
            .with_seed(55)
            .with_prompt_embeds(pe)
            .with_reference(ref_media);
        let mut cb = strassen::model::NoopCallbacks::new();
        let out = pipe.generate(&req, &mut cb).unwrap();
        assert_eq!(out.latents.as_ref().unwrap().shape(), &[4, 8]);
    }

    #[test]
    fn quantized_embedders_manifest_and_int8_convrot_forward() {
        let cfg = mini_flux2_config(true);
        let model = Flux2Model::new(cfg.clone());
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

        // Load with Int8ConvRot synthetic weights and execute a full forward step cleanly.
        let engine = Engine::cpu(SmArch::Sm120);
        let tf = Flux2Transformer::load(
            cfg,
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Int8ConvRot, 303),
        )
        .unwrap();
        assert_eq!(tf.embedders.context_embedder.weight.lane, QuantLane::Int8ConvRot);
        assert_eq!(tf.embedders.mod_img.weight.lane, QuantLane::Int8ConvRot);
        assert_eq!(tf.embedders.norm_out.weight.lane, QuantLane::Int8ConvRot);
        assert_eq!(tf.embedders.x_embedder.weight.lane, QuantLane::Bf16);
        assert_eq!(tf.embedders.proj_out.weight.lane, QuantLane::Bf16);

        let mut pipe = Flux2Pipeline::new(Arc::clone(&engine), tf, false);
        let pe = Tensor::from_host_bf16(&deterministic_bf16_vec(11, 3 * 12, 0.2), [3, 12]).unwrap();
        let req = GenerateRequest::text_to_image(32, 32, 1)
            .with_seed(77)
            .with_prompt_embeds(pe);
        let mut cb = strassen::model::NoopCallbacks::new();
        let out = pipe.generate(&req, &mut cb).unwrap();
        assert_eq!(out.latents.as_ref().unwrap().shape(), &[4, 8]);
    }
}
