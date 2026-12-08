//! FLUX.2 flagship DiT topology (`Flux2Transformer2DModel` — `[dev]`, `[klein] 9B`,
//! and `[klein] 4B`) built cleanly on `strassen::v1` (`#![forbid(unsafe_code)]`).
//!
//! Single source of truth: [`Flux2Transformer::load`] drives both live execution
//! (CPU & CUDA with automatic VMM streaming and per-block `StepGraph` capture/replay)
//! and offline checkpoint manifests ([`Flux2Model::expected_tensors`] / [`Flux2Model::block_groups`]).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod runner;

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tensorfs::format::Component;

#[cfg(feature = "cuda")]
use strassen::adapter::AttentionBackend;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::graph::BlockGraphSpec;
use strassen::kernels::{BlockKernelOp, QuantLane};
use strassen::model::{GenerateOutput, GenerateRequest, Pipeline, RunCallbacks, TaskKind};
use strassen::models::{
    BlockGroupKind, BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor, ModelFamily,
};
use strassen::nn::{
    self, AttnSpec, Attention, LayerNorm, Linear, LinearPrologue, RMSNorm, RopeLayout, RopeTable,
};
use strassen::scheduler::{FlowScheduleKind, build_schedule, f32_to_bf16_bits};
use strassen::v1::graph::{StepGraph, geometry_hash};
use strassen::v1::tensor::{DType, Tensor};
use strassen::v1::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightManifest};

/// Pixels per packed latent token (VAE 8× spatial downsample × 2×2 patchify).
pub const FLUX2_PATCH_PX: u32 = 16;
/// Reference image time step spacing (`packages/flux-2/flux_2/model.py::REFERENCE_TIME`).
pub const FLUX2_REFERENCE_TIME_STEP: u32 = 10;
/// 4D RoPE base frequency (`theta`) and per-axis rotary dimensions `(t, h, w, l)`.
pub const FLUX2_ROPE_THETA: f64 = 2000.0;
pub const FLUX2_ROPE_AXES_DIMS: [usize; 4] = [32, 32, 32, 32];
/// Max prompt token count (`packages/flux-2/flux_2/model.py::MAX_TOKENS`).
pub const FLUX2_MAX_TEXT_TOKENS: u32 = 512;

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
            context_embedder: w.linear_no_quant("context_embedder", cfg.joint_attention_dim as usize, d)?,
            mod_img: w.pp("double_stream_modulation_img").linear_no_quant("linear", d, 6 * d)?,
            mod_txt: w.pp("double_stream_modulation_txt").linear_no_quant("linear", d, 6 * d)?,
            mod_single: w.pp("single_stream_modulation").linear_no_quant("linear", d, 3 * d)?,
            timestep_1: ts.linear_no_quant("linear_1", td, d)?,
            timestep_2: ts.linear_no_quant("linear_2", d, d)?,
            x_embedder: w.linear_no_quant("x_embedder", cfg.in_channels as usize, d)?,
            norm_out: w.pp("norm_out").linear_no_quant("linear", d, 2 * d)?,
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
}

impl Flux2StepState {
    pub fn allocate(
        ctx: &StepCtx,
        cfg: &Flux2Config,
        img_tokens: usize,
        txt_tokens: usize,
        rope: RopeTable,
    ) -> strassen::Result<Self> {
        let d = cfg.hidden_dim() as usize;
        let td = cfg.timestep_embed_dim as usize;
        let s_total = img_tokens + txt_tokens;
        Ok(Self {
            latent_x: ctx.alloc_persistent([img_tokens, cfg.in_channels as usize], DType::Bf16)?,
            pred_out: ctx.alloc_persistent([img_tokens, cfg.out_channels as usize], DType::Bf16)?,
            text_embeds: ctx.alloc_persistent([txt_tokens, cfg.joint_attention_dim as usize], DType::Bf16)?,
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
        })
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

    /// Execute one complete FLUX.2 denoising step (prefix -> streamed blocks -> suffix + Euler).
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
        let d = self.config.hidden_dim() as usize;
        let td = self.config.timestep_embed_dim as usize;
        let (img_tokens, txt_tokens) = (state.img_tokens, state.txt_tokens);
        let geom = geometry_hash(&[img_tokens, txt_tokens, d]);

        ctx.begin_step();

        // 1. Pinned shared prefix: time/guidance embedders, shared AdaLN modulations, input projs.
        let t_bytes = runner::timestep_sinusoidal_bf16(timestep, td);
        ctx.upload_bf16_into(&mut state.t_sin, &t_bytes)?;
        if let (Some(g), Some(g_sin)) = (guidance, state.g_sin.as_mut()) {
            let g_bytes = runner::timestep_sinusoidal_bf16(g, td);
            ctx.upload_bf16_into(g_sin, &g_bytes)?;
        }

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
                    let g_emb = g2.forward_with_prologue(s, &g1.forward(s, g_sin)?, LinearPrologue::Silu)?;
                    nn::add_in_place(s, &mut temb, &g_emb)?;
                }
                let temb_silu = nn::silu(s, &temb)?;
                emb.mod_img.forward_into(s, &temb_silu, &mut state.mod_img)?;
                emb.mod_txt.forward_into(s, &temb_silu, &mut state.mod_txt)?;
                emb.mod_single.forward_into(s, &temb_silu, &mut state.mod_single)?;
                emb.norm_out.forward_into(s, &temb_silu, &mut state.mod_final)?;

                let mut txt_dst = state.joint_hidden.narrow(0, 0, txt_tokens)?;
                let mut img_dst = state.joint_hidden.narrow(0, txt_tokens, img_tokens)?;
                emb.context_embedder.forward_into(s, &state.text_embeds, &mut txt_dst)?;
                emb.x_embedder.forward_into(s, &state.latent_x, &mut img_dst)
            })
        })?;

        // 2. All double-stream + single-stream blocks via `StreamedBlocks` + `StepGraph`.
        let rope_txt = state.rope.slice(0..txt_tokens)?;
        let rope_img = state.rope.slice(txt_tokens..txt_tokens + img_tokens)?;
        let joint_hidden = &mut state.joint_hidden;
        let mod_img = &state.mod_img;
        let mod_txt = &state.mod_txt;
        let mod_single = &state.mod_single;
        let rope_all = &state.rope;
        self.blocks.for_each_with_geometry(ctx, geom, graphs, |c, idx, block| match block {
            Flux2Block::Double(dbl) => dbl.forward(
                c,
                joint_hidden,
                mod_img,
                mod_txt,
                &rope_txt,
                &rope_img,
                txt_tokens,
                img_tokens,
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

        // 3. Final head (`norm_out` + `proj_out`) + exact BF16 Euler update.
        self.embedders.with_pinned(ctx, |emb| {
            ctx.scope(|s| {
                let img = state.joint_hidden.narrow(0, txt_tokens, img_tokens)?;
                // Diffusers `AdaLayerNormContinuous` order is `(scale, shift)`.
                let final_scale = state.mod_final.narrow(1, 0, d)?;
                let final_shift = state.mod_final.narrow(1, d, d)?;
                emb.proj_out.forward_with_prologue_into(
                    s,
                    &img,
                    LinearPrologue::AdaLnLayerNorm {
                        shift: &final_shift,
                        scale: &final_scale,
                        eps: NORM_EPS,
                    },
                    &mut state.pred_out,
                )?;
                nn::euler_step_in_place(s, &mut state.latent_x, &state.pred_out, dt)
            })
        })
    }
}

/// Standard [`strassen::model::Pipeline`] implementation for FLUX.2 (`TextToImage`).
pub struct Flux2Pipeline {
    engine: Arc<Engine>,
    transformer: Flux2Transformer,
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
            variant_label,
            use_graphs,
            rope_axes_dims,
        }
    }

    pub fn transformer(&self) -> &Flux2Transformer {
        &self.transformer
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
        &[TaskKind::TextToImage]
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
        if req.width == 0
            || req.height == 0
            || !req.width.is_multiple_of(FLUX2_PATCH_PX)
            || !req.height.is_multiple_of(FLUX2_PATCH_PX)
        {
            return Err(strassen::Error::Config(format!(
                "FLUX.2 width ({}) and height ({}) must be non-zero multiples of {FLUX2_PATCH_PX}",
                req.width, req.height
            )));
        }

        let rows = req.height / FLUX2_PATCH_PX;
        let cols = req.width / FLUX2_PATCH_PX;
        let img_tokens = (rows as usize) * (cols as usize);
        let cfg = self.transformer.config.clone();
        let txt_tokens = req
            .prompt_embeds
            .as_ref()
            .and_then(|t| t.dim(0).ok())
            .unwrap_or(FLUX2_MAX_TEXT_TOKENS as usize);

        let mut ctx = StepCtx::with_engine(Arc::clone(&self.engine), 64 * 1024 * 1024)?
            .with_quant_policy(req.quant_policy.clone())
            .with_attn_policy(req.attn_policy.clone())
            .with_cancel(cb.cancel_token());

        let mut positions: Vec<Vec<f32>> = Vec::with_capacity(txt_tokens + img_tokens);
        for p in text_position_ids(txt_tokens as u32) {
            positions.push(vec![p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]);
        }
        for p in grid_position_ids(rows, cols, 0) {
            positions.push(vec![p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]);
        }
        let rope = RopeTable::from_nd_axes(
            &ctx,
            &positions,
            &self.rope_axes_dims,
            FLUX2_ROPE_THETA,
            RopeLayout::Interleaved,
        )?;
        let mut state = Flux2StepState::allocate(&ctx, &cfg, img_tokens, txt_tokens, rope)?;

        let lat_bytes = deterministic_bf16_vec(
            req.seed ^ 0x464c_5558_3200_0001,
            img_tokens * (cfg.in_channels as usize),
            0.5,
        );
        ctx.upload_bf16_into(&mut state.latent_x, &lat_bytes)?;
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

        let timesteps = build_schedule(
            FlowScheduleKind::Flux2Empirical {
                image_tokens: img_tokens,
                turbo: req.turbo,
            },
            req.steps.max(1),
        );
        let total_steps = timesteps.len().saturating_sub(1);
        let guidance = if cfg.guidance_embeds {
            Some(req.guidance)
        } else {
            None
        };
        let mut graph = StepGraph::new(self.use_graphs && self.engine.is_cuda());

        for (step_idx, win) in timesteps.windows(2).enumerate() {
            ctx.check_cancelled()?;
            self.transformer.denoise_step(
                &mut ctx,
                &mut state,
                Some(&mut graph),
                win[0] as f32,
                guidance,
                (win[1] - win[0]) as f32,
                step_idx,
                total_steps,
            )?;
            cb.on_progress(step_idx + 1, total_steps, win[0]);
        }
        self.engine.sync_compute()?;
        let lat_out = ctx.to_host_bytes(&state.latent_x)?;
        let lat_tensor =
            Tensor::from_host_bf16(&lat_out, [img_tokens, cfg.out_channels as usize])?;
        Ok(GenerateOutput::new(ctx.telemetry()).with_latents(lat_tensor))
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
}
