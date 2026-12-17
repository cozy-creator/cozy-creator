//! Executable FLUX.3 Image Klein DiT (`Flux3Transformer2DModel`, 359/357 zero-bias tensors,
//! 43 uniform parallel blocks) and [`Flux3KleinPipeline`] built cleanly on `strassen::v1`.

use std::sync::Arc;

use strassen_components::vae::autoencoder_kl::{Flux2Vae, VaeTileConfig};
pub(crate) use strassen_components::fixture::deterministic_bf16_vec;
use strassen_components::fixture::{
    DeterministicNormalRng, f32_to_bf16_bytes, noise_start_latent_bf16,
};
use strassen_components::rope::{
    flux3_4d_positions, flux3_image_positions, flux3_reference_positions, flux3_text_positions,
    rope_tables_alias,
};
use strassen_components::schedule::{SinusoidalTimestepConfig, sinusoidal_timestep_embedding_bf16};
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::model::{
    GenerateOutput, LoraSpec, ReferenceMedia, ReferenceRole, RunCallbacks, TaskKind,
};
use strassen::nn::{
    self, AttnSpec, Attention, LayerNorm, Linear, LinearPrologue, RMSNorm, RopeLayout, RopeTable,
};
use strassen::scheduler::{Flux3AlphaSchedule, f32_to_bf16_bits};
use strassen::adapter::{LoraAdapter, LoraSet};
use strassen::graph::{StepGraph, geometry_hash};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightManifest};

use crate::config::{
    FLUX3_IMAGE_ROPE_SCALE, FLUX3_MAX_REFERENCES, FLUX3_MAX_TEXT_TOKENS, FLUX3_PATCH_PX,
    Flux3KleinConfig, Flux3KleinModel, truncate_schedule_for_denoise,
};
use crate::layout::{prepare_multi_reference_rgb, prepare_single_reference_rgb};

// ============================================================================
// 4D Interleaved RoPE Position IDs & Sinusoidal Timestep Projection
// ============================================================================

/// 4D RoPE position IDs `(t, h, w, l)` for the target image token grid:
/// `(0, 0.5 * r, 0.5 * c, 0)` (`packages/flux-3-klein/flux_3_klein/klein.py::image_ids`).
pub fn image_position_ids(rows: u32, cols: u32) -> Vec<[f32; 4]> {
    flux3_image_positions(rows, cols, FLUX3_IMAGE_ROPE_SCALE)
}

/// 4D RoPE position IDs `(t, h, w, l)` for reference image `ref_idx` (`0, 1, ...`):
/// `(0, 0.5 * r, 0.5 * c, -(1 + ref_idx))`.
pub fn reference_position_ids(rows: u32, cols: u32, ref_idx: usize) -> Vec<[f32; 4]> {
    flux3_reference_positions(rows, cols, ref_idx, FLUX3_IMAGE_ROPE_SCALE)
}

/// 4D RoPE position IDs `(t, h, w, l)` for text tokens: `(0, 0, 0, k)` for `k in 0..length`.
pub fn text_position_ids(length: usize) -> Vec<[f32; 4]> {
    flux3_text_positions(length)
}

/// Assemble BFL's joint 4D RoPE coordinate list in `[image, text, ref_0, ref_1, ...]` order.
pub fn joint_position_ids(
    img_rows: u32,
    img_cols: u32,
    txt_tokens: usize,
    ref_grids: &[(u32, u32)],
) -> Vec<Vec<f32>> {
    flux3_4d_positions(img_rows, img_cols, txt_tokens, ref_grids, FLUX3_IMAGE_ROPE_SCALE)
}

/// Diffusers `Timesteps(num_channels=dim, flip_sin_to_cos=True, downscale_freq_shift=0)`
/// matching `packages/flux-3-klein/flux_3_klein/klein.py::_embed` (`now = bf16(t); time_proj(now * 1000).to(bf16)`).
pub fn timestep_sinusoidal_bf16(value: f32, dim: usize) -> strassen::Result<Vec<u8>> {
    sinusoidal_timestep_embedding_bf16(&[value], dim, SinusoidalTimestepConfig::flux_bf16())
}

/// Complete `StepGraph` geometry hash for FLUX.3 Klein, incorporating image/text/reference
/// token counts, reference image count, width, `flow_map`, cached-condition state, CFG mode,
/// and the unconditional-text pass discriminator.
#[allow(clippy::too_many_arguments)]
pub fn flux3_geometry_hash(
    img_tokens: usize,
    txt_tokens: usize,
    ref_tokens: usize,
    ref_count: usize,
    dim: usize,
    flow_map: bool,
    cached_cond_active: bool,
    cached_cond_tokens: usize,
    with_cfg: bool,
    use_uncond_text: bool,
) -> u64 {
    geometry_hash(&[
        img_tokens,
        txt_tokens,
        ref_tokens,
        ref_count,
        dim,
        usize::from(flow_map),
        usize::from(cached_cond_active),
        cached_cond_tokens,
        usize::from(with_cfg),
        usize::from(use_uncond_text),
    ])
}

fn checked_rgb8_len(width: u32, height: u32) -> strassen::Result<usize> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| {
            strassen::Error::Config(format!(
                "RGB8 buffer byte length overflow for dimensions {width}x{height}"
            ))
        })
}

fn checked_latent_bf16_len(tokens: usize, channels: usize) -> strassen::Result<usize> {
    tokens
        .checked_mul(channels)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| {
            strassen::Error::Config(format!(
                "packed BF16 latent byte length overflow for {tokens} tokens x {channels} channels"
            ))
        })
}

// ============================================================================
// Declarative Strassen v1 Modules (359 / 357 zero-bias tensors)
// ============================================================================

/// Pinned shared FLUX.3 Klein embedders, 6 mode modulation heads, and final projection
/// (`15` zero-bias tensors when `flow_map = true`, `13` when `flow_map = false`).
#[derive(Debug)]
pub struct Flux3Embedders {
    pub context_embedder: Linear,
    pub early_mod_image: Linear,
    pub early_mod_image_cond: Linear,
    pub early_mod_txt: Linear,
    pub single_mod_image: Linear,
    pub single_mod_image_cond: Linear,
    pub single_mod_txt: Linear,
    pub timestep_1: Linear,
    pub timestep_2: Linear,
    pub target_timestep: Option<(Linear, Linear)>,
    pub x_embedder_image: Linear,
    pub x_embedder_image_cond: Linear,
    pub norm_out: Linear,
    pub proj_out: Linear,
}

impl Flux3Embedders {
    pub fn load(cfg: &Flux3KleinConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let d = cfg.dim;
        let td = cfg.timestep_channels;

        let early = w.pp("early_stream_modulations");
        let single = w.pp("single_stream_modulations");
        let ts = w.pp("timestep_embedder");
        let target_timestep = if cfg.flow_map {
            let tt = w.pp("target_timestep_embedder");
            Some((
                tt.linear_no_quant("linear_1", td, d)?,
                tt.linear_no_quant("linear_2", d, d)?,
            ))
        } else {
            None
        };
        let xe = w.pp("x_embedders");

        Ok(Self {
            context_embedder: w.linear("context_embedder", cfg.joint_attention_dim, d)?,
            early_mod_image: early.pp("image").linear("linear", d, 3 * d)?,
            early_mod_image_cond: early.pp("image_cond").linear("linear", d, 3 * d)?,
            early_mod_txt: early.pp("txt").linear("linear", d, 3 * d)?,
            single_mod_image: single.pp("image").linear("linear", d, 3 * d)?,
            single_mod_image_cond: single.pp("image_cond").linear("linear", d, 3 * d)?,
            single_mod_txt: single.pp("txt").linear("linear", d, 3 * d)?,
            timestep_1: ts.linear_no_quant("linear_1", td, d)?,
            timestep_2: ts.linear_no_quant("linear_2", d, d)?,
            target_timestep,
            x_embedder_image: xe.linear_no_quant("image", cfg.in_channels, d)?,
            x_embedder_image_cond: xe.linear_no_quant("image_cond", cfg.cond_in_channels, d)?,
            norm_out: w.pp("norm_out").linear("linear", d, 2 * d)?,
            proj_out: w.linear_no_quant("proj_out", d, cfg.out_channels)?,
        })
    }
}

/// Contiguous token slice `[offset .. offset + len)` and its `[1, 3 * dim]` `(shift, scale, gate)` row.
#[derive(Debug, Clone, Copy)]
pub struct ModeModSegment<'a> {
    pub offset: usize,
    pub len: usize,
    pub mod_row: &'a Tensor,
}

/// Uniform FLUX.3 Klein parallel transformer block (`8` zero-bias tensors), shared by all 43
/// blocks (`mode_blocks.image.{0..4}`, `mode_blocks.image_cond.{0..4}`, `txt_mode_blocks.{0..4}`,
/// and `single_transformer_blocks.{0..27}`).
///
/// Exact block law (`packages/flux-3-klein/flux_3_klein/klein.py::KleinBlock`):
/// 1. `shift, scale, gate = mod_row[token_mode].chunk(3, -1)`
/// 2. `normed = (1 + scale) * LN_no_affine(x, eps) + shift`
/// 3. Q/K RMSNorm + 4D interleaved RoPE in FP32 with single cast back to BF16 (`RopeTable::apply_qk_in_place`)
/// 4. Parallel SwiGLU (`gate_first = true`)
/// 5. `x = x + gate * (attn_out + ff_out)`
#[derive(Debug)]
pub struct Flux3ParallelBlock {
    pub norm_q: RMSNorm,
    pub norm_k: RMSNorm,
    pub to_q: Linear,
    pub to_k: Linear,
    pub to_v: Linear,
    pub to_out: Linear,
    pub ff_in: Linear,
    pub ff_out: Linear,
    pub attn: Attention,
    pub hidden_dim: usize,
    pub eps: f32,
}

impl Flux3ParallelBlock {
    pub fn load(cfg: &Flux3KleinConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let d = cfg.dim;
        let hd = cfg.head_dim;
        let ff = cfg.ff_inner_dim();
        let a = w.pp("attn");
        let f = w.pp("ff");
        Ok(Self {
            norm_k: a.rms_norm("norm_k", hd, cfg.eps)?,
            norm_q: a.rms_norm("norm_q", hd, cfg.eps)?,
            to_k: a.linear("to_k", d, d)?,
            to_out: a.pp("to_out").linear("0", d, d)?,
            to_q: a.linear("to_q", d, d)?,
            to_v: a.linear("to_v", d, d)?,
            ff_in: f.linear("linear_in", d, 2 * ff)?,
            ff_out: f.linear("linear_out", ff, d)?,
            attn: Attention::new(cfg.num_heads, hd),
            hidden_dim: d,
            eps: cfg.eps,
        })
    }

    /// Execute one uniform parallel block in-place over `hidden` (`[seq, dim]`, BF16) with
    /// bounded per-branch scratch (`scoped_out`) and per-mode AdaLN modulation `segments`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ctx: &StepCtx,
        hidden: &mut Tensor,
        segments: &[ModeModSegment<'_>],
        rope: &RopeTable,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        let seq = hidden.dim(0)?;
        let d = self.hidden_dim;
        if hidden.dim(1)? != d {
            return Err(strassen::Error::Config(format!(
                "Flux3ParallelBlock hidden width {} != configured dim {d}",
                hidden.dim(1)?
            )));
        }
        if segments.is_empty() {
            return Err(strassen::Error::Config(
                "Flux3ParallelBlock requires at least one ModeModSegment".into(),
            ));
        }
        let mut cursor = 0usize;
        for (i, seg) in segments.iter().enumerate() {
            if seg.offset != cursor {
                return Err(strassen::Error::Config(format!(
                    "Flux3ParallelBlock segment {i} offset {} != expected contiguous cursor {cursor}",
                    seg.offset
                )));
            }
            cursor = cursor.checked_add(seg.len).ok_or_else(|| {
                strassen::Error::Config("Flux3ParallelBlock segment length overflow".into())
            })?;
        }
        if cursor != seq {
            return Err(strassen::Error::Config(format!(
                "Flux3ParallelBlock segments cover {cursor} tokens != hidden seq {seq}"
            )));
        }

        let (h, hd) = (self.attn.heads, self.attn.head_dim);
        let ln = LayerNorm::no_affine(d, self.eps);

        ctx.scope(|s| {
            // 1. Pre-norm + per-mode AdaLN: normed = (1 + scale) * LN_no_affine(x, eps) + shift
            let normed = if segments.len() == 1 {
                let chunks = segments[0].mod_row.chunk(3, 1)?;
                ln.forward_adaln(s, hidden, &chunks[0], &chunks[1])?
            } else {
                let normed_buf = s.alloc([seq, d], hidden.dtype())?;
                for seg in segments {
                    if seg.len == 0 {
                        continue;
                    }
                    s.scope(|in_s| {
                        let chunks = seg.mod_row.chunk(3, 1)?;
                        let x_slice = hidden.narrow(0, seg.offset, seg.len)?;
                        let n_slice = ln.forward_adaln(in_s, &x_slice, &chunks[0], &chunks[1])?;
                        let mut dst = normed_buf.narrow(0, seg.offset, seg.len)?;
                        nn::copy_into(in_s, &n_slice, &mut dst)
                    })?;
                }
                normed_buf
            };

            // Share one ConvRot-256 INT8 quantization across all 4 sibling projections reading
            // `normed` (`to_q`, `to_k`, `to_v`, and parallel `ff_in`). Zero overhead on BF16/FP8/CPU.
            let normed_prep = Linear::prepare_int8_input(
                s,
                &normed,
                &[&self.to_q, &self.to_k, &self.to_v, &self.ff_in],
            )?;

            // 2. Parallel attention branch with bounded scratch:
            //    QKV -> FP32 Q/K RMSNorm + 4D interleaved RoPE -> single cast to BF16 -> SDPA -> to_out
            let mut branch_sum = s.scoped_out([seq, d], hidden.dtype(), |in_s, out| {
                let mut q = self
                    .to_q
                    .forward_prepared(in_s, &normed_prep)?
                    .view([1, seq, h, hd])?;
                let mut k = self
                    .to_k
                    .forward_prepared(in_s, &normed_prep)?
                    .view([1, seq, h, hd])?;
                let v = self
                    .to_v
                    .forward_prepared(in_s, &normed_prep)?
                    .view([1, seq, h, hd])?;
                rope.apply_qk_in_place(
                    in_s,
                    &mut q,
                    &mut k,
                    Some(&self.norm_q),
                    Some(&self.norm_k),
                )?;
                let attended = self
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
                self.to_out.forward_into(in_s, &attended, out)
            })?;

            // 3. Parallel SwiGLU MLP branch (gate_first = true) with bounded scratch:
            let ff_out = s.scoped_out([seq, d], hidden.dtype(), |in_s, out| {
                let h_ff = self.ff_in.forward_prepared(in_s, &normed_prep)?;
                self.ff_out.forward_with_prologue_into(
                    in_s,
                    &h_ff,
                    LinearPrologue::SwiGlu { gate_first: true },
                    out,
                )
            })?;

            // 4. Residual update: x = x + gate * (attn_out + ff_out)
            nn::add_in_place(s, &mut branch_sum, &ff_out)?;
            for seg in segments {
                if seg.len == 0 {
                    continue;
                }
                let chunks = seg.mod_row.chunk(3, 1)?;
                let mut x_slice = hidden.narrow(0, seg.offset, seg.len)?;
                let y_slice = branch_sum.narrow(0, seg.offset, seg.len)?;
                nn::gate_residual_in_place(s, &mut x_slice, &y_slice, Some(&chunks[2]))?;
            }
            Ok(())
        })
    }
}

/// Persistent fixed-address step state for [`Flux3Transformer2DModel`] so `StepGraph` captures
/// once and replays cleanly across denoising steps.
#[derive(Debug)]
pub struct Flux3KleinStepState {
    /// FP32 denoising latent state across Euler steps (`[img_tokens, in_channels]`).
    pub latent_x_f32: Tensor,
    /// BF16 view uploaded/cast from `latent_x_f32` before each DiT call (`[img_tokens, in_channels]`).
    pub latent_x_bf16: Tensor,
    /// Predicted target velocity (`[img_tokens, out_channels]`, BF16).
    pub pred_out: Tensor,
    /// Optional unconditional predicted velocity for Base CFG (`[img_tokens, out_channels]`, BF16).
    pub pred_uncond: Option<Tensor>,
    /// Conditional prompt embeddings (`[txt_tokens, joint_attention_dim]`, BF16).
    pub text_embeds: Tensor,
    /// Optional unconditional prompt embeddings for Base CFG (`[uncond_txt_tokens, joint_attention_dim]`, BF16).
    pub text_embeds_uncond: Option<Tensor>,
    /// Optional frozen reference image tokens (`[ref_tokens, cond_in_channels]`, BF16).
    pub ref_latents: Option<Tensor>,
    /// Persistent post-early-block image hidden state (`[img_tokens, dim]`, BF16).
    pub img_hidden: Tensor,
    /// Persistent post-early-block conditional text hidden state (`[txt_tokens, dim]`, BF16; cached when `flow_map=false`).
    pub txt_hidden: Tensor,
    /// Optional persistent post-early-block unconditional text hidden state (`[uncond_txt_tokens, dim]`, BF16).
    pub txt_hidden_uncond: Option<Tensor>,
    /// Optional persistent post-early-block reference hidden state (`[ref_tokens, dim]`, BF16; cached when `flow_map=false`).
    pub ref_hidden: Option<Tensor>,
    /// Persistent joint sequence `[image, txt, image_cond]` (`[img_tokens + txt_tokens + ref_tokens, dim]`, BF16).
    pub joint_hidden: Tensor,
    /// Optional separate joint buffer when CFG `uncond_txt_tokens != txt_tokens`.
    pub joint_hidden_uncond: Option<Tensor>,
    /// Sinusoidal timestep projections (`[1, timestep_channels]`, BF16).
    pub t_sin: Tensor,
    pub t_zero_sin: Tensor,
    pub t_target_sin: Option<Tensor>,
    /// Persistent modulation rows (`[1, 3 * dim]` and `[1, 2 * dim]`, BF16).
    pub early_mod_img: Tensor,
    pub early_mod_txt: Tensor,
    pub early_mod_ref: Tensor,
    pub single_mod_img: Tensor,
    pub single_mod_txt: Tensor,
    pub single_mod_ref: Tensor,
    pub mod_final: Tensor,
    /// 4D interleaved RoPE table for `[image, txt, image_cond]`.
    pub rope_joint: RopeTable,
    /// Optional 4D interleaved RoPE table for unconditional CFG `[image, txt_uncond, image_cond]`.
    pub rope_joint_uncond: Option<RopeTable>,
    /// Whether `rope_joint_uncond` aliases the exact same underlying storage/offset as `rope_joint`.
    pub rope_joint_uncond_aliases_cond: bool,
    pub img_tokens: usize,
    pub txt_tokens: usize,
    pub uncond_txt_tokens: usize,
    pub ref_tokens: usize,
    pub ref_count: usize,
    /// Whether `txt_hidden` / `txt_hidden_uncond` / `ref_hidden` / `single_mod_{txt,ref}` are cached (`flow_map=false`).
    pub cond_cached: bool,
}

impl Flux3KleinStepState {
    /// Allocate step state for text-to-image without CFG or references.
    pub fn allocate(
        ctx: &StepCtx,
        cfg: &Flux3KleinConfig,
        img_tokens: usize,
        txt_tokens: usize,
        rope_joint: RopeTable,
    ) -> strassen::Result<Self> {
        Self::allocate_full(ctx, cfg, img_tokens, 0, 0, txt_tokens, None, rope_joint, None)
    }

    /// Allocate full step state supporting multi-reference conditioning and optional Base CFG.
    #[allow(clippy::too_many_arguments)]
    pub fn allocate_full(
        ctx: &StepCtx,
        cfg: &Flux3KleinConfig,
        img_tokens: usize,
        ref_tokens: usize,
        ref_count: usize,
        txt_tokens: usize,
        uncond_txt_tokens: Option<usize>,
        rope_joint: RopeTable,
        rope_joint_uncond: Option<RopeTable>,
    ) -> strassen::Result<Self> {
        cfg.validate()?;
        if img_tokens == 0 || txt_tokens == 0 {
            return Err(strassen::Error::Config(format!(
                "Flux3KleinStepState requires non-zero img_tokens ({img_tokens}) and txt_tokens ({txt_tokens})"
            )));
        }
        if (ref_tokens == 0) != (ref_count == 0) {
            return Err(strassen::Error::Config(format!(
                "Flux3KleinStepState ref_tokens ({ref_tokens}) and ref_count ({ref_count}) must both be zero or both non-zero"
            )));
        }
        let s_total = img_tokens + txt_tokens + ref_tokens;
        if rope_joint.seq_len() != s_total {
            return Err(strassen::Error::Config(format!(
                "Flux3KleinStepState rope_joint seq_len {} != expected {s_total} (img={img_tokens}, txt={txt_tokens}, ref={ref_tokens})",
                rope_joint.seq_len()
            )));
        }
        let (with_cfg, u_txt) = match uncond_txt_tokens {
            Some(0) => {
                return Err(strassen::Error::Config(
                    "Flux3KleinStepState uncond_txt_tokens must be non-zero when CFG is enabled".into(),
                ));
            }
            Some(u) => (true, u),
            None => (false, 0),
        };
        let resolved_rope_uncond = if with_cfg {
            let expected_u = img_tokens + u_txt + ref_tokens;
            let r = match rope_joint_uncond {
                Some(ru) => ru,
                None if u_txt == txt_tokens => rope_joint.clone(),
                None => {
                    return Err(strassen::Error::Config(format!(
                        "Flux3KleinStepState requires rope_joint_uncond when uncond_txt_tokens ({u_txt}) != txt_tokens ({txt_tokens})"
                    )));
                }
            };
            if r.seq_len() != expected_u {
                return Err(strassen::Error::Config(format!(
                    "Flux3KleinStepState rope_joint_uncond seq_len {} != expected {expected_u}",
                    r.seq_len()
                )));
            }
            Some(r)
        } else {
            None
        };

        let rope_joint_uncond_aliases_cond = resolved_rope_uncond
            .as_ref()
            .is_some_and(|ru| rope_tables_alias(&rope_joint, ru));

        let d = cfg.dim;
        let td = cfg.timestep_channels;
        Ok(Self {
            latent_x_f32: ctx.alloc_persistent([img_tokens, cfg.in_channels], DType::F32)?,
            latent_x_bf16: ctx.alloc_persistent([img_tokens, cfg.in_channels], DType::Bf16)?,
            pred_out: ctx.alloc_persistent([img_tokens, cfg.out_channels], DType::Bf16)?,
            pred_uncond: if with_cfg {
                Some(ctx.alloc_persistent([img_tokens, cfg.out_channels], DType::Bf16)?)
            } else {
                None
            },
            text_embeds: ctx.alloc_persistent([txt_tokens, cfg.joint_attention_dim], DType::Bf16)?,
            text_embeds_uncond: if with_cfg {
                Some(ctx.alloc_persistent([u_txt, cfg.joint_attention_dim], DType::Bf16)?)
            } else {
                None
            },
            ref_latents: if ref_tokens > 0 {
                Some(ctx.alloc_persistent([ref_tokens, cfg.cond_in_channels], DType::Bf16)?)
            } else {
                None
            },
            img_hidden: ctx.alloc_persistent([img_tokens, d], DType::Bf16)?,
            txt_hidden: ctx.alloc_persistent([txt_tokens, d], DType::Bf16)?,
            txt_hidden_uncond: if with_cfg {
                Some(ctx.alloc_persistent([u_txt, d], DType::Bf16)?)
            } else {
                None
            },
            ref_hidden: if ref_tokens > 0 {
                Some(ctx.alloc_persistent([ref_tokens, d], DType::Bf16)?)
            } else {
                None
            },
            joint_hidden: ctx.alloc_persistent([s_total, d], DType::Bf16)?,
            joint_hidden_uncond: if with_cfg && u_txt != txt_tokens {
                Some(ctx.alloc_persistent([img_tokens + u_txt + ref_tokens, d], DType::Bf16)?)
            } else {
                None
            },
            t_sin: ctx.alloc_persistent([1, td], DType::Bf16)?,
            t_zero_sin: ctx.alloc_persistent([1, td], DType::Bf16)?,
            t_target_sin: if cfg.flow_map {
                Some(ctx.alloc_persistent([1, td], DType::Bf16)?)
            } else {
                None
            },
            early_mod_img: ctx.alloc_persistent([1, 3 * d], DType::Bf16)?,
            early_mod_txt: ctx.alloc_persistent([1, 3 * d], DType::Bf16)?,
            early_mod_ref: ctx.alloc_persistent([1, 3 * d], DType::Bf16)?,
            single_mod_img: ctx.alloc_persistent([1, 3 * d], DType::Bf16)?,
            single_mod_txt: ctx.alloc_persistent([1, 3 * d], DType::Bf16)?,
            single_mod_ref: ctx.alloc_persistent([1, 3 * d], DType::Bf16)?,
            mod_final: ctx.alloc_persistent([1, 2 * d], DType::Bf16)?,
            rope_joint,
            rope_joint_uncond: resolved_rope_uncond,
            rope_joint_uncond_aliases_cond,
            img_tokens,
            txt_tokens,
            uncond_txt_tokens: u_txt,
            ref_tokens,
            ref_count,
            cond_cached: false,
        })
    }

    /// Invalidate cached condition hidden states (call after modifying `text_embeds` or `ref_latents`).
    #[inline]
    pub fn invalidate_condition_cache(&mut self) {
        self.cond_cached = false;
    }

    /// Returns `true` when the unconditional and conditional CFG joint passes share the exact
    /// same persistent `joint_hidden` and `RopeTable` VAs (safe to share one `StepGraph` slot).
    #[inline]
    pub fn cfg_joint_shares_va(&self) -> bool {
        self.uncond_txt_tokens == self.txt_tokens
            && self.joint_hidden_uncond.is_none()
            && self.rope_joint_uncond_aliases_cond
    }

    /// Initialize `latent_x_f32` from BF16 bytes (BF16 values held in FP32 across Euler steps,
    /// matching `klein.py`: `noise.to(torch.bfloat16).float()`).
    pub fn set_latent_from_bf16(&mut self, ctx: &StepCtx, bf16_bytes: &[u8]) -> strassen::Result<()> {
        ctx.upload_bf16_into(&mut self.latent_x_bf16, bf16_bytes)?;
        ctx.scope(|s| {
            let f32_t = nn::to_dtype(s, &self.latent_x_bf16, DType::F32)?;
            nn::copy_into(s, &f32_t, &mut self.latent_x_f32)
        })
    }

    /// Read current FP32 latent state back to host as BF16 bytes.
    pub fn read_latent_as_bf16(&self, ctx: &StepCtx) -> strassen::Result<Vec<u8>> {
        let vals = ctx.to_host_f32(&self.latent_x_f32)?;
        let mut out = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        Ok(out)
    }
}

/// Complete executable FLUX.3 Image Klein DiT (`Flux3Transformer2DModel`, 359/357 tensors,
/// 43 uniform parallel blocks) on `strassen::v1` (identical on CPU & CUDA).
#[derive(Debug)]
pub struct Flux3Transformer2DModel {
    pub config: Flux3KleinConfig,
    pub embedders: PinnedModule<Flux3Embedders>,
    pub mode_blocks_image: StreamedBlocks<Flux3ParallelBlock>,
    pub mode_blocks_image_cond: StreamedBlocks<Flux3ParallelBlock>,
    pub txt_mode_blocks: StreamedBlocks<Flux3ParallelBlock>,
    pub single_transformer_blocks: StreamedBlocks<Flux3ParallelBlock>,
    pub manifest: WeightManifest,
}

impl Flux3Transformer2DModel {
    /// Load all 359 (`flow_map=true`) or 357 (`flow_map=false`) zero-bias tensors into 1 pinned
    /// shared group and 43 streamed uniform parallel blocks.
    pub fn load(config: Flux3KleinConfig, w: &WeightLoader) -> strassen::Result<Self> {
        config.validate()?;
        let n_mode = config.num_mode_blocks;
        let n_single = config.num_single_blocks;

        let embedders = w.pinned_group("pinned_shared", |g| Flux3Embedders::load(&config, g))?;

        let mode_blocks_image = w
            .streamed_blocks(
                n_mode,
                |i| format!("mode_blocks.image.{i}"),
                |i, loader| {
                    Flux3ParallelBlock::load(&config, &loader.pp(format!("mode_blocks.image.{i}")))
                },
            )?
            .with_block_id_offset(0)
            .with_phase_id(0);

        let mode_blocks_image_cond = w
            .streamed_blocks(
                n_mode,
                |i| format!("mode_blocks.image_cond.{i}"),
                |i, loader| {
                    Flux3ParallelBlock::load(
                        &config,
                        &loader.pp(format!("mode_blocks.image_cond.{i}")),
                    )
                },
            )?
            .with_block_id_offset(n_mode)
            .with_phase_id(0);

        let txt_mode_blocks = w
            .streamed_blocks(
                n_mode,
                |i| format!("txt_mode_blocks.{i}"),
                |i, loader| {
                    Flux3ParallelBlock::load(&config, &loader.pp(format!("txt_mode_blocks.{i}")))
                },
            )?
            .with_block_id_offset(2 * n_mode)
            .with_phase_id(0);

        let single_transformer_blocks = w
            .streamed_blocks(
                n_single,
                |i| format!("single_transformer_blocks.{i}"),
                |i, loader| {
                    Flux3ParallelBlock::load(
                        &config,
                        &loader.pp(format!("single_transformer_blocks.{i}")),
                    )
                },
            )?
            .with_block_id_offset(3 * n_mode)
            .with_phase_id(0);

        let manifest = w.finish_manifest();
        Ok(Self {
            config,
            embedders,
            mode_blocks_image,
            mode_blocks_image_cond,
            txt_mode_blocks,
            single_transformer_blocks,
            manifest,
        })
    }

    /// Run `txt_mode_blocks` and (if `ref_tokens > 0`) `mode_blocks.image_cond`, plus populate
    /// `single_mod_txt` and `single_mod_ref` from `cond_act`.
    ///
    /// When `self.config.flow_map == false && use_condition_cache`, this runs ONCE per request
    /// (`at_zero = timestep_embedder(0.0)`) and caches outputs in `state`.
    #[allow(clippy::too_many_arguments)]
    fn compute_conditions(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut Flux3KleinStepState,
        mut graphs: Option<&mut StepGraph>,
        geom: u64,
        t_next: Option<f32>,
        compute_cond_txt: bool,
        compute_uncond_txt: bool,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        let td = self.config.timestep_channels;
        let zero_bytes = timestep_sinusoidal_bf16(0.0, td)?;
        ctx.upload_bf16_into(&mut state.t_zero_sin, &zero_bytes)?;

        if self.config.flow_map {
            let then = t_next.ok_or_else(|| {
                strassen::Error::Config(
                    "Flux3Transformer2DModel with flow_map=true requires target timestep `then`".into(),
                )
            })?;
            let target_bytes = timestep_sinusoidal_bf16(then, td)?;
            let t_target_sin = state.t_target_sin.as_mut().ok_or_else(|| {
                strassen::Error::Config(
                    "Flux3KleinStepState missing t_target_sin buffer for flow_map=true".into(),
                )
            })?;
            ctx.upload_bf16_into(t_target_sin, &target_bytes)?;
        }

        // Compute `cond_act = silu(at_zero + target?)`, modulation rows, and input embeddings.
        self.embedders.with_pinned(ctx, |emb| {
            ctx.scope(|s| {
                let mut cond_temb = emb.timestep_2.forward_with_prologue(
                    s,
                    &emb.timestep_1.forward(s, &state.t_zero_sin)?,
                    LinearPrologue::Silu,
                )?;
                if let (Some((tt1, tt2)), Some(t_target_sin)) =
                    (&emb.target_timestep, &state.t_target_sin)
                {
                    let target_emb = tt2.forward_with_prologue(
                        s,
                        &tt1.forward(s, t_target_sin)?,
                        LinearPrologue::Silu,
                    )?;
                    nn::add_in_place(s, &mut cond_temb, &target_emb)?;
                }
                let cond_act = nn::silu(s, &cond_temb)?;
                emb.early_mod_txt
                    .forward_into(s, &cond_act, &mut state.early_mod_txt)?;
                emb.single_mod_txt
                    .forward_into(s, &cond_act, &mut state.single_mod_txt)?;
                if state.ref_tokens > 0 {
                    emb.early_mod_image_cond
                        .forward_into(s, &cond_act, &mut state.early_mod_ref)?;
                    emb.single_mod_image_cond
                        .forward_into(s, &cond_act, &mut state.single_mod_ref)?;
                    let ref_lat = state.ref_latents.as_ref().ok_or_else(|| {
                        strassen::Error::Config(
                            "Flux3KleinStepState has ref_tokens > 0 but ref_latents is None".into(),
                        )
                    })?;
                    let ref_dst = state.ref_hidden.as_mut().ok_or_else(|| {
                        strassen::Error::Config(
                            "Flux3KleinStepState has ref_tokens > 0 but ref_hidden is None".into(),
                        )
                    })?;
                    emb.x_embedder_image_cond.forward_into(s, ref_lat, ref_dst)?;
                }
                if compute_cond_txt {
                    emb.context_embedder
                        .forward_into(s, &state.text_embeds, &mut state.txt_hidden)?;
                }
                if compute_uncond_txt {
                    let src = state.text_embeds_uncond.as_ref().ok_or_else(|| {
                        strassen::Error::Config(
                            "Flux3KleinStepState missing text_embeds_uncond".into(),
                        )
                    })?;
                    let dst = state.txt_hidden_uncond.as_mut().ok_or_else(|| {
                        strassen::Error::Config(
                            "Flux3KleinStepState missing txt_hidden_uncond".into(),
                        )
                    })?;
                    emb.context_embedder.forward_into(s, src, dst)?;
                }
                Ok(())
            })
        })?;

        let n_mode = self.config.num_mode_blocks;
        // Reference early blocks (`mode_blocks.image_cond.{0..n_mode}`)
        if state.ref_tokens > 0 {
            let ref_start = state.img_tokens + state.txt_tokens;
            let rope_ref = state
                .rope_joint
                .slice(ref_start..ref_start + state.ref_tokens)?;
            let ref_hidden = state.ref_hidden.as_mut().expect("checked ref_hidden");
            let mod_ref = &state.early_mod_ref;
            let ref_len = state.ref_tokens;
            self.mode_blocks_image_cond.for_each_with_geometry(
                ctx,
                geom,
                graphs.as_deref_mut(),
                |c, idx, block| {
                    let seg = [ModeModSegment {
                        offset: 0,
                        len: ref_len,
                        mod_row: mod_ref,
                    }];
                    block.forward(c, ref_hidden, &seg, &rope_ref, n_mode + idx, step_idx, total_steps)
                },
            )?;
        }

        // Conditional text early blocks (`txt_mode_blocks.{0..n_mode}`)
        if compute_cond_txt {
            let rope_txt = state
                .rope_joint
                .slice(state.img_tokens..state.img_tokens + state.txt_tokens)?;
            let txt_hidden = &mut state.txt_hidden;
            let mod_txt = &state.early_mod_txt;
            let txt_len = state.txt_tokens;
            self.txt_mode_blocks.for_each_with_geometry(
                ctx,
                geom,
                graphs.as_deref_mut(),
                |c, idx, block| {
                    let seg = [ModeModSegment {
                        offset: 0,
                        len: txt_len,
                        mod_row: mod_txt,
                    }];
                    block.forward(
                        c,
                        txt_hidden,
                        &seg,
                        &rope_txt,
                        2 * n_mode + idx,
                        step_idx,
                        total_steps,
                    )
                },
            )?;
        }

        // Unconditional text early blocks (when Base CFG is enabled)
        if compute_uncond_txt {
            let rope_u = state
                .rope_joint_uncond
                .as_ref()
                .ok_or_else(|| {
                    strassen::Error::Config("Flux3KleinStepState missing rope_joint_uncond".into())
                })?
                .slice(state.img_tokens..state.img_tokens + state.uncond_txt_tokens)?;
            let txt_hidden_u = state
                .txt_hidden_uncond
                .as_mut()
                .expect("checked txt_hidden_uncond");
            let mod_txt = &state.early_mod_txt;
            let u_len = state.uncond_txt_tokens;
            // When both conditional and unconditional text blocks run in one call, avoid colliding
            // `txt_hidden` and `txt_hidden_uncond` VAs in the same `(block_id, phase_id)` StepGraph slot.
            let uncond_txt_graphs = if compute_cond_txt { None } else { graphs };
            self.txt_mode_blocks.for_each_with_geometry(
                ctx,
                geom,
                uncond_txt_graphs,
                |c, idx, block| {
                    let seg = [ModeModSegment {
                        offset: 0,
                        len: u_len,
                        mod_row: mod_txt,
                    }];
                    block.forward(
                        c,
                        txt_hidden_u,
                        &seg,
                        &rope_u,
                        2 * n_mode + idx,
                        step_idx,
                        total_steps,
                    )
                },
            )?;
        }

        Ok(())
    }

    /// Compute image timestep modulation rows, embed `latent_x_bf16`, and run `mode_blocks.image`.
    #[allow(clippy::too_many_arguments)]
    fn compute_image_early(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut Flux3KleinStepState,
        graphs: Option<&mut StepGraph>,
        geom: u64,
        t_now: f32,
        t_next: Option<f32>,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        let td = self.config.timestep_channels;
        let t_bytes = timestep_sinusoidal_bf16(t_now, td)?;
        ctx.upload_bf16_into(&mut state.t_sin, &t_bytes)?;

        if self.config.flow_map {
            let then = t_next.ok_or_else(|| {
                strassen::Error::Config(
                    "Flux3Transformer2DModel with flow_map=true requires target timestep `then`".into(),
                )
            })?;
            let target_bytes = timestep_sinusoidal_bf16(then, td)?;
            let t_target_sin = state.t_target_sin.as_mut().ok_or_else(|| {
                strassen::Error::Config(
                    "Flux3KleinStepState missing t_target_sin buffer for flow_map=true".into(),
                )
            })?;
            ctx.upload_bf16_into(t_target_sin, &target_bytes)?;
        }

        // Cast FP32 latent state -> BF16 input buffer on-device.
        ctx.scope(|s| {
            let x_bf16 = nn::to_dtype(s, &state.latent_x_f32, DType::Bf16)?;
            nn::copy_into(s, &x_bf16, &mut state.latent_x_bf16)
        })?;

        // Image timestep embedding + modulations + x_embedders.image.
        self.embedders.with_pinned(ctx, |emb| {
            ctx.scope(|s| {
                let mut temb = emb.timestep_2.forward_with_prologue(
                    s,
                    &emb.timestep_1.forward(s, &state.t_sin)?,
                    LinearPrologue::Silu,
                )?;
                if let (Some((tt1, tt2)), Some(t_target_sin)) =
                    (&emb.target_timestep, &state.t_target_sin)
                {
                    let target_emb = tt2.forward_with_prologue(
                        s,
                        &tt1.forward(s, t_target_sin)?,
                        LinearPrologue::Silu,
                    )?;
                    nn::add_in_place(s, &mut temb, &target_emb)?;
                }
                let act = nn::silu(s, &temb)?;
                emb.early_mod_image
                    .forward_into(s, &act, &mut state.early_mod_img)?;
                emb.single_mod_image
                    .forward_into(s, &act, &mut state.single_mod_img)?;
                emb.norm_out
                    .forward_into(s, &act, &mut state.mod_final)?;
                emb.x_embedder_image
                    .forward_into(s, &state.latent_x_bf16, &mut state.img_hidden)
            })
        })?;

        let rope_img = state.rope_joint.slice(0..state.img_tokens)?;
        let img_hidden = &mut state.img_hidden;
        let mod_img = &state.early_mod_img;
        let img_len = state.img_tokens;
        self.mode_blocks_image
            .for_each_with_geometry(ctx, geom, graphs, |c, idx, block| {
                let seg = [ModeModSegment {
                    offset: 0,
                    len: img_len,
                    mod_row: mod_img,
                }];
                block.forward(c, img_hidden, &seg, &rope_img, idx, step_idx, total_steps)
            })
    }

    /// Assemble joint `[image, txt, ref?]` hidden sequence, run all 28 `single_transformer_blocks`,
    /// and project `[0..img_tokens]` through `norm_out` + `proj_out` into `state.pred_out`.
    #[allow(clippy::too_many_arguments)]
    fn run_joint_and_head(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut Flux3KleinStepState,
        graphs: Option<&mut StepGraph>,
        geom: u64,
        use_uncond_text: bool,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        let img_tokens = state.img_tokens;
        let ref_tokens = state.ref_tokens;
        let txt_tokens = if use_uncond_text {
            state.uncond_txt_tokens
        } else {
            state.txt_tokens
        };
        let use_alt_joint = use_uncond_text && state.joint_hidden_uncond.is_some();

        // Assemble `[image, txt, ref?]` into persistent joint buffer.
        ctx.scope(|s| {
            let joint = if use_alt_joint {
                state
                    .joint_hidden_uncond
                    .as_mut()
                    .expect("checked joint_hidden_uncond")
            } else {
                &mut state.joint_hidden
            };
            let mut img_dst = joint.narrow(0, 0, img_tokens)?;
            nn::copy_into(s, &state.img_hidden, &mut img_dst)?;

            let txt_src = if use_uncond_text {
                state.txt_hidden_uncond.as_ref().ok_or_else(|| {
                    strassen::Error::Config(
                        "Flux3KleinStepState missing txt_hidden_uncond for unconditional pass".into(),
                    )
                })?
            } else {
                &state.txt_hidden
            };
            let mut txt_dst = joint.narrow(0, img_tokens, txt_tokens)?;
            nn::copy_into(s, txt_src, &mut txt_dst)?;

            if ref_tokens > 0 {
                let ref_src = state.ref_hidden.as_ref().ok_or_else(|| {
                    strassen::Error::Config(
                        "Flux3KleinStepState missing ref_hidden with ref_tokens > 0".into(),
                    )
                })?;
                let mut ref_dst = joint.narrow(0, img_tokens + txt_tokens, ref_tokens)?;
                nn::copy_into(s, ref_src, &mut ref_dst)?;
            }
            Ok(())
        })?;

        let single_offset = 3 * self.config.num_mode_blocks;
        let rope_joint = if use_uncond_text {
            state.rope_joint_uncond.as_ref().ok_or_else(|| {
                strassen::Error::Config(
                    "Flux3KleinStepState missing rope_joint_uncond for unconditional pass".into(),
                )
            })?
        } else {
            &state.rope_joint
        };
        let mod_img = &state.single_mod_img;
        let mod_txt = &state.single_mod_txt;
        let mod_ref = &state.single_mod_ref;
        let joint = if use_alt_joint {
            state
                .joint_hidden_uncond
                .as_mut()
                .expect("checked joint_hidden_uncond")
        } else {
            &mut state.joint_hidden
        };

        self.single_transformer_blocks
            .for_each_with_geometry(ctx, geom, graphs, |c, idx, block| {
                if ref_tokens > 0 {
                    let segs = [
                        ModeModSegment {
                            offset: 0,
                            len: img_tokens,
                            mod_row: mod_img,
                        },
                        ModeModSegment {
                            offset: img_tokens,
                            len: txt_tokens,
                            mod_row: mod_txt,
                        },
                        ModeModSegment {
                            offset: img_tokens + txt_tokens,
                            len: ref_tokens,
                            mod_row: mod_ref,
                        },
                    ];
                    block.forward(
                        c,
                        joint,
                        &segs,
                        rope_joint,
                        single_offset + idx,
                        step_idx,
                        total_steps,
                    )
                } else {
                    let segs = [
                        ModeModSegment {
                            offset: 0,
                            len: img_tokens,
                            mod_row: mod_img,
                        },
                        ModeModSegment {
                            offset: img_tokens,
                            len: txt_tokens,
                            mod_row: mod_txt,
                        },
                    ];
                    block.forward(
                        c,
                        joint,
                        &segs,
                        rope_joint,
                        single_offset + idx,
                        step_idx,
                        total_steps,
                    )
                }
            })?;

        // Final head (`norm_out` + `proj_out`) over image tokens `[0..img_tokens]`.
        // Diffusers `AdaLayerNormContinuous` order is `(scale, shift)`.
        let d = self.config.dim;
        let eps = self.config.eps;
        let joint_ref = if use_alt_joint {
            state
                .joint_hidden_uncond
                .as_ref()
                .expect("checked joint_hidden_uncond")
        } else {
            &state.joint_hidden
        };
        self.embedders.with_pinned(ctx, |emb| {
            ctx.scope(|s| {
                let target_img = joint_ref.narrow(0, 0, img_tokens)?;
                let final_scale = state.mod_final.narrow(1, 0, d)?;
                let final_shift = state.mod_final.narrow(1, d, d)?;
                emb.proj_out.forward_with_prologue_into(
                    s,
                    &target_img,
                    LinearPrologue::AdaLnLayerNorm {
                        shift: &final_shift,
                        scale: &final_scale,
                        eps,
                    },
                    &mut state.pred_out,
                )
            })
        })
    }

    /// Execute one FLUX.3 Klein DiT velocity prediction into `state.pred_out` (`[img_tokens, out_channels]`).
    ///
    /// - When `self.config.flow_map == false && use_condition_cache`, `txt_mode_blocks` and
    ///   `mode_blocks.image_cond` execute once per request and are cached in `state`.
    /// - When `self.config.flow_map == true`, `target_timestep_embedder(then * 1000)` is added
    ///   to both image and condition embeddings every step (`t_next` MUST be `Some(then)`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_velocity(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut Flux3KleinStepState,
        mut graphs: Option<&mut StepGraph>,
        t_now: f32,
        t_next: Option<f32>,
        use_uncond_text: bool,
        use_condition_cache: bool,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        let effective_txt = if use_uncond_text {
            state.uncond_txt_tokens
        } else {
            state.txt_tokens
        };
        let cache_active = !self.config.flow_map && use_condition_cache;
        let cached_cond_tokens = if cache_active {
            effective_txt + state.ref_tokens
        } else {
            0
        };
        let geom = flux3_geometry_hash(
            state.img_tokens,
            effective_txt,
            state.ref_tokens,
            state.ref_count,
            self.config.dim,
            self.config.flow_map,
            cache_active,
            cached_cond_tokens,
            state.pred_uncond.is_some(),
            use_uncond_text,
        );

        ctx.begin_step();

        if cache_active {
            if !state.cond_cached {
                let has_uncond = state.text_embeds_uncond.is_some();
                self.compute_conditions(
                    ctx,
                    state,
                    None,
                    geom,
                    None,
                    true,
                    has_uncond,
                    step_idx,
                    total_steps,
                )?;
                state.cond_cached = true;
            }
        } else {
            self.compute_conditions(
                ctx,
                state,
                graphs.as_deref_mut(),
                geom,
                t_next,
                !use_uncond_text,
                use_uncond_text,
                step_idx,
                total_steps,
            )?;
        }

        self.compute_image_early(
            ctx,
            state,
            graphs.as_deref_mut(),
            geom,
            t_now,
            t_next,
            step_idx,
            total_steps,
        )?;

        self.run_joint_and_head(
            ctx,
            state,
            graphs,
            geom,
            use_uncond_text,
            step_idx,
            total_steps,
        )
    }

    /// Execute one FLUX.3 Klein denoising step (velocity prediction + FP32 Euler update
    /// `x_f32 += (t_next - t_now) * pred_f32`).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut Flux3KleinStepState,
        graphs: Option<&mut StepGraph>,
        t_now: f32,
        t_next: f32,
        use_condition_cache: bool,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        let target_opt = if self.config.flow_map {
            Some(t_next)
        } else {
            None
        };
        self.forward_velocity(
            ctx,
            state,
            graphs,
            t_now,
            target_opt,
            false,
            use_condition_cache,
            step_idx,
            total_steps,
        )?;
        let dt = t_next - t_now;
        ctx.scope(|s| {
            let mut vel_f32 = nn::to_dtype(s, &state.pred_out, DType::F32)?;
            nn::scale_in_place(s, &mut vel_f32, dt)?;
            nn::add_in_place(s, &mut state.latent_x_f32, &vel_f32)
        })
    }

    /// Execute one FLUX.3 Klein Base CFG denoising step (`uncond + cfg_scale * (cond - uncond)`
    /// in FP32, followed by FP32 Euler update `x_f32 += (t_next - t_now) * guided_vel`).
    ///
    /// Runs `mode_blocks.image` ONCE per step and shares its output across both unconditional
    /// and conditional joint passes; caches condition blocks across steps when `flow_map = false`.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step_cfg(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut Flux3KleinStepState,
        mut graphs: Option<&mut StepGraph>,
        t_now: f32,
        t_next: f32,
        cfg_scale: f32,
        use_condition_cache: bool,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        if state.text_embeds_uncond.is_none() || state.pred_uncond.is_none() {
            return Err(strassen::Error::Config(
                "Flux3Transformer2DModel::denoise_step_cfg requires Flux3KleinStepState allocated with CFG buffers".into(),
            ));
        }

        let target_opt = if self.config.flow_map {
            Some(t_next)
        } else {
            None
        };
        let cache_active = !self.config.flow_map && use_condition_cache;
        let cond_geom = flux3_geometry_hash(
            state.img_tokens,
            state.txt_tokens,
            state.ref_tokens,
            state.ref_count,
            self.config.dim,
            self.config.flow_map,
            cache_active,
            if cache_active {
                state.txt_tokens + state.ref_tokens
            } else {
                0
            },
            true,
            false,
        );
        let shared_joint_va = state.cfg_joint_shares_va();

        ctx.begin_step();

        if cache_active {
            if !state.cond_cached {
                self.compute_conditions(
                    ctx,
                    state,
                    None,
                    cond_geom,
                    None,
                    true,
                    true,
                    step_idx,
                    total_steps,
                )?;
                state.cond_cached = true;
            }
        } else {
            self.compute_conditions(
                ctx,
                state,
                graphs.as_deref_mut(),
                cond_geom,
                target_opt,
                true,
                true,
                step_idx,
                total_steps,
            )?;
        }

        // Image early blocks depend only on x and t_now (identical for uncond and cond).
        self.compute_image_early(
            ctx,
            state,
            graphs.as_deref_mut(),
            cond_geom,
            t_now,
            target_opt,
            step_idx,
            total_steps,
        )?;

        // Pass 1: unconditional velocity -> state.pred_uncond.
        // Only share the StepGraph slot with Pass 2 when joint_hidden and RopeTable VAs are identical;
        // otherwise run Pass 1 eagerly so Pass 2 captures/replays cleanly without thrashing or stale RoPE.
        let uncond_joint_graphs = if shared_joint_va {
            graphs.as_deref_mut()
        } else {
            None
        };
        self.run_joint_and_head(
            ctx,
            state,
            uncond_joint_graphs,
            cond_geom,
            true,
            step_idx,
            total_steps,
        )?;
        ctx.scope(|s| {
            let dst = state.pred_uncond.as_mut().expect("checked pred_uncond");
            nn::copy_into(s, &state.pred_out, dst)
        })?;

        // Pass 2: conditional velocity -> state.pred_out
        self.run_joint_and_head(
            ctx,
            state,
            graphs,
            cond_geom,
            false,
            step_idx,
            total_steps,
        )?;

        // Exact FP32 CFG blend + FP32 Euler step:
        // x_f32 += (t_next - t_now) * (uncond + cfg_scale * (cond - uncond))
        let dt = t_next - t_now;
        ctx.scope(|s| {
            let uncond_bf16 = state.pred_uncond.as_ref().expect("checked pred_uncond");
            let u_f32 = nn::to_dtype(s, uncond_bf16, DType::F32)?;
            let mut neg_u = nn::to_dtype(s, uncond_bf16, DType::F32)?;
            nn::scale_in_place(s, &mut neg_u, -1.0)?;
            let mut guided = nn::to_dtype(s, &state.pred_out, DType::F32)?;
            nn::add_in_place(s, &mut guided, &neg_u)?;
            nn::scale_in_place(s, &mut guided, cfg_scale)?;
            nn::add_in_place(s, &mut guided, &u_f32)?;
            nn::scale_in_place(s, &mut guided, dt)?;
            nn::add_in_place(s, &mut state.latent_x_f32, &guided)
        })
    }
}

// ============================================================================
// Flux3KleinPipeline (Flux3AlphaSchedule + Shared AutoencoderKLFlux2)
// ============================================================================

/// Typed generation request consumed by [`Flux3KleinPipeline::generate`].
#[derive(Debug, Clone)]
pub struct Flux3KleinGenerateRequest {
    pub task: TaskKind,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub guidance: f32,
    pub seed: u64,
    pub turbo: bool,
    pub prompt: Option<String>,
    pub neg_prompt: Option<String>,
    pub prompt_embeds: Option<Tensor>,
    pub neg_prompt_embeds: Option<Tensor>,
    pub references: Vec<ReferenceMedia>,
    pub loras: Vec<LoraSpec>,
    pub quant_policy: strassen::adapter::QuantPolicy,
    pub attn_policy: strassen::adapter::AttentionPolicy,
}

impl Flux3KleinGenerateRequest {
    pub fn text_to_image(width: u32, height: u32, steps: usize) -> Self {
        Self {
            task: TaskKind::TextToImage,
            width,
            height,
            steps,
            guidance: 4.0,
            seed: 0,
            turbo: false,
            prompt: None,
            neg_prompt: None,
            prompt_embeds: None,
            neg_prompt_embeds: None,
            references: Vec::new(),
            loras: Vec::new(),
            quant_policy: strassen::adapter::QuantPolicy::auto(),
            attn_policy: strassen::adapter::AttentionPolicy::auto(),
        }
    }

    pub fn with_task(mut self, task: TaskKind) -> Self {
        self.task = task;
        self
    }
}

/// Typed inference pipeline for FLUX.3 Image Klein (`TextToImage` / `ImageEdit` / `Upscale`).
/// (`TextToImage`, `ImageEdit`, and `Upscale`) supporting:
/// - `generate`: Base CFG 4.0 (50 steps, `flow_map=false`, condition caching)
/// - `generate_turbo`: Distilled flow-map (16 steps, `flow_map=true`, `target_timestep_embedder`)
/// - `image` / `upscale`: reference encoding + optional start-frame denoise truncation
/// - `Flux3AlphaSchedule` (`alpha = 16.0`), FP32 Euler stepping, `StepGraph` caching,
///   and shared `AutoencoderKLFlux2` (`flux_2::Flux2Vae`) encode/decode hookup.
pub struct Flux3KleinPipeline {
    cached_ctx: Option<StepCtx>,
    engine: Arc<Engine>,
    transformer: Flux3Transformer2DModel,
    vae: Option<Arc<Flux2Vae>>,
    vae_engine: Option<Arc<Engine>>,
    tile_config: VaeTileConfig,
    loras: Arc<LoraSet>,
    start_denoise_override: Option<f64>,
    variant_label: String,
    use_graphs: bool,
    alpha: f64,
}

impl Flux3KleinPipeline {
    pub fn new(
        engine: Arc<Engine>,
        transformer: Flux3Transformer2DModel,
        use_graphs: bool,
    ) -> Self {
        let variant_label = Flux3KleinModel::new(transformer.config.clone())
            .map(|m| m.variant_name())
            .unwrap_or_else(|_| "flux-3-klein".into());
        let tile_config = VaeTileConfig::for_vram(engine.vram_budget_bytes());
        Self {
            cached_ctx: None,
            engine,
            transformer,
            vae: None,
            vae_engine: None,
            tile_config,
            loras: LoraSet::empty_arc(),
            start_denoise_override: None,
            variant_label,
            use_graphs,
            alpha: Flux3AlphaSchedule::default().alpha,
        }
    }

    /// Attach the shared `AutoencoderKLFlux2` ([`flux_2::Flux2Vae`]) for reference/start encoding
    /// and tiled decoding to verified RGB8/PNG pixels.
    pub fn with_vae(mut self, vae: Flux2Vae) -> Self {
        self.vae = Some(Arc::new(vae));
        self.vae_engine = None;
        self
    }

    /// Attach a shared resident [`Flux2Vae`] backed by its own `vae_engine` (reused across
    /// `flux-2`, `fibo-2`, and `flux-3-klein` via weight-tensor-hash keying).
    pub fn with_shared_vae(mut self, vae: Arc<Flux2Vae>, vae_engine: Arc<Engine>) -> Self {
        self.set_shared_vae(vae, vae_engine);
        self
    }

    /// Re-attach or replace the shared resident [`Flux2Vae`] and its owning `vae_engine` on a
    /// warm [`Flux3KleinPipeline`] (e.g. after re-promoting from `HostRam`).
    pub fn set_shared_vae(&mut self, vae: Arc<Flux2Vae>, vae_engine: Arc<Engine>) {
        self.vae = Some(vae);
        self.vae_engine = Some(vae_engine);
    }

    /// Detach strong `Arc<Flux2Vae>` and `Arc<Engine>` references so demoting this pipeline to
    /// host RAM never pins the shared non-VMM `Flux2Vae` in VRAM after
    /// `SharedFlux2VaePool::trim()` or `clear_device()`.
    pub fn detach_shared_vae(&mut self) {
        if let Some(vae_engine) = &self.vae_engine {
            vae_engine.release_ephemeral_buffers();
        }
        self.vae = None;
        self.vae_engine = None;
    }

    /// Whether a VAE is currently attached to this pipeline.
    pub fn has_vae(&self) -> bool {
        self.vae.is_some()
    }

    /// Underlying `vae_engine` when a shared VAE is attached.
    pub fn vae_engine(&self) -> Option<&Arc<Engine>> {
        self.vae_engine.as_ref()
    }

    /// Configure spatial tiling for [`Flux2Vae::decode_tokens_to_rgb8`].
    pub fn with_tile_config(mut self, tile_config: VaeTileConfig) -> Self {
        self.tile_config = tile_config;
        self
    }

    /// Release the cached `StepCtx` scratch slab when demoting this runner out of VRAM.
    pub fn clear_cached_ctx(&mut self) {
        self.cached_ctx = None;
    }

    /// Attach a runtime [`LoraSet`] applied during denoising.
    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.loras = loras;
        self
    }

    /// Hot-swap the active runtime [`LoraSet`] in-place without reloading base DiT weights.
    pub fn set_loras(&mut self, loras: Arc<LoraSet>) {
        self.loras = loras;
    }

    /// Override the `denoise` level (`(0, 1]`) when a `StartFrame` is supplied.
    pub fn with_start_denoise(mut self, denoise: f64) -> Self {
        self.start_denoise_override = Some(denoise);
        self
    }

    /// Override the FLUX.3 alpha schedule parameter (defaults to `16.0`).
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn transformer(&self) -> &Flux3Transformer2DModel {
        &self.transformer
    }

    pub fn transformer_mut(&mut self) -> &mut Flux3Transformer2DModel {
        &mut self.transformer
    }

    pub fn vae(&self) -> Option<&Flux2Vae> {
        self.vae.as_deref()
    }

    fn effective_patch_px(&self) -> u32 {
        self.vae
            .as_deref()
            .map_or(FLUX3_PATCH_PX, Flux2Vae::patch_px)
    }

    fn build_effective_loras(&self, req: &Flux3KleinGenerateRequest) -> strassen::Result<Arc<LoraSet>> {
        if req.loras.is_empty() {
            return Ok(Arc::clone(&self.loras));
        }
        let mut combined = (*self.loras).clone();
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
        cond_in_channels: usize,
    ) -> strassen::Result<(Vec<u8>, u32, u32)> {
        let w = media.width.ok_or_else(|| {
            strassen::Error::Config("FLUX.3 Klein reference media missing width".into())
        })?;
        let h = media.height.ok_or_else(|| {
            strassen::Error::Config("FLUX.3 Klein reference media missing height".into())
        })?;
        let rgb_bytes = checked_rgb8_len(w, h)?;
        if media.bytes.len() == rgb_bytes {
            let vae = self.vae.as_ref().ok_or_else(|| {
                strassen::Error::Unsupported(
                    "RGB8 reference media requires AutoencoderKLFlux2 (Flux2Vae) encoder attached".into(),
                )
            })?;
            let (prep_rgb, pw, ph) = if patch_px == FLUX3_PATCH_PX {
                if num_refs <= 1 {
                    let prep = prepare_single_reference_rgb(&media.bytes, w, h)?;
                    (prep.rgb8, prep.width, prep.height)
                } else {
                    prepare_multi_reference_rgb(&media.bytes, w, h)?
                }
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
        let ref_toks = (rows as usize).checked_mul(cols as usize).ok_or_else(|| {
            strassen::Error::Config(format!(
                "packed latent reference token count overflow for {rows}x{cols}"
            ))
        })?;
        let expected_latent_bytes = checked_latent_bf16_len(ref_toks, cond_in_channels)?;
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
        let expected_latent_bytes = checked_latent_bf16_len(img_tokens, in_channels)?;
        if media.bytes.len() == expected_latent_bytes
            && media.width.unwrap_or(target_w) == target_w
            && media.height.unwrap_or(target_h) == target_h
        {
            return Ok(media.bytes.clone());
        }
        let w = media.width.unwrap_or(target_w);
        let h = media.height.unwrap_or(target_h);
        let rgb_bytes = checked_rgb8_len(w, h)?;
        if media.bytes.len() == rgb_bytes {
            let vae = self.vae.as_ref().ok_or_else(|| {
                strassen::Error::Unsupported(
                    "RGB8 StartFrame requires AutoencoderKLFlux2 (Flux2Vae) encoder attached".into(),
                )
            })?;
            let canvas = if w != target_w || h != target_h {
                resize_cover_crop_rgb8(
                    &media.bytes,
                    w as usize,
                    h as usize,
                    target_w as usize,
                    target_h as usize,
                    RoundingMode::HalfAwayFromZero,
                )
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
    pub fn family(&self) -> &'static str {
        "flux3-klein"
    }

    pub fn variant(&self) -> &str {
        &self.variant_label
    }

    pub fn supported_tasks(&self) -> &[TaskKind] {
        &[TaskKind::TextToImage, TaskKind::ImageEdit, TaskKind::Upscale]
    }

    pub fn supports_task(&self, task: TaskKind) -> bool {
        self.supported_tasks().contains(&task)
    }

    pub fn generate(
        &mut self,
        req: &Flux3KleinGenerateRequest,
        cb: &mut dyn RunCallbacks,
    ) -> strassen::Result<GenerateOutput> {
        if !self.supports_task(req.task) {
            return Err(strassen::Error::Unsupported(format!(
                "Flux3KleinPipeline does not support task {:?}",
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
                "FLUX.3 Klein width ({}) and height ({}) must be non-zero multiples of {patch_px}",
                req.width, req.height
            )));
        }

        let rows = req.height / patch_px;
        let cols = req.width / patch_px;
        let img_tokens = (rows as usize).checked_mul(cols as usize).ok_or_else(|| {
            strassen::Error::Config(format!(
                "FLUX.3 Klein image token count overflow for {rows}x{cols}"
            ))
        })?;
        let cfg = self.transformer.config.clone();

        if !req.guidance.is_finite() {
            return Err(strassen::Error::Config(format!(
                "FLUX.3 Klein guidance must be finite, got {}",
                req.guidance
            )));
        }

        let txt_tokens = match req.prompt_embeds.as_ref() {
            Some(pe) => {
                if pe.ndim() != 2 || pe.dim(0)? == 0 || pe.dim(1)? != cfg.joint_attention_dim {
                    return Err(strassen::Error::Config(format!(
                        "prompt_embeds shape {:?} does not match expected [S>0, {}]",
                        pe.shape(),
                        cfg.joint_attention_dim
                    )));
                }
                pe.dim(0)?
            }
            None => 80.min(FLUX3_MAX_TEXT_TOKENS),
        };

        let use_cfg = !cfg.flow_map && req.neg_prompt_embeds.is_some() && req.guidance > 1.0;
        let uncond_txt_tokens = if use_cfg {
            let npe = req.neg_prompt_embeds.as_ref().expect("checked use_cfg");
            if npe.ndim() != 2 || npe.dim(0)? == 0 || npe.dim(1)? != cfg.joint_attention_dim {
                return Err(strassen::Error::Config(format!(
                    "neg_prompt_embeds shape {:?} does not match expected [S>0, {}]",
                    npe.shape(),
                    cfg.joint_attention_dim
                )));
            }
            Some(npe.dim(0)?)
        } else {
            None
        };

        let effective_loras = self.build_effective_loras(req)?;
        let mut ctx = match self.cached_ctx.take() {
            Some(c) => c,
            None => StepCtx::with_engine(Arc::clone(&self.engine), 64 * 1024 * 1024)?,
        }
        .with_quant_policy(req.quant_policy.clone())
        .with_attn_policy(req.attn_policy.clone())
        .with_loras(effective_loras)
        .with_cancel(cb.cancel_token());
        ctx.begin_step();

        // Partition StartFrame (`image`/`upscale`) vs up to 10 reference images.
        let mut start_media: Option<&ReferenceMedia> = None;
        let mut cond_refs: Vec<&ReferenceMedia> = Vec::new();
        for media in &req.references {
            if media.role == ReferenceRole::StartFrame && start_media.is_none() {
                start_media = Some(media);
            } else if cond_refs.len() < FLUX3_MAX_REFERENCES {
                cond_refs.push(media);
            }
        }

        let mut upscale_canvas: Option<ReferenceMedia> = None;
        if req.task == TaskKind::Upscale
            && cond_refs.is_empty()
            && let Some(sm) = start_media
        {
            let sw = sm.width.unwrap_or(req.width);
            let sh = sm.height.unwrap_or(req.height);
            let is_rgb8 = sm.bytes.len() == checked_rgb8_len(sw, sh)?;
            if is_rgb8 {
                let canvas_rgb = if sw != req.width || sh != req.height {
                    resize_cover_crop_rgb8(
                        &sm.bytes,
                        sw as usize,
                        sh as usize,
                        req.width as usize,
                        req.height as usize,
                        RoundingMode::HalfAwayFromZero,
                    )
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

        let vae_ctx_owned = self
            .vae_engine
            .as_ref()
            .map(|e| StepCtx::with_engine(Arc::clone(e), 64 * 1024 * 1024))
            .transpose()?;

        let mut ref_tokens_bf16 = Vec::new();
        let mut ref_grids: Vec<(u32, u32)> = Vec::new();
        let mut total_ref_tokens = 0usize;
        if !cond_refs.is_empty() {
            let vae_ctx = vae_ctx_owned.as_ref().unwrap_or(&ctx);
            vae_ctx.begin_step();
            let count = cond_refs.len();
            for media in &cond_refs {
                let (tok_bytes, r, c) = self.encode_reference_media(
                    vae_ctx,
                    media,
                    count,
                    patch_px,
                    cfg.cond_in_channels,
                )?;
                ref_tokens_bf16.extend_from_slice(&tok_bytes);
                ref_grids.push((r, c));
                let r_toks = (r as usize).checked_mul(c as usize).ok_or_else(|| {
                    strassen::Error::Config(format!(
                        "FLUX.3 Klein reference token count overflow for {r}x{c}"
                    ))
                })?;
                total_ref_tokens = total_ref_tokens.checked_add(r_toks).ok_or_else(|| {
                    strassen::Error::Config(
                        "FLUX.3 Klein total reference token count overflow".into(),
                    )
                })?;
            }
        }

        let schedule_builder = Flux3AlphaSchedule::new(self.alpha);
        let mut timesteps = schedule_builder.sigmas(req.steps.max(1));

        let noise_bytes = deterministic_gaussian_bf16_vec(
            req.seed ^ 0x464c_5558_3300_0001,
            img_tokens * cfg.in_channels,
        );
        let init_latent_bytes = if let Some(sm) = start_media {
            let denoise = self
                .start_denoise_override
                .unwrap_or_else(|| f64::from(sm.weight));
            if !denoise.is_finite() || denoise <= 0.0 || denoise > 1.0 {
                return Err(strassen::Error::Config(format!(
                    "FLUX.3 Klein start denoise must be finite and in (0, 1], got {denoise}"
                )));
            }
            if denoise < 1.0 {
                let vae_ctx = vae_ctx_owned.as_ref().unwrap_or(&ctx);
                vae_ctx.begin_step();
                let start_bf16 = if let Some(ref canvas_media) = upscale_canvas {
                    let vae = self.vae.as_ref().ok_or_else(|| {
                        strassen::Error::Unsupported(
                            "RGB8 StartFrame requires AutoencoderKLFlux2 (Flux2Vae) encoder attached".into(),
                        )
                    })?;
                    let (toks, _, _) = vae.encode_rgb8_to_tokens(
                        vae_ctx,
                        &canvas_media.bytes,
                        req.width,
                        req.height,
                    )?;
                    toks
                } else {
                    self.encode_start_frame(
                        vae_ctx,
                        sm,
                        req.width,
                        req.height,
                        img_tokens,
                        cfg.in_channels,
                    )?
                };
                timesteps = truncate_schedule_for_denoise(&timesteps, denoise)?;
                noise_start_latent_bf16(&start_bf16, &noise_bytes, timesteps[0])?
            } else {
                noise_bytes
            }
        } else {
            noise_bytes
        };

        let positions = joint_position_ids(rows, cols, txt_tokens, &ref_grids);
        let rope_joint = RopeTable::from_nd_axes(
            &ctx,
            &positions,
            &cfg.axes_dims_rope,
            cfg.rope_theta,
            RopeLayout::Interleaved,
        )?;
        let rope_joint_uncond = if let Some(u_txt) = uncond_txt_tokens {
            if u_txt == txt_tokens {
                Some(rope_joint.clone())
            } else {
                let u_positions = joint_position_ids(rows, cols, u_txt, &ref_grids);
                Some(RopeTable::from_nd_axes(
                    &ctx,
                    &u_positions,
                    &cfg.axes_dims_rope,
                    cfg.rope_theta,
                    RopeLayout::Interleaved,
                )?)
            }
        } else {
            None
        };

        let mut state = Flux3KleinStepState::allocate_full(
            &ctx,
            &cfg,
            img_tokens,
            total_ref_tokens,
            ref_grids.len(),
            txt_tokens,
            uncond_txt_tokens,
            rope_joint,
            rope_joint_uncond,
        )?;

        state.set_latent_from_bf16(&ctx, &init_latent_bytes)?;
        if total_ref_tokens > 0
            && let Some(ref mut ref_dst) = state.ref_latents
        {
            ctx.upload_bf16_into(ref_dst, &ref_tokens_bf16)?;
        }
        if let Some(ref pe) = req.prompt_embeds {
            nn::copy_into(&ctx, pe, &mut state.text_embeds)?;
        } else {
            let txt_bytes = deterministic_bf16_vec(
                req.seed ^ 0x464c_5558_3300_0002,
                txt_tokens * cfg.joint_attention_dim,
                0.1,
            );
            ctx.upload_bf16_into(&mut state.text_embeds, &txt_bytes)?;
        }
        if use_cfg {
            let npe = req.neg_prompt_embeds.as_ref().expect("checked use_cfg");
            let dst = state.text_embeds_uncond.as_mut().expect("checked use_cfg");
            nn::copy_into(&ctx, npe, dst)?;
        }

        let total_steps = timesteps.len().saturating_sub(1);
        let mut graph = StepGraph::new(self.use_graphs && self.engine.is_cuda());
        let use_condition_cache = !cfg.flow_map;
        let _plan_guard = self.engine.denoise_plan_guard();

        for (step_idx, win) in timesteps.windows(2).enumerate() {
            ctx.check_cancelled()?;
            if use_cfg {
                self.transformer.denoise_step_cfg(
                    &mut ctx,
                    &mut state,
                    Some(&mut graph),
                    win[0] as f32,
                    win[1] as f32,
                    req.guidance,
                    use_condition_cache,
                    step_idx,
                    total_steps,
                )?;
            } else {
                self.transformer.denoise_step(
                    &mut ctx,
                    &mut state,
                    Some(&mut graph),
                    win[0] as f32,
                    win[1] as f32,
                    use_condition_cache,
                    step_idx,
                    total_steps,
                )?;
            }
            cb.on_progress(step_idx + 1, total_steps, win[0]);
        }
        drop(_plan_guard);
        self.engine.sync_compute()?;

        let lat_out = state.read_latent_as_bf16(&ctx)?;
        let lat_tensor = Tensor::from_host_bf16(&lat_out, [img_tokens, cfg.out_channels])?;

        let mut out = GenerateOutput::new(ctx.telemetry()).with_latents(lat_tensor);
        if let Some(ref vae) = self.vae
            && vae.has_decoder()
        {
            let vae_ctx = vae_ctx_owned.as_ref().unwrap_or(&ctx);
            vae_ctx.begin_step();
            let decoded =
                vae.decode_tokens_to_rgba8(vae_ctx, &lat_out, rows, cols, self.tile_config)?;
            let img_tensor = Tensor::from_host_bytes(
                decoded.rgba8,
                [decoded.height as usize, decoded.width as usize, 4],
                DType::U8,
            )?;
            out = out.with_image(img_tensor);
        }
        self.cached_ctx = Some(ctx);
        Ok(out)
    }
}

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
