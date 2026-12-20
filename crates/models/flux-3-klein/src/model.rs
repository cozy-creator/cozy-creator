//! Executable FLUX.3 Image Klein DiT (`Flux3Transformer2DModel`, 359/357 zero-bias tensors,
//! 43 uniform parallel blocks) built cleanly on `strassen::v1` + `strassen::toolkit` +
//! `strassen_model::SlotPool`.

use std::sync::Arc;

use strassen::adapter::LoraSet;
use strassen::ctx::StepCtx;
use strassen::diffusion::{
    CfgArgs, SinusoidalTimestepConfig, cfg_blend_f32_or_bf16, f32_to_bf16_bits,
    sinusoidal_timestep_embedding_bf16,
};
use strassen::graph::StepGraph;
use strassen::graph_cache::{ExecutionRegime, GraphKey, RefSegmentMeta, TensorSig};
use strassen::nn::{
    self, AttnSpec, Attention, LayerNorm, Linear, LinearPrologue, RMSNorm, RopeTable,
};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightManifest};
use strassen_components::rope::{
    flux3_4d_positions, flux3_image_positions, flux3_reference_positions, flux3_text_positions,
    rope_tables_alias,
};
use strassen_model::SlotPool;

use crate::config::{FLUX3_IMAGE_ROPE_SCALE, Flux3KleinConfig};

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
    flux3_4d_positions(
        img_rows,
        img_cols,
        txt_tokens,
        ref_grids,
        FLUX3_IMAGE_ROPE_SCALE,
    )
}

/// Diffusers `Timesteps(num_channels=dim, flip_sin_to_cos=True, downscale_freq_shift=0)`
/// matching `packages/flux-3-klein/flux_3_klein/klein.py::_embed` (`now = bf16(t); time_proj(now * 1000).to(bf16)`).
pub fn timestep_sinusoidal_bf16(value: f32, dim: usize) -> strassen::Result<Vec<u8>> {
    sinusoidal_timestep_embedding_bf16(
        &[value],
        dim,
        SinusoidalTimestepConfig::scaled_1000_bf16_f64(),
    )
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

// ============================================================================
// SlotPool-Backed Step Layout & Structural GraphKey Builder
// ============================================================================

pub(crate) const SLOT_LATENT_F32: &str = "latent_f32";
pub(crate) const SLOT_LATENT_BF16: &str = "latent_bf16";
pub(crate) const SLOT_PRED_OUT: &str = "pred_out";
pub(crate) const SLOT_PRED_UNCOND: &str = "pred_uncond";
pub(crate) const SLOT_TEXT_EMBEDS: &str = "text_embeds";
pub(crate) const SLOT_TEXT_EMBEDS_UNCOND: &str = "text_embeds_uncond";
pub(crate) const SLOT_REF_LATENTS: &str = "ref_latents";
pub(crate) const SLOT_IMG_HIDDEN: &str = "img_hidden";
pub(crate) const SLOT_TXT_HIDDEN: &str = "txt_hidden";
pub(crate) const SLOT_TXT_HIDDEN_UNCOND: &str = "txt_hidden_uncond";
pub(crate) const SLOT_REF_HIDDEN: &str = "ref_hidden";
pub(crate) const SLOT_JOINT_HIDDEN: &str = "joint_hidden";
pub(crate) const SLOT_JOINT_HIDDEN_UNCOND: &str = "joint_hidden_uncond";
pub(crate) const SLOT_T_SIN: &str = "t_sin";
pub(crate) const SLOT_T_ZERO_SIN: &str = "t_zero_sin";
pub(crate) const SLOT_T_TARGET_SIN: &str = "t_target_sin";
pub(crate) const SLOT_EARLY_MOD_IMG: &str = "early_mod_img";
pub(crate) const SLOT_EARLY_MOD_TXT: &str = "early_mod_txt";
pub(crate) const SLOT_EARLY_MOD_REF: &str = "early_mod_ref";
pub(crate) const SLOT_SINGLE_MOD_IMG: &str = "single_mod_img";
pub(crate) const SLOT_SINGLE_MOD_TXT: &str = "single_mod_txt";
pub(crate) const SLOT_SINGLE_MOD_REF: &str = "single_mod_ref";
pub(crate) const SLOT_MOD_FINAL: &str = "mod_final";

/// Lightweight step geometry + RoPE bindings paired with [`strassen_model::SlotPool`] for
/// zero-reallocation fixed-VA CUDA Graph capture and replay.
#[derive(Debug)]
pub struct Flux3StepLayout {
    pub rope_joint: RopeTable,
    pub rope_joint_uncond: Option<RopeTable>,
    pub rope_joint_uncond_aliases_cond: bool,
    pub img_tokens: usize,
    pub txt_tokens: usize,
    pub uncond_txt_tokens: usize,
    pub ref_tokens: usize,
    pub ref_count: usize,
    pub with_cfg: bool,
    pub cond_cached: bool,
    pub lora_epoch: u64,
    pub attn_policy_hash: u64,
    pub model_instance_id: u64,
}

impl Flux3StepLayout {
    /// Validate token geometry, bind RoPE tables, and allocate/reuse every fixed-VA buffer in `slots`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        ctx: &StepCtx,
        slots: &mut SlotPool,
        cfg: &Flux3KleinConfig,
        img_tokens: usize,
        ref_tokens: usize,
        ref_count: usize,
        txt_tokens: usize,
        uncond_txt_tokens: Option<usize>,
        rope_joint: RopeTable,
        rope_joint_uncond: Option<RopeTable>,
        lora_epoch: u64,
        attn_policy_hash: u64,
        model_instance_id: u64,
    ) -> strassen::Result<Self> {
        cfg.validate()?;
        if img_tokens == 0 || txt_tokens == 0 {
            return Err(strassen::Error::Config(format!(
                "Flux3StepLayout requires non-zero img_tokens ({img_tokens}) and txt_tokens ({txt_tokens})"
            )));
        }
        if (ref_tokens == 0) != (ref_count == 0) {
            return Err(strassen::Error::Config(format!(
                "Flux3StepLayout ref_tokens ({ref_tokens}) and ref_count ({ref_count}) must both be zero or both non-zero"
            )));
        }
        let s_total = img_tokens + txt_tokens + ref_tokens;
        if rope_joint.seq_len() != s_total {
            return Err(strassen::Error::Config(format!(
                "Flux3StepLayout rope_joint seq_len {} != expected {s_total}",
                rope_joint.seq_len()
            )));
        }
        let (with_cfg, u_txt) = match uncond_txt_tokens {
            Some(0) => {
                return Err(strassen::Error::Config(
                    "Flux3StepLayout uncond_txt_tokens must be non-zero when CFG is enabled".into(),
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
                        "Flux3StepLayout requires rope_joint_uncond when uncond_txt_tokens ({u_txt}) != txt_tokens ({txt_tokens})"
                    )));
                }
            };
            if r.seq_len() != expected_u {
                return Err(strassen::Error::Config(format!(
                    "Flux3StepLayout rope_joint_uncond seq_len {} != expected {expected_u}",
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
        let map_err = |e: strassen_model::ModelError| strassen::Error::Runtime(e.to_string());

        // Prune stale reference / uncond slots from prior warm runs so T2I or non-CFG runs do not
        // keep unused reference/CFG VRAM pinned (steady-state matching geometry still reuses 100%
        // of fixed-VA slots without bumping `slots.epoch()`).
        let has_stale_ref_slots = ref_tokens == 0
            && (slots.get(SLOT_REF_LATENTS).is_some() || slots.get(SLOT_REF_HIDDEN).is_some());
        let has_stale_cfg_slots = !with_cfg
            && (slots.get(SLOT_PRED_UNCOND).is_some()
                || slots.get(SLOT_TEXT_EMBEDS_UNCOND).is_some()
                || slots.get(SLOT_TXT_HIDDEN_UNCOND).is_some()
                || slots.get(SLOT_JOINT_HIDDEN_UNCOND).is_some());
        let has_stale_uncond_joint = with_cfg
            && u_txt == txt_tokens
            && slots.get(SLOT_JOINT_HIDDEN_UNCOND).is_some();
        if has_stale_ref_slots || has_stale_cfg_slots || has_stale_uncond_joint {
            slots.clear();
        }

        slots
            .allocate_or_reuse(ctx, SLOT_LATENT_F32, &[img_tokens, cfg.in_channels], DType::F32)
            .map_err(map_err)?;
        slots
            .allocate_or_reuse(ctx, SLOT_LATENT_BF16, &[img_tokens, cfg.in_channels], DType::Bf16)
            .map_err(map_err)?;
        slots
            .allocate_or_reuse(ctx, SLOT_PRED_OUT, &[img_tokens, cfg.out_channels], DType::Bf16)
            .map_err(map_err)?;
        slots
            .allocate_or_reuse(
                ctx,
                SLOT_TEXT_EMBEDS,
                &[txt_tokens, cfg.joint_attention_dim],
                DType::Bf16,
            )
            .map_err(map_err)?;
        slots
            .allocate_or_reuse(ctx, SLOT_IMG_HIDDEN, &[img_tokens, d], DType::Bf16)
            .map_err(map_err)?;
        slots
            .allocate_or_reuse(ctx, SLOT_TXT_HIDDEN, &[txt_tokens, d], DType::Bf16)
            .map_err(map_err)?;
        slots
            .allocate_or_reuse(ctx, SLOT_JOINT_HIDDEN, &[s_total, d], DType::Bf16)
            .map_err(map_err)?;
        slots
            .allocate_or_reuse(ctx, SLOT_T_SIN, &[1, td], DType::Bf16)
            .map_err(map_err)?;
        slots
            .allocate_or_reuse(ctx, SLOT_T_ZERO_SIN, &[1, td], DType::Bf16)
            .map_err(map_err)?;
        slots
            .allocate_or_reuse(ctx, SLOT_EARLY_MOD_IMG, &[1, 3 * d], DType::Bf16)
            .map_err(map_err)?;
        slots
            .allocate_or_reuse(ctx, SLOT_EARLY_MOD_TXT, &[1, 3 * d], DType::Bf16)
            .map_err(map_err)?;
        slots
            .allocate_or_reuse(ctx, SLOT_EARLY_MOD_REF, &[1, 3 * d], DType::Bf16)
            .map_err(map_err)?;
        slots
            .allocate_or_reuse(ctx, SLOT_SINGLE_MOD_IMG, &[1, 3 * d], DType::Bf16)
            .map_err(map_err)?;
        slots
            .allocate_or_reuse(ctx, SLOT_SINGLE_MOD_TXT, &[1, 3 * d], DType::Bf16)
            .map_err(map_err)?;
        slots
            .allocate_or_reuse(ctx, SLOT_SINGLE_MOD_REF, &[1, 3 * d], DType::Bf16)
            .map_err(map_err)?;
        slots
            .allocate_or_reuse(ctx, SLOT_MOD_FINAL, &[1, 2 * d], DType::Bf16)
            .map_err(map_err)?;

        if cfg.flow_map {
            slots
                .allocate_or_reuse(ctx, SLOT_T_TARGET_SIN, &[1, td], DType::Bf16)
                .map_err(map_err)?;
        }
        if ref_tokens > 0 {
            slots
                .allocate_or_reuse(
                    ctx,
                    SLOT_REF_LATENTS,
                    &[ref_tokens, cfg.cond_in_channels],
                    DType::Bf16,
                )
                .map_err(map_err)?;
            slots
                .allocate_or_reuse(ctx, SLOT_REF_HIDDEN, &[ref_tokens, d], DType::Bf16)
                .map_err(map_err)?;
        }
        if with_cfg {
            slots
                .allocate_or_reuse(
                    ctx,
                    SLOT_PRED_UNCOND,
                    &[img_tokens, cfg.out_channels],
                    DType::Bf16,
                )
                .map_err(map_err)?;
            slots
                .allocate_or_reuse(
                    ctx,
                    SLOT_TEXT_EMBEDS_UNCOND,
                    &[u_txt, cfg.joint_attention_dim],
                    DType::Bf16,
                )
                .map_err(map_err)?;
            slots
                .allocate_or_reuse(ctx, SLOT_TXT_HIDDEN_UNCOND, &[u_txt, d], DType::Bf16)
                .map_err(map_err)?;
            if u_txt != txt_tokens {
                slots
                    .allocate_or_reuse(
                        ctx,
                        SLOT_JOINT_HIDDEN_UNCOND,
                        &[img_tokens + u_txt + ref_tokens, d],
                        DType::Bf16,
                    )
                    .map_err(map_err)?;
            }
        }

        Ok(Self {
            rope_joint,
            rope_joint_uncond: resolved_rope_uncond,
            rope_joint_uncond_aliases_cond,
            img_tokens,
            txt_tokens,
            uncond_txt_tokens: u_txt,
            ref_tokens,
            ref_count,
            with_cfg,
            cond_cached: false,
            lora_epoch,
            attn_policy_hash,
            model_instance_id,
        })
    }

    #[inline]
    pub fn cfg_joint_shares_va(&self) -> bool {
        self.with_cfg
            && self.uncond_txt_tokens == self.txt_tokens
            && self.rope_joint_uncond_aliases_cond
    }

    /// Build a complete structural [`GraphKey`] via `strassen::toolkit::graph_cache` incorporating
    /// regime, ordered stream segments, LoRA epoch, SlotPool VA epoch, attention policy, and tensor
    /// signatures.
    pub fn build_graph_key(
        &self,
        slots: &SlotPool,
        flow_map: bool,
        cache_active: bool,
        use_uncond_text: bool,
    ) -> GraphKey {
        let eff_txt = if use_uncond_text {
            self.uncond_txt_tokens
        } else {
            self.txt_tokens
        };
        let tag = match (flow_map, cache_active, self.with_cfg, use_uncond_text) {
            (true, _, _, _) => "flow_map",
            (false, true, true, true) => "base_cached_cfg_uncond",
            (false, true, true, false) => "base_cached_cfg_cond",
            (false, true, false, _) => "base_cached",
            (false, false, true, true) => "base_uncached_cfg_uncond",
            (false, false, true, false) => "base_uncached_cfg_cond",
            (false, false, false, _) => "base_uncached",
        };
        let mut segments = vec![
            RefSegmentMeta {
                role_tag: 1,
                token_len: self.img_tokens,
                start_offset: 0,
            },
            RefSegmentMeta {
                role_tag: 2,
                token_len: eff_txt,
                start_offset: self.img_tokens,
            },
        ];
        if self.ref_tokens > 0 {
            segments.push(RefSegmentMeta {
                role_tag: 3u32.wrapping_add(self.ref_count as u32),
                token_len: self.ref_tokens,
                start_offset: self.img_tokens + eff_txt,
            });
        }
        let regime = ExecutionRegime::new(tag).with_segments(segments);
        let mut builder = GraphKey::builder(0, 0)
            .model_instance_id(self.model_instance_id)
            .regime(&regime)
            .lora_epoch(self.lora_epoch)
            .scratch_gen(slots.epoch())
            .attention_policy_hash(self.attn_policy_hash);
        // Hash every persistent tensor VA read/written inside StepGraph capture (including RoPE
        // tables, text/reference conditioning slots, hidden streams, and modulation buffers) so a
        // warm StepGraph can NEVER replay freed GPU pointers across invocations.
        builder = builder.push_io_sig(TensorSig::from_tensor(self.rope_joint.cos(), 0));
        builder = builder.push_io_sig(TensorSig::from_tensor(self.rope_joint.sin(), 0));
        if let Some(ref rope_u) = self.rope_joint_uncond {
            builder = builder.push_io_sig(TensorSig::from_tensor(rope_u.cos(), 0));
            builder = builder.push_io_sig(TensorSig::from_tensor(rope_u.sin(), 0));
        }
        let joint_slot = if use_uncond_text && self.uncond_txt_tokens != self.txt_tokens {
            SLOT_JOINT_HIDDEN_UNCOND
        } else {
            SLOT_JOINT_HIDDEN
        };
        for slot_name in [
            SLOT_LATENT_BF16,
            joint_slot,
            SLOT_IMG_HIDDEN,
            SLOT_TXT_HIDDEN,
            SLOT_TEXT_EMBEDS,
            SLOT_EARLY_MOD_IMG,
            SLOT_EARLY_MOD_TXT,
            SLOT_EARLY_MOD_REF,
            SLOT_SINGLE_MOD_IMG,
            SLOT_SINGLE_MOD_TXT,
            SLOT_SINGLE_MOD_REF,
        ] {
            if let Some(t) = slots.get(slot_name) {
                builder = builder.push_io_sig(TensorSig::from_tensor(t, 0));
            }
        }
        if self.with_cfg {
            for slot_name in [SLOT_TEXT_EMBEDS_UNCOND, SLOT_TXT_HIDDEN_UNCOND] {
                if let Some(t) = slots.get(slot_name) {
                    builder = builder.push_io_sig(TensorSig::from_tensor(t, 0));
                }
            }
        }
        if self.ref_tokens > 0 {
            for slot_name in [SLOT_REF_LATENTS, SLOT_REF_HIDDEN] {
                if let Some(t) = slots.get(slot_name) {
                    builder = builder.push_io_sig(TensorSig::from_tensor(t, 0));
                }
            }
        }
        builder.build()
    }
}

fn require_slot(slots: &SlotPool, name: &str) -> strassen::Result<Tensor> {
    slots.get(name).cloned().ok_or_else(|| {
        strassen::Error::Config(format!("Flux3 SlotPool missing required slot `{name}`"))
    })
}

/// Upload initial FP32 latent values into `SLOT_LATENT_F32` (exact BF16-rounded-to-F32 or F32).
pub fn upload_latent_f32(ctx: &StepCtx, slots: &SlotPool, values: &[f32]) -> strassen::Result<()> {
    let mut lat_f32 = require_slot(slots, SLOT_LATENT_F32)?;
    ctx.upload_f32_into(&mut lat_f32, values)
}

/// Read current FP32 latent state back to host as little-endian BF16 bytes for VAE decoding.
pub fn read_latent_as_bf16(ctx: &StepCtx, slots: &SlotPool) -> strassen::Result<Vec<u8>> {
    let lat_f32 = require_slot(slots, SLOT_LATENT_F32)?;
    let vals = ctx.to_host_f32(&lat_f32)?;
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    Ok(out)
}

// ============================================================================
// Flux3Transformer2DModel (43 Uniform Parallel Blocks)
// ============================================================================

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

    /// Deactivate all 4 VMM streaming plans before yielding at a `StepYieldGate` boundary.
    pub fn suspend_vmm_plans(&mut self) {
        self.mode_blocks_image.deactivate_plan();
        self.mode_blocks_image_cond.deactivate_plan();
        self.txt_mode_blocks.deactivate_plan();
        self.single_transformer_blocks.deactivate_plan();
    }

    /// Resume all 4 VMM streaming plans after returning from a `StepYieldGate` pause.
    pub fn resume_vmm_plans(
        &mut self,
        loras: &Arc<LoraSet>,
        allow_plan_activate: bool,
    ) -> strassen::Result<()> {
        self.mode_blocks_image
            .resume_plan(loras, allow_plan_activate)?;
        self.mode_blocks_image_cond
            .resume_plan(loras, allow_plan_activate)?;
        self.txt_mode_blocks
            .resume_plan(loras, allow_plan_activate)?;
        self.single_transformer_blocks
            .resume_plan(loras, allow_plan_activate)?;
        Ok(())
    }

    /// Run `txt_mode_blocks` and (if `ref_tokens > 0`) `mode_blocks.image_cond`, plus populate
    /// `single_mod_txt` and `single_mod_ref` from `cond_act`.
    #[allow(clippy::too_many_arguments)]
    fn compute_conditions(
        &mut self,
        ctx: &mut StepCtx,
        slots: &SlotPool,
        layout: &Flux3StepLayout,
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
        let mut t_zero_sin = require_slot(slots, SLOT_T_ZERO_SIN)?;
        ctx.upload_bf16_into(&mut t_zero_sin, &zero_bytes)?;

        let t_target_sin = if self.config.flow_map {
            let then = t_next.ok_or_else(|| {
                strassen::Error::Config(
                    "Flux3Transformer2DModel with flow_map=true requires target timestep `then`"
                        .into(),
                )
            })?;
            let target_bytes = timestep_sinusoidal_bf16(then, td)?;
            let mut slot = require_slot(slots, SLOT_T_TARGET_SIN)?;
            ctx.upload_bf16_into(&mut slot, &target_bytes)?;
            Some(slot)
        } else {
            None
        };

        let mut early_mod_txt = require_slot(slots, SLOT_EARLY_MOD_TXT)?;
        let mut single_mod_txt = require_slot(slots, SLOT_SINGLE_MOD_TXT)?;
        let mut early_mod_ref = require_slot(slots, SLOT_EARLY_MOD_REF)?;
        let mut single_mod_ref = require_slot(slots, SLOT_SINGLE_MOD_REF)?;
        let text_embeds = require_slot(slots, SLOT_TEXT_EMBEDS)?;
        let mut txt_hidden = require_slot(slots, SLOT_TXT_HIDDEN)?;

        self.embedders.with_pinned(ctx, |emb| {
            ctx.scope(|s| {
                let mut cond_temb = emb.timestep_2.forward_with_prologue(
                    s,
                    &emb.timestep_1.forward(s, &t_zero_sin)?,
                    LinearPrologue::Silu,
                )?;
                if let (Some((tt1, tt2)), Some(t_target)) = (&emb.target_timestep, &t_target_sin) {
                    let target_emb = tt2.forward_with_prologue(
                        s,
                        &tt1.forward(s, t_target)?,
                        LinearPrologue::Silu,
                    )?;
                    nn::add_in_place(s, &mut cond_temb, &target_emb)?;
                }
                let cond_act = nn::silu(s, &cond_temb)?;
                emb.early_mod_txt
                    .forward_into(s, &cond_act, &mut early_mod_txt)?;
                emb.single_mod_txt
                    .forward_into(s, &cond_act, &mut single_mod_txt)?;
                if layout.ref_tokens > 0 {
                    emb.early_mod_image_cond
                        .forward_into(s, &cond_act, &mut early_mod_ref)?;
                    emb.single_mod_image_cond
                        .forward_into(s, &cond_act, &mut single_mod_ref)?;
                    let ref_lat = require_slot(slots, SLOT_REF_LATENTS)?;
                    let mut ref_dst = require_slot(slots, SLOT_REF_HIDDEN)?;
                    emb.x_embedder_image_cond
                        .forward_into(s, &ref_lat, &mut ref_dst)?;
                }
                if compute_cond_txt {
                    emb.context_embedder
                        .forward_into(s, &text_embeds, &mut txt_hidden)?;
                }
                if compute_uncond_txt {
                    let src = require_slot(slots, SLOT_TEXT_EMBEDS_UNCOND)?;
                    let mut dst = require_slot(slots, SLOT_TXT_HIDDEN_UNCOND)?;
                    emb.context_embedder.forward_into(s, &src, &mut dst)?;
                }
                Ok(())
            })
        })?;

        let n_mode = self.config.num_mode_blocks;
        if layout.ref_tokens > 0 {
            let ref_start = layout.img_tokens + layout.txt_tokens;
            let rope_ref = layout
                .rope_joint
                .slice(ref_start..ref_start + layout.ref_tokens)?;
            let mut ref_hidden = require_slot(slots, SLOT_REF_HIDDEN)?;
            let ref_len = layout.ref_tokens;
            self.mode_blocks_image_cond.for_each_with_geometry(
                ctx,
                geom,
                graphs.as_deref_mut(),
                |c, idx, block| {
                    let seg = [ModeModSegment {
                        offset: 0,
                        len: ref_len,
                        mod_row: &early_mod_ref,
                    }];
                    block.forward(
                        c,
                        &mut ref_hidden,
                        &seg,
                        &rope_ref,
                        n_mode + idx,
                        step_idx,
                        total_steps,
                    )
                },
            )?;
        }

        if compute_cond_txt {
            let rope_txt = layout
                .rope_joint
                .slice(layout.img_tokens..layout.img_tokens + layout.txt_tokens)?;
            let txt_len = layout.txt_tokens;
            self.txt_mode_blocks.for_each_with_geometry(
                ctx,
                geom,
                graphs.as_deref_mut(),
                |c, idx, block| {
                    let seg = [ModeModSegment {
                        offset: 0,
                        len: txt_len,
                        mod_row: &early_mod_txt,
                    }];
                    block.forward(
                        c,
                        &mut txt_hidden,
                        &seg,
                        &rope_txt,
                        2 * n_mode + idx,
                        step_idx,
                        total_steps,
                    )
                },
            )?;
        }

        if compute_uncond_txt {
            let rope_u = layout
                .rope_joint_uncond
                .as_ref()
                .ok_or_else(|| {
                    strassen::Error::Config("Flux3StepLayout missing rope_joint_uncond".into())
                })?
                .slice(layout.img_tokens..layout.img_tokens + layout.uncond_txt_tokens)?;
            let mut txt_hidden_u = require_slot(slots, SLOT_TXT_HIDDEN_UNCOND)?;
            let u_len = layout.uncond_txt_tokens;
            let uncond_txt_graphs = if compute_cond_txt { None } else { graphs };
            self.txt_mode_blocks.for_each_with_geometry(
                ctx,
                geom,
                uncond_txt_graphs,
                |c, idx, block| {
                    let seg = [ModeModSegment {
                        offset: 0,
                        len: u_len,
                        mod_row: &early_mod_txt,
                    }];
                    block.forward(
                        c,
                        &mut txt_hidden_u,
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

    /// Compute image timestep modulation rows, embed `latent_bf16`, and run `mode_blocks.image`.
    #[allow(clippy::too_many_arguments)]
    fn compute_image_early(
        &mut self,
        ctx: &mut StepCtx,
        slots: &SlotPool,
        layout: &Flux3StepLayout,
        graphs: Option<&mut StepGraph>,
        geom: u64,
        t_now: f32,
        t_next: Option<f32>,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        let td = self.config.timestep_channels;
        let t_bytes = timestep_sinusoidal_bf16(t_now, td)?;
        let mut t_sin = require_slot(slots, SLOT_T_SIN)?;
        ctx.upload_bf16_into(&mut t_sin, &t_bytes)?;

        let t_target_sin = if self.config.flow_map {
            let then = t_next.ok_or_else(|| {
                strassen::Error::Config(
                    "Flux3Transformer2DModel with flow_map=true requires target timestep `then`"
                        .into(),
                )
            })?;
            let target_bytes = timestep_sinusoidal_bf16(then, td)?;
            let mut slot = require_slot(slots, SLOT_T_TARGET_SIN)?;
            ctx.upload_bf16_into(&mut slot, &target_bytes)?;
            Some(slot)
        } else {
            None
        };

        let latent_f32 = require_slot(slots, SLOT_LATENT_F32)?;
        let mut latent_bf16 = require_slot(slots, SLOT_LATENT_BF16)?;
        ctx.scope(|s| {
            let x_bf16 = nn::to_dtype(s, &latent_f32, DType::Bf16)?;
            nn::copy_into(s, &x_bf16, &mut latent_bf16)
        })?;

        let mut early_mod_img = require_slot(slots, SLOT_EARLY_MOD_IMG)?;
        let mut single_mod_img = require_slot(slots, SLOT_SINGLE_MOD_IMG)?;
        let mut mod_final = require_slot(slots, SLOT_MOD_FINAL)?;
        let mut img_hidden = require_slot(slots, SLOT_IMG_HIDDEN)?;

        self.embedders.with_pinned(ctx, |emb| {
            ctx.scope(|s| {
                let mut temb = emb.timestep_2.forward_with_prologue(
                    s,
                    &emb.timestep_1.forward(s, &t_sin)?,
                    LinearPrologue::Silu,
                )?;
                if let (Some((tt1, tt2)), Some(t_target)) = (&emb.target_timestep, &t_target_sin) {
                    let target_emb = tt2.forward_with_prologue(
                        s,
                        &tt1.forward(s, t_target)?,
                        LinearPrologue::Silu,
                    )?;
                    nn::add_in_place(s, &mut temb, &target_emb)?;
                }
                let act = nn::silu(s, &temb)?;
                emb.early_mod_image
                    .forward_into(s, &act, &mut early_mod_img)?;
                emb.single_mod_image
                    .forward_into(s, &act, &mut single_mod_img)?;
                emb.norm_out.forward_into(s, &act, &mut mod_final)?;
                emb.x_embedder_image
                    .forward_into(s, &latent_bf16, &mut img_hidden)
            })
        })?;

        let rope_img = layout.rope_joint.slice(0..layout.img_tokens)?;
        let img_len = layout.img_tokens;
        self.mode_blocks_image
            .for_each_with_geometry(ctx, geom, graphs, |c, idx, block| {
                let seg = [ModeModSegment {
                    offset: 0,
                    len: img_len,
                    mod_row: &early_mod_img,
                }];
                block.forward(c, &mut img_hidden, &seg, &rope_img, idx, step_idx, total_steps)
            })
    }

    /// Assemble joint `[image, txt, ref?]` hidden sequence, run all 28 `single_transformer_blocks`,
    /// and project `[0..img_tokens]` through `norm_out` + `proj_out` into `SLOT_PRED_OUT`.
    #[allow(clippy::too_many_arguments)]
    fn run_joint_and_head(
        &mut self,
        ctx: &mut StepCtx,
        slots: &SlotPool,
        layout: &Flux3StepLayout,
        graphs: Option<&mut StepGraph>,
        geom: u64,
        use_uncond_text: bool,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        let img_tokens = layout.img_tokens;
        let ref_tokens = layout.ref_tokens;
        let txt_tokens = if use_uncond_text {
            layout.uncond_txt_tokens
        } else {
            layout.txt_tokens
        };
        let use_alt_joint = use_uncond_text && layout.uncond_txt_tokens != layout.txt_tokens;
        let mut joint = require_slot(
            slots,
            if use_alt_joint {
                SLOT_JOINT_HIDDEN_UNCOND
            } else {
                SLOT_JOINT_HIDDEN
            },
        )?;
        let img_hidden = require_slot(slots, SLOT_IMG_HIDDEN)?;
        let txt_src = require_slot(
            slots,
            if use_uncond_text {
                SLOT_TXT_HIDDEN_UNCOND
            } else {
                SLOT_TXT_HIDDEN
            },
        )?;

        ctx.scope(|s| {
            let mut img_dst = joint.narrow(0, 0, img_tokens)?;
            nn::copy_into(s, &img_hidden, &mut img_dst)?;
            let mut txt_dst = joint.narrow(0, img_tokens, txt_tokens)?;
            nn::copy_into(s, &txt_src, &mut txt_dst)?;
            if ref_tokens > 0 {
                let ref_src = require_slot(slots, SLOT_REF_HIDDEN)?;
                let mut ref_dst = joint.narrow(0, img_tokens + txt_tokens, ref_tokens)?;
                nn::copy_into(s, &ref_src, &mut ref_dst)?;
            }
            Ok(())
        })?;

        let single_offset = 3 * self.config.num_mode_blocks;
        let rope_joint = if use_uncond_text {
            layout.rope_joint_uncond.as_ref().ok_or_else(|| {
                strassen::Error::Config(
                    "Flux3StepLayout missing rope_joint_uncond for unconditional pass".into(),
                )
            })?
        } else {
            &layout.rope_joint
        };
        let mod_img = require_slot(slots, SLOT_SINGLE_MOD_IMG)?;
        let mod_txt = require_slot(slots, SLOT_SINGLE_MOD_TXT)?;
        let mod_ref = require_slot(slots, SLOT_SINGLE_MOD_REF)?;

        self.single_transformer_blocks
            .for_each_with_geometry(ctx, geom, graphs, |c, idx, block| {
                if ref_tokens > 0 {
                    let segs = [
                        ModeModSegment {
                            offset: 0,
                            len: img_tokens,
                            mod_row: &mod_img,
                        },
                        ModeModSegment {
                            offset: img_tokens,
                            len: txt_tokens,
                            mod_row: &mod_txt,
                        },
                        ModeModSegment {
                            offset: img_tokens + txt_tokens,
                            len: ref_tokens,
                            mod_row: &mod_ref,
                        },
                    ];
                    block.forward(
                        c,
                        &mut joint,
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
                            mod_row: &mod_img,
                        },
                        ModeModSegment {
                            offset: img_tokens,
                            len: txt_tokens,
                            mod_row: &mod_txt,
                        },
                    ];
                    block.forward(
                        c,
                        &mut joint,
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
        let mod_final = require_slot(slots, SLOT_MOD_FINAL)?;
        let mut pred_out = require_slot(slots, SLOT_PRED_OUT)?;
        self.embedders.with_pinned(ctx, |emb| {
            ctx.scope(|s| {
                let target_img = joint.narrow(0, 0, img_tokens)?;
                let final_scale = mod_final.narrow(1, 0, d)?;
                let final_shift = mod_final.narrow(1, d, d)?;
                emb.proj_out.forward_with_prologue_into(
                    s,
                    &target_img,
                    LinearPrologue::AdaLnLayerNorm {
                        shift: &final_shift,
                        scale: &final_scale,
                        eps,
                    },
                    &mut pred_out,
                )
            })
        })
    }

    /// Execute one real values-free step on `ctx` (`Engine::dry_run` or `Engine::cpu`) so
    /// `strassen` records every real op, alias group, scope lifetime, transfer, and `sdpa:` tag.
    pub fn dry_run_step(
        cfg: &Flux3KleinConfig,
        ctx: &mut StepCtx,
        geom: &strassen::DenoiseGeometry,
        loader: &WeightLoader,
    ) -> strassen::Result<()> {
        let img_tokens = geom.latent_tokens(crate::config::FLUX3_PATCH_PX).max(1);
        let txt_tokens = (geom.text_tokens as usize).max(1);
        let ref_tokens = geom.reference_tokens as usize;
        let ref_count = usize::from(ref_tokens > 0);
        let s_total = img_tokens + txt_tokens + ref_tokens;
        let rope_joint = RopeTable::from_1d(
            ctx,
            s_total,
            cfg.head_dim,
            cfg.rope_theta,
            nn::RopeLayout::Interleaved,
        )?;
        let mut slots = SlotPool::new();
        let mut layout = Flux3StepLayout::prepare(
            ctx,
            &mut slots,
            cfg,
            img_tokens,
            ref_tokens,
            ref_count,
            txt_tokens,
            None,
            rope_joint,
            None,
            0,
            0,
            0,
        )?;
        let mut dit = Self::load(cfg.clone(), loader)?;
        dit.forward_velocity(
            ctx,
            &slots,
            &mut layout,
            None,
            1.0,
            cfg.flow_map.then_some(0.75),
            false,
            false,
            0,
            4,
        )
    }

    /// Execute one FLUX.3 Klein DiT velocity prediction into `SLOT_PRED_OUT`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_velocity(
        &mut self,
        ctx: &mut StepCtx,
        slots: &SlotPool,
        layout: &mut Flux3StepLayout,
        mut graphs: Option<&mut StepGraph>,
        t_now: f32,
        t_next: Option<f32>,
        use_uncond_text: bool,
        use_condition_cache: bool,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        let cache_active = !self.config.flow_map && use_condition_cache;
        let geom = layout
            .build_graph_key(slots, self.config.flow_map, cache_active, use_uncond_text)
            .fingerprint();

        ctx.begin_step();

        if cache_active {
            if !layout.cond_cached {
                self.compute_conditions(
                    ctx,
                    slots,
                    layout,
                    None,
                    geom,
                    None,
                    true,
                    layout.with_cfg,
                    step_idx,
                    total_steps,
                )?;
                layout.cond_cached = true;
            }
        } else {
            self.compute_conditions(
                ctx,
                slots,
                layout,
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
            slots,
            layout,
            graphs.as_deref_mut(),
            geom,
            t_now,
            t_next,
            step_idx,
            total_steps,
        )?;

        self.run_joint_and_head(
            ctx,
            slots,
            layout,
            graphs,
            geom,
            use_uncond_text,
            step_idx,
            total_steps,
        )
    }

    /// Execute one FLUX.3 Klein denoising step (velocity prediction + strict-FP32 Euler update
    /// `x_f32 += (t_next - t_now) * pred_f32`). Returns `Some(vel_f32_host)` only when
    /// `capture_velocity` is `true` (e.g. step-0 oracle tap).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step(
        &mut self,
        ctx: &mut StepCtx,
        slots: &SlotPool,
        layout: &mut Flux3StepLayout,
        graphs: Option<&mut StepGraph>,
        t_now: f32,
        t_next: f32,
        use_condition_cache: bool,
        step_idx: usize,
        total_steps: usize,
        capture_velocity: bool,
    ) -> strassen::Result<Option<Vec<f32>>> {
        let target_opt = self.config.flow_map.then_some(t_next);
        self.forward_velocity(
            ctx,
            slots,
            layout,
            graphs,
            t_now,
            target_opt,
            false,
            use_condition_cache,
            step_idx,
            total_steps,
        )?;
        let dt = t_next - t_now;
        let pred_out = require_slot(slots, SLOT_PRED_OUT)?;
        let mut latent_f32 = require_slot(slots, SLOT_LATENT_F32)?;
        let mut captured = None;
        ctx.scope(|s| {
            let vel_f32 = nn::to_dtype(s, &pred_out, DType::F32)?;
            if capture_velocity {
                captured = Some(s.to_host_f32(&vel_f32)?);
            }
            nn::euler_step_in_place(s, &mut latent_f32, &vel_f32, dt)
        })?;
        Ok(captured)
    }

    /// Execute one FLUX.3 Klein Base CFG denoising step using compile-time-safe named [`CfgArgs`]
    /// (`uncond + cfg_scale * (cond - uncond)` in strict FP32) followed by FP32 Euler update.
    ///
    /// Runs `mode_blocks.image` ONCE per step and shares its output across both unconditional
    /// and conditional joint passes; caches condition blocks across steps when `flow_map = false`.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step_cfg(
        &mut self,
        ctx: &mut StepCtx,
        slots: &SlotPool,
        layout: &mut Flux3StepLayout,
        mut graphs: Option<&mut StepGraph>,
        t_now: f32,
        t_next: f32,
        cfg_scale: f32,
        use_condition_cache: bool,
        step_idx: usize,
        total_steps: usize,
        capture_velocity: bool,
    ) -> strassen::Result<Option<Vec<f32>>> {
        if !layout.with_cfg {
            return Err(strassen::Error::Config(
                "Flux3Transformer2DModel::denoise_step_cfg requires Flux3StepLayout with CFG enabled"
                    .into(),
            ));
        }

        let target_opt = self.config.flow_map.then_some(t_next);
        let cache_active = !self.config.flow_map && use_condition_cache;
        let cond_geom = layout
            .build_graph_key(slots, self.config.flow_map, cache_active, false)
            .fingerprint();
        let shared_joint_va = layout.cfg_joint_shares_va();

        ctx.begin_step();

        if cache_active {
            if !layout.cond_cached {
                self.compute_conditions(
                    ctx,
                    slots,
                    layout,
                    None,
                    cond_geom,
                    None,
                    true,
                    true,
                    step_idx,
                    total_steps,
                )?;
                layout.cond_cached = true;
            }
        } else {
            self.compute_conditions(
                ctx,
                slots,
                layout,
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
            slots,
            layout,
            graphs.as_deref_mut(),
            cond_geom,
            t_now,
            target_opt,
            step_idx,
            total_steps,
        )?;

        // Pass 1: unconditional velocity -> SLOT_PRED_UNCOND.
        let uncond_joint_graphs = if shared_joint_va {
            graphs.as_deref_mut()
        } else {
            None
        };
        self.run_joint_and_head(
            ctx,
            slots,
            layout,
            uncond_joint_graphs,
            cond_geom,
            true,
            step_idx,
            total_steps,
        )?;
        let pred_out = require_slot(slots, SLOT_PRED_OUT)?;
        let mut pred_uncond = require_slot(slots, SLOT_PRED_UNCOND)?;
        ctx.scope(|s| nn::copy_into(s, &pred_out, &mut pred_uncond))?;

        // Pass 2: conditional velocity -> SLOT_PRED_OUT.
        self.run_joint_and_head(
            ctx,
            slots,
            layout,
            graphs,
            cond_geom,
            false,
            step_idx,
            total_steps,
        )?;

        // Exact strict-FP32 named CFG blend + FP32 Euler update:
        // x_f32 += (t_next - t_now) * (uncond + cfg_scale * (cond - uncond))
        let dt = t_next - t_now;
        let mut latent_f32 = require_slot(slots, SLOT_LATENT_F32)?;
        let mut captured = None;
        ctx.scope(|s| {
            let uncond_f32 = nn::to_dtype(s, &pred_uncond, DType::F32)?;
            let cond_f32 = nn::to_dtype(s, &pred_out, DType::F32)?;
            let guided = cfg_blend_f32_or_bf16(
                s,
                CfgArgs {
                    cond: &cond_f32,
                    uncond: &uncond_f32,
                    scale: cfg_scale,
                },
            )?;
            if capture_velocity {
                captured = Some(s.to_host_f32(&guided)?);
            }
            nn::euler_step_in_place(s, &mut latent_f32, &guided, dt)
        })?;
        Ok(captured)
    }
}
