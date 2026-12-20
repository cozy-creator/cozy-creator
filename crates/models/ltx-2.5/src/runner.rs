//! Strassen v1 LTX-2.5 22B dual-stream Audio+Video DiT (`LTX2VideoTransformer3DModel`) weights,
//! 48-block bidirectional AV forward pass, `strassen::model::Pipeline`, and unified CPU/CUDA
//! benchmark runner.

use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen::adapter::{AttentionPolicy, LoraSet, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::engine::{Engine, ProcessGroup};
use strassen::dist::UlyssesPlan;
use strassen::QuantLane;
use strassen::model::RunCallbacks;
use strassen_model::{BinaryPacketReader, BinaryPacketWriter};
use strassen::nn::{
    AdalnTable, AttnSpec, Attention, LayerNorm, Linear, LinearPrologue, RMSNorm, RopeLayout,
    RopeTable, UlyssesMode, add_in_place, affine_modulate, copy_into, euler_step_in_place,
    gate_residual_in_place, mul, scale_in_place, silu, to_dtype,
};
use strassen::graph::{StepGraph, geometry_hash};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightTensor};
use strassen::yield_gate::StepYieldGate;
pub use strassen_components::fixture::deterministic_bf16_vec;
use strassen::diffusion::{SinusoidalTimestepConfig, sinusoidal_timestep_embedding_bf16};

use crate::canvas::{
    LTX25_AUDIO_NOISE_STREAM, LTX25_VIDEO_NOISE_STREAM, Ltx25NoiseDraw, TemporalRegionMask,
    ancestral_euler_step, counter_gaussian_f32,
};
use crate::conditioning::{
    AppendedTokenGroup, Ltx25ExtendedVideoState, Ltx25SpatialTilingPlan, compact_token_mask_blocks,
};
use crate::{
    LTX25_ANCESTRAL_SEED_OFFSET, Ltx25Config, Ltx25Error, Ltx25LatentGrid, Ltx25Model,
    PerFrameModulationPlan, Result, build_audio_rope_tables, build_cross_attn_audio_rope_tables,
    build_cross_attn_video_rope_tables_from_coords, build_cross_attn_video_rope_tables_range,
    build_video_rope_tables_from_coords, build_video_rope_tables_range,
};
#[cfg(test)]
use crate::{Ltx25ScheduleKind, build_ltx25_schedule};

// ============================================================================
// Declarative v1 Model Weights & 48-Block Dual-Stream Audio+Video Forward Pass
// ============================================================================

/// Device-resident strict-FP32 state for masked rectified-flow / ancestral Euler updates in
/// [`Ltx25Pipeline::denoise_masked`], keeping latents resident on GPU across all denoising steps.
struct MaskedEulerStateDev {
    sample: Tensor,
    clean: Tensor,
    mask_eff: Tensor,
    active: Tensor,
    locked_clean: Tensor,
    has_editable: bool,
    global_elem_offset: usize,
    global_total_elems: usize,
}

impl MaskedEulerStateDev {
    #[cfg(test)]
    fn from_host(
        ctx: &StepCtx,
        initial: &[f32],
        clean: &[f32],
        mask: &[f32],
        shape: [usize; 2],
    ) -> strassen::Result<Self> {
        Self::from_host_sharded(ctx, initial, clean, mask, shape, 0, initial.len())
    }

    fn from_host_sharded(
        ctx: &StepCtx,
        initial: &[f32],
        clean: &[f32],
        mask: &[f32],
        shape: [usize; 2],
        global_elem_offset: usize,
        global_total_elems: usize,
    ) -> strassen::Result<Self> {
        let mut mask_eff = Vec::with_capacity(mask.len());
        let mut active = Vec::with_capacity(mask.len());
        let mut locked_clean = Vec::with_capacity(mask.len());
        let mut has_editable = false;
        for (&m, &c) in mask.iter().zip(clean.iter()) {
            if m > 0.0 {
                has_editable = true;
                mask_eff.push(m);
                active.push(1.0_f32);
                locked_clean.push(0.0_f32);
            } else {
                mask_eff.push(0.0_f32);
                active.push(0.0_f32);
                locked_clean.push(c);
            }
        }
        Ok(Self {
            sample: ctx.from_host_f32(initial, shape)?,
            clean: ctx.from_host_f32(clean, shape)?,
            mask_eff: ctx.from_host_f32(&mask_eff, shape)?,
            active: ctx.from_host_f32(&active, shape)?,
            locked_clean: ctx.from_host_f32(&locked_clean, shape)?,
            has_editable,
            global_elem_offset,
            global_total_elems,
        })
    }

    fn step(
        &mut self,
        ctx: &StepCtx,
        velocity: &Tensor,
        sigma: f64,
        next_sigma: f64,
        eta: f64,
        draw: Ltx25NoiseDraw,
    ) -> strassen::Result<()> {
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(strassen::Error::Config(format!(
                "ancestral_euler_step sigma ({sigma}) must be finite and > 0"
            )));
        }
        if !next_sigma.is_finite() || next_sigma < 0.0 || next_sigma > sigma {
            return Err(strassen::Error::Config(format!(
                "ancestral_euler_step next_sigma ({next_sigma}) must be finite and in [0, {sigma}]"
            )));
        }
        if !eta.is_finite() || eta < 0.0 {
            return Err(strassen::Error::Config(format!(
                "ancestral_euler_step eta ({eta}) must be finite and >= 0"
            )));
        }
        if !self.has_editable {
            return Ok(());
        }

        ctx.scope(|s| {
            let vel_f32 = to_dtype(s, velocity, DType::F32)?;
            let s_f32 = sigma as f32;

            // x0 = sample - sigma * velocity
            let mut x0 = s.alloc_like(&self.sample)?;
            copy_into(s, &self.sample, &mut x0)?;
            euler_step_in_place(s, &mut x0, &vel_f32, -s_f32)?;

            // denoised = clean + mask_eff * (x0 - clean)
            euler_step_in_place(s, &mut x0, &self.clean, -1.0)?;
            let masked_x0 = mul(s, &self.mask_eff, &x0)?;
            let mut denoised = s.alloc_like(&self.clean)?;
            copy_into(s, &self.clean, &mut denoised)?;
            add_in_place(s, &mut denoised, &masked_x0)?;

            if next_sigma == 0.0 {
                return copy_into(s, &denoised, &mut self.sample);
            }

            let down = next_sigma * (1.0 + (next_sigma / sigma - 1.0) * eta);
            let ratio = (down / sigma) as f32;
            let one_minus_ratio = (1.0 - down / sigma) as f32;

            // stepped = ratio * sample + one_minus_ratio * denoised
            let mut stepped = s.alloc_like(&self.sample)?;
            copy_into(s, &self.sample, &mut stepped)?;
            scale_in_place(s, &mut stepped, ratio)?;
            euler_step_in_place(s, &mut stepped, &denoised, one_minus_ratio)?;

            if eta <= 0.0 {
                let mut out = mul(s, &self.active, &stepped)?;
                add_in_place(s, &mut out, &self.locked_clean)?;
                return copy_into(s, &out, &mut self.sample);
            }

            let kept = 1.0 - next_sigma;
            let lowered = 1.0 - down;
            let (scale_kept, renoise) = if lowered.abs() <= 1e-12 {
                (1.0_f32, 0.0_f32)
            } else {
                let ratio_kl = kept / lowered;
                let var = (next_sigma * next_sigma - down * down * ratio_kl * ratio_kl).max(0.0);
                (ratio_kl as f32, var.sqrt() as f32)
            };

            scale_in_place(s, &mut stepped, scale_kept)?;
            if renoise != 0.0 {
                let local_n = self.sample.numel();
                let noise_t = if self.global_elem_offset == 0 && local_n == self.global_total_elems
                {
                    let noise_vals = counter_gaussian_f32(local_n, draw);
                    s.from_host_f32(&noise_vals, self.sample.dim_vec())?
                } else {
                    let full_noise = counter_gaussian_f32(self.global_total_elems, draw);
                    let slice = &full_noise[self.global_elem_offset..self.global_elem_offset + local_n];
                    s.from_host_f32(slice, self.sample.dim_vec())?
                };
                euler_step_in_place(s, &mut stepped, &noise_t, renoise)?;
            }

            // sample = clean + mask_eff * (updated - clean)
            euler_step_in_place(s, &mut stepped, &self.clean, -1.0)?;
            let masked_upd = mul(s, &self.mask_eff, &stepped)?;
            copy_into(s, &self.clean, &mut self.sample)?;
            add_in_place(s, &mut self.sample, &masked_upd)
        })
    }
}

/// LTX-2.5 `LTX2AdaLayerNormSingle` MLP (6 pinned tensors):
/// `emb = linear_2(silu(linear_1(t_sin)))`, `out = linear(silu(emb))`.
#[derive(Debug, Clone)]
pub struct AdaLnSingle {
    pub linear_1: Linear,
    pub linear_2: Linear,
    pub linear: Linear,
}

impl AdaLnSingle {
    fn load(
        loader: &WeightLoader,
        prefix: &str,
        td: usize,
        dim: usize,
        num_mod_params: usize,
    ) -> strassen::Result<Self> {
        let p = loader.pp(prefix);
        let emb = p.pp("emb.timestep_embedder");
        Ok(Self {
            linear_1: emb.linear_bias_no_quant("linear_1", td, dim)?,
            linear_2: emb.linear_bias_no_quant("linear_2", dim, dim)?,
            linear: p.linear_bias_no_quant("linear", dim, num_mod_params * dim)?,
        })
    }

    /// Execute `AdaLnSingle`, writing `out = linear(silu(emb))` into `mod_out` and optionally
    /// writing `emb` into `emb_out` (used by final output `scale_shift_table` heads).
    fn forward_into(
        &self,
        ctx: &StepCtx,
        t_sin: &Tensor,
        mut emb_out: Option<&mut Tensor>,
        mod_out: &mut Tensor,
    ) -> strassen::Result<()> {
        ctx.scope(|s| {
            let h1 = silu(s, &self.linear_1.forward(s, t_sin)?)?;
            let emb = if let Some(ref mut eo) = emb_out {
                self.linear_2.forward_into(s, &h1, eo)?;
                (*eo).clone()
            } else {
                self.linear_2.forward(s, &h1)?
            };
            let h2 = silu(s, &emb)?;
            self.linear.forward_into(s, &h2, mod_out)
        })
    }
}

/// Pinned shared embedders, modulation MLPs, keyframe pos emb, and output heads (59 tensors).
#[derive(Debug, Clone)]
pub struct Ltx25Pinned {
    pub proj_in: Linear,
    pub audio_proj_in: Linear,
    pub time_embed: AdaLnSingle,
    pub audio_time_embed: AdaLnSingle,
    pub av_ca_video_ss: AdaLnSingle,
    pub av_ca_video_gate: AdaLnSingle,
    pub av_ca_audio_ss: AdaLnSingle,
    pub av_ca_audio_gate: AdaLnSingle,
    pub prompt_adaln: Option<AdaLnSingle>,
    pub audio_prompt_adaln: Option<AdaLnSingle>,
    pub keyframes_abs_pos_embedding: Option<WeightTensor>,
    pub scale_shift_table: AdalnTable,
    pub audio_scale_shift_table: AdalnTable,
    pub proj_out: Linear,
    pub audio_proj_out: Linear,
}

/// One `LTX2Attention` sub-layer (self-attn, text cross-attn, or audio↔video cross-modal attn).
#[derive(Debug, Clone)]
pub struct Ltx25Attn {
    pub norm_q: RMSNorm,
    pub norm_k: RMSNorm,
    pub to_q: Linear,
    pub to_k: Linear,
    pub to_v: Linear,
    pub to_out: Linear,
    pub to_gate_logits: Option<Linear>,
    pub attn: Attention,
    pub inner_dim: usize,
}

impl Ltx25Attn {
    #[allow(clippy::too_many_arguments)]
    fn load(
        loader: &WeightLoader,
        name: &str,
        q_dim: usize,
        kv_dim: usize,
        heads: usize,
        head_dim: usize,
        bias: bool,
        out_bias: bool,
        gated: bool,
        eps: f32,
    ) -> strassen::Result<Self> {
        let p = loader.pp(name);
        let inner = heads * head_dim;
        let lin = |k: &str, in_d: usize, out_d: usize, b: bool| {
            if b {
                p.linear_bias(k, in_d, out_d)
            } else {
                p.linear(k, in_d, out_d)
            }
        };
        let norm_q = p.rms_norm("norm_q", inner, eps)?;
        let norm_k = p.rms_norm("norm_k", inner, eps)?;
        let to_q = lin("to_q", q_dim, inner, bias)?;
        let to_k = lin("to_k", kv_dim, inner, bias)?;
        let to_v = lin("to_v", kv_dim, inner, bias)?;
        let to_out = lin("to_out.0", inner, q_dim, out_bias)?;
        let to_gate_logits = if gated {
            Some(p.linear_bias_no_quant("to_gate_logits", q_dim, heads)?)
        } else {
            None
        };
        Ok(Self {
            norm_q,
            norm_k,
            to_q,
            to_k,
            to_v,
            to_out,
            to_gate_logits,
            attn: Attention::new(heads, head_dim),
            inner_dim: inner,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ctx: &StepCtx,
        q_in: &Tensor,
        kv_in: Option<&Tensor>,
        q_rope: Option<&RopeTable>,
        k_rope: Option<&RopeTable>,
        row_bias: Option<&Tensor>,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
        ulysses: UlyssesMode,
        global_seq_q: usize,
        global_seq_kv: usize,
    ) -> strassen::Result<Tensor> {
        let kv_src = kv_in.unwrap_or(q_in);
        let seq_q = q_in.dim(0)?;
        let seq_k = kv_src.dim(0)?;
        let (h, hd) = (self.attn.heads, self.attn.head_dim);

        let gate_logits = match &self.to_gate_logits {
            Some(g) => Some(g.forward(ctx, q_in)?),
            None => None,
        };
        let (q_2d, k_2d, v) = if kv_in.is_none() {
            // Self-attention: share ConvRot-256 INT8 quantization once across Q/K/V.
            let prep =
                Linear::prepare_int8_input(ctx, q_in, &[&self.to_q, &self.to_k, &self.to_v])?;
            (
                self.to_q.forward_prepared(ctx, &prep)?,
                self.to_k.forward_prepared(ctx, &prep)?,
                self.to_v
                    .forward_prepared(ctx, &prep)?
                    .view([1, seq_k, h, hd])?,
            )
        } else {
            // Cross-attention: share ConvRot-256 INT8 quantization across K/V.
            let prep_kv = Linear::prepare_int8_input(ctx, kv_src, &[&self.to_k, &self.to_v])?;
            (
                self.to_q.forward(ctx, q_in)?,
                self.to_k.forward_prepared(ctx, &prep_kv)?,
                self.to_v
                    .forward_prepared(ctx, &prep_kv)?
                    .view([1, seq_k, h, hd])?,
            )
        };

        let (q, k) = match (q_rope, k_rope) {
            (Some(qr), Some(kr)) => {
                let mut q4 = q_2d.view([1, seq_q, h, hd])?;
                let mut k4 = k_2d.view([1, seq_k, h, hd])?;
                qr.apply_in_place(ctx, &mut q4, Some(&self.norm_q))?;
                kr.apply_in_place(ctx, &mut k4, Some(&self.norm_k))?;
                (q4, k4)
            }
            (Some(qr), None) => {
                let mut q4 = q_2d.view([1, seq_q, h, hd])?;
                let mut k4 = k_2d.view([1, seq_k, h, hd])?;
                qr.apply_qk_in_place(ctx, &mut q4, &mut k4, Some(&self.norm_q), Some(&self.norm_k))?;
                (q4, k4)
            }
            (None, _) => {
                let q4 = self.norm_q.forward(ctx, &q_2d)?.view([1, seq_q, h, hd])?;
                let k4 = self.norm_k.forward(ctx, &k_2d)?.view([1, seq_k, h, hd])?;
                (q4, k4)
            }
        };

        let mut spec = AttnSpec::new()
            .with_layer(layer_idx)
            .with_step(step_idx)
            .with_total_steps(total_steps)
            .with_ulysses(ulysses);
        if ulysses == UlyssesMode::Auto {
            spec = spec
                .with_global_seq(global_seq_q)
                .with_global_kv_seq(global_seq_kv);
        }
        if let Some(ref gl) = gate_logits {
            spec = spec.with_head_gate(gl);
        }
        if let Some(bias) = row_bias {
            spec = spec.with_row_bias(bias);
        }
        let attn_out = self
            .attn
            .forward(ctx, &q, &k, &v, spec)?
            .view([seq_q, self.inner_dim])?;
        self.to_out.forward(ctx, &attn_out)
    }
}

/// One of the 48 dual-stream Audio+Video transformer blocks (`transformer_blocks.{i}`, 84 tensors).
#[derive(Debug, Clone)]
pub struct Ltx25Block {
    pub scale_shift_table: AdalnTable,
    pub audio_scale_shift_table: AdalnTable,
    pub prompt_scale_shift_table: Option<AdalnTable>,
    pub audio_prompt_scale_shift_table: Option<AdalnTable>,
    pub video_ca_table: AdalnTable,
    pub audio_ca_table: AdalnTable,
    pub attn1: Ltx25Attn,
    pub attn2: Ltx25Attn,
    pub audio_attn1: Ltx25Attn,
    pub audio_attn2: Ltx25Attn,
    pub a2v_attn: Ltx25Attn,
    pub v2a_attn: Ltx25Attn,
    pub ff_in: Linear,
    pub ff_out: Linear,
    pub audio_ff_in: Linear,
    pub audio_ff_out: Linear,
    pub video_dim: usize,
    pub audio_dim: usize,
    pub cross_attn_mod: bool,
    pub audio_cross_attn_mod: bool,
    pub eps: f32,
}

/// Build contiguous `(local_range, mod_row)` runs when a sequence-sharded tensor overlaps
/// multiple per-frame/per-block modulation rows (`mod_rows > 1`). Coalesces consecutive blocks
/// with identical `row_masks` values (e.g. I2V frames `1..F` all having mask `1.0`, or fine-GCD
/// conditioning masks) to prevent small-block kernel-launch explosion. Returns empty when a single
/// direct `forward_adaln` call suffices (`mod_rows <= 1` or unsharded full sequence).
fn build_sharded_mod_runs(
    global_start: usize,
    local_len: usize,
    global_total: usize,
    mod_rows: usize,
    row_masks: Option<&[f32]>,
) -> Vec<(Range<usize>, usize)> {
    if mod_rows <= 1 || local_len == 0 || (global_start == 0 && local_len == global_total) {
        return Vec::new();
    }
    let rows_per_block = global_total / mod_rows;
    if rows_per_block == 0 {
        return Vec::new();
    }
    let mut runs: Vec<(Range<usize>, usize)> = Vec::new();
    let mut local_pos = 0usize;
    while local_pos < local_len {
        let g = global_start + local_pos;
        let mod_idx = (g / rows_per_block).min(mod_rows - 1);
        let block_end_global = ((mod_idx + 1) * rows_per_block).min(global_start + local_len);
        let run_len = block_end_global.saturating_sub(g).max(1);
        let coalesced = if let Some((prev_range, prev_idx)) = runs.last_mut() {
            let same_idx = *prev_idx == mod_idx;
            let same_mask = row_masks.is_some_and(|masks| {
                masks
                    .get(*prev_idx)
                    .zip(masks.get(mod_idx))
                    .is_some_and(|(&a, &b)| (a - b).abs() <= 1e-6)
            });
            if (same_idx || same_mask) && prev_range.end == local_pos {
                prev_range.end += run_len;
                true
            } else {
                false
            }
        } else {
            false
        };
        if !coalesced {
            runs.push((local_pos..local_pos + run_len, mod_idx));
        }
        local_pos += run_len;
    }
    runs
}

fn rms_adaln_runs(
    ctx: &StepCtx,
    norm: &RMSNorm,
    x: &Tensor,
    shift: &Tensor,
    scale: &Tensor,
    runs: &[(Range<usize>, usize)],
) -> strassen::Result<Tensor> {
    if runs.is_empty() {
        return norm.forward_adaln(ctx, x, shift, scale);
    }
    let out = ctx.alloc(x.dim_vec(), x.dtype())?;
    for (range, mod_idx) in runs {
        let x_sub = x.narrow(0, range.start, range.len())?;
        let sh = shift.narrow(0, *mod_idx, 1)?;
        let sc = scale.narrow(0, *mod_idx, 1)?;
        let mut o_sub = out.narrow(0, range.start, range.len())?;
        norm.forward_adaln_into(ctx, &x_sub, &sh, &sc, &mut o_sub)?;
    }
    Ok(out)
}

fn ln_adaln_runs(
    ctx: &StepCtx,
    norm: &LayerNorm,
    x: &Tensor,
    shift: &Tensor,
    scale: &Tensor,
    runs: &[(Range<usize>, usize)],
) -> strassen::Result<Tensor> {
    if runs.is_empty() {
        return norm.forward_adaln(ctx, x, shift, scale);
    }
    let out = ctx.alloc(x.dim_vec(), x.dtype())?;
    for (range, mod_idx) in runs {
        let x_sub = x.narrow(0, range.start, range.len())?;
        let sh = shift.narrow(0, *mod_idx, 1)?;
        let sc = scale.narrow(0, *mod_idx, 1)?;
        let mut o_sub = out.narrow(0, range.start, range.len())?;
        norm.forward_adaln_into(ctx, &x_sub, &sh, &sc, &mut o_sub)?;
    }
    Ok(out)
}

fn gate_residual_runs(
    ctx: &StepCtx,
    x: &mut Tensor,
    delta: &Tensor,
    gate: Option<&Tensor>,
    runs: &[(Range<usize>, usize)],
) -> strassen::Result<()> {
    let Some(g) = gate else {
        return gate_residual_in_place(ctx, x, delta, None);
    };
    if runs.is_empty() {
        return gate_residual_in_place(ctx, x, delta, Some(g));
    }
    for (range, mod_idx) in runs {
        let mut x_sub = x.narrow(0, range.start, range.len())?;
        let d_sub = delta.narrow(0, range.start, range.len())?;
        let g_row = g.narrow(0, *mod_idx, 1)?;
        gate_residual_in_place(ctx, &mut x_sub, &d_sub, Some(&g_row))?;
    }
    Ok(())
}

/// Per-step persistent modulation & conditioning views shared across all 48 blocks.
struct StepInputs<'a> {
    temb_v: &'a Tensor,
    temb_a: &'a Tensor,
    temb_prompt_v: Option<&'a Tensor>,
    temb_prompt_a: Option<&'a Tensor>,
    temb_ca_v: &'a Tensor,
    temb_ca_a: &'a Tensor,
    text_v: &'a Tensor,
    text_a: &'a Tensor,
    v_rope: &'a RopeTable,
    a_rope: &'a RopeTable,
    ca_v_rope: &'a RopeTable,
    ca_a_rope: &'a RopeTable,
    video_self_attn_bias: Option<&'a Tensor>,
    mod_frames: usize,
    mod_audio_frames: usize,
    global_video_seq: usize,
    global_audio_seq: usize,
    video_mod_runs: &'a [(Range<usize>, usize)],
}

impl Ltx25Block {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ctx: &StepCtx,
        idx: usize,
        step_idx: usize,
        total_steps: usize,
        video_hidden: &mut Tensor,
        audio_hidden: &mut Tensor,
        inp: &StepInputs<'_>,
    ) -> strassen::Result<()> {
        let rms_v = RMSNorm::no_affine(self.video_dim, self.eps);
        let rms_a = RMSNorm::no_affine(self.audio_dim, self.eps);

        ctx.scope(|s| {
            let mod_v = self
                .scale_shift_table
                .add_to_temb(s, Some(inp.temb_v), inp.mod_frames)?;
            let mv = |slot: usize| mod_v.narrow(0, slot, 1)?.squeeze(0);
            let (v_sh_msa, v_sc_msa, v_gt_msa) = (mv(0)?, mv(1)?, mv(2)?);
            let (v_sh_mlp, v_sc_mlp, v_gt_mlp) = (mv(3)?, mv(4)?, mv(5)?);

            let mod_a = self
                .audio_scale_shift_table
                .add_to_temb(s, Some(inp.temb_a), inp.mod_audio_frames)?;
            let ma = |slot: usize| mod_a.narrow(0, slot, 1)?.squeeze(0);
            let (a_sh_msa, a_sc_msa, a_gt_msa) = (ma(0)?, ma(1)?, ma(2)?);
            let (a_sh_mlp, a_sc_mlp, a_gt_mlp) = (ma(3)?, ma(4)?, ma(5)?);

            // 1.1 Video Self-Attention (`attn1`)
            s.scope(|sub| {
                let vn = rms_adaln_runs(sub, &rms_v, video_hidden, &v_sh_msa, &v_sc_msa, inp.video_mod_runs)?;
                let ulysses = if inp.video_self_attn_bias.is_some() {
                    UlyssesMode::Disabled
                } else {
                    UlyssesMode::Auto
                };
                let out = self.attn1.forward(
                    sub,
                    &vn,
                    None,
                    Some(inp.v_rope),
                    None,
                    inp.video_self_attn_bias,
                    idx,
                    step_idx,
                    total_steps,
                    ulysses,
                    inp.global_video_seq,
                    inp.global_video_seq,
                )?;
                gate_residual_runs(sub, video_hidden, &out, Some(&v_gt_msa), inp.video_mod_runs)
            })?;

            // 1.2 Audio Self-Attention (`audio_attn1`)
            s.scope(|sub| {
                let an = rms_a.forward_adaln(sub, audio_hidden, &a_sh_msa, &a_sc_msa)?;
                let out = self.audio_attn1.forward(
                    sub,
                    &an,
                    None,
                    Some(inp.a_rope),
                    None,
                    None,
                    idx,
                    step_idx,
                    total_steps,
                    UlyssesMode::Auto,
                    inp.global_audio_seq,
                    inp.global_audio_seq,
                )?;
                gate_residual_in_place(sub, audio_hidden, &out, Some(&a_gt_msa))
            })?;

            // 2.1 Video-Text Cross-Attention (`attn2`, replicated prompt KV -> local SDPA)
            s.scope(|sub| {
                let v_enc = if let Some(ref ptbl) = self.prompt_scale_shift_table {
                    let mp = ptbl.add_to_temb(sub, inp.temb_prompt_v, 1)?;
                    let sh = mp.narrow(0, 0, 1)?.squeeze(0)?;
                    let sc = mp.narrow(0, 1, 1)?.squeeze(0)?;
                    affine_modulate(sub, inp.text_v, &sh, &sc)?
                } else {
                    inp.text_v.clone()
                };
                let (vn, gate) = if self.cross_attn_mod {
                    let (sh, sc, gt) = (mv(6)?, mv(7)?, mv(8)?);
                    (
                        rms_adaln_runs(sub, &rms_v, video_hidden, &sh, &sc, inp.video_mod_runs)?,
                        Some(gt),
                    )
                } else {
                    (rms_v.forward(sub, video_hidden)?, None)
                };
                let out = self.attn2.forward(
                    sub,
                    &vn,
                    Some(&v_enc),
                    None,
                    None,
                    None,
                    idx,
                    step_idx,
                    total_steps,
                    UlyssesMode::Disabled,
                    inp.global_video_seq,
                    v_enc.dim(0)?,
                )?;
                gate_residual_runs(sub, video_hidden, &out, gate.as_ref(), inp.video_mod_runs)
            })?;

            // 2.2 Audio-Text Cross-Attention (`audio_attn2`, replicated prompt KV -> local SDPA)
            s.scope(|sub| {
                let a_enc = if let Some(ref ptbl) = self.audio_prompt_scale_shift_table {
                    let mp = ptbl.add_to_temb(sub, inp.temb_prompt_a, 1)?;
                    let sh = mp.narrow(0, 0, 1)?.squeeze(0)?;
                    let sc = mp.narrow(0, 1, 1)?.squeeze(0)?;
                    affine_modulate(sub, inp.text_a, &sh, &sc)?
                } else {
                    inp.text_a.clone()
                };
                let (an, gate) = if self.audio_cross_attn_mod {
                    let (sh, sc, gt) = (ma(6)?, ma(7)?, ma(8)?);
                    (rms_a.forward_adaln(sub, audio_hidden, &sh, &sc)?, Some(gt))
                } else {
                    (rms_a.forward(sub, audio_hidden)?, None)
                };
                let out = self.audio_attn2.forward(
                    sub,
                    &an,
                    Some(&a_enc),
                    None,
                    None,
                    None,
                    idx,
                    step_idx,
                    total_steps,
                    UlyssesMode::Disabled,
                    inp.global_audio_seq,
                    a_enc.dim(0)?,
                )?;
                gate_residual_in_place(sub, audio_hidden, &out, gate.as_ref())
            })?;

            // 3. Bidirectional Audio<->Video Cross-Modal Attention (`a2v` + `v2a`)
            // Row order: [0]=a2v_scale, [1]=a2v_shift, [2]=v2a_scale, [3]=v2a_shift, [4]=gate.
            s.scope(|sub| {
                let ca_v = self.video_ca_table.add_to_temb(sub, Some(inp.temb_ca_v), 1)?;
                let ca_a = self.audio_ca_table.add_to_temb(sub, Some(inp.temb_ca_a), 1)?;
                let cv = |slot: usize| ca_v.narrow(0, slot, 1)?.squeeze(0);
                let ca = |slot: usize| ca_a.narrow(0, slot, 1)?.squeeze(0);

                // Audio-to-Video (Q = video, KV = audio)
                let (v_a2v_sc, v_a2v_sh, v_gate) = (cv(0)?, cv(1)?, cv(4)?);
                let (a_a2v_sc, a_a2v_sh) = (ca(0)?, ca(1)?);
                let vn_a2v = rms_v.forward_adaln(sub, video_hidden, &v_a2v_sh, &v_a2v_sc)?;
                let an_a2v = rms_a.forward_adaln(sub, audio_hidden, &a_a2v_sh, &a_a2v_sc)?;
                let a2v_out = self.a2v_attn.forward(
                    sub,
                    &vn_a2v,
                    Some(&an_a2v),
                    Some(inp.ca_v_rope),
                    Some(inp.ca_a_rope),
                    None,
                    idx,
                    step_idx,
                    total_steps,
                    UlyssesMode::Auto,
                    inp.global_video_seq,
                    inp.global_audio_seq,
                )?;
                // Compute v2a BEFORE mutating video_hidden? Wait: canonical LTX-2.5 updates
                // video_hidden after a2v, and v2a reads the ORIGINAL pre-a2v normalized states
                // (`v_norm` and `a_norm` computed at section 3 entry)!
                let (v_v2a_sc, v_v2a_sh) = (cv(2)?, cv(3)?);
                let (a_v2a_sc, a_v2a_sh, a_gate) = (ca(2)?, ca(3)?, ca(4)?);
                let vn_v2a = rms_v.forward_adaln(sub, video_hidden, &v_v2a_sh, &v_v2a_sc)?;
                let an_v2a = rms_a.forward_adaln(sub, audio_hidden, &a_v2a_sh, &a_v2a_sc)?;
                let v2a_out = self.v2a_attn.forward(
                    sub,
                    &an_v2a,
                    Some(&vn_v2a),
                    Some(inp.ca_a_rope),
                    Some(inp.ca_v_rope),
                    None,
                    idx,
                    step_idx,
                    total_steps,
                    UlyssesMode::Auto,
                    inp.global_audio_seq,
                    inp.global_video_seq,
                )?;
                gate_residual_in_place(sub, video_hidden, &a2v_out, Some(&v_gate))?;
                gate_residual_in_place(sub, audio_hidden, &v2a_out, Some(&a_gate))
            })?;

            // 4.1 Video Feedforward (`ff`: fused AdaLnRmsNorm -> ff_in, fused GeluTanh -> ff_out)
            s.scope(|sub| {
                let h_pre = if inp.video_mod_runs.is_empty() {
                    self.ff_in.forward_with_prologue(
                        sub,
                        video_hidden,
                        LinearPrologue::AdaLnRmsNorm {
                            weight: None,
                            shift: &v_sh_mlp,
                            scale: &v_sc_mlp,
                            eps: self.eps,
                        },
                    )?
                } else {
                    let vn = rms_adaln_runs(
                        sub,
                        &rms_v,
                        video_hidden,
                        &v_sh_mlp,
                        &v_sc_mlp,
                        inp.video_mod_runs,
                    )?;
                    self.ff_in.forward(sub, &vn)?
                };
                let out = self
                    .ff_out
                    .forward_with_prologue(sub, &h_pre, LinearPrologue::GeluTanh)?;
                gate_residual_runs(sub, video_hidden, &out, Some(&v_gt_mlp), inp.video_mod_runs)
            })?;

            // 4.2 Audio Feedforward (`audio_ff`: fused AdaLnRmsNorm -> audio_ff_in, fused GeluTanh -> audio_ff_out)
            s.scope(|sub| {
                let h_pre = self.audio_ff_in.forward_with_prologue(
                    sub,
                    audio_hidden,
                    LinearPrologue::AdaLnRmsNorm {
                        weight: None,
                        shift: &a_sh_mlp,
                        scale: &a_sc_mlp,
                        eps: self.eps,
                    },
                )?;
                let out = self
                    .audio_ff_out
                    .forward_with_prologue(sub, &h_pre, LinearPrologue::GeluTanh)?;
                gate_residual_in_place(sub, audio_hidden, &out, Some(&a_gt_mlp))
            })
        })
    }
}

/// Complete declarative LTX-2.5 model weights — single source of truth for both
/// `WeightLoader::manifest()` dry-run validation (all 4,091 tensors) and live CPU/CUDA runs.
#[derive(Debug)]
pub struct Ltx25Weights {
    pub config: Ltx25Config,
    pub pinned: PinnedModule<Ltx25Pinned>,
    pub blocks: StreamedBlocks<Ltx25Block>,
}

impl Ltx25Weights {
    pub fn load(cfg: &Ltx25Config, loader: &WeightLoader) -> strassen::Result<Self> {
        let vd = cfg.video_dim() as usize;
        let ad = cfg.audio_dim() as usize;
        let td = cfg.timestep_embed_dim as usize;
        let v_ff = cfg.video_ff_dim() as usize;
        let a_ff = cfg.audio_ff_dim() as usize;
        let v_heads = cfg.num_attention_heads as usize;
        let v_hd = cfg.attention_head_dim as usize;
        let a_heads = cfg.audio_num_attention_heads as usize;
        let a_hd = cfg.audio_attention_head_dim as usize;
        let v_mod = cfg.video_mod_params() as usize;
        let a_mod = cfg.audio_mod_params() as usize;
        let eps = cfg.norm_eps;

        let pinned = loader.pinned_group("pinned_shared", |l| {
            let proj_in = l.linear_bias_no_quant("proj_in", cfg.in_channels as usize, vd)?;
            let audio_proj_in =
                l.linear_bias_no_quant("audio_proj_in", cfg.audio_in_channels as usize, ad)?;
            let time_embed = AdaLnSingle::load(l, "time_embed", td, vd, v_mod)?;
            let audio_time_embed = AdaLnSingle::load(l, "audio_time_embed", td, ad, a_mod)?;
            let av_ca_video_ss =
                AdaLnSingle::load(l, "av_cross_attn_video_scale_shift", td, vd, 4)?;
            let av_ca_video_gate =
                AdaLnSingle::load(l, "av_cross_attn_video_a2v_gate", td, vd, 1)?;
            let av_ca_audio_ss =
                AdaLnSingle::load(l, "av_cross_attn_audio_scale_shift", td, ad, 4)?;
            let av_ca_audio_gate =
                AdaLnSingle::load(l, "av_cross_attn_audio_v2a_gate", td, ad, 1)?;
            let (prompt_adaln, audio_prompt_adaln) =
                if cfg.prompt_modulation() && cfg.use_prompt_adaln_single {
                    (
                        Some(AdaLnSingle::load(l, "prompt_adaln", td, vd, 2)?),
                        Some(AdaLnSingle::load(l, "audio_prompt_adaln", td, ad, 2)?),
                    )
                } else {
                    (None, None)
                };
            let keyframes_abs_pos_embedding = if cfg.use_keyframes_abs_pos_embedding {
                Some(l.tensor("keyframes_abs_pos_embedding", [1, vd])?)
            } else {
                None
            };
            let scale_shift_table = l.adaln_table_2d("scale_shift_table", 2, vd)?;
            let audio_scale_shift_table = l.adaln_table_2d("audio_scale_shift_table", 2, ad)?;
            let proj_out = l.linear_bias_no_quant("proj_out", vd, cfg.out_channels as usize)?;
            let audio_proj_out =
                l.linear_bias_no_quant("audio_proj_out", ad, cfg.audio_out_channels as usize)?;
            Ok(Ltx25Pinned {
                proj_in,
                audio_proj_in,
                time_embed,
                audio_time_embed,
                av_ca_video_ss,
                av_ca_video_gate,
                av_ca_audio_ss,
                av_ca_audio_gate,
                prompt_adaln,
                audio_prompt_adaln,
                keyframes_abs_pos_embedding,
                scale_shift_table,
                audio_scale_shift_table,
                proj_out,
                audio_proj_out,
            })
        })?;

        let blocks = loader.streamed_blocks(
            cfg.num_layers,
            |i| format!("transformer_blocks.{i}"),
            |i, l| {
                let p = l.pp(format!("transformer_blocks.{i}"));
            let scale_shift_table = p.adaln_table_2d("scale_shift_table", v_mod, vd)?;
            let audio_scale_shift_table =
                p.adaln_table_2d("audio_scale_shift_table", a_mod, ad)?;
            let (prompt_scale_shift_table, audio_prompt_scale_shift_table) =
                if cfg.prompt_modulation() {
                    (
                        Some(p.adaln_table_2d("prompt_scale_shift_table", 2, vd)?),
                        Some(p.adaln_table_2d("audio_prompt_scale_shift_table", 2, ad)?),
                    )
                } else {
                    (None, None)
                };
            let video_ca_table =
                p.adaln_table_2d("video_a2v_cross_attn_scale_shift_table", 5, vd)?;
            let audio_ca_table =
                p.adaln_table_2d("audio_a2v_cross_attn_scale_shift_table", 5, ad)?;

            let attn1 = Ltx25Attn::load(
                &p,
                "attn1",
                vd,
                vd,
                v_heads,
                v_hd,
                cfg.attention_bias,
                cfg.attention_out_bias,
                cfg.gated_attn,
                eps,
            )?;
            let attn2 = Ltx25Attn::load(
                &p,
                "attn2",
                vd,
                cfg.cross_attention_dim as usize,
                v_heads,
                v_hd,
                cfg.attention_bias,
                cfg.attention_out_bias,
                cfg.gated_attn,
                eps,
            )?;
            let audio_attn1 = Ltx25Attn::load(
                &p,
                "audio_attn1",
                ad,
                ad,
                a_heads,
                a_hd,
                cfg.attention_bias,
                cfg.attention_out_bias,
                cfg.audio_gated_attn,
                eps,
            )?;
            let audio_attn2 = Ltx25Attn::load(
                &p,
                "audio_attn2",
                ad,
                cfg.audio_cross_attention_dim as usize,
                a_heads,
                a_hd,
                cfg.attention_bias,
                cfg.attention_out_bias,
                cfg.audio_gated_attn,
                eps,
            )?;
            let a2v_attn = Ltx25Attn::load(
                &p,
                "audio_to_video_attn",
                vd,
                ad,
                a_heads,
                a_hd,
                cfg.attention_bias,
                cfg.attention_out_bias,
                cfg.gated_attn,
                eps,
            )?;
            let v2a_attn = Ltx25Attn::load(
                &p,
                "video_to_audio_attn",
                ad,
                vd,
                a_heads,
                a_hd,
                cfg.attention_bias,
                cfg.attention_out_bias,
                cfg.audio_gated_attn,
                eps,
            )?;

            let ff_in = if cfg.ff_bias {
                p.linear_bias("ff.net.0.proj", vd, v_ff)?
            } else {
                p.linear("ff.net.0.proj", vd, v_ff)?
            };
            let ff_out = if cfg.ff_bias {
                p.linear_bias("ff.net.2", v_ff, vd)?
            } else {
                p.linear("ff.net.2", v_ff, vd)?
            };
            let audio_ff_in = if cfg.audio_ff_bias {
                p.linear_bias("audio_ff.net.0.proj", ad, a_ff)?
            } else {
                p.linear("audio_ff.net.0.proj", ad, a_ff)?
            };
            let audio_ff_out = if cfg.audio_ff_bias {
                p.linear_bias("audio_ff.net.2", a_ff, ad)?
            } else {
                p.linear("audio_ff.net.2", a_ff, ad)?
            };

            Ok(Ltx25Block {
                scale_shift_table,
                audio_scale_shift_table,
                prompt_scale_shift_table,
                audio_prompt_scale_shift_table,
                video_ca_table,
                audio_ca_table,
                attn1,
                attn2,
                audio_attn1,
                audio_attn2,
                a2v_attn,
                v2a_attn,
                ff_in,
                ff_out,
                audio_ff_in,
                audio_ff_out,
                video_dim: vd,
                audio_dim: ad,
                cross_attn_mod: cfg.cross_attn_mod,
                audio_cross_attn_mod: cfg.audio_cross_attn_mod,
                eps,
            })
        })?;

        Ok(Self {
            config: cfg.clone(),
            pinned,
            blocks,
        })
    }

    /// Execute one real dual-stream Audio+Video DiT denoising step directly on `ctx` (supporting
    /// both `Engine::dry_run` tape recording and real CPU/CUDA `StepVerifier` checks, `cr-415`).
    pub fn forward_single_step(
        &mut self,
        ctx: &mut StepCtx,
        grid: &Ltx25LatentGrid,
        text_tokens: usize,
        dtype: DType,
    ) -> strassen::Result<()> {
        let cfg = self.config.clone();
        let (vd, ad, td) = (
            cfg.video_dim() as usize,
            cfg.audio_dim() as usize,
            cfg.timestep_embed_dim as usize,
        );
        let (v_heads, v_hd) = (
            cfg.num_attention_heads as usize,
            cfg.attention_head_dim as usize,
        );
        let (a_heads, a_hd) = (
            cfg.audio_num_attention_heads as usize,
            cfg.audio_attention_head_dim as usize,
        );
        let tv = grid.video_tokens().max(1);
        let ta = grid.audio_tokens().max(1);
        let s_txt = text_tokens.max(1);
        let world_size = ctx.world_size();
        let rank = ctx.rank();
        let v_plan = UlyssesPlan::new(world_size, tv, v_heads, v_hd)?;
        let a_plan = UlyssesPlan::new(world_size, ta, a_heads, a_hd)?;
        let tv_r = v_plan.seq_count(rank).max(1);
        let ta_r = a_plan.seq_count(rank).max(1);
        let v_c = cfg.in_channels as usize;
        let a_c = cfg.audio_in_channels as usize;

        let mut video_lat = ctx.alloc_persistent([tv_r, v_c], dtype)?;
        let mut audio_lat = ctx.alloc_persistent([ta_r, a_c], dtype)?;
        let text_v = ctx.alloc_persistent([s_txt, vd], dtype)?;
        let text_a = ctx.alloc_persistent([s_txt, ad], dtype)?;

        let alloc_rope = |seq: usize, heads: usize, hd: usize| -> strassen::Result<RopeTable> {
            let cos = ctx.alloc_persistent([seq, heads, hd / 2], DType::F32)?;
            let sin = ctx.alloc_persistent([seq, heads, hd / 2], DType::F32)?;
            RopeTable::from_cos_sin(cos, sin, hd, RopeLayout::SplitHalf)
        };
        let v_rope = alloc_rope(tv_r, v_heads, v_hd)?;
        let a_rope = alloc_rope(ta_r, a_heads, a_hd)?;
        let ca_v_rope = alloc_rope(tv_r, a_heads, a_hd)?;
        let ca_a_rope = alloc_rope(ta_r, a_heads, a_hd)?;

        let mut video_hidden = ctx.alloc_persistent([tv_r, vd], dtype)?;
        let mut audio_hidden = ctx.alloc_persistent([ta_r, ad], dtype)?;
        let mut temb_emb_v = ctx.alloc_persistent([1, vd], dtype)?;
        let mut temb_v =
            ctx.alloc_persistent([1, cfg.video_mod_params() as usize * vd], dtype)?;
        let mut temb_emb_a = ctx.alloc_persistent([1, ad], dtype)?;
        let mut temb_a =
            ctx.alloc_persistent([1, cfg.audio_mod_params() as usize * ad], dtype)?;
        let mut temb_prompt_v = self
            .pinned
            .prompt_adaln
            .is_some()
            .then(|| ctx.alloc_persistent([1, 2 * vd], dtype))
            .transpose()?;
        let mut temb_prompt_a = self
            .pinned
            .audio_prompt_adaln
            .is_some()
            .then(|| ctx.alloc_persistent([1, 2 * ad], dtype))
            .transpose()?;
        let temb_ca_v = ctx.alloc_persistent([1, 5 * vd], dtype)?;
        let temb_ca_a = ctx.alloc_persistent([1, 5 * ad], dtype)?;
        let t_scalar = ctx.alloc_persistent([1, td], dtype)?;

        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                p.proj_in.forward_into(s, &video_lat, &mut video_hidden)?;
                p.audio_proj_in.forward_into(s, &audio_lat, &mut audio_hidden)?;
                p.time_embed
                    .forward_into(s, &t_scalar, Some(&mut temb_emb_v), &mut temb_v)?;
                p.audio_time_embed
                    .forward_into(s, &t_scalar, Some(&mut temb_emb_a), &mut temb_a)?;
                if let (Some(pa), Some(buf)) = (&p.prompt_adaln, &mut temb_prompt_v) {
                    pa.forward_into(s, &t_scalar, None, buf)?;
                }
                if let (Some(pa), Some(buf)) = (&p.audio_prompt_adaln, &mut temb_prompt_a) {
                    pa.forward_into(s, &t_scalar, None, buf)?;
                }
                let mut ca_v_ss = temb_ca_v.narrow(1, 0, 4 * vd)?;
                let mut ca_v_gt = temb_ca_v.narrow(1, 4 * vd, vd)?;
                p.av_ca_video_ss.forward_into(s, &t_scalar, None, &mut ca_v_ss)?;
                p.av_ca_video_gate.forward_into(s, &t_scalar, None, &mut ca_v_gt)?;
                let mut ca_a_ss = temb_ca_a.narrow(1, 0, 4 * ad)?;
                let mut ca_a_gt = temb_ca_a.narrow(1, 4 * ad, ad)?;
                p.av_ca_audio_ss.forward_into(s, &t_scalar, None, &mut ca_a_ss)?;
                p.av_ca_audio_gate.forward_into(s, &t_scalar, None, &mut ca_a_gt)
            })
        })?;

        let step_inp = StepInputs {
            temb_v: &temb_v,
            temb_a: &temb_a,
            temb_prompt_v: temb_prompt_v.as_ref(),
            temb_prompt_a: temb_prompt_a.as_ref(),
            temb_ca_v: &temb_ca_v,
            temb_ca_a: &temb_ca_a,
            text_v: &text_v,
            text_a: &text_a,
            v_rope: &v_rope,
            a_rope: &a_rope,
            ca_v_rope: &ca_v_rope,
            ca_a_rope: &ca_a_rope,
            video_self_attn_bias: None,
            mod_frames: 1,
            mod_audio_frames: 1,
            global_video_seq: tv,
            global_audio_seq: ta,
            video_mod_runs: &[],
        };
        self.blocks.for_each(ctx, None, |c, idx, blk| {
            blk.forward(c, idx, 0, 1, &mut video_hidden, &mut audio_hidden, &step_inp)
        })?;

        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                let mf_v = p.scale_shift_table.add_to_temb(s, Some(&temb_emb_v), 1)?;
                let v_sh = mf_v.narrow(0, 0, 1)?.squeeze(0)?;
                let v_sc = mf_v.narrow(0, 1, 1)?.squeeze(0)?;
                let v_norm = LayerNorm::no_affine(vd, cfg.norm_eps)
                    .forward_adaln(s, &video_hidden, &v_sh, &v_sc)?;
                let v_pred = p.proj_out.forward(s, &v_norm)?;
                euler_step_in_place(s, &mut video_lat, &v_pred, -0.1)?;

                let mf_a = p
                    .audio_scale_shift_table
                    .add_to_temb(s, Some(&temb_emb_a), 1)?;
                let a_sh = mf_a.narrow(0, 0, 1)?.squeeze(0)?;
                let a_sc = mf_a.narrow(0, 1, 1)?.squeeze(0)?;
                let a_norm = LayerNorm::no_affine(ad, cfg.norm_eps)
                    .forward_adaln(s, &audio_hidden, &a_sh, &a_sc)?;
                let a_pred = p.audio_proj_out.forward(s, &a_norm)?;
                euler_step_in_place(s, &mut audio_lat, &a_pred, -0.1)
            })
        })?;

        Ok(())
    }
}

// ============================================================================
// Standard `strassen::model::Pipeline` Implementation (`Ltx25Pipeline`)
// ============================================================================

/// Active stage LoRA slot selector tagged on Option B multi-stage broadcast packets so DiT-only
/// follower workers swap stage-specific LoRAs in lockstep with Rank 0 (`cl-1444`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Ltx25StageLoraMode {
    #[default]
    Active,
    NonIcStage2,
    Detailing,
}

#[derive(Serialize, Deserialize)]
enum Ltx25BroadcastMeta {
    Done,
    Masked {
        lora_mode: Ltx25StageLoraMode,
        grid: Ltx25LatentGrid,
        mark_first_frame_keyframe: bool,
        video_span_bits: Option<(u64, u64)>,
        audio_span_bits: Option<(u64, u64)>,
        text_tokens: usize,
        eta_bits: u64,
        seed: u64,
        step_offset: usize,
    },
    Conditioned {
        lora_mode: Ltx25StageLoraMode,
        grid: Ltx25LatentGrid,
        target_tokens: usize,
        total_tokens: usize,
        keyframe_marked_ranges: Vec<(usize, usize)>,
        generated_slot_range: Option<(usize, usize)>,
        appended_groups: Vec<AppendedTokenGroup>,
        mod_block_size: usize,
        text_tokens: usize,
        eta_bits: u64,
        seed: u64,
        step_offset: usize,
        ancestral_seed_offset: u64,
    },
}

pub(crate) enum Ltx25BroadcastPacket {
    Masked {
        lora_mode: Ltx25StageLoraMode,
        mask: TemporalRegionMask,
        clean_video_f32: Vec<f32>,
        clean_audio_f32: Vec<f32>,
        initial_video_f32: Vec<f32>,
        initial_audio_f32: Vec<f32>,
        text_video_f32: Vec<f32>,
        text_audio_f32: Vec<f32>,
        text_tokens: usize,
        sigmas: Vec<f64>,
        eta: f64,
        seed: u64,
        step_offset: usize,
    },
    Conditioned {
        lora_mode: Ltx25StageLoraMode,
        video_state: Ltx25ExtendedVideoState,
        audio_token_mask: Vec<f32>,
        clean_audio_f32: Vec<f32>,
        initial_audio_f32: Vec<f32>,
        text_video_f32: Vec<f32>,
        text_audio_f32: Vec<f32>,
        text_tokens: usize,
        sigmas: Vec<f64>,
        eta: f64,
        seed: u64,
        step_offset: usize,
        ancestral_seed_offset: u64,
    },
    Done,
}

fn map_pkt_err(err: strassen_model::ModelError) -> Ltx25Error {
    Ltx25Error::Config(err.to_string())
}

pub(crate) fn encode_ltx25_done_packet() -> Result<Vec<u8>> {
    BinaryPacketWriter::new(&Ltx25BroadcastMeta::Done)
        .map(BinaryPacketWriter::finish)
        .map_err(map_pkt_err)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_ltx25_masked_packet(
    lora_mode: Ltx25StageLoraMode,
    mask: &TemporalRegionMask,
    clean_video_f32: &[f32],
    clean_audio_f32: &[f32],
    initial_video_f32: &[f32],
    initial_audio_f32: &[f32],
    text_video_f32: &[f32],
    text_audio_f32: &[f32],
    text_tokens: usize,
    sigmas: &[f64],
    eta: f64,
    seed: u64,
    step_offset: usize,
) -> Result<Vec<u8>> {
    let meta = Ltx25BroadcastMeta::Masked {
        lora_mode,
        grid: mask.grid,
        mark_first_frame_keyframe: mask.mark_first_frame_keyframe,
        video_span_bits: mask.video_span.map(|(a, b)| (a.to_bits(), b.to_bits())),
        audio_span_bits: mask.audio_span.map(|(a, b)| (a.to_bits(), b.to_bits())),
        text_tokens,
        eta_bits: eta.to_bits(),
        seed,
        step_offset,
    };
    let mut w = BinaryPacketWriter::new(&meta).map_err(map_pkt_err)?;
    for s in [
        mask.video_frame_mask.as_slice(),
        mask.audio_token_mask.as_slice(),
        clean_video_f32,
        clean_audio_f32,
        initial_video_f32,
        initial_audio_f32,
        text_video_f32,
        text_audio_f32,
    ] {
        w.push_f32_slice(s);
    }
    w.push_f64_slice(sigmas);
    Ok(w.finish())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_ltx25_conditioned_packet(
    lora_mode: Ltx25StageLoraMode,
    video_state: &Ltx25ExtendedVideoState,
    audio_token_mask: &[f32],
    clean_audio_f32: &[f32],
    initial_audio_f32: &[f32],
    text_video_f32: &[f32],
    text_audio_f32: &[f32],
    text_tokens: usize,
    sigmas: &[f64],
    eta: f64,
    seed: u64,
    step_offset: usize,
    ancestral_seed_offset: u64,
) -> Result<Vec<u8>> {
    let meta = Ltx25BroadcastMeta::Conditioned {
        lora_mode,
        grid: video_state.grid,
        target_tokens: video_state.target_tokens,
        total_tokens: video_state.total_tokens,
        keyframe_marked_ranges: video_state.keyframe_marked_ranges.clone(),
        generated_slot_range: video_state.generated_slot_range,
        appended_groups: video_state.appended_groups.clone(),
        mod_block_size: video_state.mod_block_size,
        text_tokens,
        eta_bits: eta.to_bits(),
        seed,
        step_offset,
        ancestral_seed_offset,
    };
    let mut w = BinaryPacketWriter::new(&meta).map_err(map_pkt_err)?;
    for s in [
        video_state.clean_video_f32.as_slice(),
        video_state.initial_video_f32.as_slice(),
        video_state.token_mask.as_slice(),
        video_state.mod_block_masks.as_slice(),
        audio_token_mask,
        clean_audio_f32,
        initial_audio_f32,
        text_video_f32,
        text_audio_f32,
    ] {
        w.push_f32_slice(s);
    }
    let mut coords_flat = Vec::with_capacity(video_state.coords.len() * 6);
    for c in &video_state.coords {
        coords_flat.extend_from_slice(&[c[0][0], c[0][1], c[1][0], c[1][1], c[2][0], c[2][1]]);
    }
    w.push_f64_slice(&coords_flat);
    w.push_f64_slice(sigmas);
    Ok(w.finish())
}

pub(crate) fn decode_ltx25_packet(raw: &[u8]) -> Result<Ltx25BroadcastPacket> {
    let (meta, mut r) = BinaryPacketReader::open::<Ltx25BroadcastMeta>(raw).map_err(map_pkt_err)?;
    match meta {
        Ltx25BroadcastMeta::Done => {
            r.finish().map_err(map_pkt_err)?;
            Ok(Ltx25BroadcastPacket::Done)
        }
        Ltx25BroadcastMeta::Masked {
            lora_mode, grid, mark_first_frame_keyframe, video_span_bits, audio_span_bits,
            text_tokens, eta_bits, seed, step_offset,
        } => {
            let mask = TemporalRegionMask {
                grid,
                video_frame_mask: r.next_f32_vec().map_err(map_pkt_err)?,
                audio_token_mask: r.next_f32_vec().map_err(map_pkt_err)?,
                mark_first_frame_keyframe,
                video_span: video_span_bits.map(|(a, b)| (f64::from_bits(a), f64::from_bits(b))),
                audio_span: audio_span_bits.map(|(a, b)| (f64::from_bits(a), f64::from_bits(b))),
            };
            let clean_video_f32 = r.next_f32_vec().map_err(map_pkt_err)?;
            let clean_audio_f32 = r.next_f32_vec().map_err(map_pkt_err)?;
            let initial_video_f32 = r.next_f32_vec().map_err(map_pkt_err)?;
            let initial_audio_f32 = r.next_f32_vec().map_err(map_pkt_err)?;
            let text_video_f32 = r.next_f32_vec().map_err(map_pkt_err)?;
            let text_audio_f32 = r.next_f32_vec().map_err(map_pkt_err)?;
            let sigmas = r.next_f64_vec().map_err(map_pkt_err)?;
            r.finish().map_err(map_pkt_err)?;
            Ok(Ltx25BroadcastPacket::Masked {
                lora_mode, mask, clean_video_f32, clean_audio_f32, initial_video_f32,
                initial_audio_f32, text_video_f32, text_audio_f32, text_tokens, sigmas,
                eta: f64::from_bits(eta_bits), seed, step_offset,
            })
        }
        Ltx25BroadcastMeta::Conditioned {
            lora_mode, grid, target_tokens, total_tokens, keyframe_marked_ranges,
            generated_slot_range, appended_groups, mod_block_size, text_tokens, eta_bits, seed,
            step_offset, ancestral_seed_offset,
        } => {
            let clean_video_f32 = r.next_f32_vec().map_err(map_pkt_err)?;
            let initial_video_f32 = r.next_f32_vec().map_err(map_pkt_err)?;
            let token_mask = r.next_f32_vec().map_err(map_pkt_err)?;
            let mod_block_masks = r.next_f32_vec().map_err(map_pkt_err)?;
            let audio_token_mask = r.next_f32_vec().map_err(map_pkt_err)?;
            let clean_audio_f32 = r.next_f32_vec().map_err(map_pkt_err)?;
            let initial_audio_f32 = r.next_f32_vec().map_err(map_pkt_err)?;
            let text_video_f32 = r.next_f32_vec().map_err(map_pkt_err)?;
            let text_audio_f32 = r.next_f32_vec().map_err(map_pkt_err)?;
            let coords_flat = r.next_f64_vec().map_err(map_pkt_err)?;
            if !coords_flat.len().is_multiple_of(6) {
                return Err(Ltx25Error::Config("Conditioned packet coords length not multiple of 6".into()));
            }
            let coords = coords_flat
                .chunks_exact(6)
                .map(|c| [[c[0], c[1]], [c[2], c[3]], [c[4], c[5]]])
                .collect();
            let sigmas = r.next_f64_vec().map_err(map_pkt_err)?;
            r.finish().map_err(map_pkt_err)?;
            let video_state = Ltx25ExtendedVideoState {
                grid, target_tokens, total_tokens, clean_video_f32, initial_video_f32, token_mask,
                coords, keyframe_marked_ranges, generated_slot_range, appended_groups,
                mod_block_size, mod_block_masks,
            };
            Ok(Ltx25BroadcastPacket::Conditioned {
                lora_mode, video_state, audio_token_mask, clean_audio_f32, initial_audio_f32,
                text_video_f32, text_audio_f32, text_tokens, sigmas,
                eta: f64::from_bits(eta_bits), seed, step_offset, ancestral_seed_offset,
            })
        }
    }
}

/// End-to-end LTX-2.5 dual-stream Audio+Video pipeline built cleanly on `strassen::v1`.
pub struct Ltx25Pipeline {
    engine: Arc<Engine>,
    weights: Ltx25Weights,
    dist: Option<Arc<ProcessGroup>>,
    stage_lora_mode: Ltx25StageLoraMode,
    loras: Arc<LoraSet>,
    yield_gate: Option<Arc<StepYieldGate>>,
    variant_label: String,
    use_graphs: bool,
    scratch_bytes: usize,
}

/// Return tuple of [`Ltx25Pipeline::denoise_masked`]: `(video_latents_f32, audio_latents_f32,
/// per_step_ms, step_telemetry)`.
pub type MaskedDenoiseOutput = (Vec<f32>, Vec<f32>, Vec<f64>, strassen::ctx::StepTelemetry);

/// Return tuple of [`Ltx25Pipeline::denoise_conditioned`]:
/// `(target_video_f32, target_audio_f32, generated_keyframes_5d, per_step_ms, step_telemetry)`.
pub type ConditionedDenoiseOutput = (
    Vec<f32>,
    Vec<f32>,
    Option<Vec<f32>>,
    Vec<f64>,
    strassen::ctx::StepTelemetry,
);

/// Report monotonic global step progress across multi-stage / tiled LTX-2.5 denoising passes
/// (`step_offset + step_idx + 1` out of `step_offset + num_steps`) so Stage 1 -> Stage 2 ->
/// epilogue transitions never jump `stage_fraction` backwards.
#[inline]
pub(crate) fn report_step_progress(
    cb: &mut dyn RunCallbacks,
    step_offset: usize,
    step_idx: usize,
    num_steps: usize,
    sigma_now: f64,
) {
    cb.on_progress(
        step_offset.saturating_add(step_idx).saturating_add(1),
        step_offset.saturating_add(num_steps),
        sigma_now,
    );
}

impl Ltx25Pipeline {
    pub fn variant(&self) -> &str {
        &self.variant_label
    }

    pub fn new(engine: Arc<Engine>, weights: Ltx25Weights, use_graphs: bool) -> Self {
        let variant_label = Ltx25Model::new(weights.config.clone()).variant_name();
        Self {
            engine,
            weights,
            dist: None,
            stage_lora_mode: Ltx25StageLoraMode::Active,
            loras: LoraSet::empty_arc(),
            yield_gate: None,
            variant_label,
            use_graphs,
            scratch_bytes: 128 * 1024 * 1024,
        }
    }

    /// Record the active stage LoRA mode for Option B multi-stage follower broadcasts.
    pub fn set_stage_lora_mode(&mut self, mode: Ltx25StageLoraMode) {
        self.stage_lora_mode = mode;
    }

    /// Attach a multi-GPU Ulysses [`ProcessGroup`] (1x..8x dual-stream sequence parallelism).
    pub fn with_dist(mut self, dist: Arc<ProcessGroup>) -> Self {
        self.dist = Some(dist);
        self
    }

    /// Hot-swap or clear the active multi-GPU [`ProcessGroup`] without reloading DiT weights.
    pub fn set_dist(&mut self, dist: Option<Arc<ProcessGroup>>) {
        self.dist = dist;
    }

    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.loras = loras;
        self
    }

    pub fn set_loras(&mut self, loras: Arc<LoraSet>) {
        self.loras = loras;
    }

    pub fn loras(&self) -> &Arc<LoraSet> {
        &self.loras
    }

    /// Attach a cooperative Tier 2 [`StepYieldGate`] (`xs-262`) checked lock-free between denoise
    /// steps so an interactive request can pause and reclaim DiT VMM weight slabs without losing
    /// latent progress.
    pub fn with_yield_gate(mut self, gate: Arc<StepYieldGate>) -> Self {
        self.yield_gate = Some(gate);
        self
    }

    /// Replace or clear the attached [`StepYieldGate`] on this pipeline.
    pub fn set_yield_gate(&mut self, gate: Option<Arc<StepYieldGate>>) {
        self.yield_gate = gate;
    }

    /// Return the pipeline-level [`StepYieldGate`], if attached.
    pub fn yield_gate(&self) -> Option<&Arc<StepYieldGate>> {
        self.yield_gate.as_ref()
    }

    pub fn synthetic(
        engine: Arc<Engine>,
        config: Ltx25Config,
        lane: QuantLane,
        seed: u64,
        use_graphs: bool,
    ) -> strassen::Result<Self> {
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), lane, seed);
        let weights = Ltx25Weights::load(&config, &loader)?;
        Ok(Self::new(engine, weights, use_graphs))
    }

    pub fn with_scratch_bytes(mut self, bytes: usize) -> Self {
        self.scratch_bytes = bytes;
        self
    }

    pub fn config(&self) -> &Ltx25Config {
        &self.weights.config
    }

    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// Deactivate the DiT `StreamedBlocks` streaming plan and drain lookahead prefetching without
    /// discarding host-RAM weight regions.
    pub fn deactivate_plan(&mut self) {
        self.weights.blocks.deactivate_plan();
    }

    /// Release ephemeral DiT GPU scratch buffers and deactivate the streamed-block streaming plan
    /// so Strassen's VMM allocator can demand-reclaim unpinned DiT weight pages if downstream stages (e.g. 3D
    /// causal Video VAE decode on <= 32 GiB consumer GPUs) need VRAM, while keeping resident
    /// weights intact whenever ample headroom already exists.
    pub fn release_streamed_residency(&mut self) {
        self.weights.blocks.deactivate_plan();
        self.engine.release_ephemeral_buffers();
    }

    /// Execute a full multi-step Audio+Video denoising pass (supports T2V and I2V per-frame AdaLN).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise(
        &mut self,
        grid: &Ltx25LatentGrid,
        video_latent_bf16: &[u8],
        audio_latent_bf16: &[u8],
        text_video_bf16: &[u8],
        text_audio_bf16: &[u8],
        text_tokens: usize,
        sigmas: &[f64],
        i2v: bool,
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        cb: &mut dyn RunCallbacks,
    ) -> strassen::Result<(Tensor, Tensor, Vec<f64>, strassen::ctx::StepTelemetry)> {
        let cfg = self.weights.config.clone();
        let (vd, ad, td) = (
            cfg.video_dim() as usize,
            cfg.audio_dim() as usize,
            cfg.timestep_embed_dim as usize,
        );
        let (v_heads, v_hd) = (
            cfg.num_attention_heads as usize,
            cfg.attention_head_dim as usize,
        );
        let (a_heads, a_hd) = (
            cfg.audio_num_attention_heads as usize,
            cfg.audio_attention_head_dim as usize,
        );
        let (tv, ta) = (grid.video_tokens(), grid.audio_tokens());
        let mod_frames = if i2v { grid.latent_frames } else { 1 };

        let mut ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.scratch_bytes)?
            .with_quant_policy(quant_policy)
            .with_attn_policy(attn_policy)
            .with_loras(Arc::clone(&self.loras))
            .with_cancel(cb.cancel_token());
        if let Some(ref pg) = self.dist {
            ctx = ctx.with_dist(Arc::clone(pg));
        }

        let world_size = ctx.world_size();
        let rank = ctx.rank();
        let is_dist = world_size > 1;
        let v_plan = UlyssesPlan::new(world_size, tv, v_heads, v_hd)?;
        let a_plan = UlyssesPlan::new(world_size, ta, a_heads, a_hd)?;
        let (v_start, tv_r) = (v_plan.seq_offset(rank), v_plan.seq_count(rank));
        let (a_start, ta_r) = (a_plan.seq_offset(rank), a_plan.seq_count(rank));
        let v_end = v_start + tv_r;
        let a_end = a_start + ta_r;
        let i2v_masks: Option<Vec<f32>> = if i2v && mod_frames > 1 {
            let mut m = vec![1.0_f32; mod_frames];
            m[0] = 0.0;
            Some(m)
        } else {
            None
        };
        let v_mod_runs = build_sharded_mod_runs(v_start, tv_r, tv, mod_frames, i2v_masks.as_deref());

        let v_c = cfg.in_channels as usize;
        let a_c = cfg.audio_in_channels as usize;
        let v_bytes = &video_latent_bf16[v_start * v_c * 2..v_end * v_c * 2];
        let a_bytes = &audio_latent_bf16[a_start * a_c * 2..a_end * a_c * 2];
        let mut video_lat = ctx.from_host_bf16(v_bytes, [tv_r, v_c])?;
        let mut audio_lat = ctx.from_host_bf16(a_bytes, [ta_r, a_c])?;
        let text_v = ctx.from_host_bf16(text_video_bf16, [text_tokens, vd])?;
        let text_a = ctx.from_host_bf16(text_audio_bf16, [text_tokens, ad])?;
        let f0_len = grid.tokens_per_frame();
        let f0_local = if v_start < f0_len {
            let hi = v_end.min(f0_len);
            Some((0usize, hi - v_start))
        } else {
            None
        };
        let ones_f0 = if i2v && cfg.use_keyframes_abs_pos_embedding
            && let Some((_, len)) = f0_local
        {
            Some(ctx.from_host_f32_as_bf16(&vec![1.0f32; len * vd], [len, vd])?)
        } else {
            None
        };

        // Precompute 3D video, 1D audio, and 1D cross-modal split-half per-head RoPE tables,
        // sliced cleanly to this rank's owned video/audio sequence spans.
        let (v_cos, v_sin) = build_video_rope_tables_range(
            &cfg,
            grid.latent_frames,
            grid.latent_height,
            grid.latent_width,
            grid.fps,
            v_start..v_end,
        );
        let v_rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&v_cos, [tv_r, v_heads, v_hd / 2])?,
            ctx.from_host_f32(&v_sin, [tv_r, v_heads, v_hd / 2])?,
            v_hd,
            RopeLayout::SplitHalf,
        )?;
        let (a_cos, a_sin) = build_audio_rope_tables(&cfg, ta);
        let a_r_stride = a_heads * (a_hd / 2);
        let a_rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&a_cos[a_start * a_r_stride..a_end * a_r_stride], [ta_r, a_heads, a_hd / 2])?,
            ctx.from_host_f32(&a_sin[a_start * a_r_stride..a_end * a_r_stride], [ta_r, a_heads, a_hd / 2])?,
            a_hd,
            RopeLayout::SplitHalf,
        )?;
        let (cav_cos, cav_sin) = build_cross_attn_video_rope_tables_range(
            &cfg,
            grid.latent_frames,
            grid.latent_height,
            grid.latent_width,
            grid.fps,
            v_start..v_end,
        );
        let ca_v_rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&cav_cos, [tv_r, a_heads, a_hd / 2])?,
            ctx.from_host_f32(&cav_sin, [tv_r, a_heads, a_hd / 2])?,
            a_hd,
            RopeLayout::SplitHalf,
        )?;
        let (caa_cos, caa_sin) = build_cross_attn_audio_rope_tables(&cfg, ta);
        let ca_a_rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&caa_cos[a_start * a_r_stride..a_end * a_r_stride], [ta_r, a_heads, a_hd / 2])?,
            ctx.from_host_f32(&caa_sin[a_start * a_r_stride..a_end * a_r_stride], [ta_r, a_heads, a_hd / 2])?,
            a_hd,
            RopeLayout::SplitHalf,
        )?;

        // Allocate fixed-address persistent buffers ONCE so StepGraph VAs remain 100% invariant.
        let mut video_hidden = ctx.alloc_persistent([tv_r, vd], DType::Bf16)?;
        let mut audio_hidden = ctx.alloc_persistent([ta_r, ad], DType::Bf16)?;
        let mut temb_emb_v = ctx.alloc_persistent([mod_frames, vd], DType::Bf16)?;
        let mut temb_v =
            ctx.alloc_persistent([mod_frames, cfg.video_mod_params() as usize * vd], DType::Bf16)?;
        let mut temb_emb_a = ctx.alloc_persistent([1, ad], DType::Bf16)?;
        let mut temb_a =
            ctx.alloc_persistent([1, cfg.audio_mod_params() as usize * ad], DType::Bf16)?;
        let mut temb_prompt_v = if self.weights.pinned.prompt_adaln.is_some() {
            Some(ctx.alloc_persistent([1, 2 * vd], DType::Bf16)?)
        } else {
            None
        };
        let mut temb_prompt_a = if self.weights.pinned.audio_prompt_adaln.is_some() {
            Some(ctx.alloc_persistent([1, 2 * ad], DType::Bf16)?)
        } else {
            None
        };
        let temb_ca_v = ctx.alloc_persistent([1, 5 * vd], DType::Bf16)?;
        let temb_ca_a = ctx.alloc_persistent([1, 5 * ad], DType::Bf16)?;

        let use_step_graph = self.use_graphs && !is_dist;
        let mut step_graph = StepGraph::new(use_step_graph);
        let _plan_guard = self.engine.denoise_plan_guard();
        let active_yield_gate = cb.yield_gate().or_else(|| self.yield_gate.clone());
        let _yield_loop_guard = active_yield_gate.as_ref().map(|g| g.enter_loop());
        let cancel_token = cb.cancel_token();
        let gh = geometry_hash(&[tv_r, ta_r, world_size, text_tokens, mod_frames, vd, ad]);
        let num_steps = sigmas.len().saturating_sub(1);
        let mut per_step_ms = Vec::with_capacity(num_steps);
        let gate_factor = cfg.cross_attn_gate_scale_factor() as f32;

        for (step_idx, win) in sigmas.windows(2).enumerate() {
            ctx.check_cancelled()?;
            let step_t0 = Instant::now();
            ctx.begin_step();

            let (sigma_now, sigma_next) = (win[0], win[1]);
            let dt = (sigma_next - sigma_now) as f32;
            let plan = if i2v {
                PerFrameModulationPlan::image_to_video(grid, sigma_now, cfg.timestep_scale_multiplier)
            } else {
                PerFrameModulationPlan::uniform_t2v(sigma_now, cfg.timestep_scale_multiplier)
            };

            // 1. Prefix: input projections + optional frame-0 keyframe pos emb + timestep MLPs.
            {
                #[cfg(feature = "cuda")]
                let _pin = self.weights.pinned.acquire_pin(&ctx)?;

                self.weights
                    .pinned
                    .proj_in
                    .forward_into(&ctx, &video_lat, &mut video_hidden)?;
                if plan.mark_first_frame_keyframe
                    && let (Some(kf), Some(ones0), Some((off, len))) =
                        (&self.weights.pinned.keyframes_abs_pos_embedding, &ones_f0, f0_local)
                {
                    let mut f0 = video_hidden.narrow(0, off, len)?;
                    gate_residual_in_place(&ctx, &mut f0, ones0, Some(kf.as_tensor()))?;
                }
                self.weights
                    .pinned
                    .audio_proj_in
                    .forward_into(&ctx, &audio_lat, &mut audio_hidden)?;

                let t_v = ctx.from_host_bf16(
                    &ltx25_timesteps_sinusoidal_bf16(&plan.frame_timesteps, td),
                    [mod_frames, td],
                )?;
                self.weights.pinned.time_embed.forward_into(
                    &ctx,
                    &t_v,
                    Some(&mut temb_emb_v),
                    &mut temb_v,
                )?;

                let t_a = ctx.from_host_bf16(
                    &ltx25_timesteps_sinusoidal_bf16(&[plan.audio_sigma], td),
                    [1, td],
                )?;
                self.weights.pinned.audio_time_embed.forward_into(
                    &ctx,
                    &t_a,
                    Some(&mut temb_emb_a),
                    &mut temb_a,
                )?;

                let t_v_scalar = ctx.from_host_bf16(
                    &ltx25_timesteps_sinusoidal_bf16(&[plan.video_sigma], td),
                    [1, td],
                )?;
                if let (Some(pa), Some(buf)) =
                    (&self.weights.pinned.prompt_adaln, &mut temb_prompt_v)
                {
                    pa.forward_into(&ctx, &t_v_scalar, None, buf)?;
                }
                if let (Some(pa), Some(buf)) =
                    (&self.weights.pinned.audio_prompt_adaln, &mut temb_prompt_a)
                {
                    pa.forward_into(&ctx, &t_a, None, buf)?;
                }

                // Cross-modal AV modulation written directly into `[0..4*d]` and `[4*d..5*d]` slices
                // of fixed persistent `temb_ca_v` and `temb_ca_a`!
                let mut ca_v_ss = temb_ca_v.narrow(1, 0, 4 * vd)?;
                let mut ca_v_gt = temb_ca_v.narrow(1, 4 * vd, vd)?;
                let t_ca_v_gt = ctx.from_host_bf16(
                    &ltx25_timesteps_sinusoidal_bf16(&[plan.audio_sigma * gate_factor], td),
                    [1, td],
                )?;
                self.weights
                    .pinned
                    .av_ca_video_ss
                    .forward_into(&ctx, &t_a, None, &mut ca_v_ss)?;
                self.weights
                    .pinned
                    .av_ca_video_gate
                    .forward_into(&ctx, &t_ca_v_gt, None, &mut ca_v_gt)?;

                let mut ca_a_ss = temb_ca_a.narrow(1, 0, 4 * ad)?;
                let mut ca_a_gt = temb_ca_a.narrow(1, 4 * ad, ad)?;
                let t_ca_a_gt = ctx.from_host_bf16(
                    &ltx25_timesteps_sinusoidal_bf16(&[plan.video_sigma * gate_factor], td),
                    [1, td],
                )?;
                self.weights
                    .pinned
                    .av_ca_audio_ss
                    .forward_into(&ctx, &t_v_scalar, None, &mut ca_a_ss)?;
                self.weights
                    .pinned
                    .av_ca_audio_gate
                    .forward_into(&ctx, &t_ca_a_gt, None, &mut ca_a_gt)?;
            }

            // 2. Execute all 48 dual-stream Audio+Video blocks via StreamedBlocks + StepGraph!
            let step_inp = StepInputs {
                temb_v: &temb_v,
                temb_a: &temb_a,
                temb_prompt_v: temb_prompt_v.as_ref(),
                temb_prompt_a: temb_prompt_a.as_ref(),
                temb_ca_v: &temb_ca_v,
                temb_ca_a: &temb_ca_a,
                text_v: &text_v,
                text_a: &text_a,
                v_rope: &v_rope,
                a_rope: &a_rope,
                ca_v_rope: &ca_v_rope,
                ca_a_rope: &ca_a_rope,
                video_self_attn_bias: None,
                mod_frames,
                mod_audio_frames: 1,
                global_video_seq: tv,
                global_audio_seq: ta,
                video_mod_runs: &v_mod_runs,
            };
            self.weights.blocks.for_each_with_geometry(
                &mut ctx,
                gh,
                Some(&mut step_graph),
                |c, idx, blk| {
                    blk.forward(
                        c,
                        idx,
                        step_idx,
                        num_steps,
                        &mut video_hidden,
                        &mut audio_hidden,
                        &step_inp,
                    )
                },
            )?;

            // 3. Final output heads + rectified-flow Euler step (I2V holds frame 0 clean!).
            {
                #[cfg(feature = "cuda")]
                let _pin = self.weights.pinned.acquire_pin(&ctx)?;
                ctx.scope(|s| {
                    let mf_v = self
                        .weights
                        .pinned
                        .scale_shift_table
                        .add_to_temb(s, Some(&temb_emb_v), mod_frames)?;
                    let v_sh = mf_v.narrow(0, 0, 1)?.squeeze(0)?;
                    let v_sc = mf_v.narrow(0, 1, 1)?.squeeze(0)?;
                    let v_norm = ln_adaln_runs(
                        s,
                        &LayerNorm::no_affine(vd, cfg.norm_eps),
                        &video_hidden,
                        &v_sh,
                        &v_sc,
                        &v_mod_runs,
                    )?;
                    let v_pred = self.weights.pinned.proj_out.forward(s, &v_norm)?;

                    if i2v && grid.latent_frames > 1 {
                        let skip = grid.tokens_per_frame();
                        if v_end > skip {
                            let local_skip = skip.saturating_sub(v_start);
                            let tail_len = tv_r - local_skip;
                            let mut v_tail = video_lat.narrow(0, local_skip, tail_len)?;
                            let p_tail = v_pred.narrow(0, local_skip, tail_len)?;
                            euler_step_in_place(s, &mut v_tail, &p_tail, dt)?;
                        }
                    } else if tv_r > 0 {
                        euler_step_in_place(s, &mut video_lat, &v_pred, dt)?;
                    }

                    let mf_a = self
                        .weights
                        .pinned
                        .audio_scale_shift_table
                        .add_to_temb(s, Some(&temb_emb_a), 1)?;
                    let a_sh = mf_a.narrow(0, 0, 1)?.squeeze(0)?;
                    let a_sc = mf_a.narrow(0, 1, 1)?.squeeze(0)?;
                    let a_norm = LayerNorm::no_affine(ad, cfg.norm_eps)
                        .forward_adaln(s, &audio_hidden, &a_sh, &a_sc)?;
                    let a_pred = self.weights.pinned.audio_proj_out.forward(s, &a_norm)?;
                    euler_step_in_place(s, &mut audio_lat, &a_pred, dt)
                })?;
            }

            self.engine.sync_compute()?;
            if ctx.scratch().cursor() != 0 {
                return Err(strassen::Error::Schedule(format!(
                    "LTX-2.5 scratch arena leaked {} bytes at end of step {step_idx}",
                    ctx.scratch().cursor()
                )));
            }
            per_step_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
            cb.on_progress(step_idx + 1, num_steps, sigma_now);
            if let Some(ref gate) = active_yield_gate
                && step_idx + 1 < num_steps
            {
                let allow_plan_activate = !use_step_graph || step_idx >= 1;
                let engine = Arc::clone(&self.engine);
                let loras = Arc::clone(ctx.loras());
                gate.maybe_yield_at_step_boundary_with(
                    step_idx,
                    Some(&cancel_token),
                    &mut self.weights.blocks,
                    |blocks| {
                        engine.sync_compute()?;
                        blocks.deactivate_plan();
                        Ok(engine.reclaim_own_vmm_weights() as u64)
                    },
                    |blocks| blocks.resume_plan(&loras, allow_plan_activate),
                )?;
            }
        }
        drop(_yield_loop_guard);

        let (out_v, out_a) = if is_dist {
            let v_full = ctx
                .gather_sequence_ragged(&video_lat, v_plan.seq_counts(), 0)?
                .unwrap_or_else(|| video_lat.clone());
            let a_full = ctx
                .gather_sequence_ragged(&audio_lat, a_plan.seq_counts(), 0)?
                .unwrap_or_else(|| audio_lat.clone());
            self.engine.sync_compute()?;
            (v_full, a_full)
        } else {
            (video_lat, audio_lat)
        };
        Ok((out_v, out_a, per_step_ms, ctx.telemetry()))
    }

    /// Execute masked Audio+Video denoising with [`TemporalRegionMask`], per-frame video +
    /// per-token audio AdaLN modulation, and strict-FP32 [`crate::canvas::ancestral_euler_step`]
    /// updates (`eta = 1.0` Stage 1 canvas / `eta = 0.0` Stage 2 refine).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_masked(
        &mut self,
        mask: &TemporalRegionMask,
        clean_video_f32: &[f32],
        clean_audio_f32: &[f32],
        initial_video_f32: &[f32],
        initial_audio_f32: &[f32],
        text_video_f32: &[f32],
        text_audio_f32: &[f32],
        text_tokens: usize,
        sigmas: &[f64],
        eta: f64,
        seed: u64,
        step_offset: usize,
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        cb: &mut dyn RunCallbacks,
    ) -> Result<MaskedDenoiseOutput> {
        if let Some(pg) = self.dist.as_ref().filter(|pg| pg.is_distributed() && pg.rank() == 0) {
            let pkt = encode_ltx25_masked_packet(
                self.stage_lora_mode, mask, clean_video_f32, clean_audio_f32,
                initial_video_f32, initial_audio_f32, text_video_f32, text_audio_f32,
                text_tokens, sigmas, eta, seed, step_offset,
            )?;
            let _ = pg.broadcast_host_bytes(&self.engine, Some(&pkt), 0)?;
        }
        self.denoise_masked_rank(
            mask,
            clean_video_f32,
            clean_audio_f32,
            initial_video_f32,
            initial_audio_f32,
            text_video_f32,
            text_audio_f32,
            text_tokens,
            sigmas,
            eta,
            seed,
            step_offset,
            quant_policy,
            attn_policy,
            cb,
        )
    }

    /// Single-rank execution entry for [`Self::denoise_masked`] (invoked directly on each rank
    /// inside an [`Ltx25MultiRankDriver`] after attaching its per-rank [`ProcessGroup`]).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_masked_rank(
        &mut self,
        mask: &TemporalRegionMask,
        clean_video_f32: &[f32],
        clean_audio_f32: &[f32],
        initial_video_f32: &[f32],
        initial_audio_f32: &[f32],
        text_video_f32: &[f32],
        text_audio_f32: &[f32],
        text_tokens: usize,
        sigmas: &[f64],
        eta: f64,
        seed: u64,
        step_offset: usize,
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        cb: &mut dyn RunCallbacks,
    ) -> Result<MaskedDenoiseOutput> {
        let cfg = self.weights.config.clone();
        let grid = mask.grid;
        let (vd, ad, td) = (
            cfg.video_dim() as usize,
            cfg.audio_dim() as usize,
            cfg.timestep_embed_dim as usize,
        );
        let (v_c, a_c) = (cfg.in_channels as usize, cfg.audio_in_channels as usize);
        let (v_heads, v_hd) = (
            cfg.num_attention_heads as usize,
            cfg.attention_head_dim as usize,
        );
        let (a_heads, a_hd) = (
            cfg.audio_num_attention_heads as usize,
            cfg.audio_attention_head_dim as usize,
        );
        let (tv, ta) = (grid.video_tokens(), grid.audio_tokens());

        if clean_video_f32.len() != tv * v_c || initial_video_f32.len() != tv * v_c {
            return Err(Ltx25Error::Grid(format!(
                "denoise_masked video buffer len mismatch (expected {}, got clean={} init={})",
                tv * v_c,
                clean_video_f32.len(),
                initial_video_f32.len()
            )));
        }
        if clean_audio_f32.len() != ta * a_c || initial_audio_f32.len() != ta * a_c {
            return Err(Ltx25Error::Grid(format!(
                "denoise_masked audio buffer len mismatch (expected {}, got clean={} init={})",
                ta * a_c,
                clean_audio_f32.len(),
                initial_audio_f32.len()
            )));
        }

        let probe_plan = mask.modulation_plan(&cfg, sigmas.first().copied().unwrap_or(1.0));
        let mod_frames = probe_plan.mod_rows;
        let uniform_audio = mask
            .audio_token_mask
            .first()
            .is_some_and(|&a0| mask.audio_token_mask.iter().all(|&m| (m - a0).abs() <= 1e-6));

        let mut ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.scratch_bytes)?
            .with_quant_policy(quant_policy)
            .with_attn_policy(attn_policy)
            .with_loras(Arc::clone(&self.loras))
            .with_cancel(cb.cancel_token());
        if let Some(ref pg) = self.dist {
            ctx = ctx.with_dist(Arc::clone(pg));
        }
        let world_size = ctx.world_size();
        let rank = ctx.rank();
        let is_dist = world_size > 1;
        let v_plan = UlyssesPlan::new(world_size, tv, v_heads, v_hd)?;
        let a_plan = UlyssesPlan::new(world_size, ta, a_heads, a_hd)?;
        let (v_start, tv_r) = (v_plan.seq_offset(rank), v_plan.seq_count(rank));
        let (a_start, ta_r) = (a_plan.seq_offset(rank), a_plan.seq_count(rank));
        let v_end = v_start + tv_r;
        let a_end = a_start + ta_r;
        let v_mod_runs = build_sharded_mod_runs(
            v_start,
            tv_r,
            tv,
            mod_frames,
            Some(&mask.video_frame_mask),
        );
        let mod_audio_frames = if uniform_audio { 1 } else { ta_r };

        let text_v = ctx.from_host_f32_as_bf16(text_video_f32, [text_tokens, vd])?;
        let text_a = ctx.from_host_f32_as_bf16(text_audio_f32, [text_tokens, ad])?;
        let f0_len = grid.tokens_per_frame();
        let f0_local = if v_start < f0_len {
            let hi = v_end.min(f0_len);
            Some((0usize, hi - v_start))
        } else {
            None
        };
        let ones_f0 = if mask.mark_first_frame_keyframe
            && cfg.use_keyframes_abs_pos_embedding
            && let Some((_, len)) = f0_local
        {
            Some(ctx.from_host_f32_as_bf16(&vec![1.0_f32; len * vd], [len, vd])?)
        } else {
            None
        };

        let (v_cos, v_sin) = build_video_rope_tables_range(
            &cfg,
            grid.latent_frames,
            grid.latent_height,
            grid.latent_width,
            grid.fps,
            v_start..v_end,
        );
        let v_rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&v_cos, [tv_r, v_heads, v_hd / 2])?,
            ctx.from_host_f32(&v_sin, [tv_r, v_heads, v_hd / 2])?,
            v_hd,
            RopeLayout::SplitHalf,
        )?;
        let (a_cos, a_sin) = build_audio_rope_tables(&cfg, ta);
        let a_r_stride = a_heads * (a_hd / 2);
        let a_rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&a_cos[a_start * a_r_stride..a_end * a_r_stride], [ta_r, a_heads, a_hd / 2])?,
            ctx.from_host_f32(&a_sin[a_start * a_r_stride..a_end * a_r_stride], [ta_r, a_heads, a_hd / 2])?,
            a_hd,
            RopeLayout::SplitHalf,
        )?;
        let (cav_cos, cav_sin) = build_cross_attn_video_rope_tables_range(
            &cfg,
            grid.latent_frames,
            grid.latent_height,
            grid.latent_width,
            grid.fps,
            v_start..v_end,
        );
        let ca_v_rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&cav_cos, [tv_r, a_heads, a_hd / 2])?,
            ctx.from_host_f32(&cav_sin, [tv_r, a_heads, a_hd / 2])?,
            a_hd,
            RopeLayout::SplitHalf,
        )?;
        let (caa_cos, caa_sin) = build_cross_attn_audio_rope_tables(&cfg, ta);
        let ca_a_rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&caa_cos[a_start * a_r_stride..a_end * a_r_stride], [ta_r, a_heads, a_hd / 2])?,
            ctx.from_host_f32(&caa_sin[a_start * a_r_stride..a_end * a_r_stride], [ta_r, a_heads, a_hd / 2])?,
            a_hd,
            RopeLayout::SplitHalf,
        )?;

        let mut video_hidden = ctx.alloc_persistent([tv_r, vd], DType::Bf16)?;
        let mut audio_hidden = ctx.alloc_persistent([ta_r, ad], DType::Bf16)?;
        let mut temb_emb_v = ctx.alloc_persistent([mod_frames, vd], DType::Bf16)?;
        let mut temb_v =
            ctx.alloc_persistent([mod_frames, cfg.video_mod_params() as usize * vd], DType::Bf16)?;
        let mut temb_emb_a = ctx.alloc_persistent([mod_audio_frames, ad], DType::Bf16)?;
        let mut temb_a = ctx.alloc_persistent(
            [mod_audio_frames, cfg.audio_mod_params() as usize * ad],
            DType::Bf16,
        )?;
        let mut temb_prompt_v = if self.weights.pinned.prompt_adaln.is_some() {
            Some(ctx.alloc_persistent([1, 2 * vd], DType::Bf16)?)
        } else {
            None
        };
        let mut temb_prompt_a = if self.weights.pinned.audio_prompt_adaln.is_some() {
            Some(ctx.alloc_persistent([1, 2 * ad], DType::Bf16)?)
        } else {
            None
        };
        let temb_ca_v = ctx.alloc_persistent([1, 5 * vd], DType::Bf16)?;
        let temb_ca_a = ctx.alloc_persistent([1, 5 * ad], DType::Bf16)?;

        let use_step_graph = self.use_graphs && !is_dist;
        let mut step_graph = StepGraph::new(use_step_graph);
        let _plan_guard = self.engine.denoise_plan_guard();
        let active_yield_gate = cb.yield_gate().or_else(|| self.yield_gate.clone());
        let _yield_loop_guard = active_yield_gate.as_ref().map(|g| g.enter_loop());
        let cancel_token = cb.cancel_token();
        let gh = geometry_hash(&[tv_r, ta_r, world_size, text_tokens, mod_frames, mod_audio_frames, vd, ad]);
        let num_steps = sigmas.len().saturating_sub(1);
        let mut per_step_ms = Vec::with_capacity(num_steps);
        let gate_factor = cfg.cross_attn_gate_scale_factor() as f32;

        let v_ch_mask = mask.video_channel_mask(v_c);
        let a_ch_mask = mask.audio_channel_mask(a_c);
        let mut init_v = initial_video_f32.to_vec();
        let mut init_a = initial_audio_f32.to_vec();
        TemporalRegionMask::apply_hard_lock_f32(&mut init_v, clean_video_f32, &v_ch_mask)?;
        TemporalRegionMask::apply_hard_lock_f32(&mut init_a, clean_audio_f32, &a_ch_mask)?;
        let mut state_v_dev = MaskedEulerStateDev::from_host_sharded(
            &ctx,
            &init_v[v_start * v_c..v_end * v_c],
            &clean_video_f32[v_start * v_c..v_end * v_c],
            &v_ch_mask[v_start * v_c..v_end * v_c],
            [tv_r, v_c],
            v_start * v_c,
            tv * v_c,
        )?;
        let mut state_a_dev = MaskedEulerStateDev::from_host_sharded(
            &ctx,
            &init_a[a_start * a_c..a_end * a_c],
            &clean_audio_f32[a_start * a_c..a_end * a_c],
            &a_ch_mask[a_start * a_c..a_end * a_c],
            [ta_r, a_c],
            a_start * a_c,
            ta * a_c,
        )?;

        for (step_idx, win) in sigmas.windows(2).enumerate() {
            ctx.check_cancelled()?;
            let step_t0 = Instant::now();
            ctx.begin_step();

            let (sigma_now, sigma_next) = (win[0], win[1]);
            let plan = mask.modulation_plan(&cfg, sigma_now);

            // 1. Prefix: input projections + optional frame-0 keyframe pos emb + timestep MLPs.
            {
                #[cfg(feature = "cuda")]
                let _pin = self.weights.pinned.acquire_pin(&ctx)?;

                ctx.scope(|s| {
                    let video_lat_bf16 = to_dtype(s, &state_v_dev.sample, DType::Bf16)?;
                    let audio_lat_bf16 = to_dtype(s, &state_a_dev.sample, DType::Bf16)?;

                    self.weights
                        .pinned
                        .proj_in
                        .forward_into(s, &video_lat_bf16, &mut video_hidden)?;
                    if plan.mark_first_frame_keyframe
                        && let (Some(kf), Some(ones0), Some((off, len))) = (
                            &self.weights.pinned.keyframes_abs_pos_embedding,
                            &ones_f0,
                            f0_local,
                        )
                    {
                        let mut f0 = video_hidden.narrow(0, off, len)?;
                        gate_residual_in_place(s, &mut f0, ones0, Some(kf.as_tensor()))?;
                    }
                    self.weights
                        .pinned
                        .audio_proj_in
                        .forward_into(s, &audio_lat_bf16, &mut audio_hidden)?;

                    let t_v = s.from_host_bf16(
                        &ltx25_timesteps_sinusoidal_bf16(&plan.frame_timesteps, td),
                        [mod_frames, td],
                    )?;
                    self.weights.pinned.time_embed.forward_into(
                        s,
                        &t_v,
                        Some(&mut temb_emb_v),
                        &mut temb_v,
                    )?;

                    let audio_ts = if uniform_audio {
                        vec![plan.audio_sigma]
                    } else {
                        let full = mask.audio_token_timesteps(&cfg, sigma_now);
                        full[a_start..a_end].to_vec()
                    };
                    let t_a_rows = s.from_host_bf16(
                        &ltx25_timesteps_sinusoidal_bf16(&audio_ts, td),
                        [mod_audio_frames, td],
                    )?;
                    self.weights.pinned.audio_time_embed.forward_into(
                        s,
                        &t_a_rows,
                        Some(&mut temb_emb_a),
                        &mut temb_a,
                    )?;

                    let t_v_scalar = s.from_host_bf16(
                        &ltx25_timesteps_sinusoidal_bf16(&[plan.video_sigma], td),
                        [1, td],
                    )?;
                    let t_a_scalar = s.from_host_bf16(
                        &ltx25_timesteps_sinusoidal_bf16(&[plan.audio_sigma], td),
                        [1, td],
                    )?;
                    if let (Some(pa), Some(buf)) =
                        (&self.weights.pinned.prompt_adaln, &mut temb_prompt_v)
                    {
                        pa.forward_into(s, &t_v_scalar, None, buf)?;
                    }
                    if let (Some(pa), Some(buf)) =
                        (&self.weights.pinned.audio_prompt_adaln, &mut temb_prompt_a)
                    {
                        pa.forward_into(s, &t_a_scalar, None, buf)?;
                    }

                    let mut ca_v_ss = temb_ca_v.narrow(1, 0, 4 * vd)?;
                    let mut ca_v_gt = temb_ca_v.narrow(1, 4 * vd, vd)?;
                    let t_ca_v_gt = s.from_host_bf16(
                        &ltx25_timesteps_sinusoidal_bf16(&[plan.audio_sigma * gate_factor], td),
                        [1, td],
                    )?;
                    self.weights
                        .pinned
                        .av_ca_video_ss
                        .forward_into(s, &t_a_scalar, None, &mut ca_v_ss)?;
                    self.weights
                        .pinned
                        .av_ca_video_gate
                        .forward_into(s, &t_ca_v_gt, None, &mut ca_v_gt)?;

                    let mut ca_a_ss = temb_ca_a.narrow(1, 0, 4 * ad)?;
                    let mut ca_a_gt = temb_ca_a.narrow(1, 4 * ad, ad)?;
                    let t_ca_a_gt = s.from_host_bf16(
                        &ltx25_timesteps_sinusoidal_bf16(&[plan.video_sigma * gate_factor], td),
                        [1, td],
                    )?;
                    self.weights
                        .pinned
                        .av_ca_audio_ss
                        .forward_into(s, &t_v_scalar, None, &mut ca_a_ss)?;
                    self.weights
                        .pinned
                        .av_ca_audio_gate
                        .forward_into(s, &t_ca_a_gt, None, &mut ca_a_gt)
                })?;
            }

            // 2. Execute all dual-stream Audio+Video blocks via StreamedBlocks + StepGraph.
            let step_inp = StepInputs {
                temb_v: &temb_v,
                temb_a: &temb_a,
                temb_prompt_v: temb_prompt_v.as_ref(),
                temb_prompt_a: temb_prompt_a.as_ref(),
                temb_ca_v: &temb_ca_v,
                temb_ca_a: &temb_ca_a,
                text_v: &text_v,
                text_a: &text_a,
                v_rope: &v_rope,
                a_rope: &a_rope,
                ca_v_rope: &ca_v_rope,
                ca_a_rope: &ca_a_rope,
                video_self_attn_bias: None,
                mod_frames,
                mod_audio_frames,
                global_video_seq: tv,
                global_audio_seq: ta,
                video_mod_runs: &v_mod_runs,
            };
            self.weights.blocks.for_each_with_geometry(
                &mut ctx,
                gh,
                Some(&mut step_graph),
                |c, idx, blk| {
                    blk.forward(
                        c,
                        idx,
                        step_idx,
                        num_steps,
                        &mut video_hidden,
                        &mut audio_hidden,
                        &step_inp,
                    )
                },
            )?;

            // 3. Final output heads -> strict-FP32 device-resident ancestral Euler step.
            let anc_seed = seed.wrapping_add(LTX25_ANCESTRAL_SEED_OFFSET);
            let global_step = (step_offset + step_idx) as u64;
            {
                #[cfg(feature = "cuda")]
                let _pin = self.weights.pinned.acquire_pin(&ctx)?;
                ctx.scope(|s| {
                    let mf_v = self
                        .weights
                        .pinned
                        .scale_shift_table
                        .add_to_temb(s, Some(&temb_emb_v), mod_frames)?;
                    let v_sh = mf_v.narrow(0, 0, 1)?.squeeze(0)?;
                    let v_sc = mf_v.narrow(0, 1, 1)?.squeeze(0)?;
                    let v_norm = ln_adaln_runs(
                        s,
                        &LayerNorm::no_affine(vd, cfg.norm_eps),
                        &video_hidden,
                        &v_sh,
                        &v_sc,
                        &v_mod_runs,
                    )?;
                    let v_pred = self.weights.pinned.proj_out.forward(s, &v_norm)?;
                    state_v_dev.step(
                        s,
                        &v_pred,
                        sigma_now,
                        sigma_next,
                        eta,
                        Ltx25NoiseDraw::new(anc_seed, global_step, LTX25_VIDEO_NOISE_STREAM),
                    )?;

                    let mf_a = self.weights.pinned.audio_scale_shift_table.add_to_temb(
                        s,
                        Some(&temb_emb_a),
                        mod_audio_frames,
                    )?;
                    let a_sh = mf_a.narrow(0, 0, 1)?.squeeze(0)?;
                    let a_sc = mf_a.narrow(0, 1, 1)?.squeeze(0)?;
                    let a_norm = LayerNorm::no_affine(ad, cfg.norm_eps)
                        .forward_adaln(s, &audio_hidden, &a_sh, &a_sc)?;
                    let a_pred = self.weights.pinned.audio_proj_out.forward(s, &a_norm)?;
                    state_a_dev.step(
                        s,
                        &a_pred,
                        sigma_now,
                        sigma_next,
                        eta,
                        Ltx25NoiseDraw::new(anc_seed, global_step, LTX25_AUDIO_NOISE_STREAM),
                    )
                })?;
            }

            if ctx.scratch().cursor() != 0 {
                return Err(Ltx25Error::Dit(strassen::Error::Schedule(format!(
                    "LTX-2.5 scratch arena leaked {} bytes at end of masked step {step_idx}",
                    ctx.scratch().cursor()
                ))));
            }
            per_step_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
            report_step_progress(cb, step_offset, step_idx, num_steps, sigma_now);
            if let Some(ref gate) = active_yield_gate
                && step_idx + 1 < num_steps
            {
                let allow_plan_activate = !use_step_graph || step_idx >= 1;
                let engine = Arc::clone(&self.engine);
                let loras = Arc::clone(ctx.loras());
                gate.maybe_yield_at_step_boundary_with(
                    step_idx,
                    Some(&cancel_token),
                    &mut self.weights.blocks,
                    |blocks| {
                        engine.sync_compute()?;
                        blocks.deactivate_plan();
                        Ok(engine.reclaim_own_vmm_weights() as u64)
                    },
                    |blocks| blocks.resume_plan(&loras, allow_plan_activate),
                )?;
            }
        }
        drop(_yield_loop_guard);

        let (state_v, state_a) = if is_dist {
            let v_f32 = ctx.scope(|s| {
                match s.gather_sequence_ragged(&state_v_dev.sample, v_plan.seq_counts(), 0)? {
                    Some(full) => s.to_host_f32(&full),
                    None => Ok(Vec::new()),
                }
            })?;
            let a_f32 = ctx.scope(|s| {
                match s.gather_sequence_ragged(&state_a_dev.sample, a_plan.seq_counts(), 0)? {
                    Some(full) => s.to_host_f32(&full),
                    None => Ok(Vec::new()),
                }
            })?;
            self.engine.sync_compute()?;
            (v_f32, a_f32)
        } else {
            (
                ctx.to_host_f32(&state_v_dev.sample)?,
                ctx.to_host_f32(&state_a_dev.sample)?,
            )
        };
        Ok((state_v, state_a, per_step_ms, ctx.telemetry()))
    }

    /// Execute full conditioned Audio+Video denoising supporting:
    /// - Arbitrary appended keyframes (`VideoConditionByKeyframeIndex` — `last_frame` & multi-keyframe),
    /// - Generated keyframe slots (`VideoGeneratedKeyframeSlots` — DFR Stage 1 & 2, marked with
    ///   `keyframes_abs_pos_embedding` and extracted after denoising),
    /// - IC-LoRA & DFR reference video tokens (`VideoConditionByReferenceLatent` with spatial/temporal
    ///   RoPE scaling and optional log-space self-attention bias),
    /// - Frozen audio conditioning (`A2Vid` and DFR epilogue where `audio_sigma = 0.0`),
    /// - Optional overlapping spatial transformer tiling (`Ltx25SpatialTilingPlan`, matching upstream
    ///   `TiledDiffusionModel` for 4K UHD DFR epilogue & tiled IC-LoRA),
    /// - Hot-swappable runtime `LoraSet` via [`Self::set_loras`].
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_conditioned(
        &mut self,
        video_state: &Ltx25ExtendedVideoState,
        audio_token_mask: &[f32],
        clean_audio_f32: &[f32],
        initial_audio_f32: &[f32],
        text_video_f32: &[f32],
        text_audio_f32: &[f32],
        text_tokens: usize,
        sigmas: &[f64],
        eta: f64,
        seed: u64,
        step_offset: usize,
        ancestral_seed_offset: u64,
        spatial_tiling: Option<&Ltx25SpatialTilingPlan>,
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        cb: &mut dyn RunCallbacks,
    ) -> Result<ConditionedDenoiseOutput> {
        if let Some(plan) = spatial_tiling {
            return self.denoise_conditioned_tiled(
                video_state,
                audio_token_mask,
                clean_audio_f32,
                initial_audio_f32,
                text_video_f32,
                text_audio_f32,
                text_tokens,
                sigmas,
                eta,
                seed,
                step_offset,
                ancestral_seed_offset,
                plan,
                quant_policy,
                attn_policy,
                cb,
            );
        }
        // Respect the `video_self_attn_bias` guard: only engage multi-rank Ulysses broadcast when
        // custom video self-attention bias is absent!
        if video_state.build_self_attention_bias().is_none()
            && let Some(pg) = self.dist.as_ref().filter(|pg| pg.is_distributed() && pg.rank() == 0)
        {
            let pkt = encode_ltx25_conditioned_packet(
                self.stage_lora_mode, video_state, audio_token_mask, clean_audio_f32,
                initial_audio_f32, text_video_f32, text_audio_f32, text_tokens,
                sigmas, eta, seed, step_offset, ancestral_seed_offset,
            )?;
            let _ = pg.broadcast_host_bytes(&self.engine, Some(&pkt), 0)?;
        }
        self.denoise_conditioned_rank(
            video_state,
            audio_token_mask,
            clean_audio_f32,
            initial_audio_f32,
            text_video_f32,
            text_audio_f32,
            text_tokens,
            sigmas,
            eta,
            seed,
            step_offset,
            ancestral_seed_offset,
            quant_policy,
            attn_policy,
            cb,
        )
    }

    /// Single-rank execution entry for [`Self::denoise_conditioned`] (invoked directly on each
    /// rank inside an [`Ltx25MultiRankDriver`] after attaching its per-rank [`ProcessGroup`]).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_conditioned_rank(
        &mut self,
        video_state: &Ltx25ExtendedVideoState,
        audio_token_mask: &[f32],
        clean_audio_f32: &[f32],
        initial_audio_f32: &[f32],
        text_video_f32: &[f32],
        text_audio_f32: &[f32],
        text_tokens: usize,
        sigmas: &[f64],
        eta: f64,
        seed: u64,
        step_offset: usize,
        ancestral_seed_offset: u64,
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        cb: &mut dyn RunCallbacks,
    ) -> Result<ConditionedDenoiseOutput> {

        let cfg = self.weights.config.clone();
        let grid = video_state.grid;
        let (vd, ad, td) = (
            cfg.video_dim() as usize,
            cfg.audio_dim() as usize,
            cfg.timestep_embed_dim as usize,
        );
        let (v_c, a_c) = (cfg.in_channels as usize, cfg.audio_in_channels as usize);
        let (v_heads, v_hd) = (
            cfg.num_attention_heads as usize,
            cfg.attention_head_dim as usize,
        );
        let (a_heads, a_hd) = (
            cfg.audio_num_attention_heads as usize,
            cfg.audio_attention_head_dim as usize,
        );
        let (tv, ta) = (video_state.total_tokens, grid.audio_tokens());

        if audio_token_mask.len() != ta {
            return Err(Ltx25Error::Grid(format!(
                "denoise_conditioned audio_token_mask len {} != audio_tokens {ta}",
                audio_token_mask.len()
            )));
        }
        if clean_audio_f32.len() != ta * a_c || initial_audio_f32.len() != ta * a_c {
            return Err(Ltx25Error::Grid(format!(
                "denoise_conditioned audio buffer len mismatch (expected {}, got clean={} init={})",
                ta * a_c,
                clean_audio_f32.len(),
                initial_audio_f32.len()
            )));
        }

        let mod_frames = video_state.mod_block_masks.len().max(1);
        let uniform_audio = audio_token_mask
            .first()
            .is_some_and(|&a0| audio_token_mask.iter().all(|&m| (m - a0).abs() <= 1e-6));
        let audio_max_mask = audio_token_mask.iter().copied().fold(0.0_f32, f32::max);
        let video_max_mask = video_state.video_max_mask();

        let self_attn_bias_raw = video_state.build_self_attention_bias();
        let mut ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.scratch_bytes)?
            .with_quant_policy(quant_policy)
            .with_attn_policy(attn_policy)
            .with_loras(Arc::clone(&self.loras))
            .with_cancel(cb.cancel_token());
        // Respect the `video_self_attn_bias` guard: when custom attention bias disables Ulysses
        // on `attn1`, execute unsharded locally instead of mixing sharded & unsharded streams.
        if self_attn_bias_raw.is_none()
            && let Some(ref pg) = self.dist
        {
            ctx = ctx.with_dist(Arc::clone(pg));
        }

        let world_size = ctx.world_size();
        let rank = ctx.rank();
        let is_dist = world_size > 1;
        let v_plan = UlyssesPlan::new(world_size, tv, v_heads, v_hd)?;
        let a_plan = UlyssesPlan::new(world_size, ta, a_heads, a_hd)?;
        let (v_start, tv_r) = (v_plan.seq_offset(rank), v_plan.seq_count(rank));
        let (a_start, ta_r) = (a_plan.seq_offset(rank), a_plan.seq_count(rank));
        let v_end = v_start + tv_r;
        let a_end = a_start + ta_r;
        let v_mod_runs = build_sharded_mod_runs(
            v_start,
            tv_r,
            tv,
            mod_frames,
            Some(&video_state.mod_block_masks),
        );
        let mod_audio_frames = if uniform_audio { 1 } else { ta_r };

        let text_v = ctx.from_host_f32_as_bf16(text_video_f32, [text_tokens, vd])?;
        let text_a = ctx.from_host_f32_as_bf16(text_audio_f32, [text_tokens, ad])?;
        let local_kf_ranges: Vec<(usize, usize)> = video_state
            .keyframe_marked_ranges
            .iter()
            .filter_map(|&(start, len)| {
                let lo = start.max(v_start);
                let hi = (start + len).min(v_end);
                (lo < hi).then_some((lo - v_start, hi - lo))
            })
            .collect();
        let max_kf_len = local_kf_ranges.iter().map(|&(_, len)| len).max().unwrap_or(0);
        let ones_kf = if max_kf_len > 0 && cfg.use_keyframes_abs_pos_embedding {
            Some(ctx.from_host_f32_as_bf16(&vec![1.0_f32; max_kf_len * vd], [max_kf_len, vd])?)
        } else {
            None
        };

        let (v_cos, v_sin) =
            build_video_rope_tables_from_coords(&cfg, &video_state.coords[v_start..v_end]);
        let v_rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&v_cos, [tv_r, v_heads, v_hd / 2])?,
            ctx.from_host_f32(&v_sin, [tv_r, v_heads, v_hd / 2])?,
            v_hd,
            RopeLayout::SplitHalf,
        )?;
        let (a_cos, a_sin) = build_audio_rope_tables(&cfg, ta);
        let a_r_stride = a_heads * (a_hd / 2);
        let a_rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&a_cos[a_start * a_r_stride..a_end * a_r_stride], [ta_r, a_heads, a_hd / 2])?,
            ctx.from_host_f32(&a_sin[a_start * a_r_stride..a_end * a_r_stride], [ta_r, a_heads, a_hd / 2])?,
            a_hd,
            RopeLayout::SplitHalf,
        )?;
        let (cav_cos, cav_sin) =
            build_cross_attn_video_rope_tables_from_coords(&cfg, &video_state.coords[v_start..v_end]);
        let ca_v_rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&cav_cos, [tv_r, a_heads, a_hd / 2])?,
            ctx.from_host_f32(&cav_sin, [tv_r, a_heads, a_hd / 2])?,
            a_hd,
            RopeLayout::SplitHalf,
        )?;
        let (caa_cos, caa_sin) = build_cross_attn_audio_rope_tables(&cfg, ta);
        let ca_a_rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&caa_cos[a_start * a_r_stride..a_end * a_r_stride], [ta_r, a_heads, a_hd / 2])?,
            ctx.from_host_f32(&caa_sin[a_start * a_r_stride..a_end * a_r_stride], [ta_r, a_heads, a_hd / 2])?,
            a_hd,
            RopeLayout::SplitHalf,
        )?;
        let self_attn_bias = match self_attn_bias_raw {
            Some(bias) => Some(ctx.from_host_f32(&bias, [tv, tv])?),
            None => None,
        };

        let mut video_hidden = ctx.alloc_persistent([tv_r, vd], DType::Bf16)?;
        let mut audio_hidden = ctx.alloc_persistent([ta_r, ad], DType::Bf16)?;
        let mut temb_emb_v = ctx.alloc_persistent([mod_frames, vd], DType::Bf16)?;
        let mut temb_v =
            ctx.alloc_persistent([mod_frames, cfg.video_mod_params() as usize * vd], DType::Bf16)?;
        let mut temb_emb_a = ctx.alloc_persistent([mod_audio_frames, ad], DType::Bf16)?;
        let mut temb_a = ctx.alloc_persistent(
            [mod_audio_frames, cfg.audio_mod_params() as usize * ad],
            DType::Bf16,
        )?;
        let mut temb_prompt_v = if self.weights.pinned.prompt_adaln.is_some() {
            Some(ctx.alloc_persistent([1, 2 * vd], DType::Bf16)?)
        } else {
            None
        };
        let mut temb_prompt_a = if self.weights.pinned.audio_prompt_adaln.is_some() {
            Some(ctx.alloc_persistent([1, 2 * ad], DType::Bf16)?)
        } else {
            None
        };
        let temb_ca_v = ctx.alloc_persistent([1, 5 * vd], DType::Bf16)?;
        let temb_ca_a = ctx.alloc_persistent([1, 5 * ad], DType::Bf16)?;

        let use_step_graph = self.use_graphs && self_attn_bias.is_none() && !is_dist;
        let mut step_graph = StepGraph::new(use_step_graph);
        let _plan_guard = self.engine.denoise_plan_guard();
        let active_yield_gate = cb.yield_gate().or_else(|| self.yield_gate.clone());
        let _yield_loop_guard = active_yield_gate.as_ref().map(|g| g.enter_loop());
        let cancel_token = cb.cancel_token();
        let gh = geometry_hash(&[
            tv_r,
            ta_r,
            world_size,
            text_tokens,
            mod_frames,
            mod_audio_frames,
            vd,
            ad,
            usize::from(self_attn_bias.is_some()),
        ]);
        let num_steps = sigmas.len().saturating_sub(1);
        let mut per_step_ms = Vec::with_capacity(num_steps);
        let gate_factor = cfg.cross_attn_gate_scale_factor() as f32;

        let v_ch_mask = video_state.channel_mask(v_c);
        let mut a_ch_mask = Vec::with_capacity(ta * a_c);
        for &m in audio_token_mask {
            a_ch_mask.extend(std::iter::repeat_n(m, a_c));
        }
        let mut init_v = video_state.initial_video_f32.clone();
        let mut init_a = initial_audio_f32.to_vec();
        TemporalRegionMask::apply_hard_lock_f32(&mut init_v, &video_state.clean_video_f32, &v_ch_mask)?;
        TemporalRegionMask::apply_hard_lock_f32(&mut init_a, clean_audio_f32, &a_ch_mask)?;
        let mut state_v_dev = MaskedEulerStateDev::from_host_sharded(
            &ctx,
            &init_v[v_start * v_c..v_end * v_c],
            &video_state.clean_video_f32[v_start * v_c..v_end * v_c],
            &v_ch_mask[v_start * v_c..v_end * v_c],
            [tv_r, v_c],
            v_start * v_c,
            tv * v_c,
        )?;
        let mut state_a_dev = MaskedEulerStateDev::from_host_sharded(
            &ctx,
            &init_a[a_start * a_c..a_end * a_c],
            &clean_audio_f32[a_start * a_c..a_end * a_c],
            &a_ch_mask[a_start * a_c..a_end * a_c],
            [ta_r, a_c],
            a_start * a_c,
            ta * a_c,
        )?;

        for (step_idx, win) in sigmas.windows(2).enumerate() {
            ctx.check_cancelled()?;
            let step_t0 = Instant::now();
            ctx.begin_step();

            let (sigma_now, sigma_next) = (win[0], win[1]);
            let t_scale = (sigma_now * cfg.timestep_scale_multiplier) as f32;
            let video_sigma = t_scale * video_max_mask;
            let audio_sigma = t_scale * audio_max_mask;
            let v_block_ts: Vec<f32> = video_state
                .mod_block_masks
                .iter()
                .map(|&m| t_scale * m)
                .collect();

            {
                #[cfg(feature = "cuda")]
                let _pin = self.weights.pinned.acquire_pin(&ctx)?;

                ctx.scope(|s| {
                    let video_lat_bf16 = to_dtype(s, &state_v_dev.sample, DType::Bf16)?;
                    let audio_lat_bf16 = to_dtype(s, &state_a_dev.sample, DType::Bf16)?;

                    self.weights
                        .pinned
                        .proj_in
                        .forward_into(s, &video_lat_bf16, &mut video_hidden)?;
                    if let (Some(kf), Some(ones_buf)) =
                        (&self.weights.pinned.keyframes_abs_pos_embedding, &ones_kf)
                    {
                        for &(start, len) in &local_kf_ranges {
                            let mut span = video_hidden.narrow(0, start, len)?;
                            let ones = ones_buf.narrow(0, 0, len)?;
                            gate_residual_in_place(s, &mut span, &ones, Some(kf.as_tensor()))?;
                        }
                    }
                    self.weights
                        .pinned
                        .audio_proj_in
                        .forward_into(s, &audio_lat_bf16, &mut audio_hidden)?;

                    let t_v = s.from_host_bf16(
                        &ltx25_timesteps_sinusoidal_bf16(&v_block_ts, td),
                        [mod_frames, td],
                    )?;
                    self.weights.pinned.time_embed.forward_into(
                        s,
                        &t_v,
                        Some(&mut temb_emb_v),
                        &mut temb_v,
                    )?;

                    let audio_ts = if uniform_audio {
                        vec![audio_sigma]
                    } else {
                        audio_token_mask[a_start..a_end]
                            .iter()
                            .map(|&m| t_scale * m)
                            .collect()
                    };
                    let t_a_rows = s.from_host_bf16(
                        &ltx25_timesteps_sinusoidal_bf16(&audio_ts, td),
                        [mod_audio_frames, td],
                    )?;
                    self.weights.pinned.audio_time_embed.forward_into(
                        s,
                        &t_a_rows,
                        Some(&mut temb_emb_a),
                        &mut temb_a,
                    )?;

                    let t_v_scalar = s.from_host_bf16(
                        &ltx25_timesteps_sinusoidal_bf16(&[video_sigma], td),
                        [1, td],
                    )?;
                    let t_a_scalar = s.from_host_bf16(
                        &ltx25_timesteps_sinusoidal_bf16(&[audio_sigma], td),
                        [1, td],
                    )?;
                    if let (Some(pa), Some(buf)) =
                        (&self.weights.pinned.prompt_adaln, &mut temb_prompt_v)
                    {
                        pa.forward_into(s, &t_v_scalar, None, buf)?;
                    }
                    if let (Some(pa), Some(buf)) =
                        (&self.weights.pinned.audio_prompt_adaln, &mut temb_prompt_a)
                    {
                        pa.forward_into(s, &t_a_scalar, None, buf)?;
                    }

                    let mut ca_v_ss = temb_ca_v.narrow(1, 0, 4 * vd)?;
                    let mut ca_v_gt = temb_ca_v.narrow(1, 4 * vd, vd)?;
                    let t_ca_v_gt = s.from_host_bf16(
                        &ltx25_timesteps_sinusoidal_bf16(&[audio_sigma * gate_factor], td),
                        [1, td],
                    )?;
                    self.weights
                        .pinned
                        .av_ca_video_ss
                        .forward_into(s, &t_a_scalar, None, &mut ca_v_ss)?;
                    self.weights
                        .pinned
                        .av_ca_video_gate
                        .forward_into(s, &t_ca_v_gt, None, &mut ca_v_gt)?;

                    let mut ca_a_ss = temb_ca_a.narrow(1, 0, 4 * ad)?;
                    let mut ca_a_gt = temb_ca_a.narrow(1, 4 * ad, ad)?;
                    let t_ca_a_gt = s.from_host_bf16(
                        &ltx25_timesteps_sinusoidal_bf16(&[video_sigma * gate_factor], td),
                        [1, td],
                    )?;
                    self.weights
                        .pinned
                        .av_ca_audio_ss
                        .forward_into(s, &t_v_scalar, None, &mut ca_a_ss)?;
                    self.weights
                        .pinned
                        .av_ca_audio_gate
                        .forward_into(s, &t_ca_a_gt, None, &mut ca_a_gt)
                })?;
            }

            let step_inp = StepInputs {
                temb_v: &temb_v,
                temb_a: &temb_a,
                temb_prompt_v: temb_prompt_v.as_ref(),
                temb_prompt_a: temb_prompt_a.as_ref(),
                temb_ca_v: &temb_ca_v,
                temb_ca_a: &temb_ca_a,
                text_v: &text_v,
                text_a: &text_a,
                v_rope: &v_rope,
                a_rope: &a_rope,
                ca_v_rope: &ca_v_rope,
                ca_a_rope: &ca_a_rope,
                video_self_attn_bias: self_attn_bias.as_ref(),
                mod_frames,
                mod_audio_frames,
                global_video_seq: tv,
                global_audio_seq: ta,
                video_mod_runs: &v_mod_runs,
            };
            self.weights.blocks.for_each_with_geometry(
                &mut ctx,
                gh,
                Some(&mut step_graph),
                |c, idx, blk| {
                    blk.forward(
                        c,
                        idx,
                        step_idx,
                        num_steps,
                        &mut video_hidden,
                        &mut audio_hidden,
                        &step_inp,
                    )
                },
            )?;

            let anc_seed = seed.wrapping_add(ancestral_seed_offset);
            let global_step = (step_offset + step_idx) as u64;
            {
                #[cfg(feature = "cuda")]
                let _pin = self.weights.pinned.acquire_pin(&ctx)?;
                ctx.scope(|s| {
                    let mf_v = self
                        .weights
                        .pinned
                        .scale_shift_table
                        .add_to_temb(s, Some(&temb_emb_v), mod_frames)?;
                    let v_sh = mf_v.narrow(0, 0, 1)?.squeeze(0)?;
                    let v_sc = mf_v.narrow(0, 1, 1)?.squeeze(0)?;
                    let v_norm = ln_adaln_runs(
                        s,
                        &LayerNorm::no_affine(vd, cfg.norm_eps),
                        &video_hidden,
                        &v_sh,
                        &v_sc,
                        &v_mod_runs,
                    )?;
                    let v_pred = self.weights.pinned.proj_out.forward(s, &v_norm)?;
                    state_v_dev.step(
                        s,
                        &v_pred,
                        sigma_now,
                        sigma_next,
                        eta,
                        Ltx25NoiseDraw::new(anc_seed, global_step, LTX25_VIDEO_NOISE_STREAM),
                    )?;

                    let mf_a = self.weights.pinned.audio_scale_shift_table.add_to_temb(
                        s,
                        Some(&temb_emb_a),
                        mod_audio_frames,
                    )?;
                    let a_sh = mf_a.narrow(0, 0, 1)?.squeeze(0)?;
                    let a_sc = mf_a.narrow(0, 1, 1)?.squeeze(0)?;
                    let a_norm = LayerNorm::no_affine(ad, cfg.norm_eps)
                        .forward_adaln(s, &audio_hidden, &a_sh, &a_sc)?;
                    let a_pred = self.weights.pinned.audio_proj_out.forward(s, &a_norm)?;
                    state_a_dev.step(
                        s,
                        &a_pred,
                        sigma_now,
                        sigma_next,
                        eta,
                        Ltx25NoiseDraw::new(anc_seed, global_step, LTX25_AUDIO_NOISE_STREAM),
                    )
                })?;
            }

            if ctx.scratch().cursor() != 0 {
                return Err(Ltx25Error::Dit(strassen::Error::Schedule(format!(
                    "LTX-2.5 scratch arena leaked {} bytes at end of conditioned step {step_idx}",
                    ctx.scratch().cursor()
                ))));
            }
            per_step_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
            report_step_progress(cb, step_offset, step_idx, num_steps, sigma_now);
            if let Some(ref gate) = active_yield_gate
                && step_idx + 1 < num_steps
            {
                let allow_plan_activate = !use_step_graph || step_idx >= 1;
                let engine = Arc::clone(&self.engine);
                let loras = Arc::clone(ctx.loras());
                gate.maybe_yield_at_step_boundary_with(
                    step_idx,
                    Some(&cancel_token),
                    &mut self.weights.blocks,
                    |blocks| {
                        engine.sync_compute()?;
                        blocks.deactivate_plan();
                        Ok(engine.reclaim_own_vmm_weights() as u64)
                    },
                    |blocks| blocks.resume_plan(&loras, allow_plan_activate),
                )?;
            }
        }
        drop(_yield_loop_guard);

        let (state_v_all, state_a) = if is_dist {
            let v_f32 = ctx.scope(|s| {
                match s.gather_sequence_ragged(&state_v_dev.sample, v_plan.seq_counts(), 0)? {
                    Some(full) => s.to_host_f32(&full),
                    None => Ok(Vec::new()),
                }
            })?;
            let a_f32 = ctx.scope(|s| {
                match s.gather_sequence_ragged(&state_a_dev.sample, a_plan.seq_counts(), 0)? {
                    Some(full) => s.to_host_f32(&full),
                    None => Ok(Vec::new()),
                }
            })?;
            self.engine.sync_compute()?;
            (v_f32, a_f32)
        } else {
            (
                ctx.to_host_f32(&state_v_dev.sample)?,
                ctx.to_host_f32(&state_a_dev.sample)?,
            )
        };
        if is_dist && rank != 0 {
            return Ok((Vec::new(), Vec::new(), None, per_step_ms, ctx.telemetry()));
        }
        let gen_kf = video_state.extract_generated_keyframes_5d(&state_v_all, v_c)?;
        let target_v = state_v_all[..video_state.target_tokens * v_c].to_vec();
        Ok((target_v, state_a, gen_kf, per_step_ms, ctx.telemetry()))
    }

    /// Spatially-tiled transformer denoising (verbatim upstream `TiledDiffusionModel` +
    /// `VideoModalityTilingHelper` for 4K UHD DFR epilogue & tiled IC-LoRA).
    #[allow(clippy::too_many_arguments)]
    fn denoise_conditioned_tiled(
        &mut self,
        video_state: &Ltx25ExtendedVideoState,
        audio_token_mask: &[f32],
        clean_audio_f32: &[f32],
        initial_audio_f32: &[f32],
        text_video_f32: &[f32],
        text_audio_f32: &[f32],
        text_tokens: usize,
        sigmas: &[f64],
        eta: f64,
        seed: u64,
        step_offset: usize,
        ancestral_seed_offset: u64,
        plan: &Ltx25SpatialTilingPlan,
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        cb: &mut dyn RunCallbacks,
    ) -> Result<ConditionedDenoiseOutput> {
        let cfg = self.weights.config.clone();
        let grid = video_state.grid;
        let (vd, ad, td) = (
            cfg.video_dim() as usize,
            cfg.audio_dim() as usize,
            cfg.timestep_embed_dim as usize,
        );
        let (v_c, a_c) = (cfg.in_channels as usize, cfg.audio_in_channels as usize);
        let (v_heads, v_hd) = (
            cfg.num_attention_heads as usize,
            cfg.attention_head_dim as usize,
        );
        let (a_heads, a_hd) = (
            cfg.audio_num_attention_heads as usize,
            cfg.audio_attention_head_dim as usize,
        );
        let (tv, ta) = (video_state.total_tokens, grid.audio_tokens());

        if audio_token_mask.len() != ta {
            return Err(Ltx25Error::Grid(format!(
                "denoise_conditioned_tiled audio_token_mask len {} != audio_tokens {ta}",
                audio_token_mask.len()
            )));
        }
        if plan.tiles.is_empty() {
            return Err(Ltx25Error::Config(
                "Ltx25SpatialTilingPlan must contain at least one tile".into(),
            ));
        }

        let uniform_audio = audio_token_mask
            .first()
            .is_some_and(|&a0| audio_token_mask.iter().all(|&m| (m - a0).abs() <= 1e-6));
        let mod_audio_frames = if uniform_audio { 1 } else { ta };
        let audio_max_mask = audio_token_mask.iter().copied().fold(0.0_f32, f32::max);
        let video_max_mask = video_state.video_max_mask();
        let full_bias_host = video_state.build_self_attention_bias();

        let v_ch_mask = video_state.channel_mask(v_c);
        let mut a_ch_mask = Vec::with_capacity(ta * a_c);
        for &m in audio_token_mask {
            a_ch_mask.extend(std::iter::repeat_n(m, a_c));
        }
        let mut sample_v = video_state.initial_video_f32.clone();
        let mut sample_a = initial_audio_f32.to_vec();
        TemporalRegionMask::apply_hard_lock_f32(
            &mut sample_v,
            &video_state.clean_video_f32,
            &v_ch_mask,
        )?;
        TemporalRegionMask::apply_hard_lock_f32(&mut sample_a, clean_audio_f32, &a_ch_mask)?;

        // Precompute per-tile keyframe-marked local ranges and compact modulation masks.
        let is_kf_marked = |abs_idx: usize| -> bool {
            video_state
                .keyframe_marked_ranges
                .iter()
                .any(|&(s, l)| abs_idx >= s && abs_idx < s + l)
        };
        type TileMeta = (Vec<(usize, usize)>, Vec<f32>);
        let tile_meta: Vec<TileMeta> = plan
            .tiles
            .iter()
            .map(|tile| {
                let mut ranges = Vec::new();
                let mut cur_start: Option<usize> = None;
                for (j, &abs_idx) in tile.keep_indices.iter().enumerate() {
                    if is_kf_marked(abs_idx) {
                        if cur_start.is_none() {
                            cur_start = Some(j);
                        }
                    } else if let Some(s) = cur_start.take() {
                        ranges.push((s, j - s));
                    }
                }
                if let Some(s) = cur_start {
                    ranges.push((s, tile.keep_indices.len() - s));
                }
                let t_masks: Vec<f32> = tile
                    .keep_indices
                    .iter()
                    .map(|&idx| video_state.token_mask[idx])
                    .collect();
                let (_, block_masks) = compact_token_mask_blocks(&t_masks);
                (ranges, block_masks)
            })
            .collect();

        let mut ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.scratch_bytes)?
            .with_quant_policy(quant_policy)
            .with_attn_policy(attn_policy)
            .with_loras(Arc::clone(&self.loras))
            .with_cancel(cb.cancel_token());

        let text_v = ctx.from_host_f32_as_bf16(text_video_f32, [text_tokens, vd])?;
        let text_a = ctx.from_host_f32_as_bf16(text_audio_f32, [text_tokens, ad])?;
        let (a_cos, a_sin) = build_audio_rope_tables(&cfg, ta);
        let a_rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&a_cos, [ta, a_heads, a_hd / 2])?,
            ctx.from_host_f32(&a_sin, [ta, a_heads, a_hd / 2])?,
            a_hd,
            RopeLayout::SplitHalf,
        )?;
        let (caa_cos, caa_sin) = build_cross_attn_audio_rope_tables(&cfg, ta);
        let ca_a_rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&caa_cos, [ta, a_heads, a_hd / 2])?,
            ctx.from_host_f32(&caa_sin, [ta, a_heads, a_hd / 2])?,
            a_hd,
            RopeLayout::SplitHalf,
        )?;

        let _plan_guard = self.engine.denoise_plan_guard();
        let active_yield_gate = cb.yield_gate().or_else(|| self.yield_gate.clone());
        let _yield_loop_guard = active_yield_gate.as_ref().map(|g| g.enter_loop());
        let cancel_token = cb.cancel_token();
        let num_steps = sigmas.len().saturating_sub(1);
        let mut per_step_ms = Vec::with_capacity(num_steps);
        let gate_factor = cfg.cross_attn_gate_scale_factor() as f32;
        let inv_tiles = 1.0_f32 / (plan.tiles.len() as f32);

        for (step_idx, win) in sigmas.windows(2).enumerate() {
            ctx.check_cancelled()?;
            let step_t0 = Instant::now();
            ctx.begin_step();

            let (sigma_now, sigma_next) = (win[0], win[1]);
            let t_scale = (sigma_now * cfg.timestep_scale_multiplier) as f32;
            let video_sigma = t_scale * video_max_mask;
            let audio_sigma = t_scale * audio_max_mask;

            let mut blended_v_pred = vec![0.0_f32; tv * v_c];
            let mut blended_a_pred = vec![0.0_f32; ta * a_c];

            for (tile_idx, tile) in plan.tiles.iter().enumerate() {
                let (ref kf_ranges, ref mod_block_masks) = tile_meta[tile_idx];
                let tile_tv = tile.keep_indices.len();
                let mod_frames = mod_block_masks.len().max(1);
                let mut tile_v_in = Vec::with_capacity(tile_tv * v_c);
                for &abs_idx in &tile.keep_indices {
                    let src = abs_idx * v_c;
                    tile_v_in.extend_from_slice(&sample_v[src..src + v_c]);
                }

                let (v_cos, v_sin) =
                    build_video_rope_tables_from_coords(&cfg, &tile.normalized_coords);
                let (cav_cos, cav_sin) =
                    build_cross_attn_video_rope_tables_from_coords(&cfg, &tile.normalized_coords);
                let tile_bias_host = full_bias_host.as_ref().map(|fb| {
                    let mut tb = Vec::with_capacity(tile_tv * tile_tv);
                    for &r in &tile.keep_indices {
                        let row = r * tv;
                        for &c in &tile.keep_indices {
                            tb.push(fb[row + c]);
                        }
                    }
                    tb
                });

                let (pinned, blocks) = (&self.weights.pinned, &mut self.weights.blocks);
                let (tile_v_pred, tile_a_pred) = ctx.scope_mut(|s| {
                    let v_rope = RopeTable::from_cos_sin(
                        s.from_host_f32(&v_cos, [tile_tv, v_heads, v_hd / 2])?,
                        s.from_host_f32(&v_sin, [tile_tv, v_heads, v_hd / 2])?,
                        v_hd,
                        RopeLayout::SplitHalf,
                    )?;
                    let ca_v_rope = RopeTable::from_cos_sin(
                        s.from_host_f32(&cav_cos, [tile_tv, a_heads, a_hd / 2])?,
                        s.from_host_f32(&cav_sin, [tile_tv, a_heads, a_hd / 2])?,
                        a_hd,
                        RopeLayout::SplitHalf,
                    )?;
                    let tile_bias_t = match &tile_bias_host {
                        Some(tb) => Some(s.from_host_f32(tb, [tile_tv, tile_tv])?),
                        None => None,
                    };

                    let video_lat_bf16 = s.from_host_f32_as_bf16(&tile_v_in, [tile_tv, v_c])?;
                    let audio_lat_bf16 = s.from_host_f32_as_bf16(&sample_a, [ta, a_c])?;

                    let mut video_hidden = s.alloc([tile_tv, vd], DType::Bf16)?;
                    let mut audio_hidden = s.alloc([ta, ad], DType::Bf16)?;
                    let mut temb_emb_v = s.alloc([mod_frames, vd], DType::Bf16)?;
                    let mut temb_v =
                        s.alloc([mod_frames, cfg.video_mod_params() as usize * vd], DType::Bf16)?;
                    let mut temb_emb_a = s.alloc([mod_audio_frames, ad], DType::Bf16)?;
                    let mut temb_a = s.alloc(
                        [mod_audio_frames, cfg.audio_mod_params() as usize * ad],
                        DType::Bf16,
                    )?;
                    let mut temb_prompt_v = if pinned.prompt_adaln.is_some() {
                        Some(s.alloc([1, 2 * vd], DType::Bf16)?)
                    } else {
                        None
                    };
                    let mut temb_prompt_a = if pinned.audio_prompt_adaln.is_some() {
                        Some(s.alloc([1, 2 * ad], DType::Bf16)?)
                    } else {
                        None
                    };
                    let temb_ca_v = s.alloc([1, 5 * vd], DType::Bf16)?;
                    let temb_ca_a = s.alloc([1, 5 * ad], DType::Bf16)?;

                    {
                        #[cfg(feature = "cuda")]
                        let _pin = pinned.acquire_pin(s)?;

                        pinned
                            .proj_in
                            .forward_into(s, &video_lat_bf16, &mut video_hidden)?;
                        if cfg.use_keyframes_abs_pos_embedding
                            && !kf_ranges.is_empty()
                            && let Some(ref kf) = pinned.keyframes_abs_pos_embedding
                        {
                            let max_l = kf_ranges.iter().map(|&(_, l)| l).max().unwrap_or(0);
                            let ones_buf =
                                s.from_host_f32_as_bf16(&vec![1.0_f32; max_l * vd], [max_l, vd])?;
                            for &(start, len) in kf_ranges {
                                let mut span = video_hidden.narrow(0, start, len)?;
                                let ones = ones_buf.narrow(0, 0, len)?;
                                gate_residual_in_place(s, &mut span, &ones, Some(kf.as_tensor()))?;
                            }
                        }
                        pinned
                            .audio_proj_in
                            .forward_into(s, &audio_lat_bf16, &mut audio_hidden)?;

                        let v_ts: Vec<f32> = mod_block_masks.iter().map(|&m| t_scale * m).collect();
                        let t_v = s.from_host_bf16(
                            &ltx25_timesteps_sinusoidal_bf16(&v_ts, td),
                            [mod_frames, td],
                        )?;
                        pinned.time_embed.forward_into(
                            s,
                            &t_v,
                            Some(&mut temb_emb_v),
                            &mut temb_v,
                        )?;

                        let audio_ts = if mod_audio_frames == 1 {
                            vec![audio_sigma]
                        } else {
                            audio_token_mask.iter().map(|&m| t_scale * m).collect()
                        };
                        let t_a_rows = s.from_host_bf16(
                            &ltx25_timesteps_sinusoidal_bf16(&audio_ts, td),
                            [mod_audio_frames, td],
                        )?;
                        pinned.audio_time_embed.forward_into(
                            s,
                            &t_a_rows,
                            Some(&mut temb_emb_a),
                            &mut temb_a,
                        )?;

                        let t_v_scalar = s.from_host_bf16(
                            &ltx25_timesteps_sinusoidal_bf16(&[video_sigma], td),
                            [1, td],
                        )?;
                        let t_a_scalar = s.from_host_bf16(
                            &ltx25_timesteps_sinusoidal_bf16(&[audio_sigma], td),
                            [1, td],
                        )?;
                        if let (Some(pa), Some(buf)) = (&pinned.prompt_adaln, &mut temb_prompt_v) {
                            pa.forward_into(s, &t_v_scalar, None, buf)?;
                        }
                        if let (Some(pa), Some(buf)) =
                            (&pinned.audio_prompt_adaln, &mut temb_prompt_a)
                        {
                            pa.forward_into(s, &t_a_scalar, None, buf)?;
                        }

                        let mut ca_v_ss = temb_ca_v.narrow(1, 0, 4 * vd)?;
                        let mut ca_v_gt = temb_ca_v.narrow(1, 4 * vd, vd)?;
                        let t_ca_v_gt = s.from_host_bf16(
                            &ltx25_timesteps_sinusoidal_bf16(&[audio_sigma * gate_factor], td),
                            [1, td],
                        )?;
                        pinned
                            .av_ca_video_ss
                            .forward_into(s, &t_a_scalar, None, &mut ca_v_ss)?;
                        pinned
                            .av_ca_video_gate
                            .forward_into(s, &t_ca_v_gt, None, &mut ca_v_gt)?;

                        let mut ca_a_ss = temb_ca_a.narrow(1, 0, 4 * ad)?;
                        let mut ca_a_gt = temb_ca_a.narrow(1, 4 * ad, ad)?;
                        let t_ca_a_gt = s.from_host_bf16(
                            &ltx25_timesteps_sinusoidal_bf16(&[video_sigma * gate_factor], td),
                            [1, td],
                        )?;
                        pinned
                            .av_ca_audio_ss
                            .forward_into(s, &t_v_scalar, None, &mut ca_a_ss)?;
                        pinned
                            .av_ca_audio_gate
                            .forward_into(s, &t_ca_a_gt, None, &mut ca_a_gt)?;
                    }

                    let step_inp = StepInputs {
                        temb_v: &temb_v,
                        temb_a: &temb_a,
                        temb_prompt_v: temb_prompt_v.as_ref(),
                        temb_prompt_a: temb_prompt_a.as_ref(),
                        temb_ca_v: &temb_ca_v,
                        temb_ca_a: &temb_ca_a,
                        text_v: &text_v,
                        text_a: &text_a,
                        v_rope: &v_rope,
                        a_rope: &a_rope,
                        ca_v_rope: &ca_v_rope,
                        ca_a_rope: &ca_a_rope,
                        video_self_attn_bias: tile_bias_t.as_ref(),
                        mod_frames,
                        mod_audio_frames,
                        global_video_seq: tile_tv,
                        global_audio_seq: ta,
                        video_mod_runs: &[],
                    };
                    let gh_tile = geometry_hash(&[tile_tv, ta, text_tokens, mod_frames, vd, ad]);
                    blocks.for_each_with_geometry(s, gh_tile, None, |c, idx, blk| {
                        blk.forward(
                            c,
                            idx,
                            step_idx,
                            num_steps,
                            &mut video_hidden,
                            &mut audio_hidden,
                            &step_inp,
                        )
                    })?;

                    #[cfg(feature = "cuda")]
                    let _pin = pinned.acquire_pin(s)?;
                    let mf_v =
                        pinned
                            .scale_shift_table
                            .add_to_temb(s, Some(&temb_emb_v), mod_frames)?;
                    let v_sh = mf_v.narrow(0, 0, 1)?.squeeze(0)?;
                    let v_sc = mf_v.narrow(0, 1, 1)?.squeeze(0)?;
                    let v_norm = LayerNorm::no_affine(vd, cfg.norm_eps)
                        .forward_adaln(s, &video_hidden, &v_sh, &v_sc)?;
                    let v_pred = pinned.proj_out.forward(s, &v_norm)?;

                    let mf_a = pinned.audio_scale_shift_table.add_to_temb(
                        s,
                        Some(&temb_emb_a),
                        mod_audio_frames,
                    )?;
                    let a_sh = mf_a.narrow(0, 0, 1)?.squeeze(0)?;
                    let a_sc = mf_a.narrow(0, 1, 1)?.squeeze(0)?;
                    let a_norm = LayerNorm::no_affine(ad, cfg.norm_eps)
                        .forward_adaln(s, &audio_hidden, &a_sh, &a_sc)?;
                    let a_pred = pinned.audio_proj_out.forward(s, &a_norm)?;

                    Ok((s.to_host_f32(&v_pred)?, s.to_host_f32(&a_pred)?))
                })?;

                // Accumulate blended video & audio predictions (verbatim `modality_tiling.py:239-248`).
                for (local_i, (&abs_idx, &w)) in tile
                    .gen_indices
                    .iter()
                    .zip(&tile.gen_blend_weights)
                    .enumerate()
                {
                    let dst = abs_idx * v_c;
                    let src = local_i * v_c;
                    for c in 0..v_c {
                        blended_v_pred[dst + c] += tile_v_pred[src + c] * w;
                    }
                }
                let n_gen = tile.gen_indices.len();
                for (ci, (&abs_idx, &w)) in tile
                    .cond_indices
                    .iter()
                    .zip(&tile.cond_blend_weights)
                    .enumerate()
                {
                    let dst = abs_idx * v_c;
                    let src = (n_gen + ci) * v_c;
                    for c in 0..v_c {
                        blended_v_pred[dst + c] += tile_v_pred[src + c] * w;
                    }
                }
                for (dst, &src) in blended_a_pred.iter_mut().zip(&tile_a_pred) {
                    *dst += src;
                }
            }

            for val in &mut blended_a_pred {
                *val *= inv_tiles;
            }

            let anc_seed = seed.wrapping_add(ancestral_seed_offset);
            let global_step = (step_offset + step_idx) as u64;
            ancestral_euler_step(
                &mut sample_v,
                &blended_v_pred,
                &video_state.clean_video_f32,
                &v_ch_mask,
                sigma_now,
                sigma_next,
                eta,
                Ltx25NoiseDraw::new(anc_seed, global_step, LTX25_VIDEO_NOISE_STREAM),
            )?;
            ancestral_euler_step(
                &mut sample_a,
                &blended_a_pred,
                clean_audio_f32,
                &a_ch_mask,
                sigma_now,
                sigma_next,
                eta,
                Ltx25NoiseDraw::new(anc_seed, global_step, LTX25_AUDIO_NOISE_STREAM),
            )?;

            if ctx.scratch().cursor() != 0 {
                return Err(Ltx25Error::Dit(strassen::Error::Schedule(format!(
                    "LTX-2.5 scratch arena leaked {} bytes at end of tiled step {step_idx}",
                    ctx.scratch().cursor()
                ))));
            }
            per_step_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
            report_step_progress(cb, step_offset, step_idx, num_steps, sigma_now);
            if let Some(ref gate) = active_yield_gate
                && step_idx + 1 < num_steps
            {
                let engine = Arc::clone(&self.engine);
                let loras = Arc::clone(ctx.loras());
                gate.maybe_yield_at_step_boundary_with(
                    step_idx,
                    Some(&cancel_token),
                    &mut self.weights.blocks,
                    |blocks| {
                        engine.sync_compute()?;
                        blocks.deactivate_plan();
                        Ok(engine.reclaim_own_vmm_weights() as u64)
                    },
                    |blocks| blocks.resume_plan(&loras, true),
                )?;
            }
        }
        drop(_yield_loop_guard);

        let gen_kf = video_state.extract_generated_keyframes_5d(&sample_v, v_c)?;
        let target_v = sample_v[..video_state.target_tokens * v_c].to_vec();
        Ok((target_v, sample_a, gen_kf, per_step_ms, ctx.telemetry()))
    }
}

// ============================================================================
// Benchmark & Parity Configuration, Helpers, and CUDA Entry Point
// ============================================================================

/// Exact Diffusers `Timesteps(num_channels=dim, flip_sin_to_cos=True, downscale_freq_shift=0)`.
pub fn ltx25_timesteps_sinusoidal_bf16(scaled_values: &[f32], dim: usize) -> Vec<u8> {
    sinusoidal_timestep_embedding_bf16(
        scaled_values,
        dim,
        SinusoidalTimestepConfig::unscaled_f64(),
    )
    .expect("ltx25_timesteps_sinusoidal_bf16 requires finite timesteps and positive even dim")
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use strassen::SmArch;
    use strassen::model::NoopCallbacks;
    use strassen::models::summarize_bf16_latent;

    use super::*;
    use crate::{LTX25_PINNED_TENSOR_COUNT, LTX25_TENSORS_PER_BLOCK, Ltx25Variant};

    fn mini_ltx25_config() -> Ltx25Config {
        let mut cfg = Ltx25Config::ltx25_22b();
        cfg.variant = Ltx25Variant::Custom;
        cfg.in_channels = 8;
        cfg.out_channels = 8;
        cfg.num_attention_heads = 2;
        cfg.attention_head_dim = 8;
        cfg.cross_attention_dim = 16;
        cfg.audio_in_channels = 8;
        cfg.audio_out_channels = 8;
        cfg.audio_num_attention_heads = 2;
        cfg.audio_attention_head_dim = 4;
        cfg.audio_cross_attention_dim = 8;
        cfg.num_layers = 2;
        cfg.timestep_embed_dim = 16;
        cfg.mlp_ratio = 2;
        cfg
    }

    #[test]
    fn sinusoidal_timestep_encoding_matches_diffusers_flip_sin_to_cos() {
        let raw = ltx25_timesteps_sinusoidal_bf16(&[0.0, 1000.0], 256);
        assert_eq!(raw.len(), 2 * 256 * 2);
        let (vals, stats) = summarize_bf16_latent(&raw);
        assert_eq!(stats.non_finite, 0);
        assert!((vals[0] - 1.0).abs() < 1e-6);
        assert!((vals[127] - 1.0).abs() < 1e-6);
        assert!(vals[128].abs() < 1e-6);
        assert!(vals[255].abs() < 1e-6);
        assert!((vals[256] - (1000.0_f64.cos() as f32)).abs() < 1e-2);
        assert!((vals[256 + 128] - (1000.0_f64.sin() as f32)).abs() < 1e-2);
    }

    #[test]
    fn cpu_e2e_mini_ltx25_pipeline_t2v_and_i2v_deterministic_rewind_and_cancellation() {
        let cfg = mini_ltx25_config();
        let manifest = Ltx25Model::new(cfg.clone()).manifest();
        assert_eq!(
            manifest.weights.len(),
            LTX25_PINNED_TENSOR_COUNT + 2 * LTX25_TENSORS_PER_BLOCK
        );
        assert_eq!(manifest.groups.len(), 1 + 2);

        let engine = Engine::cpu(SmArch::Sm89);
        let t2v_grid = Ltx25LatentGrid::from_pixels(9, 64, 64, 24.0).unwrap();
        let (tv, ta) = (t2v_grid.video_tokens(), t2v_grid.audio_tokens());
        let (vd, ad) = (cfg.video_dim() as usize, cfg.audio_dim() as usize);
        let text_tokens = 8usize;
        let seed = 99u64;
        let video_bf16 = deterministic_bf16_vec(seed, tv * cfg.in_channels as usize, 1.0);
        let audio_bf16 =
            deterministic_bf16_vec(seed ^ 0x1111, ta * cfg.audio_in_channels as usize, 1.0);
        let text_v_bf16 = deterministic_bf16_vec(seed ^ 0x2222, text_tokens * vd, 0.25);
        let text_a_bf16 = deterministic_bf16_vec(seed ^ 0x3333, text_tokens * ad, 0.25);
        let t2v_sigmas = build_ltx25_schedule(&Ltx25ScheduleKind::FullRectified {
            steps: 3,
            shift: 1.0,
        });

        let mut p1 = Ltx25Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 42, true)
            .unwrap()
            .with_scratch_bytes(8 * 1024 * 1024);

        let mut cb1 = NoopCallbacks::new();
        let (v_lat1, a_lat1, _, telemetry1) = p1
            .denoise(
                &t2v_grid,
                &video_bf16,
                &audio_bf16,
                &text_v_bf16,
                &text_a_bf16,
                text_tokens,
                &t2v_sigmas,
                false,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb1,
            )
            .unwrap();
        let ctx_read = StepCtx::with_engine(Arc::clone(&engine), 4096).unwrap();
        let v1 = v_lat1.to_host_f32(&ctx_read).unwrap();
        let a1 = a_lat1.to_host_f32(&ctx_read).unwrap();
        assert!(v1.iter().all(|v| v.is_finite()));
        assert!(a1.iter().all(|v| v.is_finite()));
        // 3 steps x 2 blocks: step 0 warmup, step 1 capture (2), step 2 replay (2).
        assert_eq!(telemetry1.graph_captures, 2);
        assert_eq!(telemetry1.graph_replays, 2);
        assert_eq!(telemetry1.blocks_executed, 6);

        // Determinism check against a fresh pipeline instance.
        let mut p2 = Ltx25Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 42, true)
            .unwrap()
            .with_scratch_bytes(8 * 1024 * 1024);
        let mut cb2 = NoopCallbacks::new();
        let (v_lat2, a_lat2, _, _) = p2
            .denoise(
                &t2v_grid,
                &video_bf16,
                &audio_bf16,
                &text_v_bf16,
                &text_a_bf16,
                text_tokens,
                &t2v_sigmas,
                false,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb2,
            )
            .unwrap();
        assert_eq!(v1, v_lat2.to_host_f32(&ctx_read).unwrap());
        assert_eq!(a1, a_lat2.to_host_f32(&ctx_read).unwrap());

        // I2V per-frame mode: 2 latent frames (9 pixels -> 2 frames); frame 0 stays clean!
        let grid = Ltx25LatentGrid::from_pixels(9, 64, 64, 24.0).unwrap();
        assert_eq!(grid.latent_frames, 2);
        let init_v = deterministic_bf16_vec(7, grid.video_tokens() * 8, 1.0);
        let init_a = deterministic_bf16_vec(8, grid.audio_tokens() * 8, 1.0);
        let txt_v = deterministic_bf16_vec(9, 4 * 16, 0.25);
        let txt_a = deterministic_bf16_vec(10, 4 * 8, 0.25);
        let mut cb3 = NoopCallbacks::new();
        let (v_i2v, a_i2v, per_step, _) = p2
            .denoise(
                &grid,
                &init_v,
                &init_a,
                &txt_v,
                &txt_a,
                4,
                &[1.0, 0.5, 0.0],
                true,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb3,
            )
            .unwrap();
        assert_eq!(per_step.len(), 2);
        let v_i2v_bytes = v_i2v.to_host_bytes(&ctx_read).unwrap();
        let f0_bytes = grid.tokens_per_frame() * 8 * 2;
        // Frame 0 is held clean across I2V Euler steps!
        assert_eq!(&v_i2v_bytes[..f0_bytes], &init_v[..f0_bytes]);
        assert!(a_i2v.to_host_f32(&ctx_read).unwrap().iter().all(|v| v.is_finite()));

        // Cooperative cancellation stops execution immediately.
        let cancel = Arc::new(AtomicBool::new(true));
        let mut cb_cancel = NoopCallbacks::with_cancel(cancel);
        assert!(
            p2.denoise(
                &t2v_grid,
                &video_bf16,
                &audio_bf16,
                &text_v_bf16,
                &text_a_bf16,
                text_tokens,
                &t2v_sigmas,
                false,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb_cancel,
            )
            .is_err()
        );
    }

    #[test]
    fn ltx25_ffn_prologues_and_prepared_qkv_match_unfused_exact() {
        let cfg = mini_ltx25_config();
        let engine = Engine::cpu(SmArch::Sm89);
        let pipeline = Ltx25Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 17, false)
            .unwrap()
            .with_scratch_bytes(4 * 1024 * 1024);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();

        let vd = cfg.video_dim() as usize;
        let seq = 6;
        let x_bytes = deterministic_bf16_vec(101, seq * vd, 0.5);
        let sh_bytes = deterministic_bf16_vec(102, 2 * vd, 0.2);
        let sc_bytes = deterministic_bf16_vec(103, 2 * vd, 0.2);
        let x = ctx.from_host_bf16(&x_bytes, [seq, vd]).unwrap();
        let shift = ctx.from_host_bf16(&sh_bytes, [2, vd]).unwrap();
        let scale = ctx.from_host_bf16(&sc_bytes, [2, vd]).unwrap();

        let block = pipeline.weights.blocks.get(0).unwrap();
        let rms = RMSNorm::no_affine(block.video_dim, block.eps);

        // 1. Fused AdaLnRmsNorm + GeluTanh FFN matches unfused `rms.forward_adaln -> ff_in -> gelu_tanh -> ff_out`.
        let fused_pre = block
            .ff_in
            .forward_with_prologue(
                &ctx,
                &x,
                LinearPrologue::AdaLnRmsNorm {
                    weight: None,
                    shift: &shift,
                    scale: &scale,
                    eps: block.eps,
                },
            )
            .unwrap();
        let fused_out = block
            .ff_out
            .forward_with_prologue(&ctx, &fused_pre, LinearPrologue::GeluTanh)
            .unwrap()
            .to_host_f32(&ctx)
            .unwrap();

        let unfused_norm = rms.forward_adaln(&ctx, &x, &shift, &scale).unwrap();
        let unfused_pre = block.ff_in.forward(&ctx, &unfused_norm).unwrap();
        let unfused_act = strassen::nn::gelu_tanh(&ctx, &unfused_pre).unwrap();
        let unfused_out = block
            .ff_out
            .forward(&ctx, &unfused_act)
            .unwrap()
            .to_host_f32(&ctx)
            .unwrap();

        assert_eq!(fused_out, unfused_out);

        // 2. Prepared QKV matches separate `to_q`/`to_k`/`to_v` calls bit-for-bit.
        let prep = Linear::prepare_int8_input(
            &ctx,
            &x,
            &[&block.attn1.to_q, &block.attn1.to_k, &block.attn1.to_v],
        )
        .unwrap();
        assert_eq!(
            block.attn1.to_q.forward_prepared(&ctx, &prep).unwrap().to_host_f32(&ctx).unwrap(),
            block.attn1.to_q.forward(&ctx, &x).unwrap().to_host_f32(&ctx).unwrap(),
        );
        assert_eq!(
            block.attn1.to_k.forward_prepared(&ctx, &prep).unwrap().to_host_f32(&ctx).unwrap(),
            block.attn1.to_k.forward(&ctx, &x).unwrap().to_host_f32(&ctx).unwrap(),
        );
        assert_eq!(
            block.attn1.to_v.forward_prepared(&ctx, &prep).unwrap().to_host_f32(&ctx).unwrap(),
            block.attn1.to_v.forward(&ctx, &x).unwrap().to_host_f32(&ctx).unwrap(),
        );
    }

    #[test]
    fn masked_euler_state_dev_matches_cpu_ancestral_euler_step() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine, 2 * 1024 * 1024).unwrap();
        let shape = [4usize, 4usize];
        let n = shape[0] * shape[1];
        let init: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.23).sin()).collect();
        let clean: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.31).cos()).collect();
        let vel: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin() * 0.5).collect();
        let mask = vec![
            0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.25, 0.75,
        ];
        let vel_t = ctx.from_host_f32(&vel, shape).unwrap();

        for (label, sigma, next_sigma, eta) in [
            ("eta=1.0 ancestral", 0.8_f64, 0.5_f64, 1.0_f64),
            ("eta=0.0 deterministic", 0.5_f64, 0.2_f64, 0.0_f64),
            ("terminal next_sigma=0.0", 0.2_f64, 0.0_f64, 0.0_f64),
        ] {
            let draw = Ltx25NoiseDraw::new(10_042, 3, LTX25_VIDEO_NOISE_STREAM);
            let mut cpu_sample = init.clone();
            crate::canvas::ancestral_euler_step(
                &mut cpu_sample,
                &vel,
                &clean,
                &mask,
                sigma,
                next_sigma,
                eta,
                draw,
            )
            .unwrap();

            let mut dev = MaskedEulerStateDev::from_host(&ctx, &init, &clean, &mask, shape).unwrap();
            dev.step(&ctx, &vel_t, sigma, next_sigma, eta, draw).unwrap();
            let got = ctx.to_host_f32(&dev.sample).unwrap();

            for (i, (&g, &e)) in got.iter().zip(cpu_sample.iter()).enumerate() {
                if mask[i] <= 0.0 {
                    assert_eq!(g, clean[i], "{label}: locked element {i} must stay bit-exact");
                } else {
                    assert!(
                        (g - e).abs() <= 1e-5,
                        "{label}: mismatch at {i}: got {g} vs {e}"
                    );
                }
            }
        }
    }

    #[test]
    fn denoise_step_yield_gate_preserves_bit_identical_output_and_cancels_cleanly() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use strassen::yield_gate::YieldWaitOutcome;

        let cfg = mini_ltx25_config();
        let engine = Engine::cpu(SmArch::Sm89);
        let grid = Ltx25LatentGrid::from_pixels(9, 64, 64, 24.0).unwrap();
        let (tv, ta) = (grid.video_tokens(), grid.audio_tokens());
        let (vd, ad) = (cfg.video_dim() as usize, cfg.audio_dim() as usize);
        let text_tokens = 8usize;
        let video_bf16 = deterministic_bf16_vec(101, tv * cfg.in_channels as usize, 1.0);
        let audio_bf16 = deterministic_bf16_vec(202, ta * cfg.audio_in_channels as usize, 1.0);
        let text_v_bf16 = deterministic_bf16_vec(303, text_tokens * vd, 0.25);
        let text_a_bf16 = deterministic_bf16_vec(404, text_tokens * ad, 0.25);
        let sigmas = build_ltx25_schedule(&Ltx25ScheduleKind::FullRectified {
            steps: 3,
            shift: 1.0,
        });

        let mut pipe =
            Ltx25Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), QuantLane::Bf16, 42, true)
                .unwrap()
                .with_scratch_bytes(8 * 1024 * 1024);
        let mut noop = NoopCallbacks::new();
        let (v_base, a_base, _, _) = pipe
            .denoise(
                &grid,
                &video_bf16,
                &audio_bf16,
                &text_v_bf16,
                &text_a_bf16,
                text_tokens,
                &sigmas,
                false,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut noop,
            )
            .unwrap();
        let dl_ctx = StepCtx::with_engine(Arc::clone(&engine), 4096).unwrap();
        let v_base_bytes = v_base.to_host_bytes(&dl_ctx).unwrap();
        let a_base_bytes = a_base.to_host_bytes(&dl_ctx).unwrap();

        struct YieldTriggerCallbacks {
            gate: Arc<StepYieldGate>,
            cancel: Arc<AtomicBool>,
            cancel_while_yielded: bool,
            steps_seen: Arc<AtomicUsize>,
            waiter: Option<std::thread::JoinHandle<YieldWaitOutcome>>,
        }

        impl RunCallbacks for YieldTriggerCallbacks {
            fn on_progress(&mut self, step: usize, _total_steps: usize, _sigma: f64) {
                self.steps_seen.fetch_add(1, Ordering::Relaxed);
                if step == 1 {
                    let handle = self.gate.request_yield();
                    let gate = Arc::clone(&self.gate);
                    let cancel = Arc::clone(&self.cancel);
                    let do_cancel = self.cancel_while_yielded;
                    self.waiter = Some(std::thread::spawn(move || {
                        let outcome = handle.wait_until_yielded();
                        if do_cancel {
                            cancel.store(true, Ordering::Release);
                            gate.cancel();
                        }
                        handle.release_yield();
                        outcome
                    }));
                }
            }

            fn cancel_token(&self) -> Arc<AtomicBool> {
                Arc::clone(&self.cancel)
            }

            fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
                Some(Arc::clone(&self.gate))
            }
        }

        // 1. Preempted run between step 0 and step 1 must produce bit-identical latents.
        let gate = StepYieldGate::new_arc();
        let steps_seen = Arc::new(AtomicUsize::new(0));
        let mut cb_yield = YieldTriggerCallbacks {
            gate: Arc::clone(&gate),
            cancel: Arc::new(AtomicBool::new(false)),
            cancel_while_yielded: false,
            steps_seen: Arc::clone(&steps_seen),
            waiter: None,
        };
        let (v_yielded, a_yielded, _, _) = pipe
            .denoise(
                &grid,
                &video_bf16,
                &audio_bf16,
                &text_v_bf16,
                &text_a_bf16,
                text_tokens,
                &sigmas,
                false,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb_yield,
            )
            .unwrap();
        let outcome = cb_yield
            .waiter
            .take()
            .expect("step 1 must spawn yield waiter")
            .join()
            .unwrap();
        assert_eq!(
            outcome,
            YieldWaitOutcome::Yielded {
                step_idx: 0,
                freed_vram_bytes: 0,
            }
        );
        assert_eq!(steps_seen.load(Ordering::Relaxed), 3);
        assert_eq!(gate.stats().yield_count, 1);
        assert_eq!(v_yielded.to_host_bytes(&dl_ctx).unwrap(), v_base_bytes);
        assert_eq!(a_yielded.to_host_bytes(&dl_ctx).unwrap(), a_base_bytes);

        // 2. Cancellation while yielded returns `Error::Cancelled` without running steps 2..3.
        let cancel_gate = StepYieldGate::new_arc();
        let cancel_steps = Arc::new(AtomicUsize::new(0));
        let mut cb_cancel = YieldTriggerCallbacks {
            gate: Arc::clone(&cancel_gate),
            cancel: Arc::new(AtomicBool::new(false)),
            cancel_while_yielded: true,
            steps_seen: Arc::clone(&cancel_steps),
            waiter: None,
        };
        let res = pipe.denoise(
            &grid,
            &video_bf16,
            &audio_bf16,
            &text_v_bf16,
            &text_a_bf16,
            text_tokens,
            &sigmas,
            false,
            QuantPolicy::auto(),
            AttentionPolicy::auto(),
            &mut cb_cancel,
        );
        assert!(matches!(res, Err(strassen::Error::Cancelled)));
        let cancel_outcome = cb_cancel
            .waiter
            .take()
            .expect("step 1 must spawn cancel waiter")
            .join()
            .unwrap();
        assert_eq!(
            cancel_outcome,
            YieldWaitOutcome::Yielded {
                step_idx: 0,
                freed_vram_bytes: 0,
            }
        );
        assert_eq!(cancel_steps.load(Ordering::Relaxed), 1);
    }
}
