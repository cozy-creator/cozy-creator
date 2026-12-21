//! Minimal zero-debt multi-GPU Ulysses Sequence Parallelism (`world_size > 1`) CrossDiT executor
//! for Kandinsky 6.0 Option B distributed gangs (`Rank 0 + Followers`).
//!
//! **Temporary bridge awaiting dedicated `crates/strassen/src/exec` multi-GPU PR:**
//! `CudaExecBackend` (`crates/strassen/src/exec/cuda_backend.rs`) does not yet support
//! `ProcessGroup` binding, `OpKind::AllToAll { world_size > 1 }` (refused by `cuda_bind.rs`),
//! unequal-length Ulysses cross-modal attention (`ProcessGroup::ulysses_cross_sdpa_with_local`),
//! or ragged sequence `AllGather`. Single-GPU TI2VA and VSR 2.0 execute 100% on
//! `strassen::author::Net` + `CudaExecBackend` + `OomStepDownRunner`; this module is constructed
//! ONLY when `ulysses.is_distributed()` (`world_size > 1`) and carries ZERO boundary debt.

#![forbid(unsafe_code)]

use std::sync::Arc;

use strassen::adapter::LoraSet;
use strassen::ctx::StepCtx;
use strassen::dist::UlyssesPlan;
use strassen::nn::{
    self, AttnSpec, Attention, LayerNorm, Linear, RMSNorm, RopeLayout, RopeTable, UlyssesMode,
};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightTensor};
use strassen::yield_gate::StepYieldGate;

use crate::config::{
    KANDINSKY6_AUDIO_SAMPLE_RATE, KANDINSKY6_SPATIAL_STRIDE, KANDINSKY6_VAE_SPATIAL_STRIDE,
    KANDINSKY6_VAE_TEMPORAL_STRIDE, Kandinsky6Config, audio_latent_frames, snap_video_frames,
    video_latent_frames,
};
use crate::dit::{
    patchify_visual_f32, reshape_piflow_grid_first_f32, sinusoidal_time_embedding_f32,
    unpatchify_visual_f32,
};
use crate::pipeline::{
    Kandinsky6ConditioningMedia, Kandinsky6GenerateParams, Kandinsky6Mode, Kandinsky6Output,
    Kandinsky6TextConditioning, build_visual_cond_input, restore_tail_references_in_place,
    seeded_gaussian_f32, video_ncthw_f32_to_rgb8,
};
use crate::sampler::{FlowMatchEulerSampler, PiflowSampler};
use crate::audio::{MelConverter44k, MmaudioBigVganVocoder, MmaudioVae};
use crate::video_vae::AutoencoderKLHunyuanVideo;
use crate::{Kandinsky6Error, Result};

const LAYER_NORM_EPS: f32 = 1e-5;
const RMS_NORM_EPS: f32 = 1e-6;

fn build_video_rope(
    ctx: &StepCtx,
    t_gen: usize,
    hp: usize,
    wp: usize,
    axes_dims: [usize; 3],
    scale_factor: [f64; 3],
    tail_ref_count: usize,
) -> Result<RopeTable> {
    let mut t_positions: Vec<usize> = (0..t_gen).collect();
    if tail_ref_count == 1 {
        t_positions.push(0);
    } else if tail_ref_count == 2 {
        t_positions.push(0);
        t_positions.push(t_gen.saturating_sub(1));
    }
    let mut positions = Vec::with_capacity(t_positions.len() * hp * wp);
    for &t in &t_positions {
        let tf = (t as f64 / scale_factor[0]) as f32;
        for h in 0..hp {
            let hf = (h as f64 / scale_factor[1]) as f32;
            for w in 0..wp {
                let wf = (w as f64 / scale_factor[2]) as f32;
                positions.push(vec![tf, hf, wf]);
            }
        }
    }
    Ok(RopeTable::from_nd_axes(
        ctx,
        &positions,
        &axes_dims,
        10_000.0,
        RopeLayout::Interleaved,
    )?)
}

fn build_audio_rope(
    ctx: &StepCtx,
    audio_len: usize,
    head_dim_a: usize,
    audio_freqs_scaling: f64,
) -> Result<RopeTable> {
    let positions: Vec<Vec<f32>> = (0..audio_len)
        .map(|pos| vec![((pos as f64) * audio_freqs_scaling) as f32])
        .collect();
    Ok(RopeTable::from_nd_axes(
        ctx,
        &positions,
        &[head_dim_a],
        10_000.0,
        RopeLayout::Interleaved,
    )?)
}

fn build_text_rope(ctx: &StepCtx, text_len: usize, head_dim: usize) -> Result<RopeTable> {
    Ok(RopeTable::from_1d(
        ctx,
        text_len,
        head_dim,
        10_000.0,
        RopeLayout::Interleaved,
    )?)
}

fn split_mod(ctx: &StepCtx, m: &Tensor, sizes: &[usize]) -> strassen::Result<Vec<Tensor>> {
    let mut out = Vec::with_capacity(sizes.len());
    let mut offset = 0usize;
    for &sz in sizes {
        out.push(m.narrow(1, offset, sz)?.contiguous(ctx)?);
        offset += sz;
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct UlyssesTimeEmb {
    model_dim: usize,
    linear_1: Linear,
    linear_2: Linear,
}

impl UlyssesTimeEmb {
    fn load(w: &WeightLoader, model_dim: usize, time_dim: usize) -> strassen::Result<Self> {
        let te = w.pp("timestep_embedder");
        Ok(Self {
            model_dim,
            linear_1: te.linear_bias("linear_1", model_dim, time_dim)?,
            linear_2: te.linear_bias("linear_2", time_dim, time_dim)?,
        })
    }

    fn forward(&self, ctx: &StepCtx, times: &[f32]) -> strassen::Result<Tensor> {
        let sin_f32 = sinusoidal_time_embedding_f32(times, self.model_dim);
        let sin_t = ctx.from_host_f32_as_bf16(&sin_f32, [times.len(), self.model_dim])?;
        let h1 = nn::silu(ctx, &self.linear_1.forward(ctx, &sin_t)?)?;
        self.linear_2.forward(ctx, &h1)
    }
}

#[derive(Debug, Clone)]
struct UlyssesTextEmb {
    in_layer: Linear,
    norm: LayerNorm,
}

impl UlyssesTextEmb {
    fn load(w: &WeightLoader, in_dim: usize, out_dim: usize) -> strassen::Result<Self> {
        Ok(Self {
            in_layer: w.linear_bias("in_layer", in_dim, out_dim)?,
            norm: w.layer_norm("norm", out_dim, LAYER_NORM_EPS, true)?,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        self.norm.forward(ctx, &self.in_layer.forward(ctx, x)?)
    }
}

#[derive(Debug, Clone)]
struct UlyssesMod {
    out_layer: Linear,
}

impl UlyssesMod {
    fn load(w: &WeightLoader, time_dim: usize, out_dim: usize) -> strassen::Result<Self> {
        Ok(Self {
            out_layer: w.linear_bias("out_layer", time_dim, out_dim)?,
        })
    }

    fn forward(&self, ctx: &StepCtx, t_emb: &Tensor) -> strassen::Result<Tensor> {
        self.out_layer.forward(ctx, &nn::silu(ctx, t_emb)?)
    }
}

#[derive(Debug, Clone)]
struct UlyssesFfn {
    up: Linear,
    down: Linear,
}

impl UlyssesFfn {
    fn load(w: &WeightLoader, dim: usize, ff_dim: usize) -> strassen::Result<Self> {
        let net = w.pp("net");
        Ok(Self {
            up: net.pp("0").linear("proj", dim, ff_dim)?,
            down: net.linear("2", ff_dim, dim)?,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let h = nn::gelu(ctx, &self.up.forward(ctx, x)?)?;
        self.down.forward(ctx, &h)
    }
}

#[derive(Debug, Clone)]
struct UlyssesMha {
    to_query: Linear,
    to_key: Linear,
    to_value: Linear,
    query_norm: RMSNorm,
    key_norm: RMSNorm,
    out_layer: Linear,
    attn: Attention,
    q_dim: usize,
    heads: usize,
    head_dim: usize,
}

impl UlyssesMha {
    fn load(w: &WeightLoader, q_dim: usize, kv_dim: usize, head_dim: usize) -> strassen::Result<Self> {
        let heads = q_dim / head_dim;
        Ok(Self {
            to_query: w.linear_bias("to_query", q_dim, q_dim)?,
            to_key: w.linear_bias("to_key", kv_dim, q_dim)?,
            to_value: w.linear_bias("to_value", kv_dim, q_dim)?,
            query_norm: w.rms_norm("query_norm", head_dim, RMS_NORM_EPS)?,
            key_norm: w.rms_norm("key_norm", head_dim, RMS_NORM_EPS)?,
            out_layer: w.linear_bias("out_layer", q_dim, q_dim)?,
            attn: Attention::new(heads, head_dim),
            q_dim,
            heads,
            head_dim,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ctx: &StepCtx,
        q_in: &Tensor,
        kv_in: &Tensor,
        rope_q: Option<&RopeTable>,
        rope_kv: Option<&RopeTable>,
        layer_idx: usize,
        allow_ulysses: bool,
        global_seq_q: Option<usize>,
        global_seq_kv: Option<usize>,
    ) -> strassen::Result<Tensor> {
        let (b, sq, sk) = (q_in.dim(0)?, q_in.dim(1)?, kv_in.dim(1)?);
        let dtype = q_in.dtype();
        ctx.scoped_out([b, sq, self.q_dim], dtype, |s, out| {
            let mut q = self.to_query.forward(s, q_in)?.view([b, sq, self.heads, self.head_dim])?;
            let mut k = self.to_key.forward(s, kv_in)?.view([b, sk, self.heads, self.head_dim])?;
            let v = self.to_value.forward(s, kv_in)?.view([b, sk, self.heads, self.head_dim])?;
            match (rope_q, rope_kv) {
                (Some(rq), Some(rk)) if std::ptr::eq(rq, rk) => {
                    rq.apply_qk_in_place(s, &mut q, &mut k, Some(&self.query_norm), Some(&self.key_norm))?;
                }
                (rq_opt, rk_opt) => {
                    if let Some(rq) = rq_opt {
                        rq.apply_in_place(s, &mut q, Some(&self.query_norm))?;
                    } else {
                        q = self.query_norm.forward(s, &q)?;
                    }
                    if let Some(rk) = rk_opt {
                        rk.apply_in_place(s, &mut k, Some(&self.key_norm))?;
                    } else {
                        k = self.key_norm.forward(s, &k)?;
                    }
                }
            }
            let mut spec = AttnSpec::new().with_layer(layer_idx).with_ulysses(if allow_ulysses {
                UlyssesMode::Auto
            } else {
                UlyssesMode::Disabled
            });
            if allow_ulysses {
                if let Some(gq) = global_seq_q {
                    spec = spec.with_global_seq(gq);
                }
                if let Some(gkv) = global_seq_kv {
                    spec = spec.with_global_kv_seq(gkv);
                }
            }
            let flat = self.attn.forward(s, &q, &k, &v, spec)?.view([b, sq, self.q_dim])?;
            nn::copy_into(s, &self.out_layer.forward(s, &flat)?, out)
        })
    }
}

#[derive(Debug, Clone)]
struct UlyssesTextBlock {
    text_mod: UlyssesMod,
    attn_norm: LayerNorm,
    attn: UlyssesMha,
    ff_norm: LayerNorm,
    ffn: UlyssesFfn,
}

impl UlyssesTextBlock {
    fn load(w: &WeightLoader, dim: usize, td: usize, ff: usize, hd: usize) -> strassen::Result<Self> {
        Ok(Self {
            text_mod: UlyssesMod::load(&w.pp("text_modulation"), td, 6 * dim)?,
            attn_norm: LayerNorm::no_affine(dim, LAYER_NORM_EPS),
            attn: UlyssesMha::load(&w.pp("attn"), dim, dim, hd)?,
            ff_norm: LayerNorm::no_affine(dim, LAYER_NORM_EPS),
            ffn: UlyssesFfn::load(&w.pp("feed_forward"), dim, ff)?,
        })
    }

    fn forward_in_place(
        &self,
        ctx: &StepCtx,
        x: &mut Tensor,
        t_emb: &Tensor,
        rope: &RopeTable,
        idx: usize,
    ) -> strassen::Result<()> {
        ctx.scope(|s| {
            let p = split_mod(s, &self.text_mod.forward(s, t_emb)?, &[self.attn_norm.dim; 6])?;
            let h_sa = self.attn_norm.forward_adaln(s, x, &p[0], &p[1])?;
            let o_sa = self.attn.forward(s, &h_sa, &h_sa, Some(rope), Some(rope), idx, false, None, None)?;
            nn::gate_residual_in_place(s, x, &o_sa, Some(&p[2]))?;
            let h_ff = self.ff_norm.forward_adaln(s, x, &p[3], &p[4])?;
            let o_ff = self.ffn.forward(s, &h_ff)?;
            nn::gate_residual_in_place(s, x, &o_ff, Some(&p[5]))
        })
    }
}

#[derive(Debug, Clone)]
struct UlyssesDecSub {
    vis_mod: UlyssesMod,
    sa_norm: LayerNorm,
    sa: UlyssesMha,
    ca_norm: LayerNorm,
    ca: UlyssesMha,
    ff_norm: LayerNorm,
    ffn: UlyssesFfn,
}

impl UlyssesDecSub {
    fn load(w: &WeightLoader, dim: usize, td: usize, ff: usize, hd: usize) -> strassen::Result<Self> {
        Ok(Self {
            vis_mod: UlyssesMod::load(&w.pp("visual_modulation"), td, 9 * dim)?,
            sa_norm: LayerNorm::no_affine(dim, LAYER_NORM_EPS),
            sa: UlyssesMha::load(&w.pp("self_attention"), dim, dim, hd)?,
            ca_norm: LayerNorm::no_affine(dim, LAYER_NORM_EPS),
            ca: UlyssesMha::load(&w.pp("cross_attention"), dim, dim, hd)?,
            ff_norm: LayerNorm::no_affine(dim, LAYER_NORM_EPS),
            ffn: UlyssesFfn::load(&w.pp("feed_forward"), dim, ff)?,
        })
    }
}

#[derive(Debug, Clone)]
struct UlyssesFusedBlock {
    video: UlyssesDecSub,
    audio: UlyssesDecSub,
    va_ca: UlyssesMha,
    av_ca: UlyssesMha,
    va_mod: UlyssesMod,
    av_mod: UlyssesMod,
    va_norm: LayerNorm,
    av_norm: LayerNorm,
    ca_rope: bool,
    cross_gates: bool,
    fix_modulation: bool,
    dv: usize,
    da: usize,
}

impl UlyssesFusedBlock {
    fn load(w: &WeightLoader, cfg: &Kandinsky6Config) -> strassen::Result<Self> {
        let (dv, da, hdv, hda) = (cfg.model_dim, cfg.model_dim_a, cfg.head_dim(), cfg.head_dim_a());
        Ok(Self {
            video: UlyssesDecSub::load(&w.pp("video_dec_block"), dv, cfg.time_dim, cfg.ff_dim, hdv)?,
            audio: UlyssesDecSub::load(&w.pp("audio_dec_block"), da, cfg.time_dim_a, cfg.ff_dim_a, hda)?,
            va_ca: UlyssesMha::load(&w.pp("va_cross_attention"), dv, da, hdv)?,
            av_ca: UlyssesMha::load(&w.pp("av_cross_attention"), da, dv, hda)?,
            va_mod: UlyssesMod::load(&w.pp("va_modulation"), cfg.time_dim, cfg.va_modulation_out_dim())?,
            av_mod: UlyssesMod::load(&w.pp("av_modulation"), cfg.time_dim_a, cfg.av_modulation_out_dim())?,
            va_norm: LayerNorm::no_affine(dv, LAYER_NORM_EPS),
            av_norm: LayerNorm::no_affine(da, LAYER_NORM_EPS),
            ca_rope: cfg.ca_rope,
            cross_gates: cfg.cross_gates,
            fix_modulation: cfg.fix_modulation,
            dv,
            da,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_in_place(
        &self,
        ctx: &StepCtx,
        mut vis: Option<&mut Tensor>,
        mut aud: Option<&mut Tensor>,
        text_v: Option<&Tensor>,
        text_a: Option<&Tensor>,
        t_v: Option<&Tensor>,
        t_a: Option<&Tensor>,
        vis_rope: Option<&RopeTable>,
        aud_rope: Option<&RopeTable>,
        idx: usize,
        g_vis: usize,
        g_aud: usize,
    ) -> strassen::Result<()> {
        ctx.scope(|s| {
            let mut vis_saved = None;
            if let (Some(v), Some(tv), Some(tm_v), Some(vr)) = (vis.as_deref_mut(), text_v, t_v, vis_rope) {
                let vp = split_mod(s, &self.video.vis_mod.forward(s, tm_v)?, &[self.dv; 9])?;
                let h_sa = self.video.sa_norm.forward_adaln(s, v, &vp[0], &vp[1])?;
                let o_sa = self.video.sa.forward(s, &h_sa, &h_sa, Some(vr), Some(vr), idx, true, Some(g_vis), Some(g_vis))?;
                nn::gate_residual_in_place(s, v, &o_sa, Some(&vp[2]))?;
                let pre_ca = self.video.ca_norm.forward_adaln(s, v, &vp[3], &vp[4])?;
                let out_t = self.video.ca.forward(s, &pre_ca, tv, None, None, idx, false, None, None)?;
                vis_saved = Some((pre_ca, out_t, vp[5].clone(), vp[6].clone(), vp[7].clone(), vp[8].clone()));
            }
            let mut aud_ff = None;
            if let (Some(a), Some(ta), Some(tm_a), Some(ar)) = (aud.as_deref_mut(), text_a, t_a, aud_rope) {
                let ap = split_mod(s, &self.audio.vis_mod.forward(s, tm_a)?, &[self.da; 9])?;
                let h_sa = self.audio.sa_norm.forward_adaln(s, a, &ap[0], &ap[1])?;
                let o_sa = self.audio.sa.forward(s, &h_sa, &h_sa, Some(ar), Some(ar), idx, true, Some(g_aud), Some(g_aud))?;
                nn::gate_residual_in_place(s, a, &o_sa, Some(&ap[2]))?;
                let aud_pre_ca = self.audio.ca_norm.forward_adaln(s, a, &ap[3], &ap[4])?;
                let aud_out_t = self.audio.ca.forward(s, &aud_pre_ca, ta, None, None, idx, false, None, None)?;
                nn::gate_residual_in_place(s, a, &aud_out_t, Some(&ap[5]))?;

                if let (Some(v), Some((vis_pre_ca, vis_out_t, gate_v, _, _, _)), Some(tm_v), Some(vr)) =
                    (vis.as_deref_mut(), vis_saved.as_ref(), t_v, vis_rope)
                {
                    let (t_va, t_av) = if self.fix_modulation { (tm_v, tm_a) } else { (tm_a, tm_v) };
                    let va_raw = self.va_mod.forward(s, t_va)?;
                    let av_raw = self.av_mod.forward(s, t_av)?;
                    let va_p = if self.cross_gates {
                        split_mod(s, &va_raw, &[self.dv, self.dv, self.da])?
                    } else {
                        split_mod(s, &va_raw, &[self.dv; 3])?
                    };
                    let av_p = if self.cross_gates {
                        split_mod(s, &av_raw, &[self.da, self.da, self.dv])?
                    } else {
                        split_mod(s, &av_raw, &[self.da; 3])?
                    };
                    nn::gate_residual_in_place(s, v, vis_out_t, Some(gate_v))?;
                    let v_va = self.va_norm.forward_adaln(s, v, &va_p[0], &va_p[1])?;
                    let a_av = self.av_norm.forward_adaln(s, a, &av_p[0], &av_p[1])?;
                    let (rq_v, rk_a) = if self.ca_rope { (Some(vr), Some(ar)) } else { (None, None) };
                    let v_from_a = self.va_ca.forward(s, &v_va, &aud_pre_ca, rq_v, rk_a, idx, true, Some(g_vis), Some(g_aud))?;
                    let a_from_v = self.av_ca.forward(s, &a_av, vis_pre_ca, rk_a, rq_v, idx, true, Some(g_aud), Some(g_vis))?;
                    let (vg, ag) = if self.cross_gates { (&av_p[2], &va_p[2]) } else { (&va_p[2], &av_p[2]) };
                    nn::gate_residual_in_place(s, v, &v_from_a, Some(vg))?;
                    nn::gate_residual_in_place(s, a, &a_from_v, Some(ag))?;
                }
                aud_ff = Some((ap[6].clone(), ap[7].clone(), ap[8].clone()));
            } else if let (Some(v), Some((_, vis_out_t, gate_v, _, _, _))) = (vis.as_deref_mut(), vis_saved.as_ref()) {
                nn::gate_residual_in_place(s, v, vis_out_t, Some(gate_v))?;
            }
            if let (Some(v), Some((_, _, _, s0, s1, g))) = (vis, vis_saved) {
                let h = self.video.ff_norm.forward_adaln(s, v, &s0, &s1)?;
                nn::gate_residual_in_place(s, v, &self.video.ffn.forward(s, &h)?, Some(&g))?;
            }
            if let (Some(a), Some((s0, s1, g))) = (aud, aud_ff) {
                let h = self.audio.ff_norm.forward_adaln(s, a, &s0, &s1)?;
                nn::gate_residual_in_place(s, a, &self.audio.ffn.forward(s, &h)?, Some(&g))?;
            }
            Ok(())
        })
    }
}

#[derive(Debug, Clone)]
struct UlyssesShared {
    visual_in: Linear,
    type_embs: Option<WeightTensor>,
    audio_in: UlyssesTextEmb,
    video_time: UlyssesTimeEmb,
    audio_time: UlyssesTimeEmb,
    video_text: UlyssesTextEmb,
    audio_text: UlyssesTextEmb,
    video_pooled: UlyssesTextEmb,
    audio_pooled: UlyssesTextEmb,
    video_text_blocks: Vec<UlyssesTextBlock>,
    audio_text_blocks: Vec<UlyssesTextBlock>,
    out_v_mod: UlyssesMod,
    out_v_norm: LayerNorm,
    out_v_lin: Linear,
    out_a_mod: UlyssesMod,
    out_a_norm: LayerNorm,
    out_a_lin: Linear,
}

impl UlyssesShared {
    fn load(w: &WeightLoader, cfg: &Kandinsky6Config) -> strassen::Result<Self> {
        let mut vt_blocks = Vec::with_capacity(cfg.num_text_blocks);
        let mut at_blocks = Vec::with_capacity(cfg.num_text_blocks);
        for i in 0..cfg.num_text_blocks {
            vt_blocks.push(UlyssesTextBlock::load(
                &w.pp("video_text_transformer_blocks").pp(i.to_string()),
                cfg.model_dim,
                cfg.time_dim,
                cfg.ff_dim,
                cfg.head_dim(),
            )?);
            at_blocks.push(UlyssesTextBlock::load(
                &w.pp("audio_text_transformer_blocks").pp(i.to_string()),
                cfg.model_dim_a,
                cfg.time_dim_a,
                cfg.ff_dim_a,
                cfg.head_dim_a(),
            )?);
        }
        Ok(Self {
            visual_in: w.pp("visual_embeddings").linear_bias("in_layer", cfg.visual_patch_in_dim(), cfg.model_dim)?,
            type_embs: (cfg.visual_token_type_num_embeddings > 0)
                .then(|| w.tensor("visual_token_type_embeddings.weight", [cfg.visual_token_type_num_embeddings, cfg.model_dim]))
                .transpose()?,
            audio_in: UlyssesTextEmb::load(&w.pp("audio_embeddings"), cfg.in_audio_dim, cfg.model_dim_a)?,
            video_time: UlyssesTimeEmb::load(&w.pp("video_time_embeddings"), cfg.model_dim, cfg.time_dim)?,
            audio_time: UlyssesTimeEmb::load(&w.pp("audio_time_embeddings"), cfg.model_dim_a, cfg.time_dim_a)?,
            video_text: UlyssesTextEmb::load(&w.pp("video_text_embeddings"), cfg.in_text_dim, cfg.model_dim)?,
            audio_text: UlyssesTextEmb::load(&w.pp("audio_text_embeddings"), cfg.in_text_dim, cfg.model_dim_a)?,
            video_pooled: UlyssesTextEmb::load(&w.pp("video_pooled_text_embeddings"), cfg.in_text_dim2, cfg.time_dim)?,
            audio_pooled: UlyssesTextEmb::load(&w.pp("audio_pooled_text_embeddings"), cfg.in_text_dim2, cfg.time_dim_a)?,
            video_text_blocks: vt_blocks,
            audio_text_blocks: at_blocks,
            out_v_mod: UlyssesMod::load(&w.pp("out_layer").pp("modulation"), cfg.time_dim, 2 * cfg.model_dim)?,
            out_v_norm: LayerNorm::no_affine(cfg.model_dim, LAYER_NORM_EPS),
            out_v_lin: w.pp("out_layer").linear_bias("out_layer", cfg.model_dim, cfg.visual_patch_out_dim())?,
            out_a_mod: UlyssesMod::load(&w.pp("audio_out_layer").pp("modulation"), cfg.time_dim_a, 2 * cfg.model_dim_a)?,
            out_a_norm: LayerNorm::no_affine(cfg.model_dim_a, LAYER_NORM_EPS),
            out_a_lin: w.pp("audio_out_layer").linear_bias("out_layer", cfg.model_dim_a, cfg.out_audio_dim)?,
        })
    }
}

/// Distributed (`world_size > 1`) Ulysses Sequence Parallelism CrossDiT runner.
pub(crate) struct Kandinsky6UlyssesDit {
    config: Kandinsky6Config,
    shared: PinnedModule<UlyssesShared>,
    blocks: StreamedBlocks<UlyssesFusedBlock>,
    loras: Arc<LoraSet>,
    yield_gate: Option<Arc<StepYieldGate>>,
}

impl Kandinsky6UlyssesDit {
    pub(crate) fn load(config: &Kandinsky6Config, w: WeightLoader) -> Result<Self> {
        config.validate()?;
        let shared = w.pinned_group("pinned_shared", |g| UlyssesShared::load(g, config))?;
        let blocks = w.streamed_blocks(
            config.num_visual_blocks,
            |i| format!("visual_transformer_blocks.{i}"),
            |i, g| UlyssesFusedBlock::load(&g.pp(format!("visual_transformer_blocks.{i}")), config),
        )?;
        Ok(Self {
            config: config.clone(),
            shared,
            blocks,
            loras: LoraSet::empty_arc(),
            yield_gate: None,
        })
    }

    pub(crate) fn set_loras(&mut self, loras: Arc<LoraSet>) {
        self.loras = loras;
    }

    pub(crate) fn set_yield_gate(&mut self, gate: Option<Arc<StepYieldGate>>) {
        self.yield_gate = gate;
    }

    fn compact_text(ctx: &StepCtx, embeds: &Tensor, mask: Option<&[Vec<bool>]>) -> Result<Tensor> {
        let Some(m) = mask else {
            return Ok(embeds.clone());
        };
        let (b, s, d) = (embeds.dim(0)?, embeds.dim(1)?, embeds.dim(2)?);
        if b == 1 && m.len() == 1 && m[0].len() == s {
            let valid: Vec<usize> = m[0]
                .iter()
                .enumerate()
                .filter_map(|(i, &ok)| ok.then_some(i))
                .collect();
            if valid.len() == s {
                return Ok(embeds.clone());
            }
            let kept = if valid.is_empty() { vec![0] } else { valid };
            let host = ctx.to_host_f32(embeds)?;
            let mut out = Vec::with_capacity(kept.len() * d);
            for &idx in &kept {
                out.extend_from_slice(&host[idx * d..(idx + 1) * d]);
            }
            return Ok(ctx.from_host_f32_as_bf16(&out, [1, kept.len(), d])?);
        }
        Ok(embeds.clone())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step(
        &mut self,
        ctx: &mut StepCtx,
        vis_cond_f32: Option<(&[f32], [usize; 5])>,
        aud_f32: Option<(&[f32], usize)>,
        proj: &(Tensor, Tensor, Tensor, Tensor),
        t_v: f32,
        t_a: f32,
        vis_rope: Option<&RopeTable>,
        aud_rope: Option<&RopeTable>,
        txt_rope_v: &RopeTable,
        txt_rope_a: &RopeTable,
        token_type_ids: Option<&[usize]>,
    ) -> Result<(Option<Vec<f32>>, Option<Vec<f32>>)> {
        let cfg = &self.config;
        let (vis_full, vis_grid, aud_full, v_te, a_te, v_tm, a_tm) = self.shared.with_pinned(ctx, |sh| {
            let (v_te, v_tm) = if vis_cond_f32.is_some() {
                let mut tm = sh.video_time.forward(ctx, &[t_v])?;
                nn::add_in_place(ctx, &mut tm, &proj.1)?;
                let mut te = ctx.alloc_like(&proj.0)?;
                nn::copy_into(ctx, &proj.0, &mut te)?;
                for (idx, blk) in sh.video_text_blocks.iter().enumerate() {
                    blk.forward_in_place(ctx, &mut te, &tm, txt_rope_v, idx)?;
                }
                (Some(te), Some(tm))
            } else {
                (None, None)
            };
            let (a_te, a_tm) = if aud_f32.is_some() {
                let mut tm = sh.audio_time.forward(ctx, &[t_a])?;
                nn::add_in_place(ctx, &mut tm, &proj.3)?;
                let mut te = ctx.alloc_like(&proj.2)?;
                nn::copy_into(ctx, &proj.2, &mut te)?;
                for (idx, blk) in sh.audio_text_blocks.iter().enumerate() {
                    blk.forward_in_place(ctx, &mut te, &tm, txt_rope_a, idx)?;
                }
                (Some(te), Some(tm))
            } else {
                (None, None)
            };
            let (vis_emb, vis_grid) = if let Some((v_vals, v_shape)) = vis_cond_f32 {
                let (patched, grid) = patchify_visual_f32(v_vals, v_shape, cfg.patch_size)
                    .map_err(|e| strassen::Error::Config(e.to_string()))?;
                let [tp, hp, wp] = grid;
                let p_t = ctx.from_host_f32_as_bf16(&patched, [v_shape[0], tp * hp * wp, cfg.visual_patch_in_dim()])?;
                let mut emb = sh.visual_in.forward(ctx, &p_t)?;
                if let (Some(type_ids), Some(table)) = (token_type_ids, sh.type_embs.as_ref()) {
                    let tbl = ctx.to_host_f32(table.as_tensor())?;
                    let d = cfg.model_dim;
                    let sp = hp * wp;
                    let mut add_buf = vec![0.0_f32; tp * sp * d];
                    for (ti, &tid) in type_ids.iter().enumerate() {
                        let r = tid.min(cfg.visual_token_type_num_embeddings - 1);
                        let src = &tbl[r * d..(r + 1) * d];
                        for s_idx in 0..sp {
                            let tok = ti * sp + s_idx;
                            add_buf[tok * d..(tok + 1) * d].copy_from_slice(src);
                        }
                    }
                    let add_t = ctx.from_host_f32_as_bf16(&add_buf, [1, tp * sp, d])?;
                    nn::add_in_place(ctx, &mut emb, &add_t)?;
                }
                (Some(emb), Some(grid))
            } else {
                (None, None)
            };
            let aud_emb = if let Some((a_vals, a_len)) = aud_f32 {
                let a_t = ctx.from_host_f32_as_bf16(a_vals, [1, a_len, cfg.in_audio_dim])?;
                Some(sh.audio_in.forward(ctx, &a_t)?)
            } else {
                None
            };
            Ok((vis_emb, vis_grid, aud_emb, v_te, a_te, v_tm, a_tm))
        })?;

        let pg = ctx
            .dist()
            .filter(|p| p.is_distributed())
            .cloned()
            .ok_or_else(|| {
                Kandinsky6Error::Config(
                    "Kandinsky6UlyssesDit requires an active distributed ProcessGroup (world_size > 1)"
                        .into(),
                )
            })?;
        let world_size = pg.world_size();
        let rank = pg.rank();
        let v_tok = vis_full.as_ref().map_or(0, |t| t.dim(1).unwrap_or(0));
        let a_tok = aud_full.as_ref().map_or(0, |t| t.dim(1).unwrap_or(0));
        let v_plan = (v_tok > 0)
            .then(|| UlyssesPlan::new(world_size, v_tok, cfg.num_heads(), cfg.head_dim()))
            .transpose()?;
        let a_plan = (a_tok > 0)
            .then(|| UlyssesPlan::new(world_size, a_tok, cfg.num_heads_a(), cfg.head_dim_a()))
            .transpose()?;

        let mut vis_local = match (vis_full.as_ref(), v_plan.as_ref()) {
            (Some(v), Some(vp)) => Some(v.narrow(1, vp.seq_offset(rank), vp.seq_count(rank))?.contiguous(ctx)?),
            _ => None,
        };
        let mut aud_local = match (aud_full.as_ref(), a_plan.as_ref()) {
            (Some(a), Some(ap)) => Some(a.narrow(1, ap.seq_offset(rank), ap.seq_count(rank))?.contiguous(ctx)?),
            _ => None,
        };
        let vis_rope_local = match (vis_rope, v_plan.as_ref()) {
            (Some(vr), Some(vp)) => Some(vr.slice(vp.seq_offset(rank)..vp.seq_offset(rank) + vp.seq_count(rank))?),
            _ => None,
        };
        let aud_rope_local = match (aud_rope, a_plan.as_ref()) {
            (Some(ar), Some(ap)) => Some(ar.slice(ap.seq_offset(rank)..ap.seq_offset(rank) + ap.seq_count(rank))?),
            _ => None,
        };

        self.blocks.for_each(ctx, None, |s, idx, blk| {
            blk.forward_in_place(
                s,
                vis_local.as_mut(),
                aud_local.as_mut(),
                v_te.as_ref(),
                a_te.as_ref(),
                v_tm.as_ref(),
                a_tm.as_ref(),
                vis_rope_local.as_ref(),
                aud_rope_local.as_ref(),
                idx,
                v_tok,
                a_tok,
            )
        })?;

        let v_gathered = match (vis_local.as_ref(), v_plan.as_ref()) {
            (Some(vl), Some(vp)) => Some(ctx.all_gather_sequence_ragged_dim(vl, 1, vp.seq_counts())?),
            _ => None,
        };
        let a_gathered = match (aud_local.as_ref(), a_plan.as_ref()) {
            (Some(al), Some(ap)) => Some(ctx.all_gather_sequence_ragged_dim(al, 1, ap.seq_counts())?),
            _ => None,
        };

        let (v_raw, a_raw) = self.shared.with_pinned(ctx, |sh| {
            let vo = if let (Some(v), Some([tp, hp, wp]), Some(tm)) = (v_gathered.as_ref(), vis_grid, v_tm.as_ref()) {
                let p = split_mod(ctx, &sh.out_v_mod.forward(ctx, tm)?, &[cfg.model_dim; 2])?;
                let proj_t = sh.out_v_lin.forward(ctx, &sh.out_v_norm.forward_adaln(ctx, v, &p[0], &p[1])?)?;
                let proj_f32 = ctx.to_host_f32(&proj_t)?;
                let unpatched = unpatchify_visual_f32(&proj_f32, 1, tp, hp, wp, cfg.out_visual_dim, cfg.patch_size);
                Some((unpatched, [1, tp * cfg.patch_size[0], hp * cfg.patch_size[1], wp * cfg.patch_size[2], cfg.out_visual_dim]))
            } else {
                None
            };
            let ao = if let (Some(a), Some(tm)) = (a_gathered.as_ref(), a_tm.as_ref()) {
                let p = split_mod(ctx, &sh.out_a_mod.forward(ctx, tm)?, &[cfg.model_dim_a; 2])?;
                let h1 = sh.out_a_norm.forward_adaln(ctx, a, &p[0], &p[1])?;
                let h2 = sh.out_a_norm.forward(ctx, &h1)?;
                let out_t = sh.out_a_lin.forward(ctx, &h2)?;
                let a_len = out_t.dim(1)?;
                Some((ctx.to_host_f32(&out_t)?, [1, a_len, cfg.out_audio_dim]))
            } else {
                None
            };
            Ok((vo, ao))
        })?;

        let v_out = match v_raw {
            Some((vals, shape)) => Some(if let Some(ng) = cfg.piflow_n_grid {
                reshape_piflow_grid_first_f32(&vals, &shape, ng)?.0
            } else {
                vals
            }),
            None => None,
        };
        let a_out = match a_raw {
            Some((vals, shape)) => Some(if let Some(ng) = cfg.piflow_n_grid {
                reshape_piflow_grid_first_f32(&vals, &shape, ng)?.0
            } else {
                vals
            }),
            None => None,
        };
        Ok((v_out, a_out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate<F>(
        &mut self,
        ctx: &mut StepCtx,
        params: &Kandinsky6GenerateParams,
        text: &Kandinsky6TextConditioning,
        media: &Kandinsky6ConditioningMedia,
        video_vae: Option<&AutoencoderKLHunyuanVideo>,
        audio_vae: Option<&MmaudioVae>,
        vocoder: Option<&MmaudioBigVganVocoder>,
        mel_converter: Option<&MelConverter44k>,
        mut on_step: F,
    ) -> Result<Kandinsky6Output>
    where
        F: FnMut(usize, usize),
    {
        if !params.width.is_multiple_of(KANDINSKY6_SPATIAL_STRIDE)
            || !params.height.is_multiple_of(KANDINSKY6_SPATIAL_STRIDE)
        {
            return Err(Kandinsky6Error::Config(format!(
                "width ({}) and height ({}) must be multiples of {KANDINSKY6_SPATIAL_STRIDE}",
                params.width, params.height
            )));
        }
        let cfg = self.config.clone();
        let snapped_frames = snap_video_frames(params.num_frames);
        let mut t_gen = video_latent_frames(snapped_frames);
        let mut h_lat = (params.height / KANDINSKY6_VAE_SPATIAL_STRIDE) as usize;
        let mut w_lat = (params.width / KANDINSKY6_VAE_SPATIAL_STRIDE) as usize;
        let (c_v, c_a) = (cfg.in_visual_dim, cfg.in_audio_dim);
        let sample_video = params.mode != Kandinsky6Mode::V2a;
        let use_audio = params.mode != Kandinsky6Mode::T2v;
        let sample_audio = use_audio && params.mode != Kandinsky6Mode::A2v;

        let (refs_thwc, ref_count) = match params.mode {
            Kandinsky6Mode::I2av | Kandinsky6Mode::Flf2av => {
                let lat = media.ref_image_latents.as_ref().ok_or_else(|| {
                    Kandinsky6Error::Config("distributed I2AV/FLF2AV requires pre-encoded ref_image_latents".into())
                })?;
                (Some(ctx.to_host_f32(lat)?), lat.dim(1)?)
            }
            _ => (None, 0),
        };
        let mut video_latents = if params.mode == Kandinsky6Mode::V2a {
            let lat = media.ref_video_latent.as_ref().ok_or_else(|| {
                Kandinsky6Error::Config("distributed V2A requires pre-encoded ref_video_latent".into())
            })?;
            t_gen = lat.dim(1)?;
            h_lat = lat.dim(2)?;
            w_lat = lat.dim(3)?;
            ctx.to_host_f32(lat)?
        } else {
            let mut noise = seeded_gaussian_f32(params.seed, (t_gen + ref_count) * h_lat * w_lat * c_v);
            if let Some(ref refs) = refs_thwc {
                restore_tail_references_in_place(&mut noise, refs, t_gen + ref_count, h_lat, w_lat, c_v, ref_count);
            }
            noise
        };
        let (hp, wp, t_total) = (h_lat / cfg.patch_size[1], w_lat / cfg.patch_size[2], t_gen + ref_count);
        let token_type_ids = (ref_count > 0).then(|| {
            let mut ids = vec![0usize; t_total];
            for slot in ids.iter_mut().skip(t_gen) {
                *slot = 1;
            }
            ids
        });
        let (mut audio_latents, a_len) = if !use_audio {
            (None, 0)
        } else if params.mode == Kandinsky6Mode::A2v {
            let lat = media.ref_audio_latent.as_ref().ok_or_else(|| {
                Kandinsky6Error::Config("distributed A2V requires pre-encoded ref_audio_latent".into())
            })?;
            let _ = mel_converter;
            (Some(ctx.to_host_f32(lat)?), lat.dim(1)?)
        } else {
            let al = audio_latent_frames(t_gen, params.fps);
            (Some(seeded_gaussian_f32(params.seed.wrapping_add(1), al * c_a)), al)
        };

        let vis_rope = build_video_rope(ctx, t_gen, hp, wp, cfg.axes_dims, cfg.scale_factor, ref_count)?;
        let aud_rope = use_audio
            .then(|| build_audio_rope(ctx, a_len, cfg.head_dim_a(), cfg.audio_freqs_scaling))
            .transpose()?;
        let cond_q = Self::compact_text(ctx, &text.qwen_embeds, text.attention_mask.as_deref())?;
        let s_txt = cond_q.dim(1)?;
        let txt_rope_v = build_text_rope(ctx, s_txt, cfg.head_dim())?;
        let txt_rope_a = build_text_rope(ctx, s_txt, cfg.head_dim_a())?;

        let prev_loras = Arc::clone(ctx.loras());
        ctx.set_loras(Arc::clone(&self.loras));
        let denoise_res: Result<()> = (|| {
            let project = |ctx: &StepCtx, q: &Tensor, c: &Tensor| -> Result<(Tensor, Tensor, Tensor, Tensor)> {
                let (b, s) = (q.dim(0)?, q.dim(1)?);
                let mut vt = ctx.alloc_persistent([b, s, cfg.model_dim], DType::Bf16)?;
                let mut vp = ctx.alloc_persistent([b, cfg.time_dim], DType::Bf16)?;
                let mut at = ctx.alloc_persistent([b, s, cfg.model_dim_a], DType::Bf16)?;
                let mut ap = ctx.alloc_persistent([b, cfg.time_dim_a], DType::Bf16)?;
                ctx.scope(|sc| {
                    let qb = nn::to_dtype(sc, q, DType::Bf16)?;
                    let cb = nn::to_dtype(sc, c, DType::Bf16)?;
                    self.shared.with_pinned(sc, |sh| {
                        nn::copy_into(sc, &sh.video_text.forward(sc, &qb)?, &mut vt)?;
                        nn::copy_into(sc, &sh.video_pooled.forward(sc, &cb)?, &mut vp)?;
                        nn::copy_into(sc, &sh.audio_text.forward(sc, &qb)?, &mut at)?;
                        nn::copy_into(sc, &sh.audio_pooled.forward(sc, &cb)?, &mut ap)?;
                        Ok(())
                    })
                })?;
                Ok((vt, vp, at, ap))
            };
            let proj_cond = project(ctx, &cond_q, &text.clip_pooled)?;
            let use_cfg = !cfg.is_piflow() && params.guidance_scale > 1.0001;
            let uncond_proj = if use_cfg {
                let nq = Self::compact_text(
                    ctx,
                    text.neg_qwen_embeds.as_ref().ok_or_else(|| {
                        Kandinsky6Error::Config("Base CFG > 1.0 requires neg_qwen_embeds".into())
                    })?,
                    text.neg_attention_mask.as_deref(),
                )?;
                let nc = text.neg_clip_pooled.as_ref().ok_or_else(|| {
                    Kandinsky6Error::Config("Base CFG > 1.0 requires neg_clip_pooled".into())
                })?;
                let sn = nq.dim(1)?;
                let nrv = build_text_rope(ctx, sn, cfg.head_dim())?;
                let nra = build_text_rope(ctx, sn, cfg.head_dim_a())?;
                Some((project(ctx, &nq, nc)?, nrv, nra))
            } else {
                None
            };

            let steps = params.steps.max(1);
            let active_gate = self.yield_gate.clone();
            let _yield_guard = active_gate.as_ref().map(|g| g.enter_loop());
            let cancel_tok = Arc::clone(ctx.cancel_token());
            let vis_shape = [1, t_total, h_lat, w_lat, cfg.visual_input_channels()];

            if let Some(n_grid) = cfg.piflow_n_grid {
                let sampler = PiflowSampler {
                    shift: params.shift,
                    ..PiflowSampler::default_kandinsky6()
                };
                for (i, seg) in sampler.segments(steps)?.iter().enumerate() {
                    ctx.check_cancelled()?;
                    ctx.begin_step();
                    let cond_in = build_visual_cond_input(&video_latents, t_total, h_lat, w_lat, c_v, ref_count, cfg.visual_cond);
                    let t_v = if sample_video { seg.dit_timestep } else { 0.0 };
                    let t_a = if sample_audio { seg.dit_timestep } else { 0.0 };
                    let (v_u, a_u) = self.forward_step(
                        ctx,
                        Some((&cond_in, vis_shape)),
                        audio_latents.as_deref().map(|a| (a, a_len)),
                        &proj_cond,
                        t_v,
                        t_a,
                        Some(&vis_rope),
                        aud_rope.as_ref(),
                        &txt_rope_v,
                        &txt_rope_a,
                        token_type_ids.as_deref(),
                    )?;
                    if sample_video && let Some(u_v) = v_u {
                        sampler.step_segment(&mut video_latents, &u_v, n_grid, seg)?;
                        if let Some(ref refs) = refs_thwc {
                            restore_tail_references_in_place(&mut video_latents, refs, t_total, h_lat, w_lat, c_v, ref_count);
                        }
                    }
                    if sample_audio && let (Some(a_lat), Some(u_a)) = (audio_latents.as_mut(), a_u) {
                        sampler.step_segment(a_lat, &u_a, n_grid, seg)?;
                    }
                    on_step(i + 1, steps);
                    if let Some(ref gate) = active_gate && i + 1 < steps {
                        let engine = Arc::clone(ctx.engine());
                        gate.maybe_yield_at_step_boundary_with(i, Some(&cancel_tok), &mut (), |_| { engine.sync_compute()?; Ok(0) }, |_| Ok(()))?;
                    }
                }
            } else {
                let sampler = FlowMatchEulerSampler {
                    shift: params.shift,
                    ..FlowMatchEulerSampler::default_kandinsky6()
                };
                let sigmas = sampler.sigmas(steps);
                for i in 0..steps {
                    ctx.check_cancelled()?;
                    ctx.begin_step();
                    let ts = sampler.timestep_from_sigma(sigmas[i]);
                    let t_v = if sample_video { ts } else { 0.0 };
                    let t_a = if sample_audio { ts } else { 0.0 };
                    let cond_in = build_visual_cond_input(&video_latents, t_total, h_lat, w_lat, c_v, ref_count, cfg.visual_cond);
                    let (vc, ac) = self.forward_step(
                        ctx,
                        Some((&cond_in, vis_shape)),
                        audio_latents.as_deref().map(|a| (a, a_len)),
                        &proj_cond,
                        t_v,
                        t_a,
                        Some(&vis_rope),
                        aud_rope.as_ref(),
                        &txt_rope_v,
                        &txt_rope_a,
                        token_type_ids.as_deref(),
                    )?;
                    let uncond = if let Some((pu, nrv, nra)) = uncond_proj.as_ref() {
                        Some(self.forward_step(
                            ctx,
                            Some((&cond_in, vis_shape)),
                            audio_latents.as_deref().map(|a| (a, a_len)),
                            pu,
                            t_v,
                            t_a,
                            Some(&vis_rope),
                            aud_rope.as_ref(),
                            nrv,
                            nra,
                            token_type_ids.as_deref(),
                        )?)
                    } else {
                        None
                    };
                    if sample_video && let Some(vc_v) = vc {
                        let vel = if let Some(vu_v) = uncond.as_ref().and_then(|u| u.0.as_ref()) {
                            FlowMatchEulerSampler::cfg_blend_named(strassen::diffusion::CfgArgs {
                                cond: &vc_v,
                                uncond: vu_v,
                                scale: params.guidance_scale,
                            })?
                        } else {
                            vc_v
                        };
                        FlowMatchEulerSampler::step_in_place(&mut video_latents, &vel, sigmas[i], sigmas[i + 1])?;
                        if let Some(ref refs) = refs_thwc {
                            restore_tail_references_in_place(&mut video_latents, refs, t_total, h_lat, w_lat, c_v, ref_count);
                        }
                    }
                    if sample_audio && let (Some(a_lat), Some(ac_v)) = (audio_latents.as_mut(), ac) {
                        let vel = if let Some(au_v) = uncond.as_ref().and_then(|u| u.1.as_ref()) {
                            FlowMatchEulerSampler::cfg_blend_named(strassen::diffusion::CfgArgs {
                                cond: &ac_v,
                                uncond: au_v,
                                scale: params.guidance_scale,
                            })?
                        } else {
                            ac_v
                        };
                        FlowMatchEulerSampler::step_in_place(a_lat, &vel, sigmas[i], sigmas[i + 1])?;
                    }
                    on_step(i + 1, steps);
                    if let Some(ref gate) = active_gate && i + 1 < steps {
                        let engine = Arc::clone(ctx.engine());
                        gate.maybe_yield_at_step_boundary_with(i, Some(&cancel_tok), &mut (), |_| { engine.sync_compute()?; Ok(0) }, |_| Ok(()))?;
                    }
                }
            }
            drop(_yield_guard);
            Ok(())
        })();
        ctx.set_loras(prev_loras);
        denoise_res?;

        video_latents.truncate(t_gen * h_lat * w_lat * c_v);
        let is_rank0 = ctx.rank() == 0;
        let video_rgb8 = if is_rank0 && params.decode_video && let Some(vae) = video_vae {
            let v_thwc = ctx.from_host_f32(&video_latents, [1, t_gen, h_lat, w_lat, c_v])?;
            let dec = vae.decode(ctx, &v_thwc.permute(&[0, 4, 1, 2, 3])?.contiguous(ctx)?)?;
            let (dt, dh, dw) = (dec.dim(2)?, dec.dim(3)?, dec.dim(4)?);
            Some(video_ncthw_f32_to_rgb8(&ctx.to_host_f32(&dec)?, dt, dh, dw))
        } else {
            None
        };
        let audio_pcm_f32 = if is_rank0 && params.decode_audio && let (Some(a_lat), Some(avae), Some(voc)) = (&audio_latents, audio_vae, vocoder) {
            let a_t = ctx.from_host_f32(a_lat, [1, a_len, c_a])?;
            let mel = avae.decode_to_mel(ctx, &a_t)?;
            Some(ctx.to_host_f32(&voc.forward(ctx, &mel)?)?)
        } else {
            None
        };
        let out_frames = if t_gen > 0 { ((t_gen - 1) * (KANDINSKY6_VAE_TEMPORAL_STRIDE as usize) + 1) as u32 } else { snapped_frames };
        Ok(Kandinsky6Output {
            video_latents,
            video_latent_shape: [1, t_gen, h_lat, w_lat, c_v],
            audio_latent_shape: audio_latents.as_ref().map(|_| [1, a_len, c_a]),
            audio_latents,
            video_rgb8,
            video_width: (w_lat * KANDINSKY6_VAE_SPATIAL_STRIDE as usize) as u32,
            video_height: (h_lat * KANDINSKY6_VAE_SPATIAL_STRIDE as usize) as u32,
            video_frames: out_frames,
            audio_pcm_f32,
            audio_sample_rate: KANDINSKY6_AUDIO_SAMPLE_RATE,
            fps: params.fps,
            seed: params.seed,
        })
    }
}
