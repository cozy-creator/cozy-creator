//! Kandinsky 6.0 Dual-Stream CrossDiT (`DiffusionTransformer3D` / `PiFlowDiffusionTransformer3D`),
//! built cleanly on `strassen::v1` (`#![forbid(unsafe_code)]`) with [`StreamedBlocks`] and
//! [`StepGraph`] capture across the 32 (Lite 3B) or 60 (Pro 29B) fused blocks.
//!
//! Preserves every upstream numerical parity detail from `kandinsky/core/components/dit.py`:
//! - Sinusoidal time embeddings (`cos` first, then `sin`, `max_period = 10000.0`) + FP32 MLP.
//! - Separate video & audio text branches (`num_text_blocks = 2` Lite / `4` Pro), exact erf GELU
//!   bias-free FFN (`FeedForward.net.{0.proj, 2}`).
//! - `FusedTransformerDecoderBlock` exact ordering:
//!   1. Video Self-Attention
//!   2. Video -> Text Cross-Attention (DEFER residual add; save `vis_pre_ca` for A->V!)
//!   3. Audio Self-Attention + Audio -> Text Cross-Attention (save `aud_pre_ca` for V->A!)
//!   4. Bidirectional V<->A Cross-Modal Attention:
//!      - `va_modulation(t_v)` -> `[D_v, D_v, D_a]`, `av_modulation(t_a)` -> `[D_a, D_a, D_v]`
//!      - Deferred video text-CA residual added BEFORE `va_normalization`
//!      - `va_cross_attention(Q=vis_for_va, KV=aud_pre_ca, rope_q=vis_rope, rope_kv=aud_rope)`
//!      - `av_cross_attention(Q=aud_for_av, KV=vis_pre_ca, rope_q=aud_rope, rope_kv=vis_rope)`
//!      - Swapped gates (`cross_gates=True`): `vis += av_gate * vis_from_aud`, `aud += va_gate * aud_from_vis`
//!   5. Video & Audio FFN
//! - Video `OutLayer` unpatchify order `(B, T, H/2, W/2, out_visual_dim, pT, pH, pW)` -> `(B, T, H, W, C)`.
//! - Audio `OutLayerAudio` **double affine-free `LayerNorm`** (`norm(AdaLN(norm, aud, scale, shift))`).
//! - Optional PiFlow grid reshape (`n_grid = 10`): `[B, ..., n_grid * C]` -> `[B, n_grid, ..., C]`.

use strassen::ctx::StepCtx;
use strassen::graph::{StepGraph, geometry_hash};
use strassen::dist::UlyssesPlan;
use strassen::nn::{
    self, AttnSpec, Attention, LayerNorm, Linear, RMSNorm, RopeLayout, RopeTable, UlyssesMode,
};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightManifest, WeightTensor};

use crate::config::Kandinsky6Config;
use crate::{Kandinsky6Error, Result};

const LAYER_NORM_EPS: f32 = 1e-5;
const RMS_NORM_EPS: f32 = 1e-6;

// ============================================================================
// Sinusoidal Time Embeddings & RoPE Builders
// ============================================================================

/// Compute Kandinsky 6.0 sinusoidal timestep embedding (`cos` first, then `sin`, FP32):
/// `omega_k = exp(-ln(10000) * k / (dim / 2))`, output `[batch, dim]`.
pub fn sinusoidal_time_embedding_f32(times: &[f32], dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let max_period_ln = 10_000.0_f64.ln();
    let freqs: Vec<f64> = (0..half)
        .map(|k| (-max_period_ln * (k as f64) / (half as f64)).exp())
        .collect();
    let mut out = Vec::with_capacity(times.len() * dim);
    for &t in times {
        let tf = f64::from(t);
        for &w in &freqs {
            out.push((tf * w).cos() as f32);
        }
        for &w in &freqs {
            out.push((tf * w).sin() as f32);
        }
    }
    out
}

/// Build Kandinsky 6.0 3D Video Interleaved RoPE table for `(t_gen, h_patch, w_patch)` with
/// `scale_factor` (typically `(1.0, 2.0, 2.0)`) and optional `tail_ref_count` (`0`, `1`, or `2`
/// appended reference frames for I2AV / FLF2AV `tail_cond_first_frame`).
pub fn build_video_3d_rope(
    ctx: &StepCtx,
    t_gen: usize,
    h_patch: usize,
    w_patch: usize,
    axes_dims: [usize; 3],
    scale_factor: [f64; 3],
    tail_ref_count: usize,
) -> Result<RopeTable> {
    if t_gen == 0 || h_patch == 0 || w_patch == 0 {
        return Err(Kandinsky6Error::Config(format!(
            "build_video_3d_rope requires positive (t, h_p, w_p), got ({t_gen}, {h_patch}, {w_patch})"
        )));
    }
    if tail_ref_count > 2 {
        return Err(Kandinsky6Error::Config(format!(
            "tail_ref_count must be 0, 1, or 2, got {tail_ref_count}"
        )));
    }
    let mut t_positions: Vec<usize> = (0..t_gen).collect();
    if tail_ref_count == 1 {
        t_positions.push(0);
    } else if tail_ref_count == 2 {
        t_positions.push(0);
        t_positions.push(t_gen.saturating_sub(1));
    }

    let total = t_positions.len() * h_patch * w_patch;
    let mut positions = Vec::with_capacity(total);
    for &t in &t_positions {
        let tf = (t as f64 / scale_factor[0]) as f32;
        for h in 0..h_patch {
            let hf = (h as f64 / scale_factor[1]) as f32;
            for w in 0..w_patch {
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

/// Build Kandinsky 6.0 1D Audio Interleaved RoPE table (`pos * get_freqs(head_dim_a/2, 10000) * audio_freqs_scaling`).
pub fn build_audio_1d_rope(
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

/// Build Kandinsky 6.0 1D Text Interleaved RoPE table (`max_period = 10000.0`).
pub fn build_text_1d_rope(ctx: &StepCtx, text_len: usize, head_dim: usize) -> Result<RopeTable> {
    Ok(RopeTable::from_1d(
        ctx,
        text_len,
        head_dim,
        10_000.0,
        RopeLayout::Interleaved,
    )?)
}

/// Build an additive SDPA attention bias tensor `[B, 1, 1, S_k]` from boolean key masks (`true` = valid,
/// `false` = masked to `-1e9`). Returns `None` if all keys are valid.
pub fn build_text_attn_bias(ctx: &StepCtx, mask: &[Vec<bool>]) -> Result<Option<Tensor>> {
    if mask.is_empty() {
        return Ok(None);
    }
    let batch = mask.len();
    let sk = mask[0].len();
    if mask.iter().all(|row| row.iter().all(|&v| v)) {
        return Ok(None);
    }
    let mut bias = Vec::with_capacity(batch * sk);
    for row in mask {
        if row.len() != sk {
            return Err(Kandinsky6Error::Config(format!(
                "attention mask row length ({}) != {sk}",
                row.len()
            )));
        }
        for &valid in row {
            bias.push(if valid { 0.0f32 } else { -1.0e9_f32 });
        }
    }
    Ok(Some(ctx.from_host_f32(&bias, [batch, 1, 1, sk])?))
}

// ============================================================================
// Submodules
// ============================================================================

#[derive(Debug, Clone)]
struct TimeEmbeddings {
    model_dim: usize,
    linear_1: Linear,
    linear_2: Linear,
}

impl TimeEmbeddings {
    fn load(w: &WeightLoader, model_dim: usize, time_dim: usize) -> strassen::Result<Self> {
        let te = w.pp("timestep_embedder");
        Ok(Self {
            model_dim,
            linear_1: te.linear_bias("linear_1", model_dim, time_dim)?,
            linear_2: te.linear_bias("linear_2", time_dim, time_dim)?,
        })
    }

    fn forward(&self, ctx: &StepCtx, times: &[f32]) -> strassen::Result<Tensor> {
        let b = times.len();
        let sin_f32 = sinusoidal_time_embedding_f32(times, self.model_dim);
        let sin_t = ctx.from_host_f32_as_bf16(&sin_f32, [b, self.model_dim])?;
        let h1 = self.linear_1.forward(ctx, &sin_t)?;
        let h1 = nn::silu(ctx, &h1)?;
        self.linear_2.forward(ctx, &h1)
    }
}

#[derive(Debug, Clone)]
struct TextEmbeddings {
    in_layer: Linear,
    norm: LayerNorm,
}

impl TextEmbeddings {
    fn load(w: &WeightLoader, in_dim: usize, out_dim: usize) -> strassen::Result<Self> {
        Ok(Self {
            in_layer: w.linear_bias("in_layer", in_dim, out_dim)?,
            norm: w.layer_norm("norm", out_dim, LAYER_NORM_EPS, true)?,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let h = self.in_layer.forward(ctx, x)?;
        self.norm.forward(ctx, &h)
    }
}

#[derive(Debug, Clone)]
struct Modulation {
    out_layer: Linear,
}

impl Modulation {
    fn load(w: &WeightLoader, time_dim: usize, out_dim: usize) -> strassen::Result<Self> {
        Ok(Self {
            out_layer: w.linear_bias("out_layer", time_dim, out_dim)?,
        })
    }

    fn forward(&self, ctx: &StepCtx, t_emb: &Tensor) -> strassen::Result<Tensor> {
        let act = nn::silu(ctx, t_emb)?;
        self.out_layer.forward(ctx, &act)
    }
}

/// Bias-free exact-GELU FeedForward (`net.0.proj -> gelu -> net.2`).
#[derive(Debug, Clone)]
struct FeedForward {
    up_proj: Linear,
    down_proj: Linear,
}

impl FeedForward {
    fn load(w: &WeightLoader, dim: usize, ff_dim: usize) -> strassen::Result<Self> {
        let net = w.pp("net");
        Ok(Self {
            up_proj: net.pp("0").linear("proj", dim, ff_dim)?,
            down_proj: net.linear("2", ff_dim, dim)?,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let h = self.up_proj.forward(ctx, x)?;
        let h = nn::gelu(ctx, &h)?;
        self.down_proj.forward(ctx, &h)
    }
}

/// Multi-head self or cross attention with Q/K per-head `RMSNorm` and optional RoPE.
#[derive(Debug, Clone)]
struct MultiheadAttention {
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

impl MultiheadAttention {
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
        attn_bias: Option<&Tensor>,
        layer_idx: usize,
        allow_ulysses: bool,
        global_seq_q: Option<usize>,
        global_seq_kv: Option<usize>,
    ) -> strassen::Result<Tensor> {
        let b = q_in.dim(0)?;
        let sq = q_in.dim(1)?;
        let sk = kv_in.dim(1)?;
        let dtype = q_in.dtype();

        ctx.scoped_out([b, sq, self.q_dim], dtype, |s, out| {
            let mut q = self
                .to_query
                .forward(s, q_in)?
                .view([b, sq, self.heads, self.head_dim])?;
            let mut k = self
                .to_key
                .forward(s, kv_in)?
                .view([b, sk, self.heads, self.head_dim])?;
            let v = self
                .to_value
                .forward(s, kv_in)?
                .view([b, sk, self.heads, self.head_dim])?;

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

            let mut spec = AttnSpec::new()
                .with_layer(layer_idx)
                .with_ulysses(if allow_ulysses {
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
            if let Some(bias) = attn_bias {
                spec = spec.with_row_bias(bias);
            }
            let attn_out = self.attn.forward(s, &q, &k, &v, spec)?;
            let flat = attn_out.view([b, sq, self.q_dim])?;
            let proj = self.out_layer.forward(s, &flat)?;
            nn::copy_into(s, &proj, out)
        })
    }
}

/// Split a `[B, total]` modulation tensor into contiguous slices along the last dimension.
fn split_mod(ctx: &StepCtx, m: &Tensor, sizes: &[usize]) -> strassen::Result<Vec<Tensor>> {
    let mut out = Vec::with_capacity(sizes.len());
    let mut offset = 0usize;
    for &sz in sizes {
        let part = m.narrow(1, offset, sz)?.contiguous(ctx)?;
        out.push(part);
        offset += sz;
    }
    Ok(out)
}

/// Text-branch `TransformerEncoderBlock` (`video_text_transformer_blocks.*`, `audio_text_transformer_blocks.*`).
#[derive(Debug, Clone)]
struct TransformerEncoderBlock {
    text_modulation: Modulation,
    attn_norm: LayerNorm,
    attn: MultiheadAttention,
    ff_norm: LayerNorm,
    feed_forward: FeedForward,
}

impl TransformerEncoderBlock {
    fn load(
        w: &WeightLoader,
        dim: usize,
        time_dim: usize,
        ff_dim: usize,
        head_dim: usize,
    ) -> strassen::Result<Self> {
        Ok(Self {
            text_modulation: Modulation::load(&w.pp("text_modulation"), time_dim, 6 * dim)?,
            attn_norm: LayerNorm::no_affine(dim, LAYER_NORM_EPS),
            attn: MultiheadAttention::load(&w.pp("attn"), dim, dim, head_dim)?,
            ff_norm: LayerNorm::no_affine(dim, LAYER_NORM_EPS),
            feed_forward: FeedForward::load(&w.pp("feed_forward"), dim, ff_dim)?,
        })
    }

    fn forward_in_place(
        &self,
        ctx: &StepCtx,
        x: &mut Tensor,
        t_emb: &Tensor,
        rope: &RopeTable,
        attn_bias: Option<&Tensor>,
        layer_idx: usize,
    ) -> strassen::Result<()> {
        ctx.scope(|s| {
            let mods = self.text_modulation.forward(s, t_emb)?;
            let parts = split_mod(s, &mods, &[self.attn_norm.dim; 6])?;
            let (sa_shift, sa_scale, sa_gate) = (&parts[0], &parts[1], &parts[2]);
            let (ff_shift, ff_scale, ff_gate) = (&parts[3], &parts[4], &parts[5]);

            let h_sa = self.attn_norm.forward_adaln(s, x, sa_shift, sa_scale)?;
            let out_sa = self.attn.forward(
                s, &h_sa, &h_sa, Some(rope), Some(rope), attn_bias, layer_idx, false, None, None,
            )?;
            nn::gate_residual_in_place(s, x, &out_sa, Some(sa_gate))?;

            let h_ff = self.ff_norm.forward_adaln(s, x, ff_shift, ff_scale)?;
            let out_ff = self.feed_forward.forward(s, &h_ff)?;
            nn::gate_residual_in_place(s, x, &out_ff, Some(ff_gate))?;
            Ok(())
        })
    }
}

/// One modality's decoder sub-block (`video_dec_block` or `audio_dec_block`).
#[derive(Debug, Clone)]
struct DecoderSubBlock {
    visual_modulation: Modulation,
    self_attention_norm: LayerNorm,
    self_attention: MultiheadAttention,
    cross_attention_norm: LayerNorm,
    cross_attention: MultiheadAttention,
    feed_forward_norm: LayerNorm,
    feed_forward: FeedForward,
}

impl DecoderSubBlock {
    fn load(
        w: &WeightLoader,
        dim: usize,
        time_dim: usize,
        ff_dim: usize,
        head_dim: usize,
    ) -> strassen::Result<Self> {
        Ok(Self {
            visual_modulation: Modulation::load(&w.pp("visual_modulation"), time_dim, 9 * dim)?,
            self_attention_norm: LayerNorm::no_affine(dim, LAYER_NORM_EPS),
            self_attention: MultiheadAttention::load(&w.pp("self_attention"), dim, dim, head_dim)?,
            cross_attention_norm: LayerNorm::no_affine(dim, LAYER_NORM_EPS),
            cross_attention: MultiheadAttention::load(&w.pp("cross_attention"), dim, dim, head_dim)?,
            feed_forward_norm: LayerNorm::no_affine(dim, LAYER_NORM_EPS),
            feed_forward: FeedForward::load(&w.pp("feed_forward"), dim, ff_dim)?,
        })
    }
}

/// Streamed `FusedTransformerDecoderBlock` (`visual_transformer_blocks.{0..N-1}`).
#[derive(Debug, Clone)]
pub struct FusedTransformerDecoderBlock {
    video_dec_block: DecoderSubBlock,
    audio_dec_block: DecoderSubBlock,
    va_cross_attention: MultiheadAttention,
    av_cross_attention: MultiheadAttention,
    va_modulation: Modulation,
    av_modulation: Modulation,
    va_normalization: LayerNorm,
    av_normalization: LayerNorm,
    ca_rope: bool,
    cross_gates: bool,
    fix_modulation: bool,
    model_dim: usize,
    model_dim_a: usize,
}

impl FusedTransformerDecoderBlock {
    fn load(w: &WeightLoader, cfg: &Kandinsky6Config) -> strassen::Result<Self> {
        let dv = cfg.model_dim;
        let da = cfg.model_dim_a;
        let hdv = cfg.head_dim();
        let hda = cfg.head_dim_a();
        Ok(Self {
            video_dec_block: DecoderSubBlock::load(
                &w.pp("video_dec_block"),
                dv,
                cfg.time_dim,
                cfg.ff_dim,
                hdv,
            )?,
            audio_dec_block: DecoderSubBlock::load(
                &w.pp("audio_dec_block"),
                da,
                cfg.time_dim_a,
                cfg.ff_dim_a,
                hda,
            )?,
            va_cross_attention: MultiheadAttention::load(&w.pp("va_cross_attention"), dv, da, hdv)?,
            av_cross_attention: MultiheadAttention::load(&w.pp("av_cross_attention"), da, dv, hda)?,
            va_modulation: Modulation::load(
                &w.pp("va_modulation"),
                cfg.time_dim,
                cfg.va_modulation_out_dim(),
            )?,
            av_modulation: Modulation::load(
                &w.pp("av_modulation"),
                cfg.time_dim_a,
                cfg.av_modulation_out_dim(),
            )?,
            va_normalization: LayerNorm::no_affine(dv, LAYER_NORM_EPS),
            av_normalization: LayerNorm::no_affine(da, LAYER_NORM_EPS),
            ca_rope: cfg.ca_rope,
            cross_gates: cfg.cross_gates,
            fix_modulation: cfg.fix_modulation,
            model_dim: dv,
            model_dim_a: da,
        })
    }

    /// Execute one fused CrossDiT block in-place on `vis` and optional `aud`, preserving the exact
    /// 5-stage ordering, pre-text-CA K/V capture, and swapped cross-modal gates (`cross_gates=True`).
    ///
    /// Wrapped in `ctx.scope` so all per-block scratch intermediates are reclaimed immediately
    /// after each streamed block.
    #[allow(clippy::too_many_arguments)]
    fn forward_in_place(
        &self,
        ctx: &StepCtx,
        vis: Option<&mut Tensor>,
        aud: Option<&mut Tensor>,
        text_v: Option<&Tensor>,
        text_a: Option<&Tensor>,
        t_v: Option<&Tensor>,
        t_a: Option<&Tensor>,
        vis_rope: Option<&RopeTable>,
        aud_rope: Option<&RopeTable>,
        text_attn_bias: Option<&Tensor>,
        block_idx: usize,
        global_vis_seq: usize,
        global_aud_seq: usize,
    ) -> strassen::Result<()> {
        ctx.scope(|s| {
            let mut vis = vis;
            let mut aud = aud;

            // 1 & 2. Video SA + Video -> Text CA (DEFER text-CA residual; save `vis_pre_ca`!)
            let mut vis_saved: Option<(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)> = None;
            if let (Some(v), Some(tv), Some(tm_v), Some(vr)) =
                (vis.as_deref_mut(), text_v, t_v, vis_rope)
            {
                let vmods = self.video_dec_block.visual_modulation.forward(s, tm_v)?;
                let vp = split_mod(s, &vmods, &[self.model_dim; 9])?;

                let h_sa = self
                    .video_dec_block
                    .self_attention_norm
                    .forward_adaln(s, v, &vp[0], &vp[1])?;
                let out_sa = self.video_dec_block.self_attention.forward(
                    s,
                    &h_sa,
                    &h_sa,
                    Some(vr),
                    Some(vr),
                    None,
                    block_idx,
                    true,
                    Some(global_vis_seq),
                    Some(global_vis_seq),
                )?;
                nn::gate_residual_in_place(s, v, &out_sa, Some(&vp[2]))?;

                let vis_pre_ca = self
                    .video_dec_block
                    .cross_attention_norm
                    .forward_adaln(s, v, &vp[3], &vp[4])?;
                let vis_out_t = self.video_dec_block.cross_attention.forward(
                    s, &vis_pre_ca, tv, None, None, text_attn_bias, block_idx, false, None, None,
                )?;
                vis_saved = Some((
                    vis_pre_ca,
                    vis_out_t,
                    vp[5].clone(), // gate_v
                    vp[6].clone(), // ff_shift
                    vp[7].clone(), // ff_scale
                    vp[8].clone(), // ff_gate
                ));
            }

            // 3. Audio SA + Audio -> Text CA (save `aud_pre_ca`!)
            let mut aud_ff_params: Option<(Tensor, Tensor, Tensor)> = None;
            if let (Some(a), Some(ta), Some(tm_a), Some(ar)) =
                (aud.as_deref_mut(), text_a, t_a, aud_rope)
            {
                let amods = self.audio_dec_block.visual_modulation.forward(s, tm_a)?;
                let ap = split_mod(s, &amods, &[self.model_dim_a; 9])?;

                let h_sa = self
                    .audio_dec_block
                    .self_attention_norm
                    .forward_adaln(s, a, &ap[0], &ap[1])?;
                let out_sa = self.audio_dec_block.self_attention.forward(
                    s,
                    &h_sa,
                    &h_sa,
                    Some(ar),
                    Some(ar),
                    None,
                    block_idx,
                    true,
                    Some(global_aud_seq),
                    Some(global_aud_seq),
                )?;
                nn::gate_residual_in_place(s, a, &out_sa, Some(&ap[2]))?;

                let aud_pre_ca = self
                    .audio_dec_block
                    .cross_attention_norm
                    .forward_adaln(s, a, &ap[3], &ap[4])?;
                let aud_out_t = self.audio_dec_block.cross_attention.forward(
                    s, &aud_pre_ca, ta, None, None, text_attn_bias, block_idx, false, None, None,
                )?;
                nn::gate_residual_in_place(s, a, &aud_out_t, Some(&ap[5]))?;

                // 4. Bidirectional Cross-Modal Attention (V <-> A) when both streams are active.
                if let (
                    Some(v),
                    Some((vis_pre_ca, vis_out_t, gate_v, _, _, _)),
                    Some(tm_v),
                    Some(vr),
                ) = (vis.as_deref_mut(), vis_saved.as_ref(), t_v, vis_rope)
                {
                    let (t_va_mod, t_av_mod) = if self.fix_modulation {
                        (tm_v, tm_a)
                    } else {
                        (tm_a, tm_v)
                    };
                    let va_raw = self.va_modulation.forward(s, t_va_mod)?;
                    let av_raw = self.av_modulation.forward(s, t_av_mod)?;

                    let (va_shift, va_scale, va_gate, av_shift, av_scale, av_gate) =
                        if self.cross_gates {
                            let va_p = split_mod(
                                s,
                                &va_raw,
                                &[self.model_dim, self.model_dim, self.model_dim_a],
                            )?;
                            let av_p = split_mod(
                                s,
                                &av_raw,
                                &[self.model_dim_a, self.model_dim_a, self.model_dim],
                            )?;
                            (
                                va_p[0].clone(),
                                va_p[1].clone(),
                                va_p[2].clone(),
                                av_p[0].clone(),
                                av_p[1].clone(),
                                av_p[2].clone(),
                            )
                        } else {
                            let va_p = split_mod(s, &va_raw, &[self.model_dim; 3])?;
                            let av_p = split_mod(s, &av_raw, &[self.model_dim_a; 3])?;
                            (
                                va_p[0].clone(),
                                va_p[1].clone(),
                                va_p[2].clone(),
                                av_p[0].clone(),
                                av_p[1].clone(),
                                av_p[2].clone(),
                            )
                        };

                    // NOW add deferred video text-CA residual BEFORE `va_normalization`!
                    nn::gate_residual_in_place(s, v, vis_out_t, Some(gate_v))?;

                    let vis_for_va =
                        self.va_normalization.forward_adaln(s, v, &va_shift, &va_scale)?;
                    let aud_for_av =
                        self.av_normalization.forward_adaln(s, a, &av_shift, &av_scale)?;

                    let (rq_v, rk_a) = if self.ca_rope {
                        (Some(vr), Some(ar))
                    } else {
                        (None, None)
                    };
                    let vis_from_aud = self.va_cross_attention.forward(
                        s,
                        &vis_for_va,
                        &aud_pre_ca,
                        rq_v,
                        rk_a,
                        None,
                        block_idx,
                        true,
                        Some(global_vis_seq),
                        Some(global_aud_seq),
                    )?;
                    let aud_from_vis = self.av_cross_attention.forward(
                        s,
                        &aud_for_av,
                        vis_pre_ca,
                        rk_a,
                        rq_v,
                        None,
                        block_idx,
                        true,
                        Some(global_aud_seq),
                        Some(global_vis_seq),
                    )?;

                    // Swapped gates when `cross_gates == true`:
                    // `av_gate` (dim D_v) gates video; `va_gate` (dim D_a) gates audio!
                    let (v_gate, a_gate) = if self.cross_gates {
                        (&av_gate, &va_gate)
                    } else {
                        (&va_gate, &av_gate)
                    };
                    nn::gate_residual_in_place(s, v, &vis_from_aud, Some(v_gate))?;
                    nn::gate_residual_in_place(s, a, &aud_from_vis, Some(a_gate))?;
                }

                aud_ff_params = Some((ap[6].clone(), ap[7].clone(), ap[8].clone()));
            } else if let (Some(v), Some((_, vis_out_t, gate_v, _, _, _))) =
                (vis.as_deref_mut(), vis_saved.as_ref())
            {
                // Video-only (T2V): apply deferred text-CA residual.
                nn::gate_residual_in_place(s, v, vis_out_t, Some(gate_v))?;
            }

            // 5. Video & Audio FFN.
            if let (Some(v), Some((_, _, _, ff_shift, ff_scale, ff_gate))) = (vis, vis_saved) {
                let h_ff = self
                    .video_dec_block
                    .feed_forward_norm
                    .forward_adaln(s, v, &ff_shift, &ff_scale)?;
                let out_ff = self.video_dec_block.feed_forward.forward(s, &h_ff)?;
                nn::gate_residual_in_place(s, v, &out_ff, Some(&ff_gate))?;
            }
            if let (Some(a), Some((ff_shift, ff_scale, ff_gate))) = (aud, aud_ff_params) {
                let h_ff = self
                    .audio_dec_block
                    .feed_forward_norm
                    .forward_adaln(s, a, &ff_shift, &ff_scale)?;
                let out_ff = self.audio_dec_block.feed_forward.forward(s, &h_ff)?;
                nn::gate_residual_in_place(s, a, &out_ff, Some(&ff_gate))?;
            }

            Ok(())
        })
    }
}

/// Video `OutLayer` (AdaLN + Linear -> unpatchify `(B, T, H/2, W/2, out_visual_dim, pT, pH, pW)`).
#[derive(Debug, Clone)]
struct OutLayerVideo {
    modulation: Modulation,
    norm: LayerNorm,
    out_layer: Linear,
    model_dim: usize,
    out_visual_dim: usize,
    patch_size: [usize; 3],
}

impl OutLayerVideo {
    fn load(w: &WeightLoader, cfg: &Kandinsky6Config) -> strassen::Result<Self> {
        Ok(Self {
            modulation: Modulation::load(&w.pp("modulation"), cfg.time_dim, 2 * cfg.model_dim)?,
            norm: LayerNorm::no_affine(cfg.model_dim, LAYER_NORM_EPS),
            out_layer: w.linear_bias("out_layer", cfg.model_dim, cfg.visual_patch_out_dim())?,
            model_dim: cfg.model_dim,
            out_visual_dim: cfg.out_visual_dim,
            patch_size: cfg.patch_size,
        })
    }

    fn forward(
        &self,
        ctx: &StepCtx,
        vis: &Tensor,
        t_v: &Tensor,
        t_patches: usize,
        h_patches: usize,
        w_patches: usize,
    ) -> strassen::Result<Tensor> {
        let b = vis.dim(0)?;
        let mods = self.modulation.forward(ctx, t_v)?;
        let parts = split_mod(ctx, &mods, &[self.model_dim, self.model_dim])?;
        let h = self.norm.forward_adaln(ctx, vis, &parts[0], &parts[1])?;
        let proj = self.out_layer.forward(ctx, &h)?; // [B, T_p*H_p*W_p, out_visual_dim * pT * pH * pW]

        let [pt, ph, pw] = self.patch_size;
        let out_t = t_patches * pt;
        let out_h = h_patches * ph;
        let out_w = w_patches * pw;
        let c = self.out_visual_dim;

        if ctx.engine().is_dry_run() {
            return Ok(ctx.alloc_persistent([b, out_t, out_h, out_w, c], DType::F32)?);
        }

        // Exact upstream unpatchify order (`dit.py` L308-313):
        // view(B, T_p, H_p, W_p, out_visual_dim, pT, pH, pW)
        //   .permute(0, 1, 5, 2, 6, 3, 7, 4)
        //   -> (B, T, H, W, out_visual_dim)
        let proj_f32 = ctx.to_host_f32(&proj)?;
        let mut unpatched = vec![0.0f32; b * out_t * out_h * out_w * c];
        let patch_stride = c * pt * ph * pw;
        for bi in 0..b {
            for tp in 0..t_patches {
                for hp in 0..h_patches {
                    for wp in 0..w_patches {
                        let tok = ((bi * t_patches + tp) * h_patches + hp) * w_patches + wp;
                        let src = &proj_f32[tok * patch_stride..(tok + 1) * patch_stride];
                        for ch in 0..c {
                            for dt in 0..pt {
                                for dh in 0..ph {
                                    for dw in 0..pw {
                                        let s_idx = ((ch * pt + dt) * ph + dh) * pw + dw;
                                        let ot = tp * pt + dt;
                                        let oh = hp * ph + dh;
                                        let ow = wp * pw + dw;
                                        let d_idx = (((bi * out_t + ot) * out_h + oh) * out_w + ow) * c + ch;
                                        unpatched[d_idx] = src[s_idx];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        ctx.from_host_f32(&unpatched, [b, out_t, out_h, out_w, c])
    }
}

/// Audio `OutLayerAudio` with **mandatory double affine-free `LayerNorm`** (`dit.py` L340-342).
#[derive(Debug, Clone)]
struct OutLayerAudio {
    modulation: Modulation,
    norm: LayerNorm,
    out_layer: Linear,
    model_dim_a: usize,
}

impl OutLayerAudio {
    fn load(w: &WeightLoader, cfg: &Kandinsky6Config) -> strassen::Result<Self> {
        Ok(Self {
            modulation: Modulation::load(&w.pp("modulation"), cfg.time_dim_a, 2 * cfg.model_dim_a)?,
            norm: LayerNorm::no_affine(cfg.model_dim_a, LAYER_NORM_EPS),
            out_layer: w.linear_bias("out_layer", cfg.model_dim_a, cfg.out_audio_dim)?,
            model_dim_a: cfg.model_dim_a,
        })
    }

    fn forward(&self, ctx: &StepCtx, aud: &Tensor, t_a: &Tensor) -> strassen::Result<Tensor> {
        let mods = self.modulation.forward(ctx, t_a)?;
        let parts = split_mod(ctx, &mods, &[self.model_dim_a, self.model_dim_a])?;
        // 1st norm + AdaLN modulation
        let x = self.norm.forward_adaln(ctx, aud, &parts[0], &parts[1])?;
        // 2nd affine-free LayerNorm (mandatory for upstream parity!)
        let x = self.norm.forward(ctx, &x)?;
        let out = self.out_layer.forward(ctx, &x)?;
        nn::to_dtype(ctx, &out, DType::F32)
    }
}

/// Pinned shared heads and text towers of Kandinsky 6.0 CrossDiT.
#[derive(Debug, Clone)]
struct Kandinsky6Shared {
    visual_in_layer: Linear,
    visual_token_type_embeddings: Option<WeightTensor>,
    audio_embeddings: TextEmbeddings,
    video_time_embeddings: TimeEmbeddings,
    audio_time_embeddings: TimeEmbeddings,
    video_text_embeddings: TextEmbeddings,
    audio_text_embeddings: TextEmbeddings,
    video_pooled_text_embeddings: TextEmbeddings,
    audio_pooled_text_embeddings: TextEmbeddings,
    video_text_blocks: Vec<TransformerEncoderBlock>,
    audio_text_blocks: Vec<TransformerEncoderBlock>,
    out_layer: OutLayerVideo,
    audio_out_layer: OutLayerAudio,
}

impl Kandinsky6Shared {
    fn load(w: &WeightLoader, cfg: &Kandinsky6Config) -> strassen::Result<Self> {
        let visual_in_layer = w
            .pp("visual_embeddings")
            .linear_bias("in_layer", cfg.visual_patch_in_dim(), cfg.model_dim)?;
        let visual_token_type_embeddings = if cfg.visual_token_type_num_embeddings > 0 {
            Some(w.tensor(
                "visual_token_type_embeddings.weight",
                [cfg.visual_token_type_num_embeddings, cfg.model_dim],
            )?)
        } else {
            None
        };
        let audio_embeddings =
            TextEmbeddings::load(&w.pp("audio_embeddings"), cfg.in_audio_dim, cfg.model_dim_a)?;
        let video_time_embeddings =
            TimeEmbeddings::load(&w.pp("video_time_embeddings"), cfg.model_dim, cfg.time_dim)?;
        let audio_time_embeddings =
            TimeEmbeddings::load(&w.pp("audio_time_embeddings"), cfg.model_dim_a, cfg.time_dim_a)?;
        let video_text_embeddings =
            TextEmbeddings::load(&w.pp("video_text_embeddings"), cfg.in_text_dim, cfg.model_dim)?;
        let audio_text_embeddings =
            TextEmbeddings::load(&w.pp("audio_text_embeddings"), cfg.in_text_dim, cfg.model_dim_a)?;
        let video_pooled_text_embeddings = TextEmbeddings::load(
            &w.pp("video_pooled_text_embeddings"),
            cfg.in_text_dim2,
            cfg.time_dim,
        )?;
        let audio_pooled_text_embeddings = TextEmbeddings::load(
            &w.pp("audio_pooled_text_embeddings"),
            cfg.in_text_dim2,
            cfg.time_dim_a,
        )?;

        let mut video_text_blocks = Vec::with_capacity(cfg.num_text_blocks);
        let mut audio_text_blocks = Vec::with_capacity(cfg.num_text_blocks);
        let vt_w = w.pp("video_text_transformer_blocks");
        let at_w = w.pp("audio_text_transformer_blocks");
        for i in 0..cfg.num_text_blocks {
            video_text_blocks.push(TransformerEncoderBlock::load(
                &vt_w.pp(i.to_string()),
                cfg.model_dim,
                cfg.time_dim,
                cfg.ff_dim,
                cfg.head_dim(),
            )?);
            audio_text_blocks.push(TransformerEncoderBlock::load(
                &at_w.pp(i.to_string()),
                cfg.model_dim_a,
                cfg.time_dim_a,
                cfg.ff_dim_a,
                cfg.head_dim_a(),
            )?);
        }

        let out_layer = OutLayerVideo::load(&w.pp("out_layer"), cfg)?;
        let audio_out_layer = OutLayerAudio::load(&w.pp("audio_out_layer"), cfg)?;

        Ok(Self {
            visual_in_layer,
            visual_token_type_embeddings,
            audio_embeddings,
            video_time_embeddings,
            audio_time_embeddings,
            video_text_embeddings,
            audio_text_embeddings,
            video_pooled_text_embeddings,
            audio_pooled_text_embeddings,
            video_text_blocks,
            audio_text_blocks,
            out_layer,
            audio_out_layer,
        })
    }
}

/// Cached time-independent projections of Qwen2.5-VL and CLIP embeddings reused across all steps.
#[derive(Debug, Clone)]
pub struct ProjectedTextCache {
    pub video_text: Tensor,
    pub video_pooled: Tensor,
    pub audio_text: Tensor,
    pub audio_pooled: Tensor,
}

/// Fixed-VA persistent working buffers for CUDA Graph capture & replay across denoising steps.
#[derive(Debug, Clone)]
pub struct Kandinsky6StepWork {
    pub vis_embed: Option<Tensor>,
    pub aud_embed: Option<Tensor>,
    pub video_te: Option<Tensor>,
    pub audio_te: Option<Tensor>,
    pub video_tm: Option<Tensor>,
    pub audio_tm: Option<Tensor>,
}

/// Output of one [`Kandinsky6Dit::forward`] call (in F32 for scheduler precision).
///
/// - For Base SFT (`piflow_n_grid == None`):
///   - `video`: `Some([B, T, H, W, out_visual_dim])`
///   - `audio`: `Some([B, A, out_audio_dim])`
/// - For PiFlow Distill (`piflow_n_grid == Some(N)`):
///   - `video`: `Some([B, N, T, H, W, base_out_visual_dim])`
///   - `audio`: `Some([B, N, A, base_out_audio_dim])`
#[derive(Debug, Clone)]
pub struct Kandinsky6DitOutput {
    pub video: Option<Tensor>,
    pub audio: Option<Tensor>,
}

/// Patchify `[B, T, H, W, C]` with `(pT, pH, pW)` into `[B, (T/pT)*(H/pH)*(W/pW), pT*pH*pW*C]`,
/// matching exact upstream `VisualEmbeddings` flatten order `(pT, pH, pW, C)`.
pub fn patchify_visual_latents(
    ctx: &StepCtx,
    x_video: &Tensor,
    patch_size: [usize; 3],
) -> Result<(Tensor, [usize; 3])> {
    if x_video.ndim() != 5 {
        return Err(Kandinsky6Error::Config(format!(
            "visual input must be 5D [B, T, H, W, C], got {:?}",
            x_video.shape()
        )));
    }
    let (b, t, h, w, c) = (
        x_video.dim(0)?,
        x_video.dim(1)?,
        x_video.dim(2)?,
        x_video.dim(3)?,
        x_video.dim(4)?,
    );
    let [pt, ph, pw] = patch_size;
    if !t.is_multiple_of(pt) || !h.is_multiple_of(ph) || !w.is_multiple_of(pw) {
        return Err(Kandinsky6Error::Config(format!(
            "visual dims ({t}, {h}, {w}) must be divisible by patch_size ({pt}, {ph}, {pw})"
        )));
    }
    let tp = t / pt;
    let hp = h / ph;
    let wp = w / pw;
    let patch_dim = pt * ph * pw * c;
    if ctx.engine().is_dry_run() {
        let patched = ctx.alloc_persistent([b, tp * hp * wp, patch_dim], DType::Bf16)?;
        return Ok((patched, [tp, hp, wp]));
    }
    let src = ctx.to_host_f32(x_video)?;
    let mut dst = vec![0.0f32; b * tp * hp * wp * patch_dim];
    for bi in 0..b {
        for ti in 0..tp {
            for hi in 0..hp {
                for wi in 0..wp {
                    let tok = ((bi * tp + ti) * hp + hi) * wp + wi;
                    let out = &mut dst[tok * patch_dim..(tok + 1) * patch_dim];
                    let mut p = 0;
                    for dt in 0..pt {
                        for dh in 0..ph {
                            for dw in 0..pw {
                                let ot = ti * pt + dt;
                                let oh = hi * ph + dh;
                                let ow = wi * pw + dw;
                                let base = (((bi * t + ot) * h + oh) * w + ow) * c;
                                out[p..p + c].copy_from_slice(&src[base..base + c]);
                                p += c;
                            }
                        }
                    }
                }
            }
        }
    }
    let patched = ctx.from_host_f32_as_bf16(&dst, [b, tp * hp * wp, patch_dim])?;
    Ok((patched, [tp, hp, wp]))
}

/// Reshape `[B, ..., N * C]` into PiFlow grid-first layout `[B, N, ..., C]`.
pub fn reshape_piflow_grid_first(ctx: &StepCtx, tensor: &Tensor, n_grid: usize) -> Result<Tensor> {
    let shape = tensor.shape().to_vec();
    let last = *shape.last().ok_or_else(|| Kandinsky6Error::Config("empty tensor".into()))?;
    if !last.is_multiple_of(n_grid) {
        return Err(Kandinsky6Error::Config(format!(
            "PiFlow output last dim ({last}) not divisible by n_grid ({n_grid})"
        )));
    }
    let b = shape[0];
    let c = last / n_grid;
    let mid: usize = shape[1..shape.len() - 1].iter().product();
    if ctx.engine().is_dry_run() {
        let mut out_shape = Vec::with_capacity(shape.len() + 1);
        out_shape.push(b);
        out_shape.push(n_grid);
        out_shape.extend_from_slice(&shape[1..shape.len() - 1]);
        out_shape.push(c);
        let dv = strassen::tensor::DimVec::from_slice(&out_shape)?;
        return Ok(ctx.alloc_persistent(dv, DType::F32)?);
    }
    let src = ctx.to_host_f32(tensor)?;
    let mut dst = vec![0.0f32; src.len()];
    for bi in 0..b {
        for m in 0..mid {
            for g in 0..n_grid {
                let s_base = ((bi * mid + m) * n_grid + g) * c;
                let d_base = ((bi * n_grid + g) * mid + m) * c;
                dst[d_base..d_base + c].copy_from_slice(&src[s_base..s_base + c]);
            }
        }
    }
    let mut out_shape = Vec::with_capacity(shape.len() + 1);
    out_shape.push(b);
    out_shape.push(n_grid);
    out_shape.extend_from_slice(&shape[1..shape.len() - 1]);
    out_shape.push(c);
    let dv = strassen::tensor::DimVec::from_slice(&out_shape)?;
    Ok(ctx.from_host_f32(&dst, dv)?)
}

/// Complete Kandinsky 6.0 `DiffusionTransformer3D` CrossDiT model.
pub struct Kandinsky6Dit {
    config: Kandinsky6Config,
    shared: PinnedModule<Kandinsky6Shared>,
    blocks: StreamedBlocks<FusedTransformerDecoderBlock>,
    manifest: WeightManifest,
}

impl Kandinsky6Dit {
    pub fn load(config: &Kandinsky6Config, w: WeightLoader) -> Result<Self> {
        config.validate()?;
        let shared = w.pinned_group("pinned_shared", |g| Kandinsky6Shared::load(g, config))?;
        let blocks = w.streamed_blocks(
            config.num_visual_blocks,
            |i| format!("visual_transformer_blocks.{i}"),
            |i, g| {
                FusedTransformerDecoderBlock::load(
                    &g.pp(format!("visual_transformer_blocks.{i}")),
                    config,
                )
            },
        )?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config: config.clone(),
            shared,
            blocks,
            manifest,
        })
    }

    pub fn config(&self) -> &Kandinsky6Config {
        &self.config
    }

    pub fn manifest(&self) -> &WeightManifest {
        &self.manifest
    }

    /// Deactivate the CrossDiT `StreamedBlocks` VMM streaming plan and drain lookahead prefetching
    /// without discarding host-RAM weight regions (`xs-262`).
    pub fn deactivate_plan(&mut self) {
        self.blocks.deactivate_plan();
    }

    /// Re-activate the CrossDiT `StreamedBlocks` VMM streaming plan after a step-boundary yield
    /// (`xs-262`).
    pub fn resume_plan(
        &mut self,
        loras: &strassen::adapter::LoraSet,
        allow_plan_activate: bool,
    ) -> strassen::Result<()> {
        self.blocks.resume_plan(loras, allow_plan_activate)
    }

    /// Project time-independent Qwen2.5-VL `[B, S_txt, 3584]` and CLIP `[B, 768]` embeddings once
    /// per generation into persistent tensors that survive `StepCtx::begin_step` across all steps.
    pub fn project_text(
        &self,
        ctx: &StepCtx,
        qwen_embeds: &Tensor,
        clip_pooled: &Tensor,
    ) -> Result<ProjectedTextCache> {
        let b = qwen_embeds.dim(0)?;
        let s_txt = qwen_embeds.dim(1)?;
        let mut video_text = ctx.alloc_persistent([b, s_txt, self.config.model_dim], DType::Bf16)?;
        let mut video_pooled = ctx.alloc_persistent([b, self.config.time_dim], DType::Bf16)?;
        let mut audio_text = ctx.alloc_persistent([b, s_txt, self.config.model_dim_a], DType::Bf16)?;
        let mut audio_pooled = ctx.alloc_persistent([b, self.config.time_dim_a], DType::Bf16)?;
        ctx.scope(|s| {
            let qwen_bf16 = nn::to_dtype(s, qwen_embeds, DType::Bf16)?;
            let clip_bf16 = nn::to_dtype(s, clip_pooled, DType::Bf16)?;
            self.shared.with_pinned(s, |sh| {
                let vt = sh.video_text_embeddings.forward(s, &qwen_bf16)?;
                let vp = sh.video_pooled_text_embeddings.forward(s, &clip_bf16)?;
                let at = sh.audio_text_embeddings.forward(s, &qwen_bf16)?;
                let ap = sh.audio_pooled_text_embeddings.forward(s, &clip_bf16)?;
                nn::copy_into(s, &vt, &mut video_text)?;
                nn::copy_into(s, &vp, &mut video_pooled)?;
                nn::copy_into(s, &at, &mut audio_text)?;
                nn::copy_into(s, &ap, &mut audio_pooled)?;
                Ok(())
            })
        })?;
        Ok(ProjectedTextCache {
            video_text,
            video_pooled,
            audio_text,
            audio_pooled,
        })
    }

    /// Allocate fixed-VA persistent working buffers for CUDA Graph capture & replay across all
    /// denoising steps of a generation call.
    pub fn alloc_step_work(
        &self,
        ctx: &StepCtx,
        batch: usize,
        v_tokens: usize,
        a_tokens: usize,
        txt_len: usize,
    ) -> Result<Kandinsky6StepWork> {
        let vis_embed = if v_tokens > 0 {
            Some(ctx.alloc_persistent([batch, v_tokens, self.config.model_dim], DType::Bf16)?)
        } else {
            None
        };
        let aud_embed = if a_tokens > 0 {
            Some(ctx.alloc_persistent([batch, a_tokens, self.config.model_dim_a], DType::Bf16)?)
        } else {
            None
        };
        let video_te = if v_tokens > 0 {
            Some(ctx.alloc_persistent([batch, txt_len, self.config.model_dim], DType::Bf16)?)
        } else {
            None
        };
        let audio_te = if a_tokens > 0 {
            Some(ctx.alloc_persistent([batch, txt_len, self.config.model_dim_a], DType::Bf16)?)
        } else {
            None
        };
        let video_tm = if v_tokens > 0 {
            Some(ctx.alloc_persistent([batch, self.config.time_dim], DType::Bf16)?)
        } else {
            None
        };
        let audio_tm = if a_tokens > 0 {
            Some(ctx.alloc_persistent([batch, self.config.time_dim_a], DType::Bf16)?)
        } else {
            None
        };
        Ok(Kandinsky6StepWork {
            vis_embed,
            aud_embed,
            video_te,
            audio_te,
            video_tm,
            audio_tm,
        })
    }

    /// Run one forward pass of Kandinsky 6.0 CrossDiT (eager or with optional fixed-VA persistent
    /// [`Kandinsky6StepWork`] + [`StepGraph`]).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        ctx: &mut StepCtx,
        x_video: Option<&Tensor>,
        x_audio: Option<&Tensor>,
        projected_text: &ProjectedTextCache,
        time_video: &[f32],
        time_audio: &[f32],
        vis_rope: Option<&RopeTable>,
        aud_rope: Option<&RopeTable>,
        text_rope_v: &RopeTable,
        text_rope_a: &RopeTable,
        text_attn_bias: Option<&Tensor>,
        visual_token_type_ids: Option<&[usize]>,
        graphs: Option<&mut StepGraph>,
    ) -> Result<Kandinsky6DitOutput> {
        self.forward_with_work(
            ctx,
            x_video,
            x_audio,
            projected_text,
            time_video,
            time_audio,
            vis_rope,
            aud_rope,
            text_rope_v,
            text_rope_a,
            text_attn_bias,
            visual_token_type_ids,
            None,
            graphs,
        )
    }

    /// Run one forward pass of Kandinsky 6.0 CrossDiT using fixed-VA persistent working buffers
    /// when provided so CUDA Graph capture & replay read/write stable device addresses across steps.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_work(
        &mut self,
        ctx: &mut StepCtx,
        x_video: Option<&Tensor>,
        x_audio: Option<&Tensor>,
        projected_text: &ProjectedTextCache,
        time_video: &[f32],
        time_audio: &[f32],
        vis_rope: Option<&RopeTable>,
        aud_rope: Option<&RopeTable>,
        text_rope_v: &RopeTable,
        text_rope_a: &RopeTable,
        text_attn_bias: Option<&Tensor>,
        visual_token_type_ids: Option<&[usize]>,
        mut work: Option<&mut Kandinsky6StepWork>,
        graphs: Option<&mut StepGraph>,
    ) -> Result<Kandinsky6DitOutput> {
        if x_video.is_none() && x_audio.is_none() {
            return Err(Kandinsky6Error::Config(
                "Kandinsky6Dit::forward requires at least one of x_video or x_audio".into(),
            ));
        }

        // 1. Pinned shared phase: time + pooled conditioning, text encoder blocks, visual & audio
        //    patch embeddings. When `work` is provided, run inside a lexical scope and copy into
        //    fixed-VA persistent buffers so CUDA Graph replay sees identical device addresses!
        let (
            mut owned_vis,
            vis_grid,
            mut owned_aud,
            owned_v_te,
            owned_a_te,
            owned_v_tm,
            owned_a_tm,
        ) = if let Some(ref mut w) = work {
            let grid = ctx.scope(|s| {
                self.shared.with_pinned(s, |sh| {
                    if x_video.is_some() {
                        let mut tm = sh.video_time_embeddings.forward(s, time_video)?;
                        nn::add_in_place(s, &mut tm, &projected_text.video_pooled)?;
                        let mut te = s.alloc_like(&projected_text.video_text)?;
                        nn::copy_into(s, &projected_text.video_text, &mut te)?;
                        for (idx, blk) in sh.video_text_blocks.iter().enumerate() {
                            blk.forward_in_place(s, &mut te, &tm, text_rope_v, text_attn_bias, idx)?;
                        }
                        if let Some(dst) = w.video_tm.as_mut() {
                            nn::copy_into(s, &tm, dst)?;
                        }
                        if let Some(dst) = w.video_te.as_mut() {
                            nn::copy_into(s, &te, dst)?;
                        }
                    }

                    if x_audio.is_some() {
                        let mut tm = sh.audio_time_embeddings.forward(s, time_audio)?;
                        nn::add_in_place(s, &mut tm, &projected_text.audio_pooled)?;
                        let mut te = s.alloc_like(&projected_text.audio_text)?;
                        nn::copy_into(s, &projected_text.audio_text, &mut te)?;
                        for (idx, blk) in sh.audio_text_blocks.iter().enumerate() {
                            blk.forward_in_place(s, &mut te, &tm, text_rope_a, text_attn_bias, idx)?;
                        }
                        if let Some(dst) = w.audio_tm.as_mut() {
                            nn::copy_into(s, &tm, dst)?;
                        }
                        if let Some(dst) = w.audio_te.as_mut() {
                            nn::copy_into(s, &te, dst)?;
                        }
                    }

                    let vis_grid = if let Some(xv) = x_video {
                        let (patched, grid) = patchify_visual_latents(s, xv, self.config.patch_size)
                            .map_err(|e| strassen::Error::Config(e.to_string()))?;
                        let mut emb = sh.visual_in_layer.forward(s, &patched)?;
                        if let (Some(type_ids), Some(table)) = (
                            visual_token_type_ids,
                            sh.visual_token_type_embeddings.as_ref(),
                        ) {
                            let [tp, hp, wp] = grid;
                            if type_ids.len() != tp {
                                return Err(strassen::Error::Config(format!(
                                    "visual_token_type_ids len ({}) != T_patches ({tp})",
                                    type_ids.len()
                                )));
                            }
                            let b = emb.dim(0)?;
                            let d = self.config.model_dim;
                            let spatial = hp * wp;
                            let add_t = if s.engine().is_dry_run() {
                                s.alloc_persistent([b, tp * spatial, d], DType::Bf16)?
                            } else {
                                let tbl_f32 = s.to_host_f32(table.as_tensor())?;
                                let mut add_buf = vec![0.0f32; b * tp * spatial * d];
                                for bi in 0..b {
                                    for (ti, &tid) in type_ids.iter().enumerate() {
                                        let row_idx =
                                            tid.min(self.config.visual_token_type_num_embeddings - 1);
                                        let src = &tbl_f32[row_idx * d..(row_idx + 1) * d];
                                        for sp in 0..spatial {
                                            let tok = (bi * tp + ti) * spatial + sp;
                                            add_buf[tok * d..(tok + 1) * d].copy_from_slice(src);
                                        }
                                    }
                                }
                                s.from_host_f32_as_bf16(&add_buf, [b, tp * spatial, d])?
                            };
                            nn::add_in_place(s, &mut emb, &add_t)?;
                        }
                        if let Some(dst) = w.vis_embed.as_mut() {
                            nn::copy_into(s, &emb, dst)?;
                        }
                        Some(grid)
                    } else {
                        None
                    };

                    if let Some(xa) = x_audio {
                        let xa_bf16 = nn::to_dtype(s, xa, DType::Bf16)?;
                        let emb = sh.audio_embeddings.forward(s, &xa_bf16)?;
                        if let Some(dst) = w.aud_embed.as_mut() {
                            nn::copy_into(s, &emb, dst)?;
                        }
                    }

                    Ok(vis_grid)
                })
            })?;
            (None, grid, None, None, None, None, None)
        } else {
            self.shared.with_pinned(ctx, |sh| {
                let (video_te, video_tm) = if x_video.is_some() {
                    let mut tm = sh.video_time_embeddings.forward(ctx, time_video)?;
                    nn::add_in_place(ctx, &mut tm, &projected_text.video_pooled)?;
                    let mut te = ctx.alloc_like(&projected_text.video_text)?;
                    nn::copy_into(ctx, &projected_text.video_text, &mut te)?;
                    for (idx, blk) in sh.video_text_blocks.iter().enumerate() {
                        blk.forward_in_place(ctx, &mut te, &tm, text_rope_v, text_attn_bias, idx)?;
                    }
                    (Some(te), Some(tm))
                } else {
                    (None, None)
                };

                let (audio_te, audio_tm) = if x_audio.is_some() {
                    let mut tm = sh.audio_time_embeddings.forward(ctx, time_audio)?;
                    nn::add_in_place(ctx, &mut tm, &projected_text.audio_pooled)?;
                    let mut te = ctx.alloc_like(&projected_text.audio_text)?;
                    nn::copy_into(ctx, &projected_text.audio_text, &mut te)?;
                    for (idx, blk) in sh.audio_text_blocks.iter().enumerate() {
                        blk.forward_in_place(ctx, &mut te, &tm, text_rope_a, text_attn_bias, idx)?;
                    }
                    (Some(te), Some(tm))
                } else {
                    (None, None)
                };

                let (vis_embed, vis_grid) = if let Some(xv) = x_video {
                    let (patched, grid) = patchify_visual_latents(ctx, xv, self.config.patch_size)
                        .map_err(|e| strassen::Error::Config(e.to_string()))?;
                    let mut emb = sh.visual_in_layer.forward(ctx, &patched)?;
                    if let (Some(type_ids), Some(table)) = (
                        visual_token_type_ids,
                        sh.visual_token_type_embeddings.as_ref(),
                    ) {
                        let [tp, hp, wp] = grid;
                        if type_ids.len() != tp {
                            return Err(strassen::Error::Config(format!(
                                "visual_token_type_ids len ({}) != T_patches ({tp})",
                                type_ids.len()
                            )));
                        }
                        let b = emb.dim(0)?;
                        let d = self.config.model_dim;
                        let spatial = hp * wp;
                        let add_t = if ctx.engine().is_dry_run() {
                            ctx.alloc_persistent([b, tp * spatial, d], DType::Bf16)?
                        } else {
                            let tbl_f32 = ctx.to_host_f32(table.as_tensor())?;
                            let mut add_buf = vec![0.0f32; b * tp * spatial * d];
                            for bi in 0..b {
                                for (ti, &tid) in type_ids.iter().enumerate() {
                                    let row_idx =
                                        tid.min(self.config.visual_token_type_num_embeddings - 1);
                                    let src = &tbl_f32[row_idx * d..(row_idx + 1) * d];
                                    for sp in 0..spatial {
                                        let tok = (bi * tp + ti) * spatial + sp;
                                        add_buf[tok * d..(tok + 1) * d].copy_from_slice(src);
                                    }
                                }
                            }
                            ctx.from_host_f32_as_bf16(&add_buf, [b, tp * spatial, d])?
                        };
                        nn::add_in_place(ctx, &mut emb, &add_t)?;
                    }
                    (Some(emb), Some(grid))
                } else {
                    (None, None)
                };

                let aud_embed = if let Some(xa) = x_audio {
                    let xa_bf16 = nn::to_dtype(ctx, xa, DType::Bf16)?;
                    Some(sh.audio_embeddings.forward(ctx, &xa_bf16)?)
                } else {
                    None
                };

                Ok((vis_embed, vis_grid, aud_embed, video_te, audio_te, video_tm, audio_tm))
            })?
        };

        let has_work = work.is_some();
        let (mut vis_ref, mut aud_ref, v_te_ref, a_te_ref, v_tm_ref, a_tm_ref) =
            if let Some(w) = work {
                (
                    w.vis_embed.as_mut(),
                    w.aud_embed.as_mut(),
                    w.video_te.as_ref(),
                    w.audio_te.as_ref(),
                    w.video_tm.as_ref(),
                    w.audio_tm.as_ref(),
                )
            } else {
                (
                    owned_vis.as_mut(),
                    owned_aud.as_mut(),
                    owned_v_te.as_ref(),
                    owned_a_te.as_ref(),
                    owned_v_tm.as_ref(),
                    owned_a_tm.as_ref(),
                )
            };

        // 2. Streamed fused CrossDiT blocks with optional StepGraph capture (single-GPU) or
        //    transparent 1x..8x Ulysses Sequence Parallelism across video & audio streams.
        let v_tok = vis_ref.as_deref().map_or(0, |t| t.dim(1).unwrap_or(0));
        let a_tok = aud_ref.as_deref().map_or(0, |t| t.dim(1).unwrap_or(0));
        let b_dim = vis_ref
            .as_deref()
            .or(aud_ref.as_deref())
            .map_or(1, |t| t.dim(0).unwrap_or(1));
        let txt_len = projected_text.video_text.dim(1)?;

        let dist_pg = ctx
            .dist()
            .filter(|pg| pg.is_distributed() && b_dim == 1)
            .cloned();

        let (gathered_vis, gathered_aud) = if let Some(ref pg) = dist_pg {
            let world_size = pg.world_size();
            let rank = pg.rank();
            let v_plan = if v_tok > 0 {
                Some(UlyssesPlan::new(
                    world_size,
                    v_tok,
                    self.config.num_heads(),
                    self.config.head_dim(),
                )?)
            } else {
                None
            };
            let a_plan = if a_tok > 0 {
                Some(UlyssesPlan::new(
                    world_size,
                    a_tok,
                    self.config.num_heads_a(),
                    self.config.head_dim_a(),
                )?)
            } else {
                None
            };

            let mut vis_local = match (vis_ref.as_deref(), v_plan.as_ref()) {
                (Some(v), Some(vp)) => Some(
                    v.narrow(1, vp.seq_offset(rank), vp.seq_count(rank))?
                        .contiguous(ctx)?,
                ),
                _ => None,
            };
            let mut aud_local = match (aud_ref.as_deref(), a_plan.as_ref()) {
                (Some(a), Some(ap)) => Some(
                    a.narrow(1, ap.seq_offset(rank), ap.seq_count(rank))?
                        .contiguous(ctx)?,
                ),
                _ => None,
            };
            let vis_rope_local = match (vis_rope, v_plan.as_ref()) {
                (Some(vr), Some(vp)) => {
                    let s0 = vp.seq_offset(rank);
                    Some(vr.slice(s0..s0 + vp.seq_count(rank))?)
                }
                _ => None,
            };
            let aud_rope_local = match (aud_rope, a_plan.as_ref()) {
                (Some(ar), Some(ap)) => {
                    let s0 = ap.seq_offset(rank);
                    Some(ar.slice(s0..s0 + ap.seq_count(rank))?)
                }
                _ => None,
            };

            let geom_hash = geometry_hash(&[
                b_dim,
                v_tok,
                a_tok,
                world_size,
                rank,
                txt_len,
                self.config.model_dim,
                self.config.model_dim_a,
                usize::from(text_attn_bias.is_some()),
                usize::from(visual_token_type_ids.is_some()),
            ]);

            // Disable CUDA graph capture around NCCL Ulysses collectives.
            self.blocks
                .for_each_with_geometry(ctx, geom_hash, None, |s, idx, blk| {
                    blk.forward_in_place(
                        s,
                        vis_local.as_mut(),
                        aud_local.as_mut(),
                        v_te_ref,
                        a_te_ref,
                        v_tm_ref,
                        a_tm_ref,
                        vis_rope_local.as_ref(),
                        aud_rope_local.as_ref(),
                        text_attn_bias,
                        idx,
                        v_tok,
                        a_tok,
                    )
                })?;

            let v_full = match (vis_local.as_ref(), v_plan.as_ref()) {
                (Some(vl), Some(vp)) => {
                    Some(ctx.all_gather_sequence_ragged_dim(vl, 1, vp.seq_counts())?)
                }
                _ => None,
            };
            let a_full = match (aud_local.as_ref(), a_plan.as_ref()) {
                (Some(al), Some(ap)) => {
                    Some(ctx.all_gather_sequence_ragged_dim(al, 1, ap.seq_counts())?)
                }
                _ => None,
            };
            (v_full, a_full)
        } else {
            let geom_hash = geometry_hash(&[
                b_dim,
                v_tok,
                a_tok,
                txt_len,
                self.config.model_dim,
                self.config.model_dim_a,
                usize::from(text_attn_bias.is_some()),
                usize::from(visual_token_type_ids.is_some()),
            ]);

            let active_graphs = if has_work { graphs } else { None };
            self.blocks
                .for_each_with_geometry(ctx, geom_hash, active_graphs, |s, idx, blk| {
                    blk.forward_in_place(
                        s,
                        vis_ref.as_deref_mut(),
                        aud_ref.as_deref_mut(),
                        v_te_ref,
                        a_te_ref,
                        v_tm_ref,
                        a_tm_ref,
                        vis_rope,
                        aud_rope,
                        text_attn_bias,
                        idx,
                        v_tok,
                        a_tok,
                    )
                })?;
            (None, None)
        };

        let final_vis = gathered_vis.as_ref().or(vis_ref.as_deref());
        let final_aud = gathered_aud.as_ref().or(aud_ref.as_deref());

        // 3. Output heads (`OutLayerVideo` & double-LN `OutLayerAudio`) + optional PiFlow grid reshape.
        let (raw_video, raw_audio) = self.shared.with_pinned(ctx, |sh| {
            let v_out = if let (Some(v), Some([tp, hp, wp]), Some(tm_v)) =
                (final_vis, vis_grid, v_tm_ref)
            {
                Some(sh.out_layer.forward(ctx, v, tm_v, tp, hp, wp)?)
            } else {
                None
            };
            let a_out = if let (Some(a), Some(tm_a)) = (final_aud, a_tm_ref) {
                Some(sh.audio_out_layer.forward(ctx, a, tm_a)?)
            } else {
                None
            };
            Ok((v_out, a_out))
        })?;

        let (video, audio) = if let Some(n_grid) = self.config.piflow_n_grid {
            let v = match raw_video {
                Some(t) => Some(reshape_piflow_grid_first(ctx, &t, n_grid)?),
                None => None,
            };
            let a = match raw_audio {
                Some(t) => Some(reshape_piflow_grid_first(ctx, &t, n_grid)?),
                None => None,
            };
            (v, a)
        } else {
            (raw_video, raw_audio)
        };

        Ok(Kandinsky6DitOutput { video, audio })
    }
}
