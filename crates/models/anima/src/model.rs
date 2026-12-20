//! Executable `CosmosTransformer3DModel` (567-tensor Anima Base 1.0 DiT) on `strassen::v1`.
//!
//! Architecture (100% bijective with Diffusers `CosmosTransformer3DModel` and
//! `crates/tensorfs/families/anima.json`):
//! - Zero padding channel concat (`16 -> 17`) + `patch_embed.proj (68 -> 2048, no bias)`.
//! - `CosmosEmbedding`: `Timesteps(2048, flip_sin_to_cos=True, downscale_freq_shift=0.0)`
//!   (`unscaled_f32`), `t_embedder` (`2048 -> 2048 -> 6144` SiLU, no bias),
//!   `embedded_timestep = RMSNorm(2048, 1e-6)(t_proj)`.
//! - 3D Split-Half NTK RoPE (`rope_scale=[1,4,4]`, `dims=[44,42,42]`, `theta_t=10000`,
//!   `theta_h = theta_w = 10000 * 4^(42/40)`), `RopeTable::from_cos_sin(..., 128, SplitHalf)`.
//! - 28 `CosmosTransformerBlock`s (`StreamedBlocks` for VMM streaming + CUDA Graphs):
//!   3× `CosmosAdaLayerNormZero` (`2048 -> 256 -> 6144` + `temb`, `LayerNorm(no_affine, 1e-6)` and
//!   `GateMode::Linear`), `attn1` (self + SplitHalf RoPE + QK-RMSNorm `1e-5`),
//!   `attn2` (cross to `1024` + QK-RMSNorm `1e-5`), and `ff` (`2048 -> 8192 -> 2048` exact `nn::gelu`).
//! - `norm_out` (`CosmosAdaLayerNorm`) + `proj_out (2048 -> 64)` + **asymmetric unpatchify**
//!   `(p_h=2, p_w=2, p_t=1, C=16)` → `[B, 16, H_lat, W_lat]`.
//! - Optional First-Block Cache (FBCache, default OFF).

use strassen::adapter::LoraSet;
use strassen::ctx::StepCtx;
use strassen::graph::StepGraph;
use strassen::graph_cache::{ExecutionRegime, GraphKey, RefSegmentMeta};
use strassen::nn::{
    self, AttnSpec, Attention, GateMode, LayerNorm, Linear, LinearPrologue, RMSNorm, RopeLayout,
    RopeTable,
};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightManifest};
use strassen::{Error, Result};
use strassen::diffusion::{SinusoidalTimestepConfig, sinusoidal_timestep_embedding_bf16};

use crate::config::AnimaConfig;

/// Per-condition First-Block Cache (FBCache) state across denoising steps.
///
/// Conditional and unconditional passes keep separate [`FirstBlockCacheState`] instances,
/// matching `packages/anima`'s `stepcache.FirstBlockCache(threshold)`.
#[derive(Debug, Clone)]
pub struct FirstBlockCacheState {
    pub threshold: f32,
    prev_first_residual: Option<Vec<f32>>,
    prev_tail_residual: Option<Vec<f32>>,
    pub hits: usize,
    pub misses: usize,
}

impl FirstBlockCacheState {
    pub fn new(threshold: f32) -> Self {
        Self {
            threshold,
            prev_first_residual: None,
            prev_tail_residual: None,
            hits: 0,
            misses: 0,
        }
    }

    pub fn reset(&mut self) {
        self.prev_first_residual = None;
        self.prev_tail_residual = None;
        self.hits = 0;
        self.misses = 0;
    }

    fn can_reuse(&self, current_first_residual: &[f32]) -> bool {
        if self.threshold <= 0.0 {
            return false;
        }
        let (Some(prev_first), Some(prev_tail)) =
            (&self.prev_first_residual, &self.prev_tail_residual)
        else {
            return false;
        };
        if prev_first.len() != current_first_residual.len()
            || prev_tail.len() != current_first_residual.len()
            || prev_first.is_empty()
        {
            return false;
        }
        let mut diff_sum = 0.0f64;
        let mut ref_sum = 0.0f64;
        for (&cur, &prev) in current_first_residual.iter().zip(prev_first.iter()) {
            diff_sum += f64::from((cur - prev).abs());
            ref_sum += f64::from(prev.abs());
        }
        if ref_sum <= 1e-12 {
            return false;
        }
        (diff_sum / ref_sum) < f64::from(self.threshold)
    }
}

/// Build Diffusers' exact 3D Split-Half NTK RoPE table (`CosmosRotaryPosEmbed`) for a
/// `(num_frames, lat_h, lat_w)` latent volume with `patch_size = [p_t, p_h, p_w]`.
///
/// For canonical Anima (`head_dim=128`, `rope_scale=[1, 4, 4]`):
/// - `dim_h = 42`, `dim_w = 42`, `dim_t = 44`
/// - `theta_t = 10000.0`, `theta_h = theta_w = 10000.0 * 4.0^(42/40)`
/// - Layout: `RopeLayout::SplitHalf`, `[T_p * H_p * W_p, head_dim / 2]` FP32 `cos`/`sin`.
pub fn build_cosmos_3d_rope(
    ctx: &StepCtx,
    cfg: &AnimaConfig,
    num_frames: usize,
    lat_h: usize,
    lat_w: usize,
) -> Result<RopeTable> {
    let [pt, ph, pw] = cfg.patch_size;
    if !num_frames.is_multiple_of(pt) || !lat_h.is_multiple_of(ph) || !lat_w.is_multiple_of(pw) {
        return Err(Error::Config(format!(
            "Cosmos 3D RoPE latent shape ({num_frames}, {lat_h}, {lat_w}) not divisible by patch_size {:?}",
            cfg.patch_size
        )));
    }
    let pe_t = num_frames / pt;
    let pe_h = lat_h / ph;
    let pe_w = lat_w / pw;
    let seq_len = pe_t * pe_h * pe_w;

    let head_dim = cfg.attention_head_dim;
    let half = head_dim / 2;
    let dim_h = (head_dim / 6) * 2;
    let dim_w = (head_dim / 6) * 2;
    let dim_t = head_dim - dim_h - dim_w;

    let (cos_vals, sin_vals) = compute_cosmos_3d_rope_cos_sin(
        pe_t,
        pe_h,
        pe_w,
        dim_t,
        dim_h,
        dim_w,
        cfg.rope_scale,
    );

    let cos = ctx.from_host_f32(&cos_vals, [seq_len, half])?;
    let sin = ctx.from_host_f32(&sin_vals, [seq_len, half])?;
    RopeTable::from_cos_sin(cos, sin, head_dim, RopeLayout::SplitHalf)
}

/// Pure host computation of Cosmos 3D Split-Half NTK RoPE `(cos, sin)` arrays (`[T_p*H_p*W_p, half]`).
pub(crate) fn compute_cosmos_3d_rope_cos_sin(
    pe_t: usize,
    pe_h: usize,
    pe_w: usize,
    dim_t: usize,
    dim_h: usize,
    dim_w: usize,
    rope_scale: [f64; 3],
) -> (Vec<f32>, Vec<f32>) {
    let t_ntk = rope_scale[0].powf(dim_t as f64 / (dim_t - 2) as f64);
    let h_ntk = rope_scale[1].powf(dim_h as f64 / (dim_h - 2) as f64);
    let w_ntk = rope_scale[2].powf(dim_w as f64 / (dim_w - 2) as f64);

    let theta_t = 10_000.0 * t_ntk;
    let theta_h = 10_000.0 * h_ntk;
    let theta_w = 10_000.0 * w_ntk;

    let freq_axis = |dim: usize, theta: f64| -> Vec<f32> {
        (0..dim / 2)
            .map(|i| {
                let exp = (2 * i) as f64 / (dim as f64);
                (1.0 / theta.powf(exp)) as f32
            })
            .collect()
    };
    let freq_t = freq_axis(dim_t, theta_t);
    let freq_h = freq_axis(dim_h, theta_h);
    let freq_w = freq_axis(dim_w, theta_w);

    let half = (dim_t + dim_h + dim_w) / 2;
    let seq_len = pe_t * pe_h * pe_w;
    let mut cos_vals = Vec::with_capacity(seq_len * half);
    let mut sin_vals = Vec::with_capacity(seq_len * half);

    for t in 0..pe_t {
        let tf = t as f32;
        for h in 0..pe_h {
            let hf = h as f32;
            for w in 0..pe_w {
                let wf = w as f32;
                for &ft in &freq_t {
                    let ang = tf * ft;
                    cos_vals.push(ang.cos());
                    sin_vals.push(ang.sin());
                }
                for &fh in &freq_h {
                    let ang = hf * fh;
                    cos_vals.push(ang.cos());
                    sin_vals.push(ang.sin());
                }
                for &fw in &freq_w {
                    let ang = wf * fw;
                    cos_vals.push(ang.cos());
                    sin_vals.push(ang.sin());
                }
            }
        }
    }
    (cos_vals, sin_vals)
}

/// Patchify `[B, C_in, H_lat, W_lat]` latents (single image frame `T = 1, p_t = 1`) into
/// `[B, (H_lat / p_h) * (W_lat / p_w), C_eff * p_h * p_w]`, concatenating 1 zero padding channel
/// when `concat_padding_mask == true` (`CosmosPatchEmbed`).
pub fn patchify_cosmos_latents(
    ctx: &StepCtx,
    latents_nchw: &Tensor,
    patch_size: [usize; 3],
    concat_padding_mask: bool,
) -> Result<Tensor> {
    latents_nchw.validate_live()?;
    if latents_nchw.ndim() != 4 {
        return Err(Error::Config(format!(
            "patchify_cosmos_latents expects 4D [B, C, H, W], got {:?}",
            latents_nchw.shape()
        )));
    }
    let [pt, ph, pw] = patch_size;
    if pt != 1 {
        return Err(Error::Unsupported(format!(
            "Anima image patchify requires patch_size[0] == 1, got {pt}"
        )));
    }
    let (b, c_in, h, w) = (
        latents_nchw.dim(0)?,
        latents_nchw.dim(1)?,
        latents_nchw.dim(2)?,
        latents_nchw.dim(3)?,
    );
    if !h.is_multiple_of(ph) || !w.is_multiple_of(pw) {
        return Err(Error::Config(format!(
            "latent spatial size ({h}, {w}) not divisible by patch ({ph}, {pw})"
        )));
    }
    let x = if concat_padding_mask {
        let pad_bytes = vec![0u8; b * h * w * latents_nchw.dtype().byte_size()];
        let pad = match latents_nchw.dtype() {
            DType::Bf16 => ctx.from_host_bf16(&pad_bytes, [b, 1, h, w])?,
            DType::F32 => ctx.from_host_f32(&vec![0.0f32; b * h * w], [b, 1, h, w])?,
            other => {
                return Err(Error::Unsupported(format!(
                    "patchify_cosmos_latents unsupported dtype {other}"
                )));
            }
        };
        nn::cat(ctx, &[latents_nchw, &pad], 1)?
    } else {
        nn::contiguous(ctx, latents_nchw)?
    };
    let c = if concat_padding_mask { c_in + 1 } else { c_in };
    let hp = h / ph;
    let wp = w / pw;
    // [B, C, H_p, p_h, W_p, p_w] -> [B, H_p, W_p, C, p_h, p_w] -> [B, H_p*W_p, C*p_h*p_w]
    let permuted = x.view([b, c, hp, ph, wp, pw])?.permute(&[0, 2, 4, 1, 3, 5])?;
    let contig = nn::contiguous(ctx, &permuted)?;
    contig.view([b, hp * wp, c * ph * pw])
}

/// Asymmetric Cosmos unpatchify (`CosmosTransformer3DModel.forward` lines 830–835):
/// unflattens `proj_out` (`[B, H_p * W_p, p_h * p_w * p_t * C_out]`) as **`(p_h, p_w, p_t, C_out)`**
/// (NOT `(C_out, p_t, p_h, p_w)`!) and permutes to `[B, C_out, H_lat, W_lat]`.
pub fn unpatchify_cosmos_latents(
    ctx: &StepCtx,
    tokens: &Tensor,
    hp: usize,
    wp: usize,
    patch_size: [usize; 3],
    out_channels: usize,
) -> Result<Tensor> {
    tokens.validate_live()?;
    if tokens.ndim() != 3 {
        return Err(Error::Config(format!(
            "unpatchify_cosmos_latents expects 3D [B, S, D], got {:?}",
            tokens.shape()
        )));
    }
    let [pt, ph, pw] = patch_size;
    if pt != 1 {
        return Err(Error::Unsupported(format!(
            "Anima image unpatchify requires patch_size[0] == 1, got {pt}"
        )));
    }
    let b = tokens.dim(0)?;
    let s = tokens.dim(1)?;
    let d = tokens.dim(2)?;
    if s != hp * wp || d != ph * pw * out_channels {
        return Err(Error::Config(format!(
            "unpatchify_cosmos_latents shape {:?} incompatible with hp={hp}, wp={wp}, patch={:?}, C={out_channels}",
            tokens.shape(),
            patch_size
        )));
    }
    // [B, H_p, W_p, p_h, p_w, C_out] -> [B, C_out, H_p, p_h, W_p, p_w] -> [B, C_out, H_lat, W_lat]
    let contig_in = nn::contiguous(ctx, tokens)?;
    let permuted = contig_in
        .view([b, hp, wp, ph, pw, out_channels])?
        .permute(&[0, 5, 1, 3, 2, 4])?;
    let contig = nn::contiguous(ctx, &permuted)?;
    contig.view([b, out_channels, hp * ph, wp * pw])
}

#[derive(Debug)]
struct CosmosAdaLayerNormZero {
    linear_1: Linear,
    linear_2: Linear,
    norm: LayerNorm,
    dim: usize,
}

impl CosmosAdaLayerNormZero {
    fn load(w: &WeightLoader, dim: usize, lora_dim: usize, eps: f32) -> Result<Self> {
        let linear_1 = w.linear("linear_1", dim, lora_dim)?;
        let linear_2 = w.linear("linear_2", lora_dim, 3 * dim)?;
        let norm = LayerNorm::no_affine(dim, eps);
        Ok(Self {
            linear_1,
            linear_2,
            norm,
            dim,
        })
    }

    /// Compute `(shift, scale, gate)` modulation slices (`[B_t, dim]` each).
    fn modulation(
        &self,
        ctx: &StepCtx,
        embedded_timestep_silu: &Tensor,
        temb: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let h1 = self.linear_1.forward(ctx, embedded_timestep_silu)?;
        let mut table = self.linear_2.forward(ctx, &h1)?;
        nn::add_in_place(ctx, &mut table, temb)?;

        let d = self.dim;
        let shift = nn::contiguous(ctx, &table.narrow(-1, 0, d)?)?;
        let scale = nn::contiguous(ctx, &table.narrow(-1, d, d)?)?;
        let gate = nn::contiguous(ctx, &table.narrow(-1, 2 * d, d)?)?;
        Ok((shift, scale, gate))
    }

    /// Returns `(modulated_hidden, gate)` where `gate` has shape `[B_t, dim]`.
    fn forward(
        &self,
        ctx: &StepCtx,
        hidden: &Tensor,
        embedded_timestep_silu: &Tensor,
        temb: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let (shift, scale, gate) = self.modulation(ctx, embedded_timestep_silu, temb)?;
        let normed = self.norm.forward_adaln(ctx, hidden, &shift, &scale)?;
        Ok((normed, gate))
    }
}

#[derive(Debug)]
struct CosmosAdaLayerNormOut {
    linear_1: Linear,
    linear_2: Linear,
    norm: LayerNorm,
    dim: usize,
}

impl CosmosAdaLayerNormOut {
    fn load(w: &WeightLoader, dim: usize, lora_dim: usize, eps: f32) -> Result<Self> {
        let linear_1 = w.linear("linear_1", dim, lora_dim)?;
        let linear_2 = w.linear("linear_2", lora_dim, 2 * dim)?;
        let norm = LayerNorm::no_affine(dim, eps);
        Ok(Self {
            linear_1,
            linear_2,
            norm,
            dim,
        })
    }

    /// Compute `(shift, scale)` modulation slices (`[B_t, dim]` each) for fused `AdaLnLayerNorm`
    /// prologue execution on `proj_out`.
    fn modulation(
        &self,
        ctx: &StepCtx,
        embedded_timestep_silu: &Tensor,
        temb: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let h1 = self.linear_1.forward(ctx, embedded_timestep_silu)?;
        let mut table = self.linear_2.forward(ctx, &h1)?;
        let d = self.dim;
        let temb_2d = nn::contiguous(ctx, &temb.narrow(-1, 0, 2 * d)?)?;
        nn::add_in_place(ctx, &mut table, &temb_2d)?;

        let shift = nn::contiguous(ctx, &table.narrow(-1, 0, d)?)?;
        let scale = nn::contiguous(ctx, &table.narrow(-1, d, d)?)?;
        Ok((shift, scale))
    }
}

#[derive(Debug)]
struct CosmosAttention {
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    norm_q: RMSNorm,
    norm_k: RMSNorm,
    num_heads: usize,
    head_dim: usize,
}

impl CosmosAttention {
    fn load(
        w: &WeightLoader,
        query_dim: usize,
        context_dim: usize,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<Self> {
        let dim = num_heads * head_dim;
        let to_q = w.linear("to_q", query_dim, dim)?;
        let to_k = w.linear("to_k", context_dim, dim)?;
        let to_v = w.linear("to_v", context_dim, dim)?;
        let to_out = w.pp("to_out").linear("0", dim, query_dim)?;
        let norm_q = w.rms_norm("norm_q", head_dim, eps)?;
        let norm_k = w.rms_norm("norm_k", head_dim, eps)?;
        Ok(Self {
            to_q,
            to_k,
            to_v,
            to_out,
            norm_q,
            norm_k,
            num_heads,
            head_dim,
        })
    }

    fn forward_self(
        &self,
        ctx: &StepCtx,
        hidden: &Tensor,
        rope: &RopeTable,
        layer_idx: usize,
    ) -> Result<Tensor> {
        let b = hidden.dim(0)?;
        let s = hidden.dim(1)?;
        let h = self.num_heads;
        let d = self.head_dim;

        let prep = Linear::prepare_int8_input(ctx, hidden, &[&self.to_q, &self.to_k, &self.to_v])?;
        let mut q = self
            .to_q
            .forward_prepared(ctx, &prep)?
            .view([b, s, h, d])?;
        let mut k = self
            .to_k
            .forward_prepared(ctx, &prep)?
            .view([b, s, h, d])?;
        let v = self
            .to_v
            .forward_prepared(ctx, &prep)?
            .view([b, s, h, d])?;

        rope.apply_qk_in_place(ctx, &mut q, &mut k, Some(&self.norm_q), Some(&self.norm_k))?;

        let attn = Attention::new(h, d);
        let spec = AttnSpec::new().with_layer(layer_idx);
        let out = attn.forward(ctx, &q, &k, &v, spec)?;
        let flat = out.view([b, s, h * d])?;
        self.to_out.forward(ctx, &flat)
    }

    fn forward_cross(
        &self,
        ctx: &StepCtx,
        hidden: &Tensor,
        q_prologue: LinearPrologue<'_>,
        encoder_hidden: &Tensor,
        layer_idx: usize,
    ) -> Result<Tensor> {
        let b = hidden.dim(0)?;
        let sq = hidden.dim(1)?;
        let sk = encoder_hidden.dim(1)?;
        let h = self.num_heads;
        let d = self.head_dim;

        let q_raw = self
            .to_q
            .forward_with_prologue(ctx, hidden, q_prologue)?
            .view([b, sq, h, d])?;
        let prep_kv =
            Linear::prepare_int8_input(ctx, encoder_hidden, &[&self.to_k, &self.to_v])?;
        let k_raw = self
            .to_k
            .forward_prepared(ctx, &prep_kv)?
            .view([b, sk, h, d])?;
        let v = self
            .to_v
            .forward_prepared(ctx, &prep_kv)?
            .view([b, sk, h, d])?;

        let q = self.norm_q.forward(ctx, &q_raw)?;
        let k = self.norm_k.forward(ctx, &k_raw)?;

        let attn = Attention::new(h, d);
        let spec = AttnSpec::new().with_layer(layer_idx);
        let out = attn.forward(ctx, &q, &k, &v, spec)?;
        let flat = out.view([b, sq, h * d])?;
        self.to_out.forward(ctx, &flat)
    }
}

#[derive(Debug)]
struct CosmosTransformerBlock {
    norm1: CosmosAdaLayerNormZero,
    attn1: CosmosAttention,
    norm2: CosmosAdaLayerNormZero,
    attn2: CosmosAttention,
    norm3: CosmosAdaLayerNormZero,
    ff_up: Linear,
    ff_down: Linear,
}

impl CosmosTransformerBlock {
    fn load(w: &WeightLoader, cfg: &AnimaConfig) -> Result<Self> {
        let d = cfg.hidden_size();
        let lora_d = cfg.adaln_lora_dim;
        let heads = cfg.num_attention_heads;
        let hd = cfg.attention_head_dim;
        let td = cfg.text_embed_dim;
        let ff_inner = cfg.ff_inner_dim();

        let norm1 = CosmosAdaLayerNormZero::load(&w.pp("norm1"), d, lora_d, cfg.layer_norm_eps)?;
        let attn1 = CosmosAttention::load(&w.pp("attn1"), d, d, heads, hd, cfg.qk_norm_eps)?;
        let norm2 = CosmosAdaLayerNormZero::load(&w.pp("norm2"), d, lora_d, cfg.layer_norm_eps)?;
        let attn2 = CosmosAttention::load(&w.pp("attn2"), d, td, heads, hd, cfg.qk_norm_eps)?;
        let norm3 = CosmosAdaLayerNormZero::load(&w.pp("norm3"), d, lora_d, cfg.layer_norm_eps)?;
        let ff_net = w.pp("ff").pp("net");
        let ff_up = ff_net.pp("0").linear("proj", d, ff_inner)?;
        let ff_down = ff_net.linear("2", ff_inner, d)?;

        Ok(Self {
            norm1,
            attn1,
            norm2,
            attn2,
            norm3,
            ff_up,
            ff_down,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_in_place(
        &self,
        ctx: &StepCtx,
        hidden: &mut Tensor,
        encoder_hidden: &Tensor,
        embedded_timestep_silu: &Tensor,
        temb: &Tensor,
        rope: &RopeTable,
        layer_idx: usize,
    ) -> Result<()> {
        // 1. Self-attention
        ctx.scope(|s| {
            let (normed, gate) = self
                .norm1
                .forward(s, hidden, embedded_timestep_silu, temb)?;
            let attn_out = self.attn1.forward_self(s, &normed, rope, layer_idx)?;
            nn::gate_residual_in_place_with_mode(
                s,
                hidden,
                &attn_out,
                Some(&gate),
                GateMode::Linear,
            )
        })?;

        // 2. Cross-attention (fuses norm2 LayerNorm+AdaLN into attn2.to_q; shares KV prequant)
        ctx.scope(|s| {
            let (shift, scale, gate) = self
                .norm2
                .modulation(s, embedded_timestep_silu, temb)?;
            let attn_out = self.attn2.forward_cross(
                s,
                hidden,
                LinearPrologue::AdaLnLayerNorm {
                    shift: &shift,
                    scale: &scale,
                    eps: self.norm2.norm.eps,
                },
                encoder_hidden,
                layer_idx,
            )?;
            nn::gate_residual_in_place_with_mode(
                s,
                hidden,
                &attn_out,
                Some(&gate),
                GateMode::Linear,
            )
        })?;

        // 3. Exact GELU_erf Feed-Forward (fuses norm3 LayerNorm+AdaLN into ff_up; keeps exact
        //    `nn::gelu` erf activation rather than `LinearPrologue::GeluTanh` for bit-exact math)
        ctx.scope(|s| {
            let (shift, scale, gate) = self
                .norm3
                .modulation(s, embedded_timestep_silu, temb)?;
            let up = self.ff_up.forward_with_prologue(
                s,
                hidden,
                LinearPrologue::AdaLnLayerNorm {
                    shift: &shift,
                    scale: &scale,
                    eps: self.norm3.norm.eps,
                },
            )?;
            let act = nn::gelu(s, &up)?;
            let ff_out = self.ff_down.forward(s, &act)?;
            nn::gate_residual_in_place_with_mode(
                s,
                hidden,
                &ff_out,
                Some(&gate),
                GateMode::Linear,
            )
        })
    }
}

#[derive(Debug)]
struct CosmosShared {
    patch_embed_proj: Linear,
    time_linear_1: Linear,
    time_linear_2: Linear,
    time_norm: RMSNorm,
    norm_out: CosmosAdaLayerNormOut,
    proj_out: Linear,
}

impl CosmosShared {
    fn load(cfg: &AnimaConfig, w: &WeightLoader) -> Result<Self> {
        let d = cfg.hidden_size();
        let patch_embed_proj = w
            .pp("patch_embed")
            .linear_no_quant("proj", cfg.patch_in_dim(), d)?;
        let te = w.pp("time_embed");
        let t_emb = te.pp("t_embedder");
        let time_linear_1 = t_emb.linear("linear_1", d, d)?;
        let time_linear_2 = t_emb.linear("linear_2", d, 3 * d)?;
        let time_norm = te.rms_norm("norm", d, cfg.layer_norm_eps)?;
        let norm_out = CosmosAdaLayerNormOut::load(
            &w.pp("norm_out"),
            d,
            cfg.adaln_lora_dim,
            cfg.layer_norm_eps,
        )?;
        let proj_out = w.linear("proj_out", d, cfg.patch_out_dim())?;

        Ok(Self {
            patch_embed_proj,
            time_linear_1,
            time_linear_2,
            time_norm,
            norm_out,
            proj_out,
        })
    }
}

/// Executable `CosmosTransformer3DModel` (567 canonical tensors) on `strassen::v1`.
#[derive(Debug)]
pub struct CosmosTransformer3DModel {
    pub config: AnimaConfig,
    shared: PinnedModule<CosmosShared>,
    blocks: StreamedBlocks<CosmosTransformerBlock>,
    pub manifest: WeightManifest,
}

impl CosmosTransformer3DModel {
    /// Load `CosmosTransformer3DModel` from any [`WeightLoader`].
    pub fn load(config: &AnimaConfig, w: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let shared = w.pinned_group("pinned_shared", |g| CosmosShared::load(config, g))?;
        let blocks = w.streamed_blocks(
            config.num_layers,
            |i| format!("transformer_blocks.{i}"),
            |i, g| CosmosTransformerBlock::load(&g.pp(format!("transformer_blocks.{i}")), config),
        )?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config: config.clone(),
            shared,
            blocks,
            manifest,
        })
    }

    /// Suspend VMM block prefetch plans before a Tier 2 step-boundary yield (`xs-262`).
    pub fn suspend_vmm_plans(&mut self) {
        self.blocks.deactivate_plan();
    }

    /// Resume VMM block prefetch plans after a Tier 2 step-boundary yield (`xs-262`).
    pub fn resume_vmm_plans(
        &mut self,
        loras: &std::sync::Arc<LoraSet>,
        allow_plan_activate: bool,
    ) -> Result<()> {
        self.blocks.resume_plan(loras, allow_plan_activate)
    }

    /// Execute one real values-free Anima forward step on `Engine::dry_run` (`cr-415`).
    pub fn dry_run_step(
        cfg: &AnimaConfig,
        ctx: &mut StepCtx,
        batch: u32,
        height: u32,
        width: u32,
        text_tokens: u32,
        loader: &WeightLoader,
    ) -> Result<()> {
        let b = batch.max(1) as usize;
        let [_, ph, pw] = cfg.patch_size;
        let lat_h = ((height / 8) as usize).max(ph).div_ceil(ph) * ph;
        let lat_w = ((width / 8) as usize).max(pw).div_ceil(pw) * pw;
        let img_tokens = (lat_h / ph) * (lat_w / pw);
        let txt_tokens = (text_tokens as usize).max(crate::config::ANIMA_MIN_CONDITIONER_SEQ_LEN);
        let mut dit = Self::load(cfg, loader)?;
        let latents = ctx.alloc_persistent([b, cfg.in_channels, lat_h, lat_w], DType::Bf16)?;
        let text = ctx.alloc_persistent([b, txt_tokens, cfg.text_embed_dim], DType::Bf16)?;
        let rope = RopeTable::from_1d(ctx, img_tokens, cfg.attention_head_dim, 10_000.0, RopeLayout::SplitHalf)?;
        let _ = dit.forward(ctx, &latents, 0.5, &text, &rope, None, None, false)?;
        Ok(())
    }

    /// Forward pass for a single image frame:
    /// - `latents_nchw`: `[B, in_channels, H_lat, W_lat]` BF16
    /// - `timestep`: normalized flow-matching sigma in `[0, 1]` (already `/ num_train_timesteps`)
    /// - `encoder_hidden_states`: `[B, S_txt, text_embed_dim]` BF16
    /// - `rope`: precomputed 3D SplitHalf NTK RoPE table for `(1, H_lat, W_lat)`
    /// - `fb_cache`: optional per-condition First-Block Cache state (disabled when `None` or on boundary steps)
    ///
    /// Returns predicted velocity `[B, out_channels, H_lat, W_lat]` BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        ctx: &mut StepCtx,
        latents_nchw: &Tensor,
        timestep: f32,
        encoder_hidden_states: &Tensor,
        rope: &RopeTable,
        graphs: Option<&mut StepGraph>,
        fb_cache: Option<&mut FirstBlockCacheState>,
        allow_fb_skip: bool,
    ) -> Result<Tensor> {
        latents_nchw.validate_live()?;
        encoder_hidden_states.validate_live()?;
        if latents_nchw.ndim() != 4 {
            return Err(Error::Config(format!(
                "CosmosTransformer3DModel expects 4D [B, C, H_lat, W_lat], got {:?}",
                latents_nchw.shape()
            )));
        }
        let batch = latents_nchw.dim(0)?;
        let c_in = latents_nchw.dim(1)?;
        let lat_h = latents_nchw.dim(2)?;
        let lat_w = latents_nchw.dim(3)?;
        if c_in != self.config.in_channels {
            return Err(Error::Config(format!(
                "CosmosTransformer3DModel expected {} latent channels, got {c_in}",
                self.config.in_channels
            )));
        }
        if encoder_hidden_states.ndim() != 3 || encoder_hidden_states.dim(0)? != batch {
            return Err(Error::Config(format!(
                "CosmosTransformer3DModel expects 3D encoder_hidden_states with batch={batch}, got {:?}",
                encoder_hidden_states.shape()
            )));
        }
        let [pt, ph, pw] = self.config.patch_size;
        let hp = lat_h / ph;
        let wp = lat_w / pw;
        let img_tokens = hp * wp;
        let txt_tokens = encoder_hidden_states.dim(1)?;
        let d = self.config.hidden_size();

        // 1. Patchify + project + timestep embedding under pinned shared weights.
        let (mut hidden, temb, embedded_timestep_silu) = self.shared.with_pinned(ctx, |sh| {
            let patches = patchify_cosmos_latents(
                ctx,
                latents_nchw,
                [pt, ph, pw],
                self.config.concat_padding_mask,
            )?;
            let hidden = sh.patch_embed_proj.forward(ctx, &patches)?;

            // Match Diffusers: `timestep = t.expand(1).to(bf16) / 1000` -> Timesteps(2048, cos-first, unscaled_f32)
            let t_bf16 = strassen::diffusion::bf16_bits_to_f32(
                strassen::diffusion::f32_to_bf16_bits(timestep),
            );
            let t_proj_bytes = sinusoidal_timestep_embedding_bf16(
                &[t_bf16],
                d,
                SinusoidalTimestepConfig::unscaled_f32(),
            )?;
            let t_proj = ctx.from_host_bf16(&t_proj_bytes, [1, d])?;
            let t1 = sh.time_linear_1.forward(ctx, &t_proj)?;
            let t1_silu = nn::silu(ctx, &t1)?;
            let temb = sh.time_linear_2.forward(ctx, &t1_silu)?;
            let embedded_timestep = sh.time_norm.forward(ctx, &t_proj)?;
            let embedded_timestep_silu = nn::silu(ctx, &embedded_timestep)?;
            Ok((hidden, temb, embedded_timestep_silu))
        })?;

        // 2. Run 28 streamed transformer blocks (with optional First-Block Cache) keyed by
        // structural [`GraphKey`] (`cr-416`, zero manual geometry hashing).
        let use_fb = fb_cache.as_ref().is_some_and(|c| c.threshold > 0.0);
        let tag = if batch >= 2 {
            "batched_cfg_b2"
        } else {
            "unguided_b1"
        };
        let regime = ExecutionRegime::new(tag).with_segments(vec![
            RefSegmentMeta {
                role_tag: 1,
                token_len: img_tokens,
                start_offset: 0,
            },
            RefSegmentMeta {
                role_tag: 2,
                token_len: txt_tokens,
                start_offset: img_tokens,
            },
            RefSegmentMeta {
                role_tag: 0x414E_0000 | (batch as u32),
                token_len: d,
                start_offset: 0,
            },
        ]);
        let geom_hash = GraphKey::builder(0, batch as u16)
            .regime(&regime)
            .build()
            .fingerprint();

        if !use_fb {
            self.blocks
                .for_each_with_geometry(ctx, geom_hash, graphs, |s, idx, block| {
                    block.forward_in_place(
                        s,
                        &mut hidden,
                        encoder_hidden_states,
                        &embedded_timestep_silu,
                        &temb,
                        rope,
                        idx,
                    )
                })?;
        } else {
            let fb = fb_cache.expect("checked Some above");
            let hidden_in_f32 = ctx.to_host_f32(&hidden)?;
            let mut block0_out_f32: Option<Vec<f32>> = None;
            let mut first_res_f32: Option<Vec<f32>> = None;
            let mut skipped_tail = false;

            self.blocks
                .for_each_with_geometry(ctx, geom_hash, None, |s, idx, block| {
                    if idx == 0 {
                        block.forward_in_place(
                            s,
                            &mut hidden,
                            encoder_hidden_states,
                            &embedded_timestep_silu,
                            &temb,
                            rope,
                            idx,
                        )?;
                        let b0 = s.to_host_f32(&hidden)?;
                        let res: Vec<f32> = b0
                            .iter()
                            .zip(hidden_in_f32.iter())
                            .map(|(&a, &b)| a - b)
                            .collect();
                        if allow_fb_skip && fb.can_reuse(&res) {
                            let tail = fb.prev_tail_residual.as_ref().expect("checked in can_reuse");
                            let combined: Vec<f32> =
                                b0.iter().zip(tail.iter()).map(|(&a, &b)| a + b).collect();
                            let reused =
                                s.from_host_f32_as_bf16(&combined, [batch, img_tokens, d])?;
                            nn::copy_into(s, &reused, &mut hidden)?;
                            fb.hits += 1;
                            skipped_tail = true;
                        } else {
                            fb.misses += 1;
                            block0_out_f32 = Some(b0);
                            first_res_f32 = Some(res);
                        }
                        return Ok(());
                    }
                    if skipped_tail {
                        return Ok(());
                    }
                    block.forward_in_place(
                        s,
                        &mut hidden,
                        encoder_hidden_states,
                        &embedded_timestep_silu,
                        &temb,
                        rope,
                        idx,
                    )
                })?;

            if !skipped_tail
                && let (Some(b0), Some(res)) = (block0_out_f32, first_res_f32)
            {
                let final_f32 = ctx.to_host_f32(&hidden)?;
                let tail: Vec<f32> = final_f32
                    .iter()
                    .zip(b0.iter())
                    .map(|(&a, &b)| a - b)
                    .collect();
                fb.prev_first_residual = Some(res);
                fb.prev_tail_residual = Some(tail);
            }
        }

        // 3. Final fused AdaLnLayerNorm + proj_out + asymmetric unpatchify.
        self.shared.with_pinned(ctx, |sh| {
            let (shift, scale) = sh
                .norm_out
                .modulation(ctx, &embedded_timestep_silu, &temb)?;
            let projected = sh.proj_out.forward_with_prologue(
                ctx,
                &hidden,
                LinearPrologue::AdaLnLayerNorm {
                    shift: &shift,
                    scale: &scale,
                    eps: sh.norm_out.norm.eps,
                },
            )?;
            unpatchify_cosmos_latents(ctx, &projected, hp, wp, [pt, ph, pw], self.config.out_channels)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use strassen::engine::Engine;
    use strassen::{QuantLane, SmArch};
    use strassen::weights::WeightLoader;
    use strassen_components::fixture::deterministic_bf16_vec;

    use super::*;

    fn mini_anima_config() -> AnimaConfig {
        AnimaConfig {
            in_channels: 4,
            out_channels: 4,
            num_attention_heads: 2,
            attention_head_dim: 16,
            num_layers: 1,
            mlp_ratio: 2.0,
            text_embed_dim: 16,
            adaln_lora_dim: 8,
            max_size: [16, 16, 16],
            patch_size: [1, 2, 2],
            rope_scale: [1.0, 2.0, 2.0],
            concat_padding_mask: true,
            layer_norm_eps: 1e-6,
            qk_norm_eps: 1e-5,
        }
    }

    #[test]
    fn anima_adaln_prologue_and_prepared_qkv_kv_match_unfused_exact() {
        let cfg = mini_anima_config();
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 31);
        let model = CosmosTransformer3DModel::load(&cfg, &loader).unwrap();

        let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
        let d = cfg.hidden_size();
        let td = cfg.text_embed_dim;
        let seq = 4;
        let s_txt = 3;

        let hidden = ctx
            .from_host_bf16(&deterministic_bf16_vec(1, seq * d, 0.5), [1, seq, d])
            .unwrap();
        let enc = ctx
            .from_host_bf16(&deterministic_bf16_vec(2, s_txt * td, 0.5), [1, s_txt, td])
            .unwrap();
        let t_silu = ctx
            .from_host_bf16(&deterministic_bf16_vec(3, d, 0.25), [1, d])
            .unwrap();
        let temb = ctx
            .from_host_bf16(&deterministic_bf16_vec(4, 3 * d, 0.25), [1, 3 * d])
            .unwrap();

        let block = model.blocks.get(0).unwrap();

        // 1. Cross-attention: fused AdaLnLayerNorm(norm2) -> to_q + prepared KV matches unfused.
        let (sh2, sc2, _) = block.norm2.modulation(&ctx, &t_silu, &temb).unwrap();
        let fused_cross = block
            .attn2
            .forward_cross(
                &ctx,
                &hidden,
                LinearPrologue::AdaLnLayerNorm {
                    shift: &sh2,
                    scale: &sc2,
                    eps: block.norm2.norm.eps,
                },
                &enc,
                0,
            )
            .unwrap()
            .to_host_f32(&ctx)
            .unwrap();

        let (normed2, _) = block.norm2.forward(&ctx, &hidden, &t_silu, &temb).unwrap();
        let unfused_q = block
            .attn2
            .to_q
            .forward(&ctx, &normed2)
            .unwrap()
            .view([1, seq, cfg.num_attention_heads, cfg.attention_head_dim])
            .unwrap();
        let unfused_k = block
            .attn2
            .to_k
            .forward(&ctx, &enc)
            .unwrap()
            .view([1, s_txt, cfg.num_attention_heads, cfg.attention_head_dim])
            .unwrap();
        let unfused_v = block
            .attn2
            .to_v
            .forward(&ctx, &enc)
            .unwrap()
            .view([1, s_txt, cfg.num_attention_heads, cfg.attention_head_dim])
            .unwrap();
        let qn = block.attn2.norm_q.forward(&ctx, &unfused_q).unwrap();
        let kn = block.attn2.norm_k.forward(&ctx, &unfused_k).unwrap();
        let unfused_cross_attn = Attention::new(cfg.num_attention_heads, cfg.attention_head_dim)
            .forward(&ctx, &qn, &kn, &unfused_v, AttnSpec::new().with_layer(0))
            .unwrap()
            .view([1, seq, d])
            .unwrap();
        let unfused_cross = block
            .attn2
            .to_out
            .forward(&ctx, &unfused_cross_attn)
            .unwrap()
            .to_host_f32(&ctx)
            .unwrap();
        assert_eq!(fused_cross, unfused_cross);

        // 2. FFN: fused AdaLnLayerNorm(norm3) -> ff_up matches unfused norm3.forward -> ff_up.
        let (sh3, sc3, _) = block.norm3.modulation(&ctx, &t_silu, &temb).unwrap();
        let fused_up = block
            .ff_up
            .forward_with_prologue(
                &ctx,
                &hidden,
                LinearPrologue::AdaLnLayerNorm {
                    shift: &sh3,
                    scale: &sc3,
                    eps: block.norm3.norm.eps,
                },
            )
            .unwrap()
            .to_host_f32(&ctx)
            .unwrap();
        let (normed3, _) = block.norm3.forward(&ctx, &hidden, &t_silu, &temb).unwrap();
        let unfused_up = block
            .ff_up
            .forward(&ctx, &normed3)
            .unwrap()
            .to_host_f32(&ctx)
            .unwrap();
        assert_eq!(fused_up, unfused_up);

        // 3. Final output head: fused AdaLnLayerNorm(norm_out) -> proj_out matches unfused.
        let (fused_proj, unfused_proj) = model
            .shared
            .with_pinned(&ctx, |sh| {
                let (sh_out, sc_out) = sh.norm_out.modulation(&ctx, &t_silu, &temb)?;
                let fused = sh
                    .proj_out
                    .forward_with_prologue(
                        &ctx,
                        &hidden,
                        LinearPrologue::AdaLnLayerNorm {
                            shift: &sh_out,
                            scale: &sc_out,
                            eps: sh.norm_out.norm.eps,
                        },
                    )?
                    .to_host_f32(&ctx)?;
                let normed_out = sh.norm_out.norm.forward_adaln(&ctx, &hidden, &sh_out, &sc_out)?;
                let unfused = sh.proj_out.forward(&ctx, &normed_out)?.to_host_f32(&ctx)?;
                Ok((fused, unfused))
            })
            .unwrap();
        assert_eq!(fused_proj, unfused_proj);

        // 4. Self-attention prepared QKV matches separate Q/K/V calls bit-for-bit.
        let prep = Linear::prepare_int8_input(
            &ctx,
            &hidden,
            &[&block.attn1.to_q, &block.attn1.to_k, &block.attn1.to_v],
        )
        .unwrap();
        assert_eq!(
            block.attn1.to_q.forward_prepared(&ctx, &prep).unwrap().to_host_f32(&ctx).unwrap(),
            block.attn1.to_q.forward(&ctx, &hidden).unwrap().to_host_f32(&ctx).unwrap(),
        );
        assert_eq!(
            block.attn1.to_k.forward_prepared(&ctx, &prep).unwrap().to_host_f32(&ctx).unwrap(),
            block.attn1.to_k.forward(&ctx, &hidden).unwrap().to_host_f32(&ctx).unwrap(),
        );
        assert_eq!(
            block.attn1.to_v.forward_prepared(&ctx, &prep).unwrap().to_host_f32(&ctx).unwrap(),
            block.attn1.to_v.forward(&ctx, &hidden).unwrap().to_host_f32(&ctx).unwrap(),
        );
    }

    #[test]
    fn cosmos_batched_b2_matches_two_b1_passes_exact() {
        let cfg = mini_anima_config();
        let engine = Engine::cpu(SmArch::Sm120);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 73);
        let mut model = CosmosTransformer3DModel::load(&cfg, &loader).unwrap();

        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
        let lat_c = cfg.in_channels;
        let lat_h = 4;
        let lat_w = 4;
        let s_txt = 6;
        let td = cfg.text_embed_dim;

        let rope = build_cosmos_3d_rope(&ctx, &cfg, 1, lat_h, lat_w).unwrap();
        let lat_bytes = deterministic_bf16_vec(11, lat_c * lat_h * lat_w, 0.75);
        let pos_bytes = deterministic_bf16_vec(12, s_txt * td, 0.6);
        let neg_bytes = deterministic_bf16_vec(13, s_txt * td, 0.6);

        let lat_b1 = ctx.from_host_bf16(&lat_bytes, [1, lat_c, lat_h, lat_w]).unwrap();
        let pos_b1 = ctx.from_host_bf16(&pos_bytes, [1, s_txt, td]).unwrap();
        let neg_b1 = ctx.from_host_bf16(&neg_bytes, [1, s_txt, td]).unwrap();

        let timestep = 0.625f32;
        let cond_b1 = model
            .forward(&mut ctx, &lat_b1, timestep, &pos_b1, &rope, None, None, false)
            .unwrap()
            .to_host_f32(&ctx)
            .unwrap();
        let uncond_b1 = model
            .forward(&mut ctx, &lat_b1, timestep, &neg_b1, &rope, None, None, false)
            .unwrap()
            .to_host_f32(&ctx)
            .unwrap();

        let mut lat_b2_bytes = Vec::with_capacity(lat_bytes.len() * 2);
        lat_b2_bytes.extend_from_slice(&lat_bytes);
        lat_b2_bytes.extend_from_slice(&lat_bytes);
        let mut enc_b2_bytes = Vec::with_capacity(pos_bytes.len() + neg_bytes.len());
        enc_b2_bytes.extend_from_slice(&pos_bytes);
        enc_b2_bytes.extend_from_slice(&neg_bytes);

        let lat_b2 = ctx
            .from_host_bf16(&lat_b2_bytes, [2, lat_c, lat_h, lat_w])
            .unwrap();
        let enc_b2 = ctx.from_host_bf16(&enc_b2_bytes, [2, s_txt, td]).unwrap();

        let out_b2 = model
            .forward(&mut ctx, &lat_b2, timestep, &enc_b2, &rope, None, None, false)
            .unwrap();
        assert_eq!(out_b2.shape(), &[2, cfg.out_channels, lat_h, lat_w]);
        let out_b2_f32 = ctx.to_host_f32(&out_b2).unwrap();
        let (cond_b2, uncond_b2) = out_b2_f32.split_at(cond_b1.len());

        let max_diff_cond = cond_b1
            .iter()
            .zip(cond_b2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_diff_uncond = uncond_b1
            .iter()
            .zip(uncond_b2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cond_vs_uncond = cond_b2
            .iter()
            .zip(uncond_b2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(
            max_diff_cond < 1e-4,
            "batched B=2 cond slice drifted from B=1: max_abs_diff={max_diff_cond}"
        );
        assert!(
            max_diff_uncond < 1e-4,
            "batched B=2 uncond slice drifted from B=1: max_abs_diff={max_diff_uncond}"
        );
        assert!(
            cond_vs_uncond > 1e-4,
            "distinct pos/neg text embeddings must produce distinct B=2 slices (diff={cond_vs_uncond})"
        );
    }
}
