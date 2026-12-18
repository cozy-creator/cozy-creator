//! Executable `MOSSImageTransformer` (463 tensors), 2-block `TextProjection`, 42 `SiTU`
//! DiT blocks, split-half 4D RoPE `(r, f, h, w)`, reference KV cache precomputation at `t = 0`,
//! `UNCOND_SKIP = {22}` CFG execution, and [`MossImagePipeline`] built cleanly on `strassen::v1`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen_components::fixture::{
    DeterministicNormalRng, f32_to_bf16_bytes, noise_start_latent_bf16,
};
pub use strassen_components::rope::{
    moss_4d_positions as moss_joint_positions,
    moss_4d_positions_with_offset as moss_joint_positions_with_offset, moss_image_positions,
    moss_image_positions_with_offset, moss_reference_positions, moss_text_positions,
    moss_text_positions_with_offset,
};
use strassen_components::schedule::{
    SinusoidalTimestepConfig, sinusoidal_timestep_embedding_bf16, truncate_schedule_for_denoise,
};
use strassen_components::vae::autoencoder_kl::{Flux2Vae, VaeConfig, VaeTileConfig};
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::model::{
    GenerateOutput, LoraSpec, ReferenceMedia, ReferenceRole, RunCallbacks, TaskKind,
};
use strassen::nn::{
    self, AttnSpec, Attention, GateMode, KvCacheOp, Linear, LinearPrologue, RMSNorm, RopeLayout,
    RopeTable,
};
use strassen::scheduler::MossSnappedSchedule;
use strassen::adapter::{AttentionPolicy, LoraAdapter, LoraSet, QuantPolicy};
use strassen::graph::{GraphStats, StepGraph, geometry_hash};
use strassen::tensor::{DType, StorageRef, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightManifest, WeightTensor};
use strassen::yield_gate::StepYieldGate;
use strassen_components::rope::persist_rope;

use crate::config::{MossImageConfig, MossImageModel};
use crate::{MOSS_MAX_REFERENCES, MOSS_MAX_TEXT_TOKENS, MOSS_PATCH_PX, MOSS_REFERENCE_EDGE};

/// Shared `AutoencoderKLFlux2` VAE handle (supports MOSS-Image's asymmetric `[96, 192, 384, 384]`
/// decoder paired with FLUX.2's `[128, 256, 512, 512]` encoder and 128-channel BatchNorm stats).
pub type MossVae = Flux2Vae;

/// Canonical asymmetric `AutoencoderKLFlux2` config for MOSS-Image (`[96, 192, 384, 384]` decoder).
pub fn moss_vae_config() -> VaeConfig {
    VaeConfig::moss_flux2()
}

/// Preprocess an RGB8 reference image for MOSS-Image-Edit (`packages/moss-image/moss_image/model.py`):
/// - Cap the longest edge at [`MOSS_REFERENCE_EDGE`] (`512` px) without upscaling smaller images:
///   `scale = (512.0 / max(w, h) as f64).min(1.0)`
/// - Snap each dimension onto the `16`-pixel DiT patch grid (floored at `16`):
///   `out_w = ((w as f64 * scale / 16.0).round() as usize * 16).max(16)`
///   `out_h = ((h as f64 * scale / 16.0).round() as usize * 16).max(16)`
/// - Resize with zero-stretch cover-crop Lanczos-3 (`resize_cover_crop_rgb8`) so grid rounding
///   never introduces non-uniform aspect stretch.
pub fn prepare_moss_reference_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
) -> strassen::Result<(Vec<u8>, u32, u32)> {
    if width == 0 || height == 0 {
        return Err(strassen::Error::Config(format!(
            "MOSS-Image reference dimensions must be non-zero, got {width}x{height}"
        )));
    }
    let expected_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| {
            strassen::Error::Config(format!(
                "MOSS-Image reference dimensions overflow RGB8 byte count: {width}x{height}"
            ))
        })?;
    if rgb.len() != expected_bytes {
        return Err(strassen::Error::Config(format!(
            "MOSS-Image reference RGB8 length {} != expected {expected_bytes} for {width}x{height}",
            rgb.len()
        )));
    }

    let scale = (f64::from(MOSS_REFERENCE_EDGE) / f64::from(width.max(height))).min(1.0);
    let out_w = ((f64::from(width) * scale / 16.0).round() as usize * 16).max(16);
    let out_h = ((f64::from(height) * scale / 16.0).round() as usize * 16).max(16);
    let out_w_u32 = u32::try_from(out_w).map_err(|_| {
        strassen::Error::Config(format!("MOSS-Image reference width {out_w} overflows u32"))
    })?;
    let out_h_u32 = u32::try_from(out_h).map_err(|_| {
        strassen::Error::Config(format!("MOSS-Image reference height {out_h} overflows u32"))
    })?;

    if out_w_u32 == width && out_h_u32 == height {
        return Ok((rgb.to_vec(), out_w_u32, out_h_u32));
    }

    let resized = resize_cover_crop_rgb8(
        rgb,
        width as usize,
        height as usize,
        out_w,
        out_h,
        RoundingMode::HalfAwayFromZero,
    )
    .map_err(|e| strassen::Error::Config(e.to_string()))?;
    Ok((resized, out_w_u32, out_h_u32))
}

/// Preprocess an RGB8 control map (`pose`/`depth`/`canny`/`lineart`/`sketch`) for MOSS-Image
/// control LoRAs (thedeoxen's ai-toolkit workflows): size directly to the full output canvas
/// `(target_w, target_h)` with zero-stretch cover-crop Lanczos-3 (no 512 px cap).
pub fn prepare_moss_control_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    target_w: u32,
    target_h: u32,
) -> strassen::Result<Vec<u8>> {
    if width == 0 || height == 0 || target_w == 0 || target_h == 0 {
        return Err(strassen::Error::Config(format!(
            "MOSS-Image control map dimensions must be non-zero, got {width}x{height} -> {target_w}x{target_h}"
        )));
    }
    let expected_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| {
            strassen::Error::Config(format!(
                "MOSS-Image control map dimensions overflow RGB8 byte count: {width}x{height}"
            ))
        })?;
    if rgb.len() != expected_bytes {
        return Err(strassen::Error::Config(format!(
            "MOSS-Image control map RGB8 length {} != expected {expected_bytes} for {width}x{height}",
            rgb.len()
        )));
    }
    if width == target_w && height == target_h {
        return Ok(rgb.to_vec());
    }
    resize_cover_crop_rgb8(
        rgb,
        width as usize,
        height as usize,
        target_w as usize,
        target_h as usize,
        RoundingMode::HalfAwayFromZero,
    )
    .map_err(|e| strassen::Error::Config(e.to_string()))
}

#[inline]
fn is_control_role(role: ReferenceRole) -> bool {
    matches!(
        role,
        ReferenceRole::Depth | ReferenceRole::Canny | ReferenceRole::Mask | ReferenceRole::PlateMask
    )
}

/// Logical inference endpoint selected by [`MossImagePipeline::resolve_endpoint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MossEndpoint {
    TextToImage,
    Edit,
    Control,
    ImageToImage,
    Upscale,
}

/// Forward execution mode hashed into [`StepGraph`] `geometry_hash`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum MossForwardMode {
    Denoise = 0,
    RefKvPrecompute = 1,
    DenoiseCfg = 2,
}

/// Deterministic 64-bit `StepGraph` geometry hash capturing mode, image/text/ref sequence lengths,
/// hidden dimension, unconditional branch flag, and the exact active `uncond_skip_layers` set.
pub fn moss_step_geometry_hash(
    mode: MossForwardMode,
    img_tokens: usize,
    txt_tokens: usize,
    ref_kv_len: usize,
    dim: usize,
    is_uncond: bool,
    uncond_skip_layers: &[usize],
) -> u64 {
    let mut dims = Vec::with_capacity(7 + if is_uncond { uncond_skip_layers.len() } else { 0 });
    dims.push(mode as usize);
    dims.push(img_tokens);
    dims.push(txt_tokens);
    dims.push(ref_kv_len);
    dims.push(dim);
    dims.push(usize::from(is_uncond));
    if is_uncond {
        let mut sorted = uncond_skip_layers.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        dims.push(sorted.len());
        dims.extend(sorted);
    } else {
        dims.push(0);
    }
    geometry_hash(&dims)
}

/// Deterministic 64-bit `StepGraph` geometry hash for a fused single-pass CFG step
/// ([`MossForwardMode::DenoiseCfg`]), capturing both conditional and unconditional text lengths,
/// reference KV length, image tokens, hidden dim, and canonical `uncond_skip_layers`.
pub fn moss_cfg_geometry_hash(
    img_tokens: usize,
    cond_txt_tokens: usize,
    uncond_txt_tokens: usize,
    ref_kv_len: usize,
    dim: usize,
    uncond_skip_layers: &[usize],
) -> u64 {
    let mut sorted = uncond_skip_layers.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut dims = Vec::with_capacity(7 + sorted.len());
    dims.push(MossForwardMode::DenoiseCfg as usize);
    dims.push(img_tokens);
    dims.push(cond_txt_tokens);
    dims.push(uncond_txt_tokens);
    dims.push(ref_kv_len);
    dims.push(dim);
    dims.push(sorted.len());
    dims.extend(sorted);
    geometry_hash(&dims)
}

/// Mix `StepCtx` scratch arena identity and active `LoraSet` into a MOSS geometry hash so
/// cached `StepGraph`s never alias across arenas or LoRA sets.
fn moss_effective_geometry_hash(base_geom: u64, ctx: &StepCtx) -> u64 {
    let arena_id = ctx.scratch().arena_id();
    geometry_hash(&[
        (base_geom & 0xffff_ffff) as usize,
        (base_geom >> 32) as usize,
        (arena_id & 0xffff_ffff) as usize,
        (arena_id >> 32) as usize,
        ctx.loras().len(),
        ctx.loras().fingerprint() as usize,
    ])
}

// ============================================================================
// Split-Half 4D RoPE `(r, f, h, w)` Position Builders & Sinusoidal Timestep
// ============================================================================

/// Build a split-half 4D RoPE table from `(r, f, h, w)` coordinates matching
/// `packages/moss-image/moss_image/model.py::MossTransformer::phase` + `rotate`.
pub fn build_moss_rope_table(
    ctx: &StepCtx,
    cfg: &MossImageConfig,
    positions: &[[f32; 4]],
) -> strassen::Result<RopeTable> {
    cfg.validate()?;
    let pos_vecs: Vec<Vec<f32>> = positions.iter().map(|p| p.to_vec()).collect();
    RopeTable::from_nd_axes(
        ctx,
        &pos_vecs,
        &cfg.rope_axes_dims(),
        cfg.rope_base,
        RopeLayout::SplitHalf,
    )
}

/// Exact f64 sinusoidal timestep embedding matching `MossTransformer::modulation`:
/// `freq[i] = 10000^(-i / (freq_dim / 2))`, `[cos(t * freq); sin(t * freq)]` cast to BF16.
pub fn moss_timestep_sinusoidal_bf16(timestep: f32, freq_dim: usize) -> Vec<u8> {
    sinusoidal_timestep_embedding_bf16(&[timestep], freq_dim, SinusoidalTimestepConfig::unscaled_f64())
        .expect("moss_timestep_sinusoidal_bf16 requires finite timestep and positive even freq_dim")
}

// ============================================================================
// Strassen v1 Declarative MOSS-Image Modules (Single Source of Truth: 463 Tensors)
// ============================================================================

/// One text refiner block (`text_embedder.blocks.{i}`, 14 tensors, BF16).
#[derive(Debug)]
pub struct TextBlock {
    pub norm1: RMSNorm,
    pub norm2: RMSNorm,
    pub q_norm: RMSNorm,
    pub k_norm: RMSNorm,
    pub qkv: Linear,
    pub proj: Linear,
    pub ffn_gate: Linear,
    pub ffn_up: Linear,
    pub ffn_down: Linear,
    pub attn: Attention,
    pub dim: usize,
}

impl TextBlock {
    pub fn load(cfg: &MossImageConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let d = cfg.dim;
        let hd = cfg.head_dim;
        let ff = cfg.ffn_dim;
        Ok(Self {
            norm1: w.rms_norm("norm1", d, cfg.eps)?,
            norm2: w.rms_norm("norm2", d, cfg.eps)?,
            q_norm: w.rms_norm("q_norm", hd, cfg.eps)?,
            k_norm: w.rms_norm("k_norm", hd, cfg.eps)?,
            qkv: w.linear_bias_no_quant("qkv", d, 3 * d)?,
            proj: w.linear_bias_no_quant("proj", d, d)?,
            ffn_gate: w.linear_bias_no_quant("ffn_gate", d, ff)?,
            ffn_up: w.linear_bias_no_quant("ffn_up", d, ff)?,
            ffn_down: w.linear_bias_no_quant("ffn_down", ff, d)?,
            attn: Attention::new(cfg.num_heads, hd),
            dim: d,
        })
    }

    /// Execute one text refiner block in-place over `x` (`[seq_txt, dim]`, BF16).
    pub fn forward(
        &self,
        ctx: &StepCtx,
        x: &mut Tensor,
        rope_txt: &RopeTable,
    ) -> strassen::Result<()> {
        let seq = x.dim(0)?;
        let d = self.dim;
        let (h, hd) = (self.attn.heads, self.attn.head_dim);

        ctx.scope(|s| {
            let proj_out = s.scoped_out([seq, d], x.dtype(), |o_s, o_out| {
                let attn_out = o_s.scoped_out([seq, d], x.dtype(), |in_s, out| {
                    let n1 = self.norm1.forward(in_s, x)?;
                    let qkv = self.qkv.forward(in_s, &n1)?;
                    let (q, k, v) = rope_txt.split_qkv_norm_rope(
                        in_s,
                        &qkv,
                        h,
                        h,
                        hd,
                        Some(&self.q_norm),
                        Some(&self.k_norm),
                    )?;
                    let a = self
                        .attn
                        .forward(in_s, &q, &k, &v, AttnSpec::new().with_exact_layer(true))?
                        .view([seq, d])?;
                    nn::copy_into(in_s, &a, out)
                })?;
                self.proj.forward_into(o_s, &attn_out, o_out)
            })?;

            // Fused attention residual + norm2 (`cr-370`) in a single HBM pass.
            let y = self.norm2.forward_residual_adaln(
                s,
                x,
                &proj_out,
                None,
                GateMode::Linear,
                None,
                None,
            )?;
            let gate = self.ffn_gate.forward(s, &y)?;
            let up = self.ffn_up.forward(s, &y)?;
            // `nn::situ_split(ctx, gate, up)` computes `(4*tanh(gate/4)*sig(gate)) * (25*tanh(up/25))`.
            let act = nn::situ_split(s, &gate, &up)?;
            let ffn_out = self.ffn_down.forward(s, &act)?;
            nn::add_in_place(s, x, &ffn_out)
        })
    }
}

/// 2-block `TextProjection` (`text_embedder`: `proj` + `blocks.{0..text_embedder_layers}`).
#[derive(Debug)]
pub struct TextProjection {
    pub proj: Linear,
    pub blocks: Vec<TextBlock>,
}

impl TextProjection {
    pub fn load(cfg: &MossImageConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let proj = w.linear_bias_no_quant("proj", cfg.text_dim, cfg.dim)?;
        let bw = w.pp("blocks");
        let mut blocks = Vec::with_capacity(cfg.text_embedder_layers);
        for i in 0..cfg.text_embedder_layers {
            blocks.push(TextBlock::load(cfg, &bw.pp(i.to_string()))?);
        }
        Ok(Self { proj, blocks })
    }

    /// Project Qwen3.5-9B `result_norm` hidden states `[seq_txt, text_dim]` -> `[seq_txt, dim]`
    /// into caller-provided `out` (`[seq_txt, dim]`, BF16).
    pub fn forward_into(
        &self,
        ctx: &StepCtx,
        context: &Tensor,
        rope_txt: &RopeTable,
        out: &mut Tensor,
    ) -> strassen::Result<()> {
        self.proj.forward_into(ctx, context, out)?;
        for block in &self.blocks {
            block.forward(ctx, out, rope_txt)?;
        }
        Ok(())
    }
}

/// Pinned shared embedders, `TextProjection`, shared modulation heads, and final video head
/// (43 tensors in production MOSS-Image).
#[derive(Debug)]
pub struct MossPinnedModules {
    pub rope_bands: WeightTensor,
    pub video_embedder: Linear,
    pub text_embedder: TextProjection,
    pub time_embedding_0: Linear,
    pub time_embedding_2: Linear,
    pub shared_block_modulation: Linear,
    pub video_head_modulation: Linear,
    pub final_norm_video: RMSNorm,
    pub final_linear_video: Linear,
}

impl MossPinnedModules {
    pub fn load(cfg: &MossImageConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let te = w.pp("time_embedding");
        Ok(Self {
            rope_bands: w.pp("rope").tensor("bands", [cfg.num_rope_bands()])?,
            video_embedder: w.linear_bias_no_quant("video_embedder", cfg.latent_channels, cfg.dim)?,
            text_embedder: TextProjection::load(cfg, &w.pp("text_embedder"))?,
            time_embedding_0: te.linear_bias_no_quant("0", cfg.freq_dim, cfg.dim)?,
            time_embedding_2: te.linear_bias_no_quant("2", cfg.dim, cfg.dim)?,
            shared_block_modulation: w.linear_bias_no_quant(
                "shared_block_modulation",
                cfg.dim,
                6 * cfg.dim,
            )?,
            video_head_modulation: w.linear_bias_no_quant(
                "video_head_modulation",
                cfg.dim,
                2 * cfg.dim,
            )?,
            final_norm_video: w.rms_norm("final_norm_video", cfg.dim, cfg.eps)?,
            final_linear_video: w.linear_no_quant(
                "final_linear_video",
                cfg.dim,
                cfg.latent_channels,
            )?,
        })
    }
}

/// One MOSS-Image single-stream DiT block (`layers.{i}`, 10 tensors; 42 blocks = 420 tensors).
///
/// Attention uses modulated RMSNorm + separate `q/k/v` sharing one [`Linear::prepare_int8_input`]
/// quantization/ConvRot pass (keeping `N = 3072` in Banded L2-swizzle, producing 100% contiguous
/// Q/K/V for cuDNN 9 SDPA & `KvCacheOp::StaticPrefix`, and avoiding 3× padded LoRA cache entries
/// on `edit_lora`) + fused per-head QK-RMSNorm + split-half 4D RoPE + `proj_o`; FFN uses modulated
/// RMSNorm + packed `ffn_up_gate` (`[up | gate]`, `up` FIRST, `gate` SECOND) +
/// `LinearPrologue::SiTU` into `ffn_down`.
#[derive(Debug)]
pub struct MossDiTBlock {
    pub norm1: RMSNorm,
    pub norm2: RMSNorm,
    pub q_norm: RMSNorm,
    pub k_norm: RMSNorm,
    pub proj_q: Linear,
    pub proj_k: Linear,
    pub proj_v: Linear,
    pub proj_o: Linear,
    pub ffn_up_gate: Linear,
    pub ffn_down: Linear,
    pub attn: Attention,
    pub dim: usize,
}

impl MossDiTBlock {
    pub fn load(cfg: &MossImageConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let d = cfg.dim;
        let hd = cfg.head_dim;
        let ff = cfg.ffn_dim;
        let p = w.pp("proj");
        Ok(Self {
            norm1: w.rms_norm("norm1", d, cfg.eps)?,
            norm2: w.rms_norm("norm2", d, cfg.eps)?,
            q_norm: w.rms_norm("q_norm", hd, cfg.eps)?,
            k_norm: w.rms_norm("k_norm", hd, cfg.eps)?,
            proj_q: p.linear("q", d, d)?,
            proj_k: p.linear("k", d, d)?,
            proj_v: p.linear("v", d, d)?,
            proj_o: p.linear("o", d, d)?,
            ffn_up_gate: p.linear("ffn_up_gate", d, 2 * ff)?,
            ffn_down: p.linear("ffn_down", ff, d)?,
            attn: Attention::new(cfg.num_heads, hd),
            dim: d,
        })
    }

    /// Fused attention gated residual + `norm2` AdaLN (+ direct rowwise FP8 E4M3 quantize when
    /// `ffn_up_gate` runs on `Fp8Rowwise` with zero active runtime LoRAs) -> `ffn_up_gate` GEMM.
    ///
    /// Eliminates the redundant `hidden` read/write between attention residual and `norm2`, and on
    /// `Fp8Rowwise` without LoRAs eliminates the intermediate BF16 `norm_f` buffer and separate
    /// FP8 quantization launch completely (`cr-370`).
    #[allow(clippy::too_many_arguments)]
    fn norm2_residual_ffn_up_gate_into(
        &self,
        ctx: &StepCtx,
        hidden: &mut Tensor,
        attn_proj: &Tensor,
        attn_gate: &Tensor,
        ffn_shift: &Tensor,
        ffn_scale: &Tensor,
        out: &mut Tensor,
    ) -> strassen::Result<()> {
        let rows = hidden.dim(0)?;
        if self.ffn_up_gate.accepts_prequantized_fp8_only(ctx, rows) {
            let (fp8_act, row_scales) = self.norm2.forward_residual_adaln_fp8(
                ctx,
                hidden,
                attn_proj,
                Some(attn_gate),
                GateMode::Linear,
                Some(ffn_shift),
                Some(ffn_scale),
            )?;
            return self
                .ffn_up_gate
                .forward_prequantized_fp8_into(ctx, &fp8_act, &row_scales, out);
        }
        let norm_f = self.norm2.forward_residual_adaln(
            ctx,
            hidden,
            attn_proj,
            Some(attn_gate),
            GateMode::Linear,
            Some(ffn_shift),
            Some(ffn_scale),
        )?;
        self.ffn_up_gate.forward_into(ctx, &norm_f, out)
    }

    /// Execute one DiT block in-place over `hidden` (`[seq, dim]`, BF16) with optional KV-cache
    /// operation (`KvCacheOp::Extract` during `t=0` ref precompute or `KvCacheOp::StaticPrefix`
    /// during denoising steps).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ctx: &StepCtx,
        hidden: &mut Tensor,
        modulation: &Tensor,
        rope: &RopeTable,
        kv_cache: Option<KvCacheOp<'_>>,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        let seq = hidden.dim(0)?;
        let d = self.dim;
        let (h, hd) = (self.attn.heads, self.attn.head_dim);
        let m = modulation.chunk(6, 1)?;

        // Single block scope: Q/K/V/SDPA/attn_out are reclaimed before `proj_o`, and `proj_o` +
        // `norm2` scratch are reclaimed before `ffn_down` while fusing `gate_residual + norm2_adaln`
        // (+ rowwise FP8 quant on `Fp8Rowwise` without LoRAs) in one pass (`cr-370`).
        ctx.scope(|block_s| {
            let up_gate = block_s.scoped_out(
                [seq, self.ffn_up_gate.out_features],
                hidden.dtype(),
                |s, ug_out| {
                    let o = s.scoped_out([seq, d], hidden.dtype(), |o_s, o_out| {
                        let attn_out = o_s.scoped_out([seq, d], hidden.dtype(), |in_s, out| {
                            let norm_a = self.norm1.forward_adaln(in_s, hidden, &m[0], &m[1])?;
                            let prep_qkv = Linear::prepare_int8_input(
                                in_s,
                                &norm_a,
                                &[&self.proj_q, &self.proj_k, &self.proj_v],
                            )?;
                            let mut q = self
                                .proj_q
                                .forward_prepared(in_s, &prep_qkv)?
                                .view([1, seq, h, hd])?;
                            let mut k = self
                                .proj_k
                                .forward_prepared(in_s, &prep_qkv)?
                                .view([1, seq, h, hd])?;
                            let v = self
                                .proj_v
                                .forward_prepared(in_s, &prep_qkv)?
                                .view([1, seq, h, hd])?;
                            rope.apply_qk_in_place(
                                in_s,
                                &mut q,
                                &mut k,
                                Some(&self.q_norm),
                                Some(&self.k_norm),
                            )?;
                            let mut spec = AttnSpec::new()
                                .with_layer(layer_idx)
                                .with_step(step_idx)
                                .with_total_steps(total_steps);
                            if let Some(op) = kv_cache {
                                spec = spec.with_kv_cache(op);
                            }
                            let mut out_4d = out.view([1, seq, h, hd])?;
                            self.attn.forward_into(in_s, &q, &k, &v, spec, &mut out_4d)
                        })?;
                        self.proj_o.forward_into(o_s, &attn_out, o_out)
                    })?;
                    self.norm2_residual_ffn_up_gate_into(
                        s,
                        hidden,
                        &o,
                        &m[2],
                        &m[3],
                        &m[4],
                        ug_out,
                    )
                },
            )?;
            self.ffn_down.forward_with_prologue_residual_gate_into(
                block_s,
                &up_gate,
                LinearPrologue::SiTU,
                Some(&m[5]),
                GateMode::Linear,
                hidden,
            )
        })
    }

    /// Execute one non-skipped CFG DiT block in-place over packed `[s_cond + s_uncond, dim]`
    /// (`[cond_tokens; uncond_tokens]`) using batched `M = s_cond + s_uncond` Q/K/V/O GEMMs
    /// (sharing one [`Linear::prepare_int8_input`] pass across `proj_q`/`proj_k`/`proj_v` so
    /// `N = 3072` stays in Banded L2-swizzle and Q/K/V remain 100% contiguous!), fused
    /// attention-residual + `norm2` AdaLN (`cr-370`), SiTU FFN, and gated residuals:
    /// - When `same_seq_and_rope && s_cond == s_uncond`: runs `B = 2` batched QK-RMSNorm + 4D RoPE
    ///   + FlashAttention directly on contiguous Q/K/V views.
    /// - Otherwise (`s_cond != s_uncond`): runs ONE single `rope_cfg_packed.apply_qk_in_place`
    ///   over contiguous `[1, s_cond + s_uncond, h, hd]` `q_packed`/`k_packed`, then two zero-copy
    ///   contiguous `B = 1` SDPA calls (keeping `BlockSparseInt8Mma` active with zero padding error).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_cfg_batched(
        &self,
        ctx: &StepCtx,
        joint_packed: &mut Tensor,
        s_cond: usize,
        s_uncond: usize,
        modulation: &Tensor,
        rope_cond: &RopeTable,
        rope_uncond: &RopeTable,
        rope_cfg_packed: Option<&RopeTable>,
        same_seq_and_rope: bool,
        ref_kv_layer: Option<(&Tensor, &Tensor)>,
        layer_idx: usize,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        let total_seq = s_cond + s_uncond;
        let d = self.dim;
        let (h, hd) = (self.attn.heads, self.attn.head_dim);
        let m = modulation.chunk(6, 1)?;

        ctx.scope(|block_s| {
            let up_gate = block_s.scoped_out(
                [total_seq, self.ffn_up_gate.out_features],
                joint_packed.dtype(),
                |s, ug_out| {
                    let o = s.scoped_out([total_seq, d], joint_packed.dtype(), |o_s, o_out| {
                        let attn_out =
                            o_s.scoped_out([total_seq, d], joint_packed.dtype(), |in_s, out| {
                                let norm_a =
                                    self.norm1.forward_adaln(in_s, joint_packed, &m[0], &m[1])?;
                                let prep_qkv = Linear::prepare_int8_input(
                                    in_s,
                                    &norm_a,
                                    &[&self.proj_q, &self.proj_k, &self.proj_v],
                                )?;
                                let q_all = self.proj_q.forward_prepared(in_s, &prep_qkv)?;
                                let k_all = self.proj_k.forward_prepared(in_s, &prep_qkv)?;
                                let v_all = self.proj_v.forward_prepared(in_s, &prep_qkv)?;

                                if same_seq_and_rope && s_cond == s_uncond {
                                    let mut q = q_all.view([2, s_cond, h, hd])?;
                                    let mut k = k_all.view([2, s_cond, h, hd])?;
                                    let v = v_all.view([2, s_cond, h, hd])?;
                                    rope_cond.apply_qk_in_place(
                                        in_s,
                                        &mut q,
                                        &mut k,
                                        Some(&self.q_norm),
                                        Some(&self.k_norm),
                                    )?;
                                    let mut spec = AttnSpec::new()
                                        .with_layer(layer_idx)
                                        .with_step(step_idx)
                                        .with_total_steps(total_steps);
                                    let kv_rep = match ref_kv_layer {
                                        Some((kp, vp)) => Some((
                                            nn::cat(in_s, &[kp, kp], 0)?,
                                            nn::cat(in_s, &[vp, vp], 0)?,
                                        )),
                                        None => None,
                                    };
                                    if let Some((ref kr, ref vr)) = kv_rep {
                                        spec = spec.with_kv_cache(KvCacheOp::StaticPrefix {
                                            k_prefix: kr,
                                            v_prefix: vr,
                                        });
                                    }
                                    let mut out_4d = out.view([2, s_cond, h, hd])?;
                                    self.attn.forward_into(in_s, &q, &k, &v, spec, &mut out_4d)
                                } else {
                                    // Single packed QK-RMSNorm+RoPE launch over contiguous `[1, s_cond + s_uncond, h, hd]`
                                    // + two zero-copy contiguous `B = 1` SDPA calls (keeping `BlockSparseInt8Mma` active, zero padding error!).
                                    let mut q_packed = q_all.view([1, total_seq, h, hd])?;
                                    let mut k_packed = k_all.view([1, total_seq, h, hd])?;
                                    let v_packed = v_all.view([1, total_seq, h, hd])?;

                                    if let Some(rope_packed) = rope_cfg_packed {
                                        rope_packed.apply_qk_in_place(
                                            in_s,
                                            &mut q_packed,
                                            &mut k_packed,
                                            Some(&self.q_norm),
                                            Some(&self.k_norm),
                                        )?;
                                    } else {
                                        let mut q_c = q_packed.narrow(1, 0, s_cond)?;
                                        let mut k_c = k_packed.narrow(1, 0, s_cond)?;
                                        rope_cond.apply_qk_in_place(
                                            in_s,
                                            &mut q_c,
                                            &mut k_c,
                                            Some(&self.q_norm),
                                            Some(&self.k_norm),
                                        )?;
                                        let mut q_u = q_packed.narrow(1, s_cond, s_uncond)?;
                                        let mut k_u = k_packed.narrow(1, s_cond, s_uncond)?;
                                        rope_uncond.apply_qk_in_place(
                                            in_s,
                                            &mut q_u,
                                            &mut k_u,
                                            Some(&self.q_norm),
                                            Some(&self.k_norm),
                                        )?;
                                    }

                                    let q_c = q_packed.narrow(1, 0, s_cond)?;
                                    let k_c = k_packed.narrow(1, 0, s_cond)?;
                                    let v_c = v_packed.narrow(1, 0, s_cond)?;
                                    let mut spec_c = AttnSpec::new()
                                        .with_layer(layer_idx)
                                        .with_step(step_idx)
                                        .with_total_steps(total_steps);
                                    if let Some((kp, vp)) = ref_kv_layer {
                                        spec_c = spec_c.with_kv_cache(KvCacheOp::StaticPrefix {
                                            k_prefix: kp,
                                            v_prefix: vp,
                                        });
                                    }
                                    let mut out_c =
                                        out.narrow(0, 0, s_cond)?.view([1, s_cond, h, hd])?;
                                    self.attn
                                        .forward_into(in_s, &q_c, &k_c, &v_c, spec_c, &mut out_c)?;

                                    let q_u = q_packed.narrow(1, s_cond, s_uncond)?;
                                    let k_u = k_packed.narrow(1, s_cond, s_uncond)?;
                                    let v_u = v_packed.narrow(1, s_cond, s_uncond)?;
                                    let mut spec_u = AttnSpec::new()
                                        .with_layer(layer_idx)
                                        .with_step(step_idx)
                                        .with_total_steps(total_steps);
                                    if let Some((kp, vp)) = ref_kv_layer {
                                        spec_u = spec_u.with_kv_cache(KvCacheOp::StaticPrefix {
                                            k_prefix: kp,
                                            v_prefix: vp,
                                        });
                                    }
                                    let mut out_u = out
                                        .narrow(0, s_cond, s_uncond)?
                                        .view([1, s_uncond, h, hd])?;
                                    self.attn
                                        .forward_into(in_s, &q_u, &k_u, &v_u, spec_u, &mut out_u)
                                }
                            })?;
                        self.proj_o.forward_into(o_s, &attn_out, o_out)
                    })?;
                    self.norm2_residual_ffn_up_gate_into(
                        s,
                        joint_packed,
                        &o,
                        &m[2],
                        &m[3],
                        &m[4],
                        ug_out,
                    )
                },
            )?;
            self.ffn_down.forward_with_prologue_residual_gate_into(
                block_s,
                &up_gate,
                LinearPrologue::SiTU,
                Some(&m[5]),
                GateMode::Linear,
                joint_packed,
            )
        })
    }
}

/// Precomputed per-layer reference image K/V cache computed once at `t = 0` across all 42 layers
/// and reused across every denoising step (conditional and unconditional).
#[derive(Debug)]
pub struct MossRefKvCache {
    pub k_layers: Vec<Tensor>,
    pub v_layers: Vec<Tensor>,
    pub ref_tokens: usize,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl MossRefKvCache {
    /// Allocate persistent per-layer `[1, ref_tokens, num_heads, head_dim]` BF16 cache tensors.
    pub fn allocate(
        ctx: &StepCtx,
        cfg: &MossImageConfig,
        ref_tokens: usize,
    ) -> strassen::Result<Self> {
        cfg.validate()?;
        if ref_tokens == 0 {
            return Err(strassen::Error::Config(
                "MossRefKvCache::allocate requires ref_tokens > 0".into(),
            ));
        }
        let mut k_layers = Vec::with_capacity(cfg.num_layers);
        let mut v_layers = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            k_layers.push(
                ctx.alloc_persistent([1, ref_tokens, cfg.num_heads, cfg.head_dim], DType::Bf16)?,
            );
            v_layers.push(
                ctx.alloc_persistent([1, ref_tokens, cfg.num_heads, cfg.head_dim], DType::Bf16)?,
            );
        }
        Ok(Self {
            k_layers,
            v_layers,
            ref_tokens,
            num_heads: cfg.num_heads,
            head_dim: cfg.head_dim,
        })
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.k_layers.len()
    }
}

/// Persistent fixed-VA step buffers so [`StepGraph`] captures once and replays cleanly across
/// denoising steps, supporting distinct positive and negative prompt token lengths.
#[derive(Debug)]
pub struct MossStepState {
    pub latent_x: Tensor,
    pub pred_out: Tensor,
    pub pred_uncond: Option<Tensor>,
    pub t_sin: Tensor,
    pub mod_block: Tensor,
    pub mod_head: Tensor,
    /// Pre-projected conditional text stream `[cond_txt_tokens, dim]` (step-invariant).
    pub text_hidden_cond: Tensor,
    /// Fixed-VA conditional joint stream `[img_tokens + cond_txt_tokens, dim]`.
    pub joint_hidden_cond: Tensor,
    pub rope_cond: RopeTable,
    /// Optional pre-projected unconditional text stream `[uncond_txt_tokens, dim]`.
    pub text_hidden_uncond: Option<Tensor>,
    /// Optional fixed-VA packed CFG joint stream `[2*img_tokens + cond_txt_tokens + uncond_txt_tokens, dim]`
    /// enabling `B = 2` batched execution on non-skipped CFG blocks (`!= UNCOND_SKIP`) and
    /// serving as the backing uncond slice (`[s_cond..s_cond + s_uncond]`) for single-pass `forward_velocity`.
    pub joint_hidden_cfg_packed: Option<Tensor>,
    pub rope_uncond: Option<RopeTable>,
    /// Precomputed persistent packed CFG RoPE table `[s_cond + s_uncond, half]`
    /// (`[rope_cond[..s_cond]; rope_uncond[..s_uncond]]`) so uneven-length CFG runs ONE single
    /// fused QK-RMSNorm+RoPE launch per block instead of two.
    pub rope_cfg_packed: Option<RopeTable>,
    pub img_tokens: usize,
    pub cond_txt_tokens: usize,
    pub uncond_txt_tokens: usize,
}

impl MossStepState {
    /// Allocate persistent step buffers for a single-branch or CFG denoising run.
    #[allow(clippy::too_many_arguments)]
    pub fn allocate(
        ctx: &StepCtx,
        cfg: &MossImageConfig,
        img_tokens: usize,
        cond_txt_tokens: usize,
        rope_cond: RopeTable,
        uncond_txt_tokens: Option<usize>,
        rope_uncond: Option<RopeTable>,
    ) -> strassen::Result<Self> {
        cfg.validate()?;
        if img_tokens == 0 {
            return Err(strassen::Error::Config(
                "MossStepState::allocate requires img_tokens > 0".into(),
            ));
        }
        if cond_txt_tokens == 0 {
            return Err(strassen::Error::Config(
                "MossStepState::allocate requires cond_txt_tokens > 0".into(),
            ));
        }
        if rope_cond.seq_len() < img_tokens + cond_txt_tokens {
            return Err(strassen::Error::Config(format!(
                "MossStepState rope_cond len {} < img_tokens ({img_tokens}) + cond_txt_tokens ({cond_txt_tokens})",
                rope_cond.seq_len()
            )));
        }

        let (
            text_hidden_uncond,
            joint_hidden_cfg_packed,
            rope_cfg_packed,
            pred_uncond,
            uncond_len,
        ) = match (uncond_txt_tokens, &rope_uncond) {
            (Some(ut), Some(ru)) => {
                if ut == 0 {
                    return Err(strassen::Error::Config(
                        "MossStepState::allocate requires uncond_txt_tokens > 0 when CFG is enabled"
                            .into(),
                    ));
                }
                let s_cond = img_tokens + cond_txt_tokens;
                let s_uncond = img_tokens + ut;
                if ru.seq_len() < s_uncond {
                    return Err(strassen::Error::Config(format!(
                        "MossStepState rope_uncond len {} < img_tokens ({img_tokens}) + uncond_txt_tokens ({ut})",
                        ru.seq_len()
                    )));
                }
                if rope_cond.rotary_dim() != ru.rotary_dim() || rope_cond.layout() != ru.layout() {
                    return Err(strassen::Error::Config(format!(
                        "MossStepState rope_cond/rope_uncond mismatch: cond=({}, {:?}), uncond=({}, {:?})",
                        rope_cond.rotary_dim(),
                        rope_cond.layout(),
                        ru.rotary_dim(),
                        ru.layout()
                    )));
                }
                let half = rope_cond.cos().dim(1)?;
                let packed_cos = ctx.alloc_persistent([s_cond + s_uncond, half], DType::F32)?;
                let packed_sin = ctx.alloc_persistent([s_cond + s_uncond, half], DType::F32)?;
                let mut cos_c_dst = packed_cos.narrow(0, 0, s_cond)?;
                let mut cos_u_dst = packed_cos.narrow(0, s_cond, s_uncond)?;
                let mut sin_c_dst = packed_sin.narrow(0, 0, s_cond)?;
                let mut sin_u_dst = packed_sin.narrow(0, s_cond, s_uncond)?;
                nn::copy_into(ctx, &rope_cond.cos().narrow(0, 0, s_cond)?, &mut cos_c_dst)?;
                nn::copy_into(ctx, &ru.cos().narrow(0, 0, s_uncond)?, &mut cos_u_dst)?;
                nn::copy_into(ctx, &rope_cond.sin().narrow(0, 0, s_cond)?, &mut sin_c_dst)?;
                nn::copy_into(ctx, &ru.sin().narrow(0, 0, s_uncond)?, &mut sin_u_dst)?;
                let packed_rope = RopeTable::from_cos_sin(
                    packed_cos,
                    packed_sin,
                    rope_cond.rotary_dim(),
                    rope_cond.layout(),
                )?;
                (
                    Some(ctx.alloc_persistent([ut, cfg.dim], DType::Bf16)?),
                    Some(ctx.alloc_persistent([s_cond + s_uncond, cfg.dim], DType::Bf16)?),
                    Some(packed_rope),
                    Some(ctx.alloc_persistent([img_tokens, cfg.latent_channels], DType::Bf16)?),
                    ut,
                )
            }
            (None, None) => (None, None, None, None, 0),
            _ => {
                return Err(strassen::Error::Config(
                    "MossStepState::allocate requires uncond_txt_tokens and rope_uncond to both be Some or both None"
                        .into(),
                ));
            }
        };

        Ok(Self {
            latent_x: ctx.alloc_persistent([img_tokens, cfg.latent_channels], DType::Bf16)?,
            pred_out: ctx.alloc_persistent([img_tokens, cfg.latent_channels], DType::Bf16)?,
            pred_uncond,
            t_sin: ctx.alloc_persistent([1, cfg.freq_dim], DType::Bf16)?,
            mod_block: ctx.alloc_persistent([1, 6 * cfg.dim], DType::Bf16)?,
            mod_head: ctx.alloc_persistent([1, 2 * cfg.dim], DType::Bf16)?,
            text_hidden_cond: ctx.alloc_persistent([cond_txt_tokens, cfg.dim], DType::Bf16)?,
            joint_hidden_cond: ctx
                .alloc_persistent([img_tokens + cond_txt_tokens, cfg.dim], DType::Bf16)?,
            rope_cond,
            text_hidden_uncond,
            joint_hidden_cfg_packed,
            rope_uncond,
            rope_cfg_packed,
            img_tokens,
            cond_txt_tokens,
            uncond_txt_tokens: uncond_len,
        })
    }

    #[inline]
    pub fn has_cfg(&self) -> bool {
        self.text_hidden_uncond.is_some()
            && self.joint_hidden_cfg_packed.is_some()
            && self.rope_uncond.is_some()
            && self.rope_cfg_packed.is_some()
            && self.pred_uncond.is_some()
    }
}

/// Complete executable 463-tensor `MOSSImageTransformer` on `strassen::v1`
/// (runs identically on CPU & CUDA with automatic VMM streaming and per-block `StepGraph` caching).
#[derive(Debug)]
pub struct MOSSImageTransformer {
    pub config: MossImageConfig,
    pub pinned: PinnedModule<MossPinnedModules>,
    pub blocks: StreamedBlocks<MossDiTBlock>,
    pub manifest: WeightManifest,
}

impl MOSSImageTransformer {
    /// Load `MOSSImageTransformer` declaratively through `WeightLoader` (supports `manifest()`,
    /// `synthetic_on()`, `from_host_bytes_map_on_engine()`, and live `from_checkpoint_live()`).
    pub fn load(config: MossImageConfig, w: &WeightLoader) -> strassen::Result<Self> {
        config.validate()?;
        let pinned = w.pinned_group("pinned_shared", |g| MossPinnedModules::load(&config, g))?;
        let blocks = w.streamed_blocks(
            config.num_layers,
            |i| format!("layers.{i}"),
            |i, loader| MossDiTBlock::load(&config, &loader.pp(format!("layers.{i}"))),
        )?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config,
            pinned,
            blocks,
            manifest,
        })
    }

    /// Project step-invariant Qwen3.5-9B `result_norm` hidden states `[seq_txt, text_dim]`
    /// through `text_embedder.proj` + `text_embedder.blocks.{0..}` with 4D split-half text RoPE
    /// directly into persistent buffer `out` (`[seq_txt, dim]`, BF16).
    pub fn encode_text_into(
        &self,
        ctx: &StepCtx,
        context: &Tensor,
        out: &mut Tensor,
    ) -> strassen::Result<()> {
        self.encode_text_into_with_offset(ctx, context, out, 0)
    }

    /// Project step-invariant Qwen3.5-9B `result_norm` hidden states `[seq_txt, text_dim]`
    /// through `text_embedder` with 4D split-half text RoPE shifted by `f_offset` on the `f` axis
    /// (`-(seq_txt as i64)` for `ai-toolkit` control LoRAs, `0` for `Moss-Image-Edit` / T2I).
    pub fn encode_text_into_with_offset(
        &self,
        ctx: &StepCtx,
        context: &Tensor,
        out: &mut Tensor,
        f_offset: i64,
    ) -> strassen::Result<()> {
        context.validate_live()?;
        out.validate_live()?;
        if context.dtype() != DType::Bf16 {
            return Err(strassen::Error::Config(format!(
                "MOSSImageTransformer::encode_text_into requires BF16 context, got {}",
                context.dtype()
            )));
        }
        if out.dtype() != DType::Bf16 {
            return Err(strassen::Error::Config(format!(
                "MOSSImageTransformer::encode_text_into requires BF16 output, got {}",
                out.dtype()
            )));
        }
        if context.ndim() != 2 || context.dim(1)? != self.config.text_dim {
            return Err(strassen::Error::Config(format!(
                "MOSSImageTransformer::encode_text_into expects [seq_txt, {}], got {:?}",
                self.config.text_dim,
                context.shape()
            )));
        }
        let seq_txt = context.dim(0)?;
        if seq_txt == 0 || seq_txt > MOSS_MAX_TEXT_TOKENS {
            return Err(strassen::Error::Config(format!(
                "MOSSImageTransformer::encode_text_into requires 1 <= seq_txt <= {MOSS_MAX_TEXT_TOKENS}, got {seq_txt}"
            )));
        }
        if out.shape() != [seq_txt, self.config.dim] {
            return Err(strassen::Error::Config(format!(
                "MOSSImageTransformer::encode_text_into output shape {:?} != [{seq_txt}, {}]",
                out.shape(),
                self.config.dim
            )));
        }
        let positions = moss_text_positions_with_offset(seq_txt, f_offset);
        let rope_txt = build_moss_rope_table(ctx, &self.config, &positions)?;
        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                if matches!(context.storage(), StorageRef::Host(_)) {
                    let mut dev = s.alloc([seq_txt, self.config.text_dim], DType::Bf16)?;
                    nn::copy_into(s, context, &mut dev)?;
                    p.text_embedder.forward_into(s, &dev, &rope_txt, out)
                } else {
                    p.text_embedder.forward_into(s, context, &rope_txt, out)
                }
            })
        })
    }

    /// Precompute per-layer reference image K/V cache once at `t = 0.0` across all `num_layers`
    /// DiT blocks using `KvCacheOp::Extract`, returning a reusable [`MossRefKvCache`].
    pub fn precompute_ref_kv(
        &mut self,
        ctx: &mut StepCtx,
        ref_latents: &Tensor,
        ref_rope: &RopeTable,
        graphs: Option<&mut StepGraph>,
    ) -> strassen::Result<MossRefKvCache> {
        ref_latents.validate_live()?;
        if ref_latents.ndim() != 2 || ref_latents.dim(1)? != self.config.latent_channels {
            return Err(strassen::Error::Config(format!(
                "precompute_ref_kv expects [ref_tokens, {}], got {:?}",
                self.config.latent_channels,
                ref_latents.shape()
            )));
        }
        let ref_tokens = ref_latents.dim(0)?;
        let mut cache = MossRefKvCache::allocate(ctx, &self.config, ref_tokens)?;
        self.precompute_ref_kv_into(ctx, ref_latents, ref_rope, &mut cache, graphs)?;
        Ok(cache)
    }

    /// Precompute per-layer reference image K/V cache at `t = 0.0` directly into an existing
    /// fixed-VA [`MossRefKvCache`] (so warm edit/control/upscale requests keep cached `StepGraph`
    /// VAs invariant!).
    pub fn precompute_ref_kv_into(
        &mut self,
        ctx: &mut StepCtx,
        ref_latents: &Tensor,
        ref_rope: &RopeTable,
        cache: &mut MossRefKvCache,
        graphs: Option<&mut StepGraph>,
    ) -> strassen::Result<()> {
        ref_latents.validate_live()?;
        if ref_latents.ndim() != 2 || ref_latents.dim(1)? != self.config.latent_channels {
            return Err(strassen::Error::Config(format!(
                "precompute_ref_kv expects [ref_tokens, {}], got {:?}",
                self.config.latent_channels,
                ref_latents.shape()
            )));
        }
        let ref_tokens = ref_latents.dim(0)?;
        if ref_tokens == 0 {
            return Err(strassen::Error::Config(
                "precompute_ref_kv requires ref_tokens > 0".into(),
            ));
        }
        if ref_rope.seq_len() < ref_tokens {
            return Err(strassen::Error::Config(format!(
                "precompute_ref_kv ref_rope len {} < ref_tokens {ref_tokens}",
                ref_rope.seq_len()
            )));
        }
        if cache.ref_tokens != ref_tokens || cache.num_layers() != self.config.num_layers {
            return Err(strassen::Error::Config(format!(
                "precompute_ref_kv_into cache mismatch: cache(tokens={}, layers={}) != ({ref_tokens}, {})",
                cache.ref_tokens,
                cache.num_layers(),
                self.config.num_layers
            )));
        }

        ctx.begin_step();
        let t0_bytes = moss_timestep_sinusoidal_bf16(0.0, self.config.freq_dim);
        let t0_sin = ctx.from_host_bf16(&t0_bytes, [1, self.config.freq_dim])?;
        let mut mod_t0 = ctx.alloc([1, 6 * self.config.dim], DType::Bf16)?;
        let mut ref_hidden = ctx.alloc([ref_tokens, self.config.dim], DType::Bf16)?;

        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                let h0 = p.time_embedding_0.forward(s, &t0_sin)?;
                let time = p
                    .time_embedding_2
                    .forward_with_prologue(s, &h0, LinearPrologue::Silu)?;
                p.shared_block_modulation
                    .forward_into(s, &time, &mut mod_t0)?;
                p.video_embedder
                    .forward_into(s, ref_latents, &mut ref_hidden)
            })
        })?;

        let geom = moss_effective_geometry_hash(
            moss_step_geometry_hash(
                MossForwardMode::RefKvPrecompute,
                ref_tokens,
                0,
                ref_tokens,
                self.config.dim,
                false,
                &[],
            ),
            ctx,
        );

        let k_layers = &mut cache.k_layers;
        let v_layers = &mut cache.v_layers;
        self.blocks
            .for_each_with_geometry(ctx, geom, graphs, |c, idx, block| {
                block.forward(
                    c,
                    &mut ref_hidden,
                    &mod_t0,
                    ref_rope,
                    Some(KvCacheOp::Extract {
                        k_out: &mut k_layers[idx],
                        v_out: &mut v_layers[idx],
                    }),
                    idx,
                    0,
                    1,
                )
            })?;

        Ok(())
    }

    /// Execute one DiT forward pass predicting velocity at model `timestep` (`0..=1000`).
    ///
    /// - When `is_uncond == false`: uses `state.text_hidden_cond` + `state.rope_cond`, runs ALL
    ///   `num_layers` DiT blocks, and writes velocity into `state.pred_out`.
    /// - When `is_uncond == true`: requires a CFG-allocated [`MossStepState`] (returns
    ///   `Err(Error::Config)` if `pred_uncond` / unconditional buffers are `None`), uses
    ///   `state.text_hidden_uncond` + `state.rope_uncond`, SKIPS every block in
    ///   `config.uncond_skip_layers` (default `{22}`), and writes velocity into
    ///   `state.pred_uncond`.
    /// - When `ref_kv` is `Some`: every executed block prepends the `t = 0` cached reference K/V
    ///   via `KvCacheOp::StaticPrefix`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_velocity(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut MossStepState,
        graphs: Option<&mut StepGraph>,
        timestep: f32,
        is_uncond: bool,
        ref_kv: Option<&MossRefKvCache>,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        if let Some(cache) = ref_kv
            && (cache.num_layers() != self.config.num_layers
                || cache.num_heads != self.config.num_heads
                || cache.head_dim != self.config.head_dim)
        {
            return Err(strassen::Error::Config(format!(
                "MossRefKvCache mismatch: cache(layers={}, heads={}, head_dim={}) != model({}, {}, {})",
                cache.num_layers(),
                cache.num_heads,
                cache.head_dim,
                self.config.num_layers,
                self.config.num_heads,
                self.config.head_dim
            )));
        }

        let d = self.config.dim;
        let img_tokens = state.img_tokens;
        let txt_tokens = if is_uncond {
            if !state.has_cfg() {
                return Err(strassen::Error::Config(
                    "MOSSImageTransformer::forward_velocity(is_uncond=true) requires CFG-allocated MossStepState"
                        .into(),
                ));
            }
            state.uncond_txt_tokens
        } else {
            state.cond_txt_tokens
        };
        let ref_kv_len = ref_kv.map_or(0, |c| c.ref_tokens);

        let geom = moss_effective_geometry_hash(
            moss_step_geometry_hash(
                MossForwardMode::Denoise,
                img_tokens,
                txt_tokens,
                ref_kv_len,
                d,
                is_uncond,
                &self.config.uncond_skip_layers,
            ),
            ctx,
        );

        ctx.begin_step();

        // 1. Pinned prefix: sinusoidal timestep -> shared block & head modulations + joint stream assembly.
        let t_bytes = moss_timestep_sinusoidal_bf16(timestep, self.config.freq_dim);
        ctx.upload_bf16_into(&mut state.t_sin, &t_bytes)?;

        let s_cond = img_tokens + state.cond_txt_tokens;
        let mut uncond_joint_hidden = if is_uncond {
            Some(
                state
                    .joint_hidden_cfg_packed
                    .as_ref()
                    .expect("checked has_cfg")
                    .narrow(0, s_cond, img_tokens + txt_tokens)?,
            )
        } else {
            None
        };
        let (text_src, joint_hidden, rope) = if is_uncond {
            (
                state.text_hidden_uncond.as_ref().expect("checked has_cfg"),
                uncond_joint_hidden
                    .as_mut()
                    .expect("allocated uncond slice when is_uncond"),
                state.rope_uncond.as_ref().expect("checked has_cfg"),
            )
        } else {
            (
                &state.text_hidden_cond,
                &mut state.joint_hidden_cond,
                &state.rope_cond,
            )
        };

        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                let h0 = p.time_embedding_0.forward(s, &state.t_sin)?;
                let time = p
                    .time_embedding_2
                    .forward_with_prologue(s, &h0, LinearPrologue::Silu)?;
                p.shared_block_modulation
                    .forward_into(s, &time, &mut state.mod_block)?;
                p.video_head_modulation
                    .forward_into(s, &time, &mut state.mod_head)?;

                let mut img_dst = joint_hidden.narrow(0, 0, img_tokens)?;
                let mut txt_dst = joint_hidden.narrow(0, img_tokens, txt_tokens)?;
                p.video_embedder
                    .forward_into(s, &state.latent_x, &mut img_dst)?;
                nn::copy_into(s, text_src, &mut txt_dst)
            })
        })?;

        // 2. 42 streamed DiT blocks (skipping `uncond_skip_layers` on unconditional CFG pass).
        let mod_block = &state.mod_block;
        let skip_layers = &self.config.uncond_skip_layers;
        self.blocks
            .for_each_with_geometry(ctx, geom, graphs, |c, idx, block| {
                if is_uncond && skip_layers.contains(&idx) {
                    return Ok(());
                }
                let kv_op = ref_kv.map(|cache| KvCacheOp::StaticPrefix {
                    k_prefix: &cache.k_layers[idx],
                    v_prefix: &cache.v_layers[idx],
                });
                block.forward(
                    c,
                    joint_hidden,
                    mod_block,
                    rope,
                    kv_op,
                    idx,
                    step_idx,
                    total_steps,
                )
            })?;

        // 3. Pinned final velocity head strictly over image tokens `joint_hidden[0..img_tokens]`.
        // `video_head_modulation` layout: `[shift (0..d), scale (d..2*d)]` (`model.py::velocity`).
        let pred_dst = if is_uncond {
            state.pred_uncond.as_mut().expect("checked has_cfg")
        } else {
            &mut state.pred_out
        };
        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                let img_slice = joint_hidden.narrow(0, 0, img_tokens)?;
                let head_shift = state.mod_head.narrow(1, 0, d)?;
                let head_scale = state.mod_head.narrow(1, d, d)?;
                let normed =
                    p.final_norm_video
                        .forward_adaln(s, &img_slice, &head_shift, &head_scale)?;
                p.final_linear_video.forward_into(s, &normed, pred_dst)
            })
        })
    }

    /// Execute one non-CFG Euler denoising step (`guidance == 1.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut MossStepState,
        graphs: Option<&mut StepGraph>,
        timestep: f32,
        dt: f32,
        ref_kv: Option<&MossRefKvCache>,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        self.forward_velocity(
            ctx,
            state,
            graphs,
            timestep,
            false,
            ref_kv,
            step_idx,
            total_steps,
        )?;
        ctx.scope(|s| nn::euler_step_in_place(s, &mut state.latent_x, &state.pred_out, dt))
    }

    /// Execute one fused CFG Euler denoising step with `UNCOND_SKIP` active on the negative branch:
    /// both `cond` and `uncond` streams traverse each streamed block in turn inside a single
    /// [`StreamedBlocks::for_each_with_geometry`] pass (eliminating `StepGraph` slot collisions,
    /// avoiding empty graphs on skipped layers, and streaming each block once per step), then
    /// blends `pred = uncond + guidance * (cond - uncond)` and updates `latent_x += dt * pred`.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step_cfg(
        &mut self,
        ctx: &mut StepCtx,
        state: &mut MossStepState,
        graphs: Option<&mut StepGraph>,
        timestep: f32,
        guidance: f32,
        dt: f32,
        ref_kv: Option<&MossRefKvCache>,
        step_idx: usize,
        total_steps: usize,
    ) -> strassen::Result<()> {
        if !state.has_cfg() {
            return Err(strassen::Error::Config(
                "MOSSImageTransformer::denoise_step_cfg requires CFG-allocated MossStepState"
                    .into(),
            ));
        }
        if let Some(cache) = ref_kv
            && (cache.num_layers() != self.config.num_layers
                || cache.num_heads != self.config.num_heads
                || cache.head_dim != self.config.head_dim)
        {
            return Err(strassen::Error::Config(format!(
                "MossRefKvCache mismatch: cache(layers={}, heads={}, head_dim={}) != model({}, {}, {})",
                cache.num_layers(),
                cache.num_heads,
                cache.head_dim,
                self.config.num_layers,
                self.config.num_heads,
                self.config.head_dim
            )));
        }

        let d = self.config.dim;
        let img_tokens = state.img_tokens;
        let cond_txt_tokens = state.cond_txt_tokens;
        let uncond_txt_tokens = state.uncond_txt_tokens;
        let s_cond = img_tokens + cond_txt_tokens;
        let s_uncond = img_tokens + uncond_txt_tokens;
        let same_seq_and_rope = cond_txt_tokens == uncond_txt_tokens;
        let ref_kv_len = ref_kv.map_or(0, |c| c.ref_tokens);
        let geom_cfg = moss_effective_geometry_hash(
            moss_cfg_geometry_hash(
                img_tokens,
                cond_txt_tokens,
                uncond_txt_tokens,
                ref_kv_len,
                d,
                &self.config.uncond_skip_layers,
            ),
            ctx,
        );

        ctx.begin_step();

        // 1. Pinned prefix computed ONCE: timestep modulation + shared `video_embedder(latent_x)`
        // assembled into packed `joint_hidden_cfg_packed` (`[0..s_cond)` = cond,
        // `[s_cond..s_cond + s_uncond)` = uncond).
        let t_bytes = moss_timestep_sinusoidal_bf16(timestep, self.config.freq_dim);
        ctx.upload_bf16_into(&mut state.t_sin, &t_bytes)?;

        let text_cond = &state.text_hidden_cond;
        let text_uncond = state.text_hidden_uncond.as_ref().expect("checked has_cfg");
        let joint_packed = state
            .joint_hidden_cfg_packed
            .as_mut()
            .expect("checked has_cfg");

        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                let h0 = p.time_embedding_0.forward(s, &state.t_sin)?;
                let time = p
                    .time_embedding_2
                    .forward_with_prologue(s, &h0, LinearPrologue::Silu)?;
                p.shared_block_modulation
                    .forward_into(s, &time, &mut state.mod_block)?;
                p.video_head_modulation
                    .forward_into(s, &time, &mut state.mod_head)?;

                let mut img_cond_dst = joint_packed.narrow(0, 0, img_tokens)?;
                let mut txt_cond_dst = joint_packed.narrow(0, img_tokens, cond_txt_tokens)?;
                p.video_embedder
                    .forward_into(s, &state.latent_x, &mut img_cond_dst)?;
                nn::copy_into(s, text_cond, &mut txt_cond_dst)?;

                let mut img_uncond_dst = joint_packed.narrow(0, s_cond, img_tokens)?;
                let mut txt_uncond_dst =
                    joint_packed.narrow(0, s_cond + img_tokens, uncond_txt_tokens)?;
                nn::copy_into(s, &img_cond_dst, &mut img_uncond_dst)?;
                nn::copy_into(s, text_uncond, &mut txt_uncond_dst)
            })
        })?;

        // 2. Single streamed pass over all 42 DiT blocks:
        //    - Non-skipped blocks (`!= UNCOND_SKIP`, 41/42): batched `B = 2` execution over
        //      `joint_packed` (`[s_cond + s_uncond, dim]`).
        //    - Skipped blocks (`UNCOND_SKIP`, default `{22}`): `B = 1` cond-only execution on
        //      zero-copy slice `joint_packed[0..s_cond]`, leaving `uncond` bit-for-bit untouched!
        let mod_block = &state.mod_block;
        let rope_cond = &state.rope_cond;
        let rope_uncond = state.rope_uncond.as_ref().expect("checked has_cfg");
        let rope_cfg_packed = state.rope_cfg_packed.as_ref();
        let skip_layers = &self.config.uncond_skip_layers;
        self.blocks
            .for_each_with_geometry(ctx, geom_cfg, graphs, |c, idx, block| {
                if skip_layers.contains(&idx) {
                    let mut cond_only = joint_packed.narrow(0, 0, s_cond)?;
                    let kv_cond = ref_kv.map(|cache| KvCacheOp::StaticPrefix {
                        k_prefix: &cache.k_layers[idx],
                        v_prefix: &cache.v_layers[idx],
                    });
                    block.forward(
                        c,
                        &mut cond_only,
                        mod_block,
                        rope_cond,
                        kv_cond,
                        idx,
                        step_idx,
                        total_steps,
                    )
                } else {
                    let ref_kv_layer =
                        ref_kv.map(|cache| (&cache.k_layers[idx], &cache.v_layers[idx]));
                    block.forward_cfg_batched(
                        c,
                        joint_packed,
                        s_cond,
                        s_uncond,
                        mod_block,
                        rope_cond,
                        rope_uncond,
                        rope_cfg_packed,
                        same_seq_and_rope,
                        ref_kv_layer,
                        idx,
                        step_idx,
                        total_steps,
                    )
                }
            })?;

        // 3. Pinned velocity head on both image token slices + CFG blend + Euler update.
        let pred_cond = &mut state.pred_out;
        let pred_uncond = state.pred_uncond.as_mut().expect("checked has_cfg");
        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                let head_shift = state.mod_head.narrow(1, 0, d)?;
                let head_scale = state.mod_head.narrow(1, d, d)?;

                let img_cond = joint_packed.narrow(0, 0, img_tokens)?;
                let normed_cond =
                    p.final_norm_video
                        .forward_adaln(s, &img_cond, &head_shift, &head_scale)?;
                p.final_linear_video
                    .forward_into(s, &normed_cond, pred_cond)?;

                let img_uncond = joint_packed.narrow(0, s_cond, img_tokens)?;
                let normed_uncond =
                    p.final_norm_video
                        .forward_adaln(s, &img_uncond, &head_shift, &head_scale)?;
                p.final_linear_video
                    .forward_into(s, &normed_uncond, pred_uncond)
            })
        })?;

        ctx.scope(|s| {
            let uncond = state.pred_uncond.as_ref().expect("checked has_cfg");
            let guided = nn::cfg_blend(s, uncond, &state.pred_out, guidance)?;
            nn::copy_into(s, &guided, &mut state.pred_out)?;
            nn::euler_step_in_place(s, &mut state.latent_x, &state.pred_out, dt)
        })
    }
}

/// Typed generation request consumed by [`MossImagePipeline::generate`].
#[derive(Debug, Clone)]
pub struct MossImageGenerateRequest {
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
    pub quant_policy: QuantPolicy,
    pub attn_policy: AttentionPolicy,
}

impl MossImageGenerateRequest {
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
            quant_policy: QuantPolicy::auto(),
            attn_policy: AttentionPolicy::auto(),
        }
    }

    pub fn with_task(mut self, task: TaskKind) -> Self {
        self.task = task;
        self
    }
}

// ============================================================================
// Typed Inference Pipeline (`MossImagePipeline`)
// ============================================================================

/// Geometry key determining whether cached persistent staging buffers, `MossStepState`,
/// optional `MossRefKvCache`, and captured `StepGraph` in [`MossImagePipeline`] can be reused
/// verbatim across warm requests.
#[derive(Debug, Clone, PartialEq, Eq)]
struct MossCachedGeometry {
    rows: usize,
    cols: usize,
    cond_txt_tokens: usize,
    uncond_txt_tokens: Option<usize>,
    ref_grids: Vec<(usize, usize)>,
    use_ai_toolkit_rope: bool,
    quant_policy: QuantPolicy,
    attn_policy: AttentionPolicy,
    lora_count: usize,
    lora_fingerprint: usize,
}

/// Fixed-VA persistent buffers, `StepCtx`, and captured [`StepGraph`] cached across warm
/// Maximum number of distinct geometry states (`StepGraph` + fixed-VA staging buffers) retained
/// in [`MossImagePipeline`]'s LRU warm graph cache.
pub const MOSS_WARM_GRAPH_LRU_CAPACITY: usize = 4;

/// Fixed-VA persistent state + captured [`StepGraph`] cached across warm `generate()`
/// invocations on [`MossImagePipeline`].
///
/// Field declaration order is safety-critical: `graph` MUST drop FIRST so `cuGraphExecDestroy`
/// always runs before freeing persistent buffers.
struct MossWarmGraphState {
    graph: StepGraph,
    geometry: MossCachedGeometry,
    captured_scratch_capacity: usize,
    state: MossStepState,
    ref_kv: Option<MossRefKvCache>,
    ref_lat: Option<Tensor>,
    ref_rope: Option<RopeTable>,
}

/// Full MOSS-Image pipeline with [`MossSnappedSchedule`] (`shift = 5.0` snapped to `1000`-step
/// `training_shift = 1.0` grid), multi-endpoint router (`text_to_image` / `edit` / `control` /
/// `image_to_image` / `upscale`), `t = 0` reference KV caching, `UNCOND_SKIP = {22}` `B = 2`
/// batched CFG, warm cross-request [`StepGraph`] LRU caching, and shared asymmetric
/// `[96, 192, 384, 384]` `AutoencoderKLFlux2` (`MossVae`) encode/decode hookup.
pub struct MossImagePipeline {
    /// LRU cache (oldest at index `0`, MRU at back) of up to `MOSS_WARM_GRAPH_LRU_CAPACITY`
    /// fixed-VA staging + `StepGraph` states. Dropped FIRST so cached `StepGraph`s destroy
    /// `CUgraphExec` before `step_ctx`/transformer/engine teardown.
    warm_states: Vec<MossWarmGraphState>,
    step_ctx: Option<StepCtx>,
    vae_ctx: Option<StepCtx>,
    engine: Arc<Engine>,
    transformer: MOSSImageTransformer,
    vae: Option<MossVae>,
    tile_config: VaeTileConfig,
    schedule: MossSnappedSchedule,
    loras: Arc<LoraSet>,
    yield_gate: Option<Arc<StepYieldGate>>,
    start_denoise_override: Option<f64>,
    variant_label: String,
    use_graphs: bool,
    last_graph_stats: GraphStats,
    graph_cache_hits: u64,
    graph_cache_misses: u64,
}

impl MossImagePipeline {
    pub fn new(engine: Arc<Engine>, transformer: MOSSImageTransformer, use_graphs: bool) -> Self {
        let variant_label = MossImageModel::new(transformer.config.clone())
            .map(|m| strassen::internal::models::DitArchitecture::variant_name(&m))
            .unwrap_or_else(|_| "moss-image-sft".to_owned());
        let tile_config = VaeTileConfig::full();
        Self {
            warm_states: Vec::new(),
            step_ctx: None,
            vae_ctx: None,
            engine,
            transformer,
            vae: None,
            tile_config,
            schedule: MossSnappedSchedule::default(),
            loras: LoraSet::empty_arc(),
            yield_gate: None,
            start_denoise_override: None,
            variant_label,
            use_graphs,
            last_graph_stats: GraphStats::default(),
            graph_cache_hits: 0,
            graph_cache_misses: 0,
        }
    }

    /// Drop any cached warm `StepGraph` + persistent staging buffers cleanly.
    pub fn clear_graph_cache(&mut self) {
        if (!self.warm_states.is_empty() || self.step_ctx.is_some()) && self.engine.is_cuda() {
            let _ = self.engine.sync_compute();
        }
        for st in &mut self.warm_states {
            st.graph.invalidate_all();
        }
        self.warm_states.clear();
        self.step_ctx = None;
        self.vae_ctx = None;
    }

    /// [`StepGraph`] statistics from the most recent [`Pipeline::generate`] call.
    #[inline]
    pub fn last_graph_stats(&self) -> GraphStats {
        self.last_graph_stats
    }

    /// Number of warm graph-cache hits across [`Pipeline::generate`] calls.
    #[inline]
    pub fn graph_cache_hits(&self) -> u64 {
        self.graph_cache_hits
    }

    /// Number of warm graph-cache misses / geometry rebuilds across [`Pipeline::generate`] calls.
    #[inline]
    pub fn graph_cache_misses(&self) -> u64 {
        self.graph_cache_misses
    }

    /// Whether any warm [`StepGraph`] + persistent state is currently cached on this pipeline.
    #[inline]
    pub fn has_cached_graph(&self) -> bool {
        !self.warm_states.is_empty()
    }

    /// Number of warm geometry states currently resident in the LRU graph cache.
    #[inline]
    pub fn cached_graph_count(&self) -> usize {
        self.warm_states.len()
    }

    /// Allocate the smallest unused `StepGraph` slot namespace in `0..MOSS_WARM_GRAPH_LRU_CAPACITY`.
    fn next_free_slot_namespace(&self) -> u16 {
        for ns in 0..(MOSS_WARM_GRAPH_LRU_CAPACITY as u16) {
            if !self
                .warm_states
                .iter()
                .any(|w| w.graph.slot_namespace() == ns)
            {
                return ns;
            }
        }
        0
    }

    /// Attach the shared asymmetric `[96, 192, 384, 384]` `AutoencoderKLFlux2` VAE for
    /// encoding reference/start images and tiled decoding to verified RGB8/PNG output.
    pub fn with_vae(mut self, vae: MossVae) -> Self {
        self.vae = Some(vae);
        self
    }

    /// Configure spatial tiling for [`MossVae::decode_tokens_to_rgb8`].
    pub fn with_tile_config(mut self, tile_config: VaeTileConfig) -> Self {
        self.tile_config = tile_config;
        self
    }

    /// Override the [`MossSnappedSchedule`] parameters (defaults to `1000` steps, `shift = 5.0`,
    /// `training_shift = 1.0`).
    pub fn with_schedule(mut self, schedule: MossSnappedSchedule) -> Self {
        self.schedule = schedule;
        self
    }

    /// Attach a runtime [`LoraSet`] applied on every generation request.
    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.set_loras(loras);
        self
    }

    /// Hot-swap the active runtime [`LoraSet`] in-place without reloading base DiT/VAE weights.
    pub fn set_loras(&mut self, loras: Arc<LoraSet>) {
        self.clear_graph_cache();
        self.loras = loras;
    }

    /// Attach a cooperative Tier 2 [`StepYieldGate`] (`xs-262`) checked lock-free between denoise
    /// steps so an interactive request can pause and reclaim DiT VMM weight slabs without losing
    /// latent or warm `StepGraph` progress.
    pub fn with_yield_gate(mut self, gate: Arc<StepYieldGate>) -> Self {
        self.yield_gate = Some(gate);
        self
    }

    /// Replace or clear the attached [`StepYieldGate`] on this pipeline without touching cached
    /// warm `StepGraph` or `StepCtx` state.
    pub fn set_yield_gate(&mut self, gate: Option<Arc<StepYieldGate>>) {
        self.yield_gate = gate;
    }

    /// Return the pipeline-level [`StepYieldGate`], if attached.
    pub fn yield_gate(&self) -> Option<&Arc<StepYieldGate>> {
        self.yield_gate.as_ref()
    }

    /// Override the `denoise` strength (`(0, 1]`) used for `image_to_image` / `upscale`.
    pub fn with_start_denoise(mut self, denoise: f64) -> Self {
        self.start_denoise_override = Some(denoise);
        self
    }

    #[inline]
    pub fn transformer(&self) -> &MOSSImageTransformer {
        &self.transformer
    }

    #[inline]
    pub fn transformer_mut(&mut self) -> &mut MOSSImageTransformer {
        &mut self.transformer
    }

    #[inline]
    pub fn vae(&self) -> Option<&MossVae> {
        self.vae.as_ref()
    }

    #[inline]
    pub fn schedule(&self) -> MossSnappedSchedule {
        self.schedule
    }

    /// Route a [`MossImageGenerateRequest`] to its canonical MOSS-Image endpoint
    /// (`text_to_image` / `edit` / `control` / `image_to_image` / `upscale`).
    pub fn resolve_endpoint(req: &MossImageGenerateRequest) -> MossEndpoint {
        if req.task == TaskKind::Upscale {
            return MossEndpoint::Upscale;
        }
        let has_control = req.references.iter().any(|r| is_control_role(r.role));
        if has_control {
            return MossEndpoint::Control;
        }
        let has_cond_ref = req
            .references
            .iter()
            .any(|r| r.role != ReferenceRole::StartFrame);
        if has_cond_ref {
            return MossEndpoint::Edit;
        }
        let has_start = req
            .references
            .iter()
            .any(|r| r.role == ReferenceRole::StartFrame);
        if has_start {
            return MossEndpoint::ImageToImage;
        }
        MossEndpoint::TextToImage
    }

    fn effective_patch_px(&self) -> u32 {
        self.vae.as_ref().map_or(MOSS_PATCH_PX, MossVae::patch_px)
    }

    fn build_effective_loras(&self, req: &MossImageGenerateRequest) -> strassen::Result<Arc<LoraSet>> {
        if req.loras.is_empty() {
            return Ok(Arc::clone(&self.loras));
        }
        let mut combined = (*self.loras).clone();
        for spec in &req.loras {
            if let Some(ref path) = spec.path {
                let bytes = std::fs::read(path).map_err(|e| {
                    strassen::Error::Weights(format!("read LoRA {} ({path}): {e}", spec.name))
                })?;
                let adapter =
                    LoraAdapter::from_safetensors_bytes(&spec.name, &bytes, spec.strength)?;
                combined.push(adapter);
            }
        }
        Ok(Arc::new(combined))
    }

    fn encode_reference_media(
        &self,
        ctx: &StepCtx,
        media: &ReferenceMedia,
        target_w: u32,
        target_h: u32,
        patch_px: u32,
        latent_channels: usize,
    ) -> strassen::Result<(Vec<u8>, usize, usize)> {
        let w = media.width.ok_or_else(|| {
            strassen::Error::Config("MOSS-Image reference media missing width".into())
        })?;
        let h = media.height.ok_or_else(|| {
            strassen::Error::Config("MOSS-Image reference media missing height".into())
        })?;
        let rgb_bytes = (w as usize) * (h as usize) * 3;
        if media.bytes.len() == rgb_bytes {
            let vae = self.vae.as_ref().ok_or_else(|| {
                strassen::Error::Unsupported(
                    "RGB8 reference media requires MossVae encoder attached to MossImagePipeline"
                        .into(),
                )
            })?;
            let (prep_rgb, pw, ph) = if is_control_role(media.role) {
                let sized = prepare_moss_control_rgb(&media.bytes, w, h, target_w, target_h)?;
                (sized, target_w, target_h)
            } else if patch_px == MOSS_PATCH_PX {
                prepare_moss_reference_rgb(&media.bytes, w, h)?
            } else {
                (media.bytes.clone(), w, h)
            };
            let (toks, rows, cols) = vae.encode_rgb8_to_tokens(ctx, &prep_rgb, pw, ph)?;
            return Ok((toks, rows as usize, cols as usize));
        }

        if w == 0 || h == 0 || !w.is_multiple_of(patch_px) || !h.is_multiple_of(patch_px) {
            return Err(strassen::Error::Config(format!(
                "packed latent reference dimensions {w}x{h} must be non-zero multiples of {patch_px}"
            )));
        }
        let rows = (h / patch_px) as usize;
        let cols = (w / patch_px) as usize;
        let expected_latent_bytes = rows * cols * latent_channels * 2;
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
        latent_channels: usize,
    ) -> strassen::Result<Vec<u8>> {
        let expected_latent_bytes = img_tokens * latent_channels * 2;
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
                    "RGB8 StartFrame requires MossVae encoder attached to MossImagePipeline".into(),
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
        "moss-image"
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
        req: &MossImageGenerateRequest,
        cb: &mut dyn RunCallbacks,
    ) -> strassen::Result<GenerateOutput> {
        if !self.supports_task(req.task) {
            return Err(strassen::Error::Unsupported(format!(
                "MossImagePipeline does not support task {:?}",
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
                "MOSS-Image width ({}) and height ({}) must be non-zero multiples of {patch_px}",
                req.width, req.height
            )));
        }

        if !req.guidance.is_finite() || req.guidance < 1.0 {
            return Err(strassen::Error::Config(format!(
                "MOSS-Image guidance must be finite and >= 1.0, got {}",
                req.guidance
            )));
        }

        let endpoint = Self::resolve_endpoint(req);
        let rows = (req.height / patch_px) as usize;
        let cols = (req.width / patch_px) as usize;
        let img_tokens = rows * cols;
        let cfg = self.transformer.config.clone();

        let pe = req.prompt_embeds.as_ref().ok_or_else(|| {
            strassen::Error::Config(
                "MossImagePipeline::generate requires `prompt_embeds` (synthetic fallback is not permitted)"
                    .into(),
            )
        })?;
        if pe.dtype() != DType::Bf16 {
            return Err(strassen::Error::Config(format!(
                "prompt_embeds requires BF16 dtype, got {}",
                pe.dtype()
            )));
        }
        if pe.ndim() != 2
            || pe.dim(1)? != cfg.text_dim
            || pe.dim(0)? == 0
            || pe.dim(0)? > MOSS_MAX_TEXT_TOKENS
        {
            return Err(strassen::Error::Config(format!(
                "prompt_embeds shape {:?} must be [1..={MOSS_MAX_TEXT_TOKENS}, {}]",
                pe.shape(),
                cfg.text_dim
            )));
        }
        let cond_txt_tokens = pe.dim(0)?;

        let use_cfg = req.neg_prompt_embeds.is_some() && req.guidance > 1.0;
        let uncond_txt_tokens = if use_cfg {
            let npe = req.neg_prompt_embeds.as_ref().expect("checked use_cfg");
            if npe.dtype() != DType::Bf16 {
                return Err(strassen::Error::Config(format!(
                    "neg_prompt_embeds requires BF16 dtype, got {}",
                    npe.dtype()
                )));
            }
            if npe.ndim() != 2
                || npe.dim(1)? != cfg.text_dim
                || npe.dim(0)? == 0
                || npe.dim(0)? > MOSS_MAX_TEXT_TOKENS
            {
                return Err(strassen::Error::Config(format!(
                    "neg_prompt_embeds shape {:?} must be [1..={MOSS_MAX_TEXT_TOKENS}, {}]",
                    npe.shape(),
                    cfg.text_dim
                )));
            }
            Some(npe.dim(0)?)
        } else {
            None
        };

        let effective_loras = self.build_effective_loras(req)?;
        let lora_count = effective_loras.len();
        let lora_fingerprint = effective_loras.fingerprint() as usize;

        // Keep VAE encode/decode strictly on a dedicated persistent `vae_ctx` so VAE scratch
        // growth never reallocates the warm denoising `StepCtx` scratch slab (preserving captured
        // graphs!) and warm invokes don't recreate a GPU slab per call.
        let vae_ctx = match self.vae_ctx.take() {
            Some(c) => c,
            None => StepCtx::with_engine(Arc::clone(&self.engine), 64 * 1024 * 1024)?,
        }
        .with_quant_policy(req.quant_policy.clone())
        .with_attn_policy(req.attn_policy.clone())
        .with_cancel(cb.cancel_token());
        vae_ctx.begin_step();

        // Partition StartFrame (img2img / upscale) vs reference conditioning images (edit / control).
        let mut start_media: Option<&ReferenceMedia> = None;
        let mut cond_refs: Vec<&ReferenceMedia> = Vec::new();
        for media in &req.references {
            if media.role == ReferenceRole::StartFrame && start_media.is_none() {
                start_media = Some(media);
            } else if cond_refs.len() < MOSS_MAX_REFERENCES {
                cond_refs.push(media);
            }
        }

        // Upscale with StartFrame only: also condition reference KV cache on the resized canvas.
        let mut upscale_canvas: Option<ReferenceMedia> = None;
        if endpoint == MossEndpoint::Upscale
            && cond_refs.is_empty()
            && let Some(sm) = start_media
        {
            let sw = sm.width.unwrap_or(req.width);
            let sh = sm.height.unwrap_or(req.height);
            let is_rgb8 = sm.bytes.len() == (sw as usize) * (sh as usize) * 3;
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

        // Encode optional reference conditioning images on `vae_ctx` before warm-cache lookup
        // so `ref_grids` is known for the geometry key!
        let mut ref_tokens_bf16 = Vec::new();
        let mut ref_grids: Vec<(usize, usize)> = Vec::with_capacity(cond_refs.len());
        let mut total_ref_tokens = 0usize;
        if !cond_refs.is_empty() {
            vae_ctx.begin_step();
            for media in &cond_refs {
                let (tok_bytes, rr, rc) = self.encode_reference_media(
                    &vae_ctx,
                    media,
                    req.width,
                    req.height,
                    patch_px,
                    cfg.latent_channels,
                )?;
                ref_tokens_bf16.extend_from_slice(&tok_bytes);
                ref_grids.push((rr, rc));
                total_ref_tokens += rr * rc;
            }
        }

        // Build snapped MOSS sigma schedule and optional start-latent noising for img2img/upscale.
        let mut sigmas = self.schedule.sigmas(req.steps.max(1));
        let noise_bytes = deterministic_gaussian_bf16_vec(
            req.seed,
            img_tokens * cfg.latent_channels,
        );
        let init_latent_bytes = if let Some(sm) = start_media {
            let denoise = self
                .start_denoise_override
                .unwrap_or_else(|| f64::from(sm.weight));
            if !denoise.is_finite() || denoise <= 0.0 || denoise > 1.0 {
                return Err(strassen::Error::Config(format!(
                    "MOSS-Image start denoise must be finite and in (0, 1], got {denoise}"
                )));
            }
            if denoise < 1.0 {
                vae_ctx.begin_step();
                let start_bf16 = if let Some(ref canvas_media) = upscale_canvas {
                    let vae = self.vae.as_ref().ok_or_else(|| {
                        strassen::Error::Unsupported(
                            "RGB8 StartFrame requires MossVae encoder attached to MossImagePipeline"
                                .into(),
                        )
                    })?;
                    let (toks, _, _) = vae.encode_rgb8_to_tokens(
                        &vae_ctx,
                        &canvas_media.bytes,
                        req.width,
                        req.height,
                    )?;
                    toks
                } else {
                    self.encode_start_frame(
                        &vae_ctx,
                        sm,
                        req.width,
                        req.height,
                        img_tokens,
                        cfg.latent_channels,
                    )?
                };
                sigmas = truncate_schedule_for_denoise(&sigmas, denoise)
                    .map_err(|e| strassen::Error::Config(e.to_string()))?;
                noise_start_latent_bf16(&start_bf16, &noise_bytes, sigmas[0])?
            } else {
                noise_bytes
            }
        } else {
            noise_bytes
        };

        let use_ai_toolkit_rope = endpoint == MossEndpoint::Control && total_ref_tokens > 0;
        let cond_f_offset = if use_ai_toolkit_rope {
            -(cond_txt_tokens as i64)
        } else {
            0
        };
        let target_geom = MossCachedGeometry {
            rows,
            cols,
            cond_txt_tokens,
            uncond_txt_tokens,
            ref_grids: ref_grids.clone(),
            use_ai_toolkit_rope,
            quant_policy: req.quant_policy.clone(),
            attn_policy: req.attn_policy.clone(),
            lora_count,
            lora_fingerprint,
        };
        let graphs_enabled = self.use_graphs && self.engine.is_cuda();

        if self.step_ctx.is_none() {
            self.step_ctx = Some(StepCtx::with_engine(
                Arc::clone(&self.engine),
                64 * 1024 * 1024,
            )?);
        }
        let cur_scratch_cap = {
            let sctx = self.step_ctx.as_mut().expect("step_ctx initialized");
            sctx.replace_quant_policy(req.quant_policy.clone());
            sctx.replace_attn_policy(req.attn_policy.clone());
            sctx.set_loras(Arc::clone(&effective_loras));
            sctx.set_cancel(cb.cancel_token());
            sctx.scratch().capacity_bytes()
        };

        let matched_pos = self
            .warm_states
            .iter()
            .position(|w| w.geometry == target_geom);
        let mut cache_hit = false;
        if let Some(pos) = matched_pos {
            let is_valid = self.warm_states[pos].captured_scratch_capacity == cur_scratch_cap
                && self.warm_states[pos].graph.is_enabled() == graphs_enabled;
            if is_valid {
                // Warm cache HIT: move to MRU back and preserve exact `StepCtx` (`arena_id` +
                // scratch VA), persistent `MossStepState`, optional `MossRefKvCache`, and `StepGraph`.
                let w = self.warm_states.remove(pos);
                self.warm_states.push(w);
                self.graph_cache_hits += 1;
                cache_hit = true;
            } else {
                if self.engine.is_cuda() {
                    self.engine.sync_compute()?;
                }
                let mut stale = self.warm_states.remove(pos);
                stale.graph.invalidate_all();
                drop(stale);
            }
        }

        if !cache_hit {
            // Warm cache MISS: evict LRU entry when full (invalidating its StepGraph BEFORE
            // dropping persistent buffers) and allocate a distinct slot namespace.
            while self.warm_states.len() >= MOSS_WARM_GRAPH_LRU_CAPACITY {
                if self.engine.is_cuda() {
                    self.engine.sync_compute()?;
                }
                let mut evicted = self.warm_states.remove(0);
                evicted.graph.invalidate_all();
                drop(evicted);
            }
            let ns = self.next_free_slot_namespace();
            let graph = StepGraph::with_slot_namespace(graphs_enabled, ns);
            let sctx = self.step_ctx.as_ref().expect("step_ctx initialized");
            sctx.begin_step();

            let cond_pos =
                moss_joint_positions_with_offset(rows, cols, cond_txt_tokens, cond_f_offset);
            let rope_cond = persist_rope(sctx, &build_moss_rope_table(sctx, &cfg, &cond_pos)?)?;
            let rope_uncond = match uncond_txt_tokens {
                Some(ut) if ut == cond_txt_tokens => Some(rope_cond.clone()),
                Some(ut) => {
                    let uncond_f_offset = if use_ai_toolkit_rope { -(ut as i64) } else { 0 };
                    let uncond_pos =
                        moss_joint_positions_with_offset(rows, cols, ut, uncond_f_offset);
                    Some(persist_rope(
                        sctx,
                        &build_moss_rope_table(sctx, &cfg, &uncond_pos)?,
                    )?)
                }
                None => None,
            };
            let state = MossStepState::allocate(
                sctx,
                &cfg,
                img_tokens,
                cond_txt_tokens,
                rope_cond,
                uncond_txt_tokens,
                rope_uncond,
            )?;

            let (ref_kv, ref_lat, ref_rope) = if total_ref_tokens > 0 {
                let kv = MossRefKvCache::allocate(sctx, &cfg, total_ref_tokens)?;
                let rlat =
                    sctx.alloc_persistent([total_ref_tokens, cfg.latent_channels], DType::Bf16)?;
                let ref_pos = moss_reference_positions(&ref_grids);
                let rrope = persist_rope(sctx, &build_moss_rope_table(sctx, &cfg, &ref_pos)?)?;
                (Some(kv), Some(rlat), Some(rrope))
            } else {
                (None, None, None)
            };

            self.graph_cache_misses += 1;
            let cap = sctx.scratch().capacity_bytes();
            self.warm_states.push(MossWarmGraphState {
                graph,
                geometry: target_geom,
                captured_scratch_capacity: cap,
                state,
                ref_kv,
                ref_lat,
                ref_rope,
            });
        }

        let step_ctx = self.step_ctx.as_mut().expect("step_ctx initialized");
        let warm = self.warm_states.last_mut().expect("active warm state");

        // Precompute reference KV cache once at `t = 0` directly into fixed-VA `warm.ref_kv`!
        if total_ref_tokens > 0 {
            let ref_lat = warm.ref_lat.as_mut().expect("allocated ref_lat");
            let ref_rope = warm.ref_rope.as_ref().expect("allocated ref_rope");
            let ref_kv = warm.ref_kv.as_mut().expect("allocated ref_kv");
            step_ctx.upload_bf16_into(ref_lat, &ref_tokens_bf16)?;
            self.transformer.precompute_ref_kv_into(
                step_ctx,
                ref_lat,
                ref_rope,
                ref_kv,
                None,
            )?;
        }

        // Upload initial latents & project prompt embeddings directly into fixed-VA `warm.state`.
        step_ctx.upload_bf16_into(&mut warm.state.latent_x, &init_latent_bytes)?;

        step_ctx.begin_step();
        self.transformer.encode_text_into_with_offset(
            step_ctx,
            pe,
            &mut warm.state.text_hidden_cond,
            cond_f_offset,
        )?;
        if use_cfg {
            let npe = req.neg_prompt_embeds.as_ref().expect("checked use_cfg");
            let uncond_f_offset = if use_ai_toolkit_rope {
                -(uncond_txt_tokens.expect("checked use_cfg") as i64)
            } else {
                0
            };
            let dst = warm
                .state
                .text_hidden_uncond
                .as_mut()
                .expect("checked has_cfg");
            self.transformer
                .encode_text_into_with_offset(step_ctx, npe, dst, uncond_f_offset)?;
        }

        let total_steps = sigmas.len().saturating_sub(1);
        let time_scale = self.schedule.num_train_timesteps.max(1) as f64;
        let _plan_guard = self.engine.denoise_plan_guard();
        let active_yield_gate = cb.yield_gate().or_else(|| self.yield_gate.clone());
        let _yield_loop_guard = active_yield_gate.as_ref().map(|g| g.enter_loop());
        let cancel_token = cb.cancel_token();

        for (step_idx, win) in sigmas.windows(2).enumerate() {
            step_ctx.check_cancelled()?;
            let timestep = (win[0] * time_scale) as f32;
            let dt = (win[1] - win[0]) as f32;
            if use_cfg {
                self.transformer.denoise_step_cfg(
                    step_ctx,
                    &mut warm.state,
                    Some(&mut warm.graph),
                    timestep,
                    req.guidance,
                    dt,
                    warm.ref_kv.as_ref(),
                    step_idx,
                    total_steps,
                )?;
            } else {
                self.transformer.denoise_step(
                    step_ctx,
                    &mut warm.state,
                    Some(&mut warm.graph),
                    timestep,
                    dt,
                    warm.ref_kv.as_ref(),
                    step_idx,
                    total_steps,
                )?;
            }
            warm.captured_scratch_capacity = step_ctx.scratch().capacity_bytes();
            cb.on_progress(step_idx + 1, total_steps, win[0]);
            if let Some(ref gate) = active_yield_gate
                && step_idx + 1 < total_steps
            {
                let allow_plan_activate = !warm.graph.is_enabled() || step_idx >= 1;
                let engine = Arc::clone(&self.engine);
                let loras = Arc::clone(step_ctx.loras());
                gate.maybe_yield_at_step_boundary_with(
                    step_idx,
                    Some(&cancel_token),
                    &mut self.transformer.blocks,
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
        drop(_plan_guard);

        self.engine.sync_compute()?;
        let graph_stats = warm.graph.stats();
        let lat_out = step_ctx.to_host_bytes(&warm.state.latent_x)?;
        let telemetry = step_ctx.telemetry();
        self.last_graph_stats = graph_stats;

        let lat_tensor = Tensor::from_host_bf16(&lat_out, [img_tokens, cfg.latent_channels])?;
        let mut out = GenerateOutput::new(telemetry).with_latents(lat_tensor);
        if let Some(ref vae) = self.vae
            && vae.has_decoder()
        {
            vae_ctx.begin_step();
            let decoded = vae.decode_tokens_to_rgba8(
                &vae_ctx,
                &lat_out,
                rows as u32,
                cols as u32,
                self.tile_config,
            )?;
            let img_tensor = Tensor::from_host_bytes(
                decoded.rgba8,
                [decoded.height as usize, decoded.width as usize, 4],
                DType::U8,
            )?;
            out = out.with_image(img_tensor);
        }
        self.vae_ctx = Some(vae_ctx);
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
        // Deterministic for identical seed, distinct for another seed.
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

        assert!(
            mean.abs() < 0.05,
            "expected N(0, 1) mean near 0, got {mean}"
        );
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
