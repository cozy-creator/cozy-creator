//! Executable `MOSSImageTransformer` (463 tensors), 2-block `TextProjection`, 42 `SiTU`
//! DiT blocks, split-half 4D RoPE `(r, f, h, w)`, reference KV cache precomputation at `t = 0`,
//! `UNCOND_SKIP = {22}` CFG execution, and fixed-VA [`MossStepLayout`] built on `strassen::v1`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen::adapter::LoraSet;
use strassen::ctx::StepCtx;
use strassen::graph::{StepGraph, geometry_hash};
use strassen::nn::{
    self, AttnSpec, Attention, GateMode, KvCacheOp, Linear, LinearPrologue, RMSNorm, RopeLayout,
    RopeTable,
};
use strassen::tensor::{DType, StorageRef, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightManifest, WeightTensor};
use strassen_components::fixture::f32_to_bf16_bytes;
pub use strassen_components::rope::{
    moss_4d_positions as moss_joint_positions,
    moss_4d_positions_with_offset as moss_joint_positions_with_offset, moss_image_positions,
    moss_image_positions_with_offset, moss_reference_positions, moss_text_positions,
    moss_text_positions_with_offset,
};
use strassen::diffusion::{SinusoidalTimestepConfig, sinusoidal_timestep_embedding_bf16};
use strassen_components::vae::autoencoder_kl::{Flux2Vae, VaeConfig};
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8};
use strassen_model::SlotPool;

use crate::config::MossImageConfig;
use crate::{MOSS_MAX_TEXT_TOKENS, MOSS_REFERENCE_EDGE};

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

/// Logical inference endpoint resolved by [`crate::MossImagePlugin`].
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

fn moss_attn_policy_fingerprint(ctx: &StepCtx) -> u64 {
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

/// Mix `StepCtx` scratch arena identity, active `LoraSet`, `AttentionPolicy`, and persistent
/// tensor VA fingerprints into a MOSS geometry hash so cached `StepGraph`s never alias across
/// arenas, LoRA sets, attention policies, or reallocated persistent buffers (RoPE, slots, ref KV).
fn moss_effective_geometry_hash(base_geom: u64, ctx: &StepCtx, va_fps: &[u64]) -> u64 {
    let arena_id = ctx.scratch().arena_id();
    let lora_fp = ctx.loras().fingerprint();
    let attn_fp = moss_attn_policy_fingerprint(ctx);
    let mut dims = Vec::with_capacity(9 + va_fps.len() * 2);
    dims.extend_from_slice(&[
        (base_geom & 0xffff_ffff) as usize,
        (base_geom >> 32) as usize,
        (arena_id & 0xffff_ffff) as usize,
        (arena_id >> 32) as usize,
        ctx.loras().len(),
        (lora_fp & 0xffff_ffff) as usize,
        (lora_fp >> 32) as usize,
        (attn_fp & 0xffff_ffff) as usize,
        (attn_fp >> 32) as usize,
    ]);
    for &fp in va_fps {
        dims.push((fp & 0xffff_ffff) as usize);
        dims.push((fp >> 32) as usize);
    }
    geometry_hash(&dims)
}

fn push_ref_kv_va_fps(dst: &mut Vec<u64>, ref_kv: Option<&MossRefKvCache>) {
    if let Some(cache) = ref_kv {
        dst.push(cache.k_layers.len() as u64);
        if let (Some(k0), Some(v0)) = (cache.k_layers.first(), cache.v_layers.first()) {
            dst.push(k0.storage_va_fingerprint());
            dst.push(v0.storage_va_fingerprint());
        }
        if let (Some(kl), Some(vl)) = (cache.k_layers.last(), cache.v_layers.last()) {
            dst.push(kl.storage_va_fingerprint());
            dst.push(vl.storage_va_fingerprint());
        }
    } else {
        dst.push(0);
    }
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
/// Attention uses modulated RMSNorm + separate `q/k/v` sharing quantized activations via
/// `QuantActCache` (keeping `N = 3072` in Banded L2-swizzle, producing 100% contiguous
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

    /// Fused `norm1` AdaLN + Q/K/V projections: when all three projections accept pre-rotated
    /// INT8 activations (`#5260` GQ-2, zero active LoRAs), runs one single `norm1.forward_adaln_int8`
    /// kernel and feeds the shared `(int8_act, row_scales)` directly into `proj_q`, `proj_k`, and
    /// `proj_v` with zero intermediate BF16 round-trip or separate `rotate_quantize` launch.
    fn norm1_adaln_qkv(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        shift: &Tensor,
        scale: &Tensor,
    ) -> strassen::Result<(Tensor, Tensor, Tensor)> {
        let rows = x.dim(0)?;
        if self.proj_q.accepts_prequantized_int8_only(ctx, rows)
            && self.proj_k.accepts_prequantized_int8_only(ctx, rows)
            && self.proj_v.accepts_prequantized_int8_only(ctx, rows)
        {
            let (int8_act, row_scales) =
                self.norm1
                    .forward_adaln_int8(ctx, x, Some(shift), Some(scale))?;
            let out_dtype = x.dtype();
            let q = self
                .proj_q
                .forward_prequantized_int8(ctx, &int8_act, &row_scales, out_dtype)?;
            let k = self
                .proj_k
                .forward_prequantized_int8(ctx, &int8_act, &row_scales, out_dtype)?;
            let v = self
                .proj_v
                .forward_prequantized_int8(ctx, &int8_act, &row_scales, out_dtype)?;
            return Ok((q, k, v));
        }
        let norm_a = self.norm1.forward_adaln(ctx, x, shift, scale)?;
        let q = self.proj_q.forward(ctx, &norm_a)?;
        let k = self.proj_k.forward(ctx, &norm_a)?;
        let v = self.proj_v.forward(ctx, &norm_a)?;
        Ok((q, k, v))
    }

    /// Fused attention gated residual + `norm2` AdaLN (+ direct rowwise FP8 E4M3 or H256 INT8
    /// quantize when `ffn_up_gate` runs on `Fp8Rowwise` / `Int8ConvRot` / `W4A8ConvRot` with zero
    /// active runtime LoRAs) -> `ffn_up_gate` GEMM.
    ///
    /// Eliminates the redundant `hidden` read/write between attention residual and `norm2`, and on
    /// `Fp8Rowwise` / INT8 lanes without LoRAs eliminates the intermediate BF16 `norm_f` buffer and
    /// separate quantization launch completely (`cr-370`, `#5260` GQ-2).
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
        if self.ffn_up_gate.accepts_prequantized_int8_only(ctx, rows) {
            let (int8_act, row_scales) = self.norm2.forward_residual_adaln_int8(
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
                .forward_prequantized_int8_into(ctx, &int8_act, &row_scales, out);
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
                            let (q_lin, k_lin, v_lin) =
                                self.norm1_adaln_qkv(in_s, hidden, &m[0], &m[1])?;
                            let mut q = q_lin.view([1, seq, h, hd])?;
                            let mut k = k_lin.view([1, seq, h, hd])?;
                            let v = v_lin.view([1, seq, h, hd])?;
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
    /// (automatically sharing quantized activations across `proj_q`/`proj_k`/`proj_v` via
    /// `QuantActCache` so `N = 3072` stays in Banded L2-swizzle and Q/K/V remain 100% contiguous!), fused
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
                                let (q_all, k_all, v_all) =
                                    self.norm1_adaln_qkv(in_s, joint_packed, &m[0], &m[1])?;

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

/// Canonical [`SlotPool`] buffer names for fixed-VA MOSS-Image execution (`cr-406`).
pub const SLOT_LATENT_X: &str = "moss.latent_x";
pub const SLOT_PRED_OUT: &str = "moss.pred_out";
pub const SLOT_PRED_UNCOND: &str = "moss.pred_uncond";
pub const SLOT_T_SIN: &str = "moss.t_sin";
pub const SLOT_MOD_BLOCK: &str = "moss.mod_block";
pub const SLOT_MOD_HEAD: &str = "moss.mod_head";
pub const SLOT_TEXT_HIDDEN_COND: &str = "moss.text_hidden_cond";
pub const SLOT_JOINT_HIDDEN_COND: &str = "moss.joint_hidden_cond";
pub const SLOT_TEXT_HIDDEN_UNCOND: &str = "moss.text_hidden_uncond";
pub const SLOT_JOINT_HIDDEN_CFG_PACKED: &str = "moss.joint_hidden_cfg_packed";
pub const SLOT_REF_LATENTS: &str = "moss.ref_latents";
pub const SLOT_ROPE_CFG_PACKED_COS: &str = "moss.rope_cfg_packed_cos";
pub const SLOT_ROPE_CFG_PACKED_SIN: &str = "moss.rope_cfg_packed_sin";

fn require_slot(slots: &SlotPool, name: &str) -> strassen::Result<Tensor> {
    slots
        .get(name)
        .cloned()
        .ok_or_else(|| strassen::Error::Config(format!("MOSS-Image SlotPool missing `{name}`")))
}

/// Geometry descriptor & RoPE tables paired with a fixed-VA [`SlotPool`] for MOSS-Image
/// single-branch or fused `B = 2` CFG denoising (`UNCOND_SKIP = {22}`).
#[derive(Debug)]
pub struct MossStepLayout {
    pub rope_cond: RopeTable,
    pub rope_uncond: Option<RopeTable>,
    pub rope_cfg_packed: Option<RopeTable>,
    pub img_tokens: usize,
    pub cond_txt_tokens: usize,
    pub uncond_txt_tokens: usize,
    pub ref_tokens: usize,
}

impl MossStepLayout {
    /// Allocate or reuse every persistent MOSS-Image step buffer in `slots` at fixed device VA.
    ///
    /// Returns `(layout, any_reallocated)` so callers invalidate captured `StepGraph` handles
    /// whenever any tensor VA changes.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        slots: &mut SlotPool,
        ctx: &StepCtx,
        cfg: &MossImageConfig,
        img_tokens: usize,
        cond_txt_tokens: usize,
        rope_cond: RopeTable,
        uncond_txt_tokens: Option<usize>,
        rope_uncond: Option<RopeTable>,
        ref_tokens: usize,
    ) -> strassen_model::Result<(Self, bool)> {
        cfg.validate()?;
        if img_tokens == 0 {
            return Err(strassen::Error::Config(
                "MossStepLayout::prepare requires img_tokens > 0".into(),
            )
            .into());
        }
        if cond_txt_tokens == 0 {
            return Err(strassen::Error::Config(
                "MossStepLayout::prepare requires cond_txt_tokens > 0".into(),
            )
            .into());
        }
        if rope_cond.seq_len() < img_tokens + cond_txt_tokens {
            return Err(strassen::Error::Config(format!(
                "MossStepLayout rope_cond len {} < img_tokens ({img_tokens}) + cond_txt_tokens ({cond_txt_tokens})",
                rope_cond.seq_len()
            ))
            .into());
        }

        let mut any_reallocated = false;
        let mut ensure = |name: &str, shape: &[usize]| -> strassen_model::Result<()> {
            let (_, reused) = slots.allocate_or_reuse(ctx, name, shape, DType::Bf16)?;
            if !reused {
                any_reallocated = true;
            }
            Ok(())
        };

        ensure(SLOT_LATENT_X, &[img_tokens, cfg.latent_channels])?;
        ensure(SLOT_PRED_OUT, &[img_tokens, cfg.latent_channels])?;
        ensure(SLOT_T_SIN, &[1, cfg.freq_dim])?;
        ensure(SLOT_MOD_BLOCK, &[1, 6 * cfg.dim])?;
        ensure(SLOT_MOD_HEAD, &[1, 2 * cfg.dim])?;
        ensure(SLOT_TEXT_HIDDEN_COND, &[cond_txt_tokens, cfg.dim])?;
        ensure(
            SLOT_JOINT_HIDDEN_COND,
            &[img_tokens + cond_txt_tokens, cfg.dim],
        )?;
        if ref_tokens > 0 {
            ensure(SLOT_REF_LATENTS, &[ref_tokens, cfg.latent_channels])?;
        }

        let (rope_cfg_packed, uncond_len) = match (uncond_txt_tokens, &rope_uncond) {
            (Some(ut), Some(ru)) => {
                if ut == 0 {
                    return Err(strassen::Error::Config(
                        "MossStepLayout::prepare requires uncond_txt_tokens > 0 when CFG is enabled"
                            .into(),
                    )
                    .into());
                }
                let s_cond = img_tokens + cond_txt_tokens;
                let s_uncond = img_tokens + ut;
                if ru.seq_len() < s_uncond {
                    return Err(strassen::Error::Config(format!(
                        "MossStepLayout rope_uncond len {} < img_tokens ({img_tokens}) + uncond_txt_tokens ({ut})",
                        ru.seq_len()
                    ))
                    .into());
                }
                if rope_cond.rotary_dim() != ru.rotary_dim() || rope_cond.layout() != ru.layout() {
                    return Err(strassen::Error::Config(format!(
                        "MossStepLayout rope_cond/rope_uncond mismatch: cond=({}, {:?}), uncond=({}, {:?})",
                        rope_cond.rotary_dim(),
                        rope_cond.layout(),
                        ru.rotary_dim(),
                        ru.layout()
                    ))
                    .into());
                }
                ensure(SLOT_TEXT_HIDDEN_UNCOND, &[ut, cfg.dim])?;
                ensure(SLOT_JOINT_HIDDEN_CFG_PACKED, &[s_cond + s_uncond, cfg.dim])?;
                ensure(SLOT_PRED_UNCOND, &[img_tokens, cfg.latent_channels])?;

                let half = rope_cond.cos().dim(1)?;
                let (packed_cos, cos_reused) = slots.allocate_or_reuse(
                    ctx,
                    SLOT_ROPE_CFG_PACKED_COS,
                    &[s_cond + s_uncond, half],
                    DType::F32,
                )?;
                let (packed_sin, sin_reused) = slots.allocate_or_reuse(
                    ctx,
                    SLOT_ROPE_CFG_PACKED_SIN,
                    &[s_cond + s_uncond, half],
                    DType::F32,
                )?;
                if !cos_reused || !sin_reused {
                    any_reallocated = true;
                }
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
                (Some(packed_rope), ut)
            }
            (None, None) => (None, 0),
            _ => {
                return Err(strassen::Error::Config(
                    "MossStepLayout::prepare requires uncond_txt_tokens and rope_uncond to both be Some or both None"
                        .into(),
                )
                .into());
            }
        };

        Ok((
            Self {
                rope_cond,
                rope_uncond,
                rope_cfg_packed,
                img_tokens,
                cond_txt_tokens,
                uncond_txt_tokens: uncond_len,
                ref_tokens,
            },
            any_reallocated,
        ))
    }

    #[inline]
    pub fn has_cfg(&self) -> bool {
        self.uncond_txt_tokens > 0 && self.rope_uncond.is_some() && self.rope_cfg_packed.is_some()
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

        let mut ref_va_fps = vec![
            ref_rope.cos().storage_va_fingerprint(),
            ref_rope.sin().storage_va_fingerprint(),
        ];
        push_ref_kv_va_fps(&mut ref_va_fps, Some(cache));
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
            &ref_va_fps,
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

    /// Execute one DiT forward pass predicting velocity at model `timestep` (`0..=1000`) against
    /// a fixed-VA [`SlotPool`] + [`MossStepLayout`].
    ///
    /// - When `is_uncond == false`: uses `SLOT_TEXT_HIDDEN_COND` + `layout.rope_cond`, runs ALL
    ///   `num_layers` DiT blocks, and writes velocity into `SLOT_PRED_OUT`.
    /// - When `is_uncond == true`: requires a CFG-prepared [`MossStepLayout`], uses
    ///   `SLOT_TEXT_HIDDEN_UNCOND` + `layout.rope_uncond`, SKIPS every block in
    ///   `config.uncond_skip_layers` (default `{22}`), and writes velocity into `SLOT_PRED_UNCOND`.
    /// - When `ref_kv` is `Some`: every executed block prepends the `t = 0` cached reference K/V
    ///   via `KvCacheOp::StaticPrefix`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_velocity(
        &mut self,
        ctx: &mut StepCtx,
        slots: &SlotPool,
        layout: &MossStepLayout,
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
        let img_tokens = layout.img_tokens;
        let txt_tokens = if is_uncond {
            if !layout.has_cfg() {
                return Err(strassen::Error::Config(
                    "MOSSImageTransformer::forward_velocity(is_uncond=true) requires CFG-prepared MossStepLayout"
                        .into(),
                ));
            }
            layout.uncond_txt_tokens
        } else {
            layout.cond_txt_tokens
        };
        let ref_kv_len = ref_kv.map_or(0, |c| c.ref_tokens);

        let mut t_sin = require_slot(slots, SLOT_T_SIN)?;
        let mut mod_block = require_slot(slots, SLOT_MOD_BLOCK)?;
        let mut mod_head = require_slot(slots, SLOT_MOD_HEAD)?;
        let latent_x = require_slot(slots, SLOT_LATENT_X)?;

        let s_cond = img_tokens + layout.cond_txt_tokens;
        let (text_src, mut joint_hidden, rope, mut pred_dst) = if is_uncond {
            let packed = require_slot(slots, SLOT_JOINT_HIDDEN_CFG_PACKED)?;
            (
                require_slot(slots, SLOT_TEXT_HIDDEN_UNCOND)?,
                packed.narrow(0, s_cond, img_tokens + txt_tokens)?,
                layout.rope_uncond.as_ref().expect("checked has_cfg"),
                require_slot(slots, SLOT_PRED_UNCOND)?,
            )
        } else {
            (
                require_slot(slots, SLOT_TEXT_HIDDEN_COND)?,
                require_slot(slots, SLOT_JOINT_HIDDEN_COND)?,
                &layout.rope_cond,
                require_slot(slots, SLOT_PRED_OUT)?,
            )
        };

        let mut va_fps = vec![
            slots.epoch(),
            joint_hidden.storage_va_fingerprint(),
            mod_block.storage_va_fingerprint(),
            rope.cos().storage_va_fingerprint(),
            rope.sin().storage_va_fingerprint(),
        ];
        push_ref_kv_va_fps(&mut va_fps, ref_kv);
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
            &va_fps,
        );

        ctx.begin_step();

        // 1. Pinned prefix: sinusoidal timestep -> shared block & head modulations + joint stream assembly.
        let t_bytes = moss_timestep_sinusoidal_bf16(timestep, self.config.freq_dim);
        ctx.upload_bf16_into(&mut t_sin, &t_bytes)?;

        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                let h0 = p.time_embedding_0.forward(s, &t_sin)?;
                let time = p
                    .time_embedding_2
                    .forward_with_prologue(s, &h0, LinearPrologue::Silu)?;
                p.shared_block_modulation
                    .forward_into(s, &time, &mut mod_block)?;
                p.video_head_modulation
                    .forward_into(s, &time, &mut mod_head)?;

                let mut img_dst = joint_hidden.narrow(0, 0, img_tokens)?;
                let mut txt_dst = joint_hidden.narrow(0, img_tokens, txt_tokens)?;
                p.video_embedder.forward_into(s, &latent_x, &mut img_dst)?;
                nn::copy_into(s, &text_src, &mut txt_dst)
            })
        })?;

        // 2. 42 streamed DiT blocks (skipping `uncond_skip_layers` on unconditional CFG pass).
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
                    &mut joint_hidden,
                    &mod_block,
                    rope,
                    kv_op,
                    idx,
                    step_idx,
                    total_steps,
                )
            })?;

        // 3. Pinned final velocity head strictly over image tokens `joint_hidden[0..img_tokens]`.
        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                let img_slice = joint_hidden.narrow(0, 0, img_tokens)?;
                let head_shift = mod_head.narrow(1, 0, d)?;
                let head_scale = mod_head.narrow(1, d, d)?;
                let normed =
                    p.final_norm_video
                        .forward_adaln(s, &img_slice, &head_shift, &head_scale)?;
                p.final_linear_video.forward_into(s, &normed, &mut pred_dst)
            })
        })
    }

    /// Execute one non-CFG Euler denoising step (`guidance == 1.0`) against `slots`, optionally
    /// returning host FP32 predicted velocity for the `v.step0` parity tap.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step(
        &mut self,
        ctx: &mut StepCtx,
        slots: &SlotPool,
        layout: &MossStepLayout,
        graphs: Option<&mut StepGraph>,
        timestep: f32,
        dt: f32,
        ref_kv: Option<&MossRefKvCache>,
        step_idx: usize,
        total_steps: usize,
        capture_v0: bool,
    ) -> strassen::Result<Option<Vec<f32>>> {
        self.forward_velocity(
            ctx,
            slots,
            layout,
            graphs,
            timestep,
            false,
            ref_kv,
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

    /// Execute one fused `B = 2` CFG Euler denoising step with `UNCOND_SKIP = {22}` active on the
    /// negative branch against `slots`, optionally returning the blended host FP32 velocity for
    /// the `v.step0` parity tap.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_step_cfg(
        &mut self,
        ctx: &mut StepCtx,
        slots: &SlotPool,
        layout: &MossStepLayout,
        graphs: Option<&mut StepGraph>,
        timestep: f32,
        guidance: f32,
        dt: f32,
        ref_kv: Option<&MossRefKvCache>,
        step_idx: usize,
        total_steps: usize,
        capture_v0: bool,
    ) -> strassen::Result<Option<Vec<f32>>> {
        if !layout.has_cfg() {
            return Err(strassen::Error::Config(
                "MOSSImageTransformer::denoise_step_cfg requires CFG-prepared MossStepLayout"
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
        let img_tokens = layout.img_tokens;
        let cond_txt_tokens = layout.cond_txt_tokens;
        let uncond_txt_tokens = layout.uncond_txt_tokens;
        let s_cond = img_tokens + cond_txt_tokens;
        let s_uncond = img_tokens + uncond_txt_tokens;
        let same_seq_and_rope = cond_txt_tokens == uncond_txt_tokens;
        let ref_kv_len = ref_kv.map_or(0, |c| c.ref_tokens);
        let mut t_sin = require_slot(slots, SLOT_T_SIN)?;
        let mut mod_block = require_slot(slots, SLOT_MOD_BLOCK)?;
        let mut mod_head = require_slot(slots, SLOT_MOD_HEAD)?;
        let mut latent_x = require_slot(slots, SLOT_LATENT_X)?;
        let text_cond = require_slot(slots, SLOT_TEXT_HIDDEN_COND)?;
        let text_uncond = require_slot(slots, SLOT_TEXT_HIDDEN_UNCOND)?;
        let mut joint_packed = require_slot(slots, SLOT_JOINT_HIDDEN_CFG_PACKED)?;
        let mut pred_cond = require_slot(slots, SLOT_PRED_OUT)?;
        let mut pred_uncond = require_slot(slots, SLOT_PRED_UNCOND)?;

        let rope_cond_ref = &layout.rope_cond;
        let rope_uncond_ref = layout.rope_uncond.as_ref().expect("checked has_cfg");
        let mut va_fps = vec![
            slots.epoch(),
            joint_packed.storage_va_fingerprint(),
            mod_block.storage_va_fingerprint(),
            rope_cond_ref.cos().storage_va_fingerprint(),
            rope_cond_ref.sin().storage_va_fingerprint(),
            rope_uncond_ref.cos().storage_va_fingerprint(),
            rope_uncond_ref.sin().storage_va_fingerprint(),
            layout
                .rope_cfg_packed
                .as_ref()
                .map_or(0, |r| r.cos().storage_va_fingerprint()),
            layout
                .rope_cfg_packed
                .as_ref()
                .map_or(0, |r| r.sin().storage_va_fingerprint()),
        ];
        push_ref_kv_va_fps(&mut va_fps, ref_kv);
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
            &va_fps,
        );

        ctx.begin_step();

        // 1. Pinned prefix computed ONCE: timestep modulation + shared `video_embedder(latent_x)`
        // assembled into packed `joint_packed` (`[0..s_cond)` = cond, `[s_cond..s_cond + s_uncond)` = uncond).
        let t_bytes = moss_timestep_sinusoidal_bf16(timestep, self.config.freq_dim);
        ctx.upload_bf16_into(&mut t_sin, &t_bytes)?;

        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                let h0 = p.time_embedding_0.forward(s, &t_sin)?;
                let time = p
                    .time_embedding_2
                    .forward_with_prologue(s, &h0, LinearPrologue::Silu)?;
                p.shared_block_modulation
                    .forward_into(s, &time, &mut mod_block)?;
                p.video_head_modulation
                    .forward_into(s, &time, &mut mod_head)?;

                let mut img_cond_dst = joint_packed.narrow(0, 0, img_tokens)?;
                let mut txt_cond_dst = joint_packed.narrow(0, img_tokens, cond_txt_tokens)?;
                p.video_embedder
                    .forward_into(s, &latent_x, &mut img_cond_dst)?;
                nn::copy_into(s, &text_cond, &mut txt_cond_dst)?;

                let mut img_uncond_dst = joint_packed.narrow(0, s_cond, img_tokens)?;
                let mut txt_uncond_dst =
                    joint_packed.narrow(0, s_cond + img_tokens, uncond_txt_tokens)?;
                nn::copy_into(s, &img_cond_dst, &mut img_uncond_dst)?;
                nn::copy_into(s, &text_uncond, &mut txt_uncond_dst)
            })
        })?;

        // 2. Single streamed pass over all 42 DiT blocks:
        //    - Non-skipped blocks (`!= UNCOND_SKIP`, 41/42): batched `B = 2` execution.
        //    - Skipped blocks (`UNCOND_SKIP`, default `{22}`): `B = 1` cond-only execution.
        let rope_cond = &layout.rope_cond;
        let rope_uncond = layout.rope_uncond.as_ref().expect("checked has_cfg");
        let rope_cfg_packed = layout.rope_cfg_packed.as_ref();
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
                        &mod_block,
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
                        &mut joint_packed,
                        s_cond,
                        s_uncond,
                        &mod_block,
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
        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                let head_shift = mod_head.narrow(1, 0, d)?;
                let head_scale = mod_head.narrow(1, d, d)?;

                let img_cond = joint_packed.narrow(0, 0, img_tokens)?;
                let normed_cond =
                    p.final_norm_video
                        .forward_adaln(s, &img_cond, &head_shift, &head_scale)?;
                p.final_linear_video
                    .forward_into(s, &normed_cond, &mut pred_cond)?;

                let img_uncond = joint_packed.narrow(0, s_cond, img_tokens)?;
                let normed_uncond =
                    p.final_norm_video
                        .forward_adaln(s, &img_uncond, &head_shift, &head_scale)?;
                p.final_linear_video
                    .forward_into(s, &normed_uncond, &mut pred_uncond)
            })
        })?;

        ctx.scope(|s| {
            let guided = nn::cfg_blend(s, &pred_uncond, &pred_cond, guidance)?;
            nn::copy_into(s, &guided, &mut pred_cond)
        })?;
        let v0 = if capture_v0 {
            Some(ctx.to_host_f32(&pred_cond)?)
        } else {
            None
        };
        ctx.scope(|s| nn::euler_step_in_place(s, &mut latent_x, &pred_cond, dt))?;
        Ok(v0)
    }
}

/// Generate standard-normal `N(0, 1)` BF16 initial latent noise via [`strassen::noise::Noise`].
pub fn moss_gaussian_latent_bf16(seed: u64, elems: usize) -> Vec<u8> {
    let mut noise = strassen::noise::Noise::torch_cpu(seed);
    let vals = noise.randn_f32(elems);
    f32_to_bf16_bytes(&vals)
}

#[cfg(test)]
mod noise_unit_tests {
    use strassen_components::fixture::bf16_bytes_to_f32;

    use super::*;

    #[test]
    fn initial_latent_noise_is_standard_normal_gaussian_not_uniform_half() {
        let count = 16_384;
        let bytes = moss_gaussian_latent_bf16(42, count);
        assert_eq!(bytes.len(), count * 2);
        assert_eq!(bytes, moss_gaussian_latent_bf16(42, count));
        assert_ne!(bytes, moss_gaussian_latent_bf16(43, count));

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
            "expected N(0, 1) std near 1.0, got {std}"
        );
        assert!(
            max_abs > 2.0,
            "expected Gaussian tails > 2.0, got max_abs={max_abs}"
        );
    }

    #[test]
    fn moss_dit_block_prequantized_int8_norm1_and_norm2_match_bf16_reference() {
        use strassen::QuantLane;

        let mut cfg = MossImageConfig::moss_image();
        cfg.dim = 256;
        cfg.num_heads = 4;
        cfg.head_dim = 64;
        cfg.ffn_dim = 256;
        cfg.num_layers = 1;

        let loader = WeightLoader::synthetic(QuantLane::Int8ConvRot, 107);
        let block = MossDiTBlock::load(&cfg, &loader.pp("layers.0")).unwrap();

        let ctx = StepCtx::new(8 * 1024 * 1024);
        ctx.begin_step();
        let seq = 4usize;
        let d = cfg.dim;

        let h_f32: Vec<f32> = (0..(seq * d))
            .map(|i| (((i * 19 + 5) % 37) as f32 - 18.0) * 0.05)
            .collect();
        let o_f32: Vec<f32> = (0..(seq * d))
            .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.04)
            .collect();
        let m_f32: Vec<f32> = (0..(6 * d))
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.03)
            .collect();

        let hidden = ctx.from_host_f32_as_bf16(&h_f32, [seq, d]).unwrap();
        let attn_proj = ctx.from_host_f32_as_bf16(&o_f32, [seq, d]).unwrap();
        let mod_t = ctx.from_host_f32_as_bf16(&m_f32, [1, 6 * d]).unwrap();
        let m = mod_t.chunk(6, 1).unwrap();

        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += f64::from(x) * f64::from(y);
                na += f64::from(x) * f64::from(x);
                nb += f64::from(y) * f64::from(y);
            }
            dot / (na.sqrt() * nb.sqrt()).max(1e-12)
        };

        // 1. Compare `norm1.forward_adaln_int8` + prequantized Q/K/V vs unfused `norm1_adaln_qkv`.
        let (ref_q, ref_k, ref_v) = block.norm1_adaln_qkv(&ctx, &hidden, &m[0], &m[1]).unwrap();
        let (q_act, q_scales) = block
            .norm1
            .forward_adaln_int8(&ctx, &hidden, Some(&m[0]), Some(&m[1]))
            .unwrap();
        for (label, ref_t, proj) in [
            ("q", &ref_q, &block.proj_q),
            ("k", &ref_k, &block.proj_k),
            ("v", &ref_v, &block.proj_v),
        ] {
            let got_t = proj
                .forward_prequantized_int8(&ctx, &q_act, &q_scales, DType::Bf16)
                .unwrap();
            let sim = cos_sim(
                &ctx.to_host_f32(ref_t).unwrap(),
                &ctx.to_host_f32(&got_t).unwrap(),
            );
            assert!(sim > 0.999, "MOSS norm1->{label} INT8 prequant cos_sim={sim}");
        }

        // 2. Compare `norm2.forward_residual_adaln_int8` + prequantized `ffn_up_gate` vs unfused path.
        let mut h_ref = ctx.from_host_f32_as_bf16(&h_f32, [seq, d]).unwrap();
        let mut h_got = ctx.from_host_f32_as_bf16(&h_f32, [seq, d]).unwrap();
        let mut ug_ref = ctx.alloc([seq, 2 * cfg.ffn_dim], DType::Bf16).unwrap();
        let mut ug_got = ctx.alloc([seq, 2 * cfg.ffn_dim], DType::Bf16).unwrap();
        block
            .norm2_residual_ffn_up_gate_into(&ctx, &mut h_ref, &attn_proj, &m[2], &m[3], &m[4], &mut ug_ref)
            .unwrap();
        let (ffn_act, ffn_scales) = block
            .norm2
            .forward_residual_adaln_int8(
                &ctx,
                &mut h_got,
                &attn_proj,
                Some(&m[2]),
                GateMode::Linear,
                Some(&m[3]),
                Some(&m[4]),
            )
            .unwrap();
        block
            .ffn_up_gate
            .forward_prequantized_int8_into(&ctx, &ffn_act, &ffn_scales, &mut ug_got)
            .unwrap();
        assert_eq!(
            ctx.to_host_f32(&h_ref).unwrap(),
            ctx.to_host_f32(&h_got).unwrap()
        );
        let sim_ug = cos_sim(
            &ctx.to_host_f32(&ug_ref).unwrap(),
            &ctx.to_host_f32(&ug_got).unwrap(),
        );
        assert!(
            sim_ug > 0.999,
            "MOSS norm2+residual->ffn_up_gate INT8 prequant cos_sim={sim_ug}"
        );
    }
}
