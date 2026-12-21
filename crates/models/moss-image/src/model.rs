//! Pure MOSS-Image 5B single-stream DiT mathematics (`MOSSImageTransformer`, 463 tensors:
//! 2-block `TextProjection`, 42 `SiTU` DiT blocks, split-half 4D RoPE `(r, f, h, w)`,
//! `t = 0` reference KV cache via `StateKind::PrefixReuse`, and `UNCOND_SKIP = {22}`)
//! authored directly on `strassen::author::Net`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use strassen::DType;
use strassen::author::{
    AuthorError, AuthorResult, MemoryWeightResolver, Net, Value, WeightMeta, WeightResolver,
    encode_f32_slice,
};
use strassen::diffusion::{
    SinusoidalTimestepConfig, sinusoidal_timestep_embedding_bf16,
    sinusoidal_timestep_embedding_f32,
};
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, OpGraph, OpKind, StateKind, TensorDesc,
    WeightEncoding,
};
use strassen::kernels::QuantLane;
use strassen::models::{BlockGroupKind, BlockGroupSpec, ExpectedTensor};
use strassen::tensor::DimVec;
use strassen::weights::{BlockGroupManifest, ExpectedWeight, WeightManifest};
use strassen_components::fixture::f32_to_bf16_bytes;
pub use strassen_components::rope::{
    moss_4d_positions as moss_joint_positions,
    moss_4d_positions_with_offset as moss_joint_positions_with_offset, moss_image_positions,
    moss_image_positions_with_offset, moss_reference_positions, moss_text_positions,
    moss_text_positions_with_offset,
};
use strassen_components::vae::autoencoder_kl::{Flux2Vae, VaeConfig};
use strassen_media::resize::{RoundingMode, resize_cover_crop_rgb8};

use crate::config::{MossImageConfig, moss_tensor_lane};
use crate::MOSS_REFERENCE_EDGE;

/// Maximum row chunk size for FP32 SiTU activation (`4 * tanh(g/4) * sig(g) * 25 * tanh(u/25)`)
/// so even 4 MP (`seq = 16384, ffn_dim = 8192`) keeps peak SiTU F32 scratch <= 96 MiB!
const SITU_ROW_CHUNK: usize = 1024;

/// Shared `AutoencoderKLFlux2` VAE handle (supports MOSS-Image's asymmetric `[96, 192, 384, 384]`
/// decoder paired with FLUX.2's `[128, 256, 512, 512]` encoder and 128-channel BatchNorm stats).
pub type MossVae = Flux2Vae;

/// Canonical asymmetric `AutoencoderKLFlux2` config for MOSS-Image (`[96, 192, 384, 384]` decoder).
pub fn moss_vae_config() -> VaeConfig {
    VaeConfig::moss_flux2()
}

/// Preprocess an RGB8 reference image for MOSS-Image-Edit (`packages/moss-image/moss_image/model.py`):
/// - Cap the longest edge at [`MOSS_REFERENCE_EDGE`] (`512` px) without upscaling smaller images.
/// - Snap each dimension onto the `16`-pixel DiT patch grid (floored at `16`).
/// - Resize with zero-stretch cover-crop Lanczos-3 (`resize_cover_crop_rgb8`).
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

/// Concrete sequence and branch geometry for one recorded MOSS-Image denoising step graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MossStepSpec {
    pub img_tokens: usize,
    pub txt_tokens: usize,
    pub ref_tokens: usize,
    pub is_uncond: bool,
}

impl MossStepSpec {
    pub const fn new(
        img_tokens: usize,
        txt_tokens: usize,
        ref_tokens: usize,
        is_uncond: bool,
    ) -> Self {
        Self {
            img_tokens,
            txt_tokens,
            ref_tokens,
            is_uncond,
        }
    }

    #[inline]
    pub const fn joint_seq_len(&self) -> usize {
        self.img_tokens + self.txt_tokens
    }
}

/// Precomputed per-layer reference image K/V cache computed once at `t = 0.0` across all
/// `num_layers` DiT blocks and reused across every denoising step (conditional & unconditional).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MossRefKv {
    pub ref_tokens: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub dtype: DType,
    /// Per-layer `(k_bytes, v_bytes)` each shaped `[1, ref_tokens, num_heads, head_dim]` in `dtype`.
    pub layers: Vec<(Vec<u8>, Vec<u8>)>,
}

impl MossRefKv {
    #[inline]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }
}

// ============================================================================
// Split-Half 4D RoPE `(r, f, h, w)` Tables & Sinusoidal Timestep Embeddings
// ============================================================================

/// Compute exact FP32 `[seq, head_dim / 2]` `(cos, sin)` tables for MOSS-Image's split-half 4D
/// `(r, f, h, w)` RoPE matching `packages/moss-image/moss_image/model.py::MossTransformer::phase`.
pub fn compute_moss_rope_tables_f32(
    cfg: &MossImageConfig,
    positions: &[[f32; 4]],
) -> strassen::Result<(Vec<f32>, Vec<f32>)> {
    cfg.validate()?;
    let half = cfg.head_dim / 2;
    let num_bands = cfg.num_rope_bands();
    let bands: Vec<f64> = (0..num_bands)
        .map(|i| 1.0 / cfg.rope_base.powf((i as f64) / (num_bands as f64)))
        .collect();

    let mut cos_vals = Vec::with_capacity(positions.len() * half);
    let mut sin_vals = Vec::with_capacity(positions.len() * half);
    for pos in positions {
        for &coord in pos {
            let p = f64::from(coord);
            for &band in &bands {
                let angle = p * band;
                cos_vals.push(angle.cos() as f32);
                sin_vals.push(angle.sin() as f32);
            }
        }
    }
    Ok((cos_vals, sin_vals))
}

/// Compute and encode FP32 `(cos_bytes, sin_bytes)` ready for `CudaExecBackend` graph inputs.
pub fn encode_moss_rope_tables_f32(
    cfg: &MossImageConfig,
    positions: &[[f32; 4]],
) -> strassen::Result<(Vec<u8>, Vec<u8>)> {
    let (cos, sin) = compute_moss_rope_tables_f32(cfg, positions)?;
    Ok((
        encode_f32_slice(&cos, DType::F32).map_err(|e| strassen::Error::Config(e.to_string()))?,
        encode_f32_slice(&sin, DType::F32).map_err(|e| strassen::Error::Config(e.to_string()))?,
    ))
}

/// Exact f64 sinusoidal timestep embedding matching `MossTransformer::modulation`:
/// `freq[i] = 10000^(-i / (freq_dim / 2))`, `[cos(t * freq); sin(t * freq)]` cast to BF16.
pub fn moss_timestep_sinusoidal_bf16(timestep: f32, freq_dim: usize) -> Vec<u8> {
    sinusoidal_timestep_embedding_bf16(&[timestep], freq_dim, SinusoidalTimestepConfig::unscaled_f64())
        .expect("moss_timestep_sinusoidal_bf16 requires finite timestep and positive even freq_dim")
}

/// Compute and encode a single MOSS sinusoidal timestep embedding `[1, freq_dim]` into `dtype`.
pub fn moss_timestep_sinusoidal_bytes(
    timestep: f32,
    freq_dim: usize,
    dtype: DType,
) -> strassen::Result<Vec<u8>> {
    let vals = sinusoidal_timestep_embedding_f32(
        &[timestep],
        freq_dim,
        SinusoidalTimestepConfig::unscaled_f64(),
    )?;
    encode_f32_slice(&vals, dtype).map_err(|e| strassen::Error::Config(e.to_string()))
}

/// Generate standard-normal `N(0, 1)` BF16 initial latent noise via [`strassen::noise::Noise`].
pub fn moss_gaussian_latent_bf16(seed: u64, elems: usize) -> Vec<u8> {
    let mut noise = strassen::noise::Noise::torch_cpu(seed);
    let vals = noise.randn_f32(elems);
    f32_to_bf16_bytes(&vals)
}

/// Encoded scalar `1.0_f32` (`[1, 1]` F32) passed into MOSS `Net` recordings for exact FP32
/// `1 + scale` AdaLN modulation and exact FP32 `tanh(z) = 2 * sigmoid(2z) - 1` SiTU math.
#[inline]
pub(crate) fn one_f32_bytes() -> Vec<u8> {
    1.0_f32.to_le_bytes().to_vec()
}

// ============================================================================
// Pure MOSS-Image Forward Mathematics on `strassen::author::Net`
// ============================================================================

/// Replicate `val` along `axis` `count` times via O(log2(count)) `concat` so every elementwise
/// op operates strictly on exact equal-shape operands (`#5324`) on both CPU and CUDA.
fn repeat_axis<'p>(net: &Net<'p>, val: Value<'p>, axis: usize, count: usize) -> AuthorResult<Value<'p>> {
    if count <= 1 {
        return Ok(val);
    }
    let (mut parts, mut cur, mut rem) = (Vec::new(), val, count);
    while rem > 0 {
        if rem & 1 == 1 {
            parts.push(cur);
        }
        rem >>= 1;
        if rem > 0 {
            cur = net.concat(&[cur, cur], axis)?;
        }
    }
    if parts.len() == 1 {
        Ok(parts[0])
    } else {
        net.concat(&parts, axis)
    }
}

/// Cast `x` to `target` if not already `target`.
#[inline]
fn cast_if_needed<'p>(net: &Net<'p>, x: Value<'p>, target: DType) -> AuthorResult<Value<'p>> {
    if net.dtype(x)? == target {
        Ok(x)
    } else {
        net.cast(x, target)
    }
}

/// Exact FP32 AdaLN-modulated RMSNorm (`#5356`/`#5359`):
/// `out = cast((RMSNorm_weighted(x, eps) * (1 + scale) + shift), act_dtype)`.
/// Every binary op operates on strict equal-shape `[seq, d]` FP32 operands (`#5324`).
#[allow(clippy::too_many_arguments)]
fn rms_norm_adaln_f32<'p>(
    net: &Net<'p>,
    norm_name: &str,
    x: Value<'p>,
    shift_1_d: Value<'p>,
    scale_1_d: Value<'p>,
    ones_1_d_f32: Value<'p>,
    eps: f32,
) -> AuthorResult<Value<'p>> {
    let x_desc = net.desc(x)?;
    let seq = x_desc.shape[0];
    let normed = net.rms_norm_weighted(norm_name, x, eps)?;
    let normed_f32 = cast_if_needed(net, normed, DType::F32)?;
    let scale_f32 = cast_if_needed(net, scale_1_d, DType::F32)?;
    let shift_f32 = cast_if_needed(net, shift_1_d, DType::F32)?;
    let one_plus_scale = net.add(ones_1_d_f32, scale_f32)?;
    let ops_b = repeat_axis(net, one_plus_scale, 0, seq)?;
    let shift_b = repeat_axis(net, shift_f32, 0, seq)?;
    let modulated_f32 = net.add(net.mul(normed_f32, ops_b)?, shift_b)?;
    cast_if_needed(net, modulated_f32, x_desc.dtype)
}

/// Exact FP32 gated residual (`#5356`/`#5359`):
/// `out = cast(residual_f32 + broadcast(gate_f32) * delta_f32, act_dtype)`.
fn gated_residual_f32<'p>(
    net: &Net<'p>,
    residual: Value<'p>,
    delta: Value<'p>,
    gate_1_d: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let r_desc = net.desc(residual)?;
    let seq = r_desc.shape[0];
    let r_f32 = cast_if_needed(net, residual, DType::F32)?;
    let d_f32 = cast_if_needed(net, delta, DType::F32)?;
    let g_f32 = cast_if_needed(net, gate_1_d, DType::F32)?;
    let g_b = repeat_axis(net, g_f32, 0, seq)?;
    let out_f32 = net.add(r_f32, net.mul(g_b, d_f32)?)?;
    cast_if_needed(net, out_f32, r_desc.dtype)
}

/// Exact FP32 MOSS SiTU activation on `[rows, ff]` (`up` FIRST, `gate` SECOND):
/// `(4 * tanh(gate / 4) * sigmoid(gate)) * (25 * tanh(up / 25))`
/// using the exact identity `tanh(z) = 2 * sigmoid(2z) - 1`, chunked along rows at
/// [`SITU_ROW_CHUNK`] so 4 MP activation scratch stays compact under a 6 GiB VRAM cap.
fn situ_chunk_f32<'p>(
    net: &Net<'p>,
    up: Value<'p>,
    gate: Value<'p>,
    ones_1_ff_f32: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let desc = net.desc(up)?;
    let rows = desc.shape[0];
    let gate_f32 = cast_if_needed(net, gate, DType::F32)?;
    let up_f32 = cast_if_needed(net, up, DType::F32)?;
    let ones_ff = repeat_axis(net, ones_1_ff_f32, 0, rows)?;

    // 4 * tanh(gate / 4) * sigmoid(gate)
    let tanh_g4 = net.subtract(net.two_sigmoid(net.scale(gate_f32, 0.5)?)?, ones_ff)?;
    let sig_g = net.sigmoid(gate_f32)?;
    let gate_part = net.scale(net.mul(tanh_g4, sig_g)?, 4.0)?;

    // 25 * tanh(up / 25)
    let tanh_u25 = net.subtract(net.two_sigmoid(net.scale(up_f32, 2.0 / 25.0)?)?, ones_ff)?;
    let up_part = net.scale(tanh_u25, 25.0)?;

    let act_f32 = net.mul(gate_part, up_part)?;
    cast_if_needed(net, act_f32, desc.dtype)
}

fn situ_f32<'p>(
    net: &Net<'p>,
    up: Value<'p>,
    gate: Value<'p>,
    one_f32: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let shape = net.shape(up)?;
    let (seq, ff) = (shape[0], shape[1]);
    let ones_1_ff = repeat_axis(net, one_f32, 1, ff)?;
    if seq <= SITU_ROW_CHUNK {
        return situ_chunk_f32(net, up, gate, ones_1_ff);
    }
    let mut chunks = Vec::with_capacity(seq.div_ceil(SITU_ROW_CHUNK));
    let mut off = 0usize;
    while off < seq {
        let len = (seq - off).min(SITU_ROW_CHUNK);
        let u_c = net.slice(up, 0, off, len)?;
        let g_c = net.slice(gate, 0, off, len)?;
        chunks.push(situ_chunk_f32(net, u_c, g_c, ones_1_ff)?);
        off += len;
    }
    net.concat(&chunks, 0)
}

/// 2-block `TextProjection` (`text_embedder.proj` + `text_embedder.blocks.{0..text_embedder_layers}`)
/// projecting Qwen3.5-9B `result_norm` hidden states `[seq_txt, text_dim]` -> `[seq_txt, dim]`.
pub fn moss_text_projection_forward<'p>(
    net: &Net<'p>,
    cfg: &MossImageConfig,
    context: Value<'p>,
    cos_txt: Value<'p>,
    sin_txt: Value<'p>,
    one_f32: Value<'p>,
) -> AuthorResult<Value<'p>> {
    let (d, h, hd, ff) = (cfg.dim, cfg.num_heads, cfg.head_dim, cfg.ffn_dim);
    let seq = net.shape(context)?[0];
    let te = net.sub("text_embedder");
    let mut x = te.linear_bias("proj", context, d)?;

    for idx in 0..cfg.text_embedder_layers {
        let blk = te.sub(format!("blocks.{idx}"));
        let n1 = blk.rms_norm_weighted("norm1", x, cfg.eps)?;
        let qkv = blk.linear_bias("qkv", n1, 3 * d)?;
        let q = blk.reshape(blk.slice(qkv, 1, 0, d)?, [1, seq, h, hd])?;
        let k = blk.reshape(blk.slice(qkv, 1, d, d)?, [1, seq, h, hd])?;
        let v = blk.reshape(blk.slice(qkv, 1, 2 * d, d)?, [1, seq, h, hd])?;
        let (q, k) = blk.qk_norm_rope_named(q, k, cos_txt, sin_txt, "q_norm", "k_norm", cfg.eps, false)?;
        let attn = blk.attention(
            q,
            k,
            v,
            AttentionParams {
                heads: h,
                kv_heads: h,
                head_dim: hd,
                mask: AttentionMask::Dense,
                scale: None,
            },
        )?;
        let proj = blk.linear_bias("proj", blk.reshape(attn, [seq, d])?, d)?;
        x = blk.add(x, proj)?;

        let n2 = blk.rms_norm_weighted("norm2", x, cfg.eps)?;
        let gate = blk.linear_bias("ffn_gate", n2, ff)?;
        let up = blk.linear_bias("ffn_up", n2, ff)?;
        let act = situ_f32(&blk, up, gate, one_f32)?;
        let ffn_out = blk.linear_bias("ffn_down", act, d)?;
        x = blk.add(x, ffn_out)?;
    }

    Ok(x)
}

/// One MOSS single-stream DiT block (`layers.{idx}`, 10 weights).
/// Optionally extracts `(k, v)` into `StateKind::PrefixReuse` (for `t = 0` reference KV precompute)
/// or prepends a cached `(k_ref, v_ref)` static prefix for denoising attention.
#[allow(clippy::too_many_arguments)]
fn moss_dit_block<'p>(
    blk: &Net<'p>,
    cfg: &MossImageConfig,
    layer_idx: usize,
    hidden: Value<'p>,
    mod_block: Value<'p>,
    cos: Value<'p>,
    sin: Value<'p>,
    one_f32: Value<'p>,
    ones_1_d_f32: Value<'p>,
    ref_prefix: Option<(Value<'p>, Value<'p>)>,
    extract_kv: bool,
) -> AuthorResult<(Value<'p>, Option<(Value<'p>, Value<'p>)>)> {
    let (d, h, hd, ff) = (cfg.dim, cfg.num_heads, cfg.head_dim, cfg.ffn_dim);
    let seq = blk.shape(hidden)?[0];

    let shift_a = blk.slice(mod_block, 1, 0, d)?;
    let scale_a = blk.slice(mod_block, 1, d, d)?;
    let gate_a = blk.slice(mod_block, 1, 2 * d, d)?;
    let shift_f = blk.slice(mod_block, 1, 3 * d, d)?;
    let scale_f = blk.slice(mod_block, 1, 4 * d, d)?;
    let gate_f = blk.slice(mod_block, 1, 5 * d, d)?;

    let norm_a = rms_norm_adaln_f32(blk, "norm1", hidden, shift_a, scale_a, ones_1_d_f32, cfg.eps)?;
    let p = blk.sub("proj");
    let q = blk.reshape(p.linear("q", norm_a, d)?, [1, seq, h, hd])?;
    let k = blk.reshape(p.linear("k", norm_a, d)?, [1, seq, h, hd])?;
    let v = blk.reshape(p.linear("v", norm_a, d)?, [1, seq, h, hd])?;
    let (q, k) = blk.qk_norm_rope_named(q, k, cos, sin, "q_norm", "k_norm", cfg.eps, false)?;

    let params = AttentionParams {
        heads: h,
        kv_heads: h,
        head_dim: hd,
        mask: AttentionMask::Dense,
        scale: None,
    };

    let (attended, extracted) = if extract_kv {
        let k_state = blk.declare_state(format!("ref_k.{layer_idx}"), StateKind::PrefixReuse, blk.desc(k)?);
        let v_state = blk.declare_state(format!("ref_v.{layer_idx}"), StateKind::PrefixReuse, blk.desc(v)?);
        let (k_out, _) = blk.state_out("ref_k_commit", k, k_state)?;
        let (v_out, _) = blk.state_out("ref_v_commit", v, v_state)?;
        let a = blk.attention_with_state("sdpa_ref", q, k_out, v_out, params, &[k_state, v_state], &[])?;
        (a, Some((k_out, v_out)))
    } else if let Some((k_ref, v_ref)) = ref_prefix {
        let k_state = blk.declare_state(format!("ref_k.{layer_idx}"), StateKind::PrefixReuse, blk.desc(k_ref)?);
        let v_state = blk.declare_state(format!("ref_v.{layer_idx}"), StateKind::PrefixReuse, blk.desc(v_ref)?);
        let _ = (blk.state_in(k_state)?, blk.state_in(v_state)?);
        let k_full = blk.concat(&[k_ref, k], 1)?;
        let v_full = blk.concat(&[v_ref, v], 1)?;
        let a = blk.attention_with_state("sdpa_prefixed", q, k_full, v_full, params, &[k_state, v_state], &[])?;
        (a, None)
    } else {
        let a = blk.attention(q, k, v, params)?;
        (a, None)
    };

    let o = p.linear("o", blk.reshape(attended, [seq, d])?, d)?;
    let h_mid = gated_residual_f32(blk, hidden, o, gate_a)?;

    let norm_f = rms_norm_adaln_f32(blk, "norm2", h_mid, shift_f, scale_f, ones_1_d_f32, cfg.eps)?;
    let up_gate = p.linear("ffn_up_gate", norm_f, 2 * ff)?;
    // MOSS-Image layout is strictly `[up | gate]` (`up` FIRST, `gate` SECOND).
    let up = blk.slice(up_gate, 1, 0, ff)?;
    let gate = blk.slice(up_gate, 1, ff, ff)?;
    let act = situ_f32(blk, up, gate, one_f32)?;
    let ffn_out = p.linear("ffn_down", act, d)?;
    let h_out = gated_residual_f32(blk, h_mid, ffn_out, gate_f)?;

    Ok((h_out, extracted))
}

/// Precompute per-layer reference image K/V cache at `t = 0.0` across all `cfg.num_layers` blocks,
/// returning `2 * num_layers` outputs `[k_0, v_0, ..., k_{L-1}, v_{L-1}]`.
pub fn moss_ref_kv_forward<'p>(
    net: &Net<'p>,
    cfg: &MossImageConfig,
    ref_latents: Value<'p>,
    t0_sin: Value<'p>,
    cos_ref: Value<'p>,
    sin_ref: Value<'p>,
    one_f32: Value<'p>,
) -> AuthorResult<Vec<Value<'p>>> {
    let d = cfg.dim;
    let te = net.sub("time_embedding");
    let h0 = te.linear_bias("0", t0_sin, d)?;
    let time = te.linear_bias("2", te.silu(h0)?, d)?;
    let mod_block = net.linear_bias("shared_block_modulation", time, 6 * d)?;
    let ones_1_d = repeat_axis(net, one_f32, 1, d)?;

    let mut hidden = net.linear_bias("video_embedder", ref_latents, d)?;
    let mut kv_outs = Vec::with_capacity(cfg.num_layers * 2);
    for idx in 0..cfg.num_layers {
        let (h_next, kv) = net.block(idx, "layers", |blk| {
            moss_dit_block(
                blk,
                cfg,
                idx,
                hidden,
                mod_block,
                cos_ref,
                sin_ref,
                one_f32,
                ones_1_d,
                None,
                true,
            )
        })?;
        hidden = h_next;
        let (k_out, v_out) = kv.expect("extract_kv returns (k, v)");
        kv_outs.push(k_out);
        kv_outs.push(v_out);
    }
    Ok(kv_outs)
}

/// Single-recording MOSS-Image DiT velocity forward predicting `[img_tokens, latent_channels]`.
/// When `spec.is_uncond` is `true`, skips every block in `cfg.uncond_skip_layers` (default `{22}`).
#[allow(clippy::too_many_arguments)]
pub fn moss_dit_forward<'p>(
    net: &Net<'p>,
    cfg: &MossImageConfig,
    spec: &MossStepSpec,
    latent: Value<'p>,
    text_hidden: Value<'p>,
    t_sin: Value<'p>,
    cos_joint: Value<'p>,
    sin_joint: Value<'p>,
    one_f32: Value<'p>,
    ref_kv_pairs: &[(Value<'p>, Value<'p>)],
) -> AuthorResult<Value<'p>> {
    let d = cfg.dim;
    let img_tokens = spec.img_tokens;

    let te = net.sub("time_embedding");
    let h0 = te.linear_bias("0", t_sin, d)?;
    let time = te.linear_bias("2", te.silu(h0)?, d)?;
    let mod_block = net.linear_bias("shared_block_modulation", time, 6 * d)?;
    let mod_head = net.linear_bias("video_head_modulation", time, 2 * d)?;
    let ones_1_d = repeat_axis(net, one_f32, 1, d)?;

    let img_h = net.linear_bias("video_embedder", latent, d)?;
    let mut joint = net.concat(&[img_h, text_hidden], 0)?;

    let mut kv_cursor = 0usize;
    for idx in 0..cfg.num_layers {
        if spec.is_uncond && cfg.is_uncond_skip_layer(idx) {
            continue;
        }
        let ref_pair = if spec.ref_tokens > 0 {
            let pair = ref_kv_pairs.get(kv_cursor).copied().ok_or_else(|| {
                AuthorError::InvalidOp {
                    op: "moss_dit_forward".to_owned(),
                    detail: format!("missing ref_kv pair at active layer cursor {kv_cursor}"),
                }
            })?;
            kv_cursor += 1;
            Some(pair)
        } else {
            None
        };
        let (h_next, _) = net.block(idx, "layers", |blk| {
            moss_dit_block(
                blk,
                cfg,
                idx,
                joint,
                mod_block,
                cos_joint,
                sin_joint,
                one_f32,
                ones_1_d,
                ref_pair,
                false,
            )
        })?;
        joint = h_next;
    }

    let img_slice = net.slice(joint, 0, 0, img_tokens)?;
    let head_shift = net.slice(mod_head, 1, 0, d)?;
    let head_scale = net.slice(mod_head, 1, d, d)?;
    let normed = rms_norm_adaln_f32(
        net,
        "final_norm_video",
        img_slice,
        head_shift,
        head_scale,
        ones_1_d,
        cfg.eps,
    )?;
    net.linear("final_linear_video", normed, cfg.latent_channels)
}

// ============================================================================
// Graph Recording, Single-Source Manifest Derivation & Synthetic Weights
// ============================================================================

/// Record [`moss_text_projection_forward`] into an immutable [`OpGraph`].
/// Input order: `[context, cos_txt, sin_txt, one_f32]`.
pub fn record_moss_text_projection_graph(
    cfg: &MossImageConfig,
    txt_tokens: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let half_hd = cfg.head_dim / 2;
    let descs = [
        ("context", TensorDesc::contiguous(vec![txt_tokens, cfg.text_dim], dtype)),
        ("cos_txt", TensorDesc::contiguous(vec![txt_tokens, half_hd], DType::F32)),
        ("sin_txt", TensorDesc::contiguous(vec![txt_tokens, half_hd], DType::F32)),
        ("one_f32", TensorDesc::contiguous(vec![1, 1], DType::F32)),
    ];
    Net::record(&descs, resolver, |net, ins| {
        moss_text_projection_forward(net, cfg, ins[0], ins[1], ins[2], ins[3])
    })
}

/// Record [`moss_ref_kv_forward`] into an immutable multi-output [`OpGraph`].
/// Input order: `[ref_latents, t0_sin, cos_ref, sin_ref, one_f32]`.
/// Output order: `[k_0, v_0, ..., k_{L-1}, v_{L-1}]`.
pub fn record_moss_ref_kv_graph(
    cfg: &MossImageConfig,
    ref_tokens: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let half_hd = cfg.head_dim / 2;
    let descs = [
        ("ref_latents", TensorDesc::contiguous(vec![ref_tokens, cfg.latent_channels], dtype)),
        ("t0_sin", TensorDesc::contiguous(vec![1, cfg.freq_dim], dtype)),
        ("cos_ref", TensorDesc::contiguous(vec![ref_tokens, half_hd], DType::F32)),
        ("sin_ref", TensorDesc::contiguous(vec![ref_tokens, half_hd], DType::F32)),
        ("one_f32", TensorDesc::contiguous(vec![1, 1], DType::F32)),
    ];
    Net::record_multi(&descs, resolver, |net, ins| {
        moss_ref_kv_forward(net, cfg, ins[0], ins[1], ins[2], ins[3], ins[4])
    })
}

/// Record [`moss_dit_forward`] into an immutable [`OpGraph`].
/// Input order: `[latent, text_hidden, t_sin, cos_joint, sin_joint, one_f32, (k_ref_i, v_ref_i)...]`.
/// Only non-skipped layers declare `(k_ref_i, v_ref_i)` inputs when `spec.ref_tokens > 0`.
pub fn record_moss_step_graph(
    cfg: &MossImageConfig,
    spec: &MossStepSpec,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let seq = spec.joint_seq_len();
    let half_hd = cfg.head_dim / 2;
    let mut descs = vec![
        ("latent".to_owned(), TensorDesc::contiguous(vec![spec.img_tokens, cfg.latent_channels], dtype)),
        ("text_hidden".to_owned(), TensorDesc::contiguous(vec![spec.txt_tokens, cfg.dim], dtype)),
        ("t_sin".to_owned(), TensorDesc::contiguous(vec![1, cfg.freq_dim], dtype)),
        ("cos_joint".to_owned(), TensorDesc::contiguous(vec![seq, half_hd], DType::F32)),
        ("sin_joint".to_owned(), TensorDesc::contiguous(vec![seq, half_hd], DType::F32)),
        ("one_f32".to_owned(), TensorDesc::contiguous(vec![1, 1], DType::F32)),
    ];
    if spec.ref_tokens > 0 {
        let kv_desc = TensorDesc::contiguous(vec![1, spec.ref_tokens, cfg.num_heads, cfg.head_dim], dtype);
        for idx in 0..cfg.num_layers {
            if spec.is_uncond && cfg.is_uncond_skip_layer(idx) {
                continue;
            }
            descs.push((format!("ref_k_{idx}"), kv_desc.clone()));
            descs.push((format!("ref_v_{idx}"), kv_desc.clone()));
        }
    }
    let desc_refs: Vec<(&str, TensorDesc)> = descs.iter().map(|(n, d)| (n.as_str(), d.clone())).collect();
    Net::record(&desc_refs, resolver, |net, ins| {
        let mut ref_pairs = Vec::new();
        if spec.ref_tokens > 0 {
            for &[k_ref, v_ref] in ins[6..].as_chunks::<2>().0 {
                ref_pairs.push((k_ref, v_ref));
            }
        }
        moss_dit_forward(net, cfg, spec, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], &ref_pairs)
    })
}

struct ManifestProbeResolver;

impl WeightResolver for ManifestProbeResolver {
    fn resolve(&self, _slot: &str, _key: &str) -> AuthorResult<WeightMeta> {
        Ok(WeightMeta::new(2, WeightEncoding::Bf16))
    }

    fn contains(&self, _slot: &str, _key: &str) -> bool {
        true
    }
}

fn collect_graph_weight_shapes(
    graph: &OpGraph,
    keys: &mut Vec<String>,
    shapes: &mut BTreeMap<String, Vec<u64>>,
    seen: &mut BTreeSet<String>,
) {
    let mut record = |key: &str, shape: Vec<u64>| {
        if seen.insert(key.to_owned()) {
            keys.push(key.to_owned());
            shapes.insert(key.to_owned(), shape);
        }
    };
    for node in &graph.nodes {
        match &node.op {
            OpKind::Linear {
                in_features,
                out_features,
                weight,
                bias,
            } => {
                record(&weight.key, vec![*out_features as u64, *in_features as u64]);
                if let Some(b) = bias {
                    record(&b.key, vec![*out_features as u64]);
                }
            }
            OpKind::RmsNorm { weight: Some(w), .. } => {
                if let Some(in_id) = node.inputs.first()
                    && let Some(desc) = graph.value_desc(*in_id)
                    && let Some(&dim) = desc.shape.last()
                {
                    record(&w.key, vec![dim as u64]);
                }
            }
            OpKind::QkNormRope {
                head_dim,
                q_weight,
                k_weight,
                ..
            } => {
                record(&q_weight.key, vec![*head_dim as u64]);
                record(&k_weight.key, vec![*head_dim as u64]);
            }
            _ => {}
        }
    }
}

/// Derive `(ExpectedTensor, BlockGroupSpec)` directly from `strassen::author::Net` recordings of
/// [`moss_text_projection_forward`] and [`moss_dit_forward`] (exact 463/463 `moss.json` bijection:
/// 43 pinned including `rope.bands` + 42 streamed blocks × 10 = 420).
pub fn derive_manifest_from_author_forward(
    cfg: &MossImageConfig,
) -> strassen::Result<(Vec<ExpectedTensor>, Vec<BlockGroupSpec>)> {
    cfg.validate()?;
    let text_graph = record_moss_text_projection_graph(cfg, 1, DType::Bf16, &ManifestProbeResolver)
        .map_err(|e| strassen::Error::Config(e.to_string()))?;
    let step_graph = record_moss_step_graph(
        cfg,
        &MossStepSpec::new(1, 1, 0, false),
        DType::Bf16,
        &ManifestProbeResolver,
    )
    .map_err(|e| strassen::Error::Config(e.to_string()))?;

    let (mut keys, mut shapes, mut seen) = (Vec::new(), BTreeMap::new(), BTreeSet::new());
    // Checkpoint buffer `rope.bands` (`[head_dim / 8]`, F32/BF16 frequency bands stored alongside transformer weights).
    if seen.insert("rope.bands".to_owned()) {
        keys.push("rope.bands".to_owned());
        shapes.insert("rope.bands".to_owned(), vec![cfg.num_rope_bands() as u64]);
    }
    collect_graph_weight_shapes(&text_graph, &mut keys, &mut shapes, &mut seen);
    collect_graph_weight_shapes(&step_graph, &mut keys, &mut shapes, &mut seen);

    let expected_tensors: Vec<ExpectedTensor> = keys
        .iter()
        .map(|key| ExpectedTensor {
            shape: shapes[key].clone(),
            quantizable: moss_tensor_lane(QuantLane::Int8ConvRot, key) != QuantLane::Bf16,
            optional: false,
            key: key.clone(),
        })
        .collect();

    let mut pinned_keys = Vec::new();
    let mut pinned_seen = BTreeSet::new();
    pinned_seen.insert("rope.bands".to_owned());
    pinned_keys.push("rope.bands".to_owned());
    for w in text_graph
        .pinned_weights
        .iter()
        .chain(step_graph.pinned_weights.iter())
    {
        if pinned_seen.insert(w.key.clone()) {
            pinned_keys.push(w.key.clone());
        }
    }

    let mut block_groups = Vec::with_capacity(1 + step_graph.blocks.len());
    block_groups.push(BlockGroupSpec {
        name: "pinned_shared".to_owned(),
        kind: BlockGroupKind::PinnedShared,
        tensor_keys: pinned_keys,
        stage_only: false,
    });
    for blk in &step_graph.blocks {
        block_groups.push(BlockGroupSpec {
            name: blk.name.strip_prefix("model:").unwrap_or(&blk.name).to_owned(),
            kind: BlockGroupKind::StreamedBlock,
            tensor_keys: blk.weights.iter().map(|w| w.key.clone()).collect(),
            stage_only: false,
        });
    }
    Ok((expected_tensors, block_groups))
}

/// Derive a full [`WeightManifest`] directly from [`derive_manifest_from_author_forward`].
pub fn derive_weight_manifest_from_author_forward(
    cfg: &MossImageConfig,
) -> strassen::Result<WeightManifest> {
    let (tensors, groups) = derive_manifest_from_author_forward(cfg)?;
    let mut group_by_key = BTreeMap::new();
    for g in &groups {
        for k in &g.tensor_keys {
            group_by_key.insert(k.clone(), g.name.clone());
        }
    }
    let mut shape_bytes = BTreeMap::new();
    let mut weights = Vec::with_capacity(tensors.len());
    for t in &tensors {
        let dims: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        let numel: u64 = t.shape.iter().copied().product();
        let logical_bytes = numel.saturating_mul(2);
        shape_bytes.insert(t.key.clone(), logical_bytes);
        let lora_target = t
            .key
            .strip_suffix(".weight")
            .filter(|_| t.shape.len() == 2)
            .map(str::to_owned);
        weights.push(ExpectedWeight {
            key: t.key.clone(),
            shape: DimVec::from_slice(&dims)?,
            dtype: DType::Bf16,
            quantizable: t.quantizable,
            optional: t.optional,
            group: group_by_key
                .get(&t.key)
                .cloned()
                .unwrap_or_else(|| "pinned_shared".to_owned()),
            sub_phase: None,
            logical_bytes,
            lora_target,
            lane: QuantLane::Bf16,
        });
    }
    let group_manifests = groups
        .into_iter()
        .map(|g| {
            let logical_bytes: u64 = g
                .tensor_keys
                .iter()
                .filter_map(|k| shape_bytes.get(k))
                .copied()
                .sum();
            BlockGroupManifest {
                name: g.name,
                kind: g.kind,
                weights: g.tensor_keys,
                sub_phases: Vec::new(),
                logical_bytes,
                aligned_bytes: logical_bytes,
                stage_only: g.stage_only,
            }
        })
        .collect();
    Ok(WeightManifest {
        weights,
        groups: group_manifests,
    })
}

/// Deterministic synthetic weight values for one declared MOSS-Image tensor key.
pub(crate) fn synthetic_tensor_values(key: &str, t_idx: usize, numel: usize, seed: u64) -> Vec<f32> {
    let is_norm = key.ends_with(".norm1.weight")
        || key.ends_with(".norm2.weight")
        || key.ends_with(".q_norm.weight")
        || key.ends_with(".k_norm.weight")
        || key == "final_norm_video.weight";
    let is_bias = key.ends_with(".bias");
    (0..numel)
        .map(|i| {
            if is_norm {
                1.0 + (((seed as usize + t_idx * 17 + i * 7) % 19) as f32 - 9.0) * 0.01
            } else if is_bias {
                (((seed as usize + t_idx * 13 + i * 5) % 17) as f32 - 8.0) * 0.002
            } else {
                let h = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add((t_idx as u64 + 1).wrapping_mul(1442695040888963407))
                    .wrapping_add((i as u64).wrapping_mul(2654435761));
                (((h >> 16) % 199) as f32 - 99.0) * 0.0025
            }
        })
        .collect()
}

/// Populate deterministic synthetic weights for MOSS-Image into `resolver` + `backend`.
pub fn populate_synthetic_moss_weights(
    cfg: &MossImageConfig,
    seed: u64,
    dtype: DType,
    backend: &mut CudaExecBackend,
) -> strassen::Result<MemoryWeightResolver> {
    let (tensors, _) = derive_manifest_from_author_forward(cfg)?;
    let encoding = match dtype {
        DType::F32 => WeightEncoding::F32,
        DType::Fp16 => WeightEncoding::F16,
        DType::Bf16 => WeightEncoding::Bf16,
        other => {
            return Err(strassen::Error::Config(format!(
                "unsupported MOSS synthetic dtype {other}"
            )));
        }
    };
    let mut resolver = MemoryWeightResolver::new();
    for (t_idx, exp) in tensors.iter().enumerate() {
        let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
        let vals = synthetic_tensor_values(&exp.key, t_idx, shape.iter().product(), seed);
        resolver
            .insert_shaped("model", &exp.key, shape, encoding)
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let bytes =
            encode_f32_slice(&vals, dtype).map_err(|e| strassen::Error::Config(e.to_string()))?;
        backend.insert_weight_bytes("model", &exp.key, bytes);
    }
    Ok(resolver)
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
}
