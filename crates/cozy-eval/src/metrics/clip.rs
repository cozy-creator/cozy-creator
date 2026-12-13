//! Native zero-Python Rust **Strassen CLIP-I & CLIP-T** semantic similarity scorer.
//!
//! Runs OpenAI CLIP (`ViT-B/32`, `ViT-B/16`, `ViT-L/14`, `ViT-L/14@336`) and LAION OpenCLIP
//! (`ViT-H/14`, `ViT-bigG/14`) vision and text encoders directly on `strassen::v1` (CPU & CUDA,
//! `#![forbid(unsafe_code)]`, zero Python / PyTorch / ONNX):
//!
//! - **CLIP-I** ([`NativeClipScorer::clip_image_similarity`]): L2-normalized cosine similarity
//!   between CLIP vision projected embeddings (`visual_projection(post_layernorm(CLS))`, falling
//!   back to `post_layernorm(CLS)` when `visual_projection` is absent) of a reference image and a
//!   generated output image.
//! - **CLIP-T** ([`NativeClipScorer::clip_text_similarity`]): L2-normalized cosine similarity
//!   between L2-normalized CLIP text projected embeddings (`text_projection(EOS)`) and CLIP vision
//!   projected embeddings (`visual_projection(post_layernorm(CLS))`).
//! - Implements [`SubjectSimilarityScorer`] (CLIP-I) and [`ImageTextScorer`] (CLIP-T) so it plugs
//!   straight into the evaluation pipeline.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use strassen::ctx::StepCtx;
use strassen::nn::{
    self, AttnSpec, Attention, Conv2d, Conv2dConfig, LayerNorm, Linear, UlyssesMode,
};
use strassen::scheduler::f32_to_bf16_bits;
use strassen::tokenizer::Tokenizer;
use strassen::v1::engine::Engine;
use strassen::v1::tensor::{DType, DimVec, Layout, Tensor};
use strassen::v1::weights::{PinnedModule, WeightLoader, WeightTensor};
use strassen_media::RgbImage;

use crate::metrics::face_id::{TensorMap, parse_safetensors_file_with_limit};
use crate::metrics::similarity::{ImageTextScorer, SubjectSimilarityScorer};
use crate::{EvalError, Result};

/// Exact CLIP / OpenCLIP RGB channel mean (`CLIPImageProcessor` default).
pub const CLIP_IMAGE_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];

/// Exact CLIP / OpenCLIP RGB channel standard deviation (`CLIPImageProcessor` default).
#[allow(clippy::excessive_precision)]
pub const CLIP_IMAGE_STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];

/// Standard CLIP `<|startoftext|>` token ID (`49406`).
pub const CLIP_BOS_TOKEN_ID: u32 = 49406;

/// Standard CLIP `<|endoftext|>` token ID (`49407`).
pub const CLIP_EOS_TOKEN_ID: u32 = 49407;

/// Standard CLIP text sequence length (`77` tokens including BOS & EOS).
pub const CLIP_MAX_SEQUENCE_LENGTH: usize = 77;

/// Standard CLIP LayerNorm epsilon (`1e-5`).
pub const CLIP_LAYER_NORM_EPS: f32 = 1e-5;

/// Hardened upper bound for CLIP `.safetensors` files (4 GiB covers full F32 CLIP-ViT-H/bigG
/// checkpoints while rejecting runaway allocations).
pub const MAX_CLIP_SAFETENSORS_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Default exponential logit scale (`exp(logit_scale)`) used by official `yuvalkirstain/PickScore_v1`
/// (CLIP-ViT-H/14 trained with CLIP's clamped `max=100.0` temperature scale).
pub const DEFAULT_PICKSCORE_LOGIT_SCALE: f64 = 100.0;

/// Default Strassen scratch buffer size per forward step (128 MiB).
const DEFAULT_CLIP_SCRATCH_BYTES: usize = 128 * 1024 * 1024;

// ============================================================================
// Pure-Rust L2 Normalization & Cosine Similarity Math
// ============================================================================

/// L2-normalize a non-empty finite float vector (`v / ||v||_2`).
///
/// Refuses empty vectors, non-finite elements, and near-zero norms (`< 1e-12`).
pub fn l2_normalize_f64(vec: &[f64]) -> Result<Vec<f64>> {
    if vec.is_empty() {
        return Err(EvalError::Metric(
            "cannot L2-normalize an empty CLIP embedding vector".into(),
        ));
    }
    let mut norm_sq = 0.0_f64;
    for &x in vec {
        if !x.is_finite() {
            return Err(EvalError::Metric(
                "CLIP embedding contains non-finite value".into(),
            ));
        }
        norm_sq += x * x;
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm < 1e-12 {
        return Err(EvalError::Metric(
            "CLIP embedding has near-zero L2 norm".into(),
        ));
    }
    Ok(vec.iter().map(|&x| x / norm).collect())
}

/// Compute L2-normalized cosine similarity in `[-1.0, 1.0]` between two equal-length CLIP
/// embedding vectors (rounded cleanly to 4 decimal places).
pub fn clip_cosine_similarity(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.is_empty() || b.is_empty() {
        return Err(EvalError::Metric(
            "CLIP cosine similarity requires non-empty embeddings".into(),
        ));
    }
    if a.len() != b.len() {
        return Err(EvalError::Metric(format!(
            "CLIP embedding dimension mismatch: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    let na = l2_normalize_f64(a)?;
    let nb = l2_normalize_f64(b)?;
    let dot: f64 = na.iter().zip(nb.iter()).map(|(&x, &y)| x * y).sum();
    if !dot.is_finite() {
        return Err(EvalError::Metric(
            "CLIP cosine similarity produced non-finite value".into(),
        ));
    }
    let clamped = dot.clamp(-1.0, 1.0);
    Ok((clamped * 10_000.0).round() / 10_000.0)
}

/// Compute official `PickScore_v1` scalar (`logit_scale_exp * cosine_similarity`), matching
/// `yuvalkirstain/PickScore_v1` (`model.logit_scale.exp() * (text_emb @ image_emb.T)`).
pub fn compute_pick_score(cosine_similarity: f64, logit_scale_exp: f64) -> Result<f64> {
    if !cosine_similarity.is_finite() {
        return Err(EvalError::Metric(
            "PickScore cosine similarity must be finite".into(),
        ));
    }
    if !logit_scale_exp.is_finite() || logit_scale_exp <= 0.0 {
        return Err(EvalError::Metric(format!(
            "PickScore logit_scale must be finite and positive, got {logit_scale_exp}"
        )));
    }
    let raw = logit_scale_exp * cosine_similarity.clamp(-1.0, 1.0);
    if !raw.is_finite() {
        return Err(EvalError::Metric("PickScore produced non-finite value".into()));
    }
    Ok((raw * 10_000.0).round() / 10_000.0)
}

// ============================================================================
// CLIP Activations (QuickGELU vs Exact GELU(erf))
// ============================================================================

/// MLP hidden activation used by a CLIP vision or text tower.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipActivation {
    /// OpenAI CLIP activation: `x * sigmoid(1.702 * x)`.
    QuickGelu,
    /// OpenCLIP activation: exact `0.5 * x * (1 + erf(x / sqrt(2)))`.
    GeluErf,
}

#[inline]
fn erf_f64(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[inline]
fn quick_gelu_f32(x: f32) -> f32 {
    let xf = f64::from(x);
    let z = 1.702 * xf;
    let sig = if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    };
    (xf * sig) as f32
}

#[inline]
fn gelu_erf_f32(x: f32) -> f32 {
    let xf = f64::from(x);
    (0.5 * xf * (1.0 + erf_f64(xf * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

fn f32_slice_to_host_tensor(
    values: &[f32],
    shape: DimVec,
    dtype: DType,
) -> strassen::Result<Tensor> {
    match dtype {
        DType::Bf16 => {
            let mut bytes = Vec::with_capacity(values.len() * 2);
            for &v in values {
                bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            Tensor::from_host_bf16(&bytes, shape)
        }
        DType::F32 => Tensor::from_host_f32(values, shape),
        other => Err(strassen::Error::Unsupported(format!(
            "CLIP tensor conversion expects F32 or BF16, got {other}"
        ))),
    }
}

fn apply_clip_activation(
    ctx: &StepCtx,
    x: &Tensor,
    activation: ClipActivation,
) -> strassen::Result<Tensor> {
    x.validate_live()?;
    if ctx.engine().is_cuda() && x.dtype() == DType::Bf16 {
        return match activation {
            ClipActivation::GeluErf => nn::gelu_tanh(ctx, x),
            ClipActivation::QuickGelu => {
                let mut gate = ctx.alloc_like(x)?;
                nn::copy_into(ctx, x, &mut gate)?;
                nn::scale_in_place(ctx, &mut gate, 1.702)?;
                nn::sigmoid_mul(ctx, x, &gate)
            }
        };
    }
    let x_c = x.contiguous(ctx)?;
    let dtype = x_c.dtype();
    let shape = x_c.dim_vec();
    ctx.scoped_out(shape, dtype, |s, out| {
        let vals = s.to_host_f32(&x_c)?;
        let activated: Vec<f32> = match activation {
            ClipActivation::QuickGelu => vals.into_iter().map(quick_gelu_f32).collect(),
            ClipActivation::GeluErf => vals.into_iter().map(gelu_erf_f32).collect(),
        };
        let host = f32_slice_to_host_tensor(&activated, shape, dtype)?;
        nn::copy_into(s, &host, out)
    })
}

/// Convert IEEE 754 binary16 bits to `f32` in pure safe Rust.
#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let biased = ((e + 127) as u32) << 23;
            sign | biased | (m << 13)
        }
    } else if exp == 0x1F {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// Convert F32 and FP16 weight tensors in `map` to little-endian BF16 so HuggingFace F32/FP16
/// and native BF16 CLIP `.safetensors` checkpoints all match Strassen's `WeightLoader` BF16 layout.
fn convert_float_tensors_to_bf16(map: &mut TensorMap) {
    for (bytes, _shape, dtype) in map.values_mut() {
        match *dtype {
            DType::F32 => {
                let mut bf16_bytes = Vec::with_capacity(bytes.len() / 2);
                for &chunk in bytes.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(chunk);
                    bf16_bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
                *bytes = bf16_bytes;
                *dtype = DType::Bf16;
            }
            DType::Fp16 => {
                let mut bf16_bytes = Vec::with_capacity(bytes.len());
                for &chunk in bytes.as_chunks::<2>().0 {
                    let v = f16_bits_to_f32(u16::from_le_bytes(chunk));
                    bf16_bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
                *bytes = bf16_bytes;
                *dtype = DType::Bf16;
            }
            _ => {}
        }
    }
}

// ============================================================================
// Pure-Rust CLIP Image Preprocessor
// ============================================================================

/// Compute HuggingFace `CLIPImageProcessor` (`size={"shortest_edge": image_size}`) resize target
/// `(new_height, new_width)` preserving aspect ratio.
#[inline]
pub fn clip_shortest_edge_resize_hw(
    src_width: usize,
    src_height: usize,
    image_size: usize,
) -> Result<(usize, usize)> {
    if src_width == 0 || src_height == 0 || image_size == 0 {
        return Err(EvalError::Config(
            "CLIP image preprocessor requires non-zero source and target dimensions".into(),
        ));
    }
    let (short, long) = if src_width <= src_height {
        (src_width, src_height)
    } else {
        (src_height, src_width)
    };
    let new_long = (((image_size as f64) * (long as f64) / (short as f64)) as usize).max(image_size);
    let (new_h, new_w) = if src_width <= src_height {
        (new_long, image_size)
    } else {
        (image_size, new_long)
    };
    Ok((new_h, new_w))
}

/// Preprocess one interleaved 8-bit RGB image into a CLIP-normalized planar NCHW `f32` buffer of
/// shape `[1, 3, image_size, image_size]`:
/// 1. Rescale `u8` pixels to `[0.0, 1.0]`.
/// 2. Bicubic resize shortest edge to `image_size` preserving aspect ratio.
/// 3. Center crop to `image_size x image_size`.
/// 4. Normalize each RGB channel by [`CLIP_IMAGE_MEAN`] and [`CLIP_IMAGE_STD`].
pub fn preprocess_clip_image_rgb_u8(
    rgb: &[u8],
    src_width: usize,
    src_height: usize,
    image_size: usize,
) -> Result<Vec<f32>> {
    let (new_h, new_w) = clip_shortest_edge_resize_hw(src_width, src_height, image_size)?;
    let expected = src_width
        .checked_mul(src_height)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| EvalError::Config("CLIP input image dimensions overflow".into()))?;
    if rgb.len() != expected {
        return Err(EvalError::Config(format!(
            "CLIP RGB buffer length {} != expected {} ({src_width}x{src_height}x3)",
            rgb.len(),
            expected
        )));
    }
    let plane = image_size
        .checked_mul(image_size)
        .ok_or_else(|| EvalError::Config("CLIP target image_size overflow".into()))?;
    let out_len = plane
        .checked_mul(3)
        .ok_or_else(|| EvalError::Config("CLIP output buffer size overflow".into()))?;

    let src_f32: Vec<f32> = rgb.iter().map(|&b| f32::from(b) / 255.0).collect();
    let resized = strassen_media::resize::resize_bicubic_interleaved_f32(
        &src_f32, src_width, src_height, new_w, new_h, 3,
    )?;

    let top = (new_h - image_size) / 2;
    let left = (new_w - image_size) / 2;
    let mut chw = vec![0.0_f32; out_len];
    for y in 0..image_size {
        for x in 0..image_size {
            let src_idx = ((top + y) * new_w + (left + x)) * 3;
            let dst_idx = y * image_size + x;
            chw[dst_idx] = (resized[src_idx] - CLIP_IMAGE_MEAN[0]) / CLIP_IMAGE_STD[0];
            chw[plane + dst_idx] = (resized[src_idx + 1] - CLIP_IMAGE_MEAN[1]) / CLIP_IMAGE_STD[1];
            chw[2 * plane + dst_idx] =
                (resized[src_idx + 2] - CLIP_IMAGE_MEAN[2]) / CLIP_IMAGE_STD[2];
        }
    }
    Ok(chw)
}

// ============================================================================
// CLIP Vision & Text Configurations
// ============================================================================

/// Structural hyperparameters of a CLIP Vision Transformer (`CLIPVisionModel[WithProjection]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipVisionConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub num_channels: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub layer_norm_eps: f32,
    pub activation: ClipActivation,
    pub with_projection: bool,
    pub projection_dim: usize,
}

impl ClipVisionConfig {
    /// OpenAI CLIP ViT-B/32 (`image_size=224`, `patch_size=32`, `hidden=768`, `12` layers, `QuickGELU`).
    pub fn openai_vit_b_32() -> Self {
        Self {
            image_size: 224,
            patch_size: 32,
            num_channels: 3,
            hidden_size: 768,
            intermediate_size: 3072,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            activation: ClipActivation::QuickGelu,
            with_projection: true,
            projection_dim: 512,
        }
    }

    /// OpenAI CLIP ViT-L/14 (`image_size=224`, `patch_size=14`, `hidden=1024`, `24` layers, `QuickGELU`).
    pub fn openai_vit_l_14() -> Self {
        Self {
            image_size: 224,
            patch_size: 14,
            num_channels: 3,
            hidden_size: 1024,
            intermediate_size: 4096,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            activation: ClipActivation::QuickGelu,
            with_projection: true,
            projection_dim: 768,
        }
    }

    /// LAION OpenCLIP ViT-H/14 (`image_size=224`, `patch_size=14`, `hidden=1280`, `32` layers, `GELU(erf)`).
    pub fn openclip_vit_h_14() -> Self {
        Self {
            image_size: 224,
            patch_size: 14,
            num_channels: 3,
            hidden_size: 1280,
            intermediate_size: 5120,
            num_hidden_layers: 32,
            num_attention_heads: 16,
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            activation: ClipActivation::GeluErf,
            with_projection: true,
            projection_dim: 1024,
        }
    }

    /// Tiny deterministic CLIP vision config for fast CPU unit tests (`16x16`, patch `8`, `hidden=16`, `2` layers).
    pub fn tiny_test() -> Self {
        Self {
            image_size: 16,
            patch_size: 8,
            num_channels: 3,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            activation: ClipActivation::QuickGelu,
            with_projection: true,
            projection_dim: 12,
        }
    }

    /// Validate structural invariants (non-zero sizes, exact patch & head divisibility).
    pub fn validate(&self) -> Result<()> {
        if self.image_size == 0
            || self.patch_size == 0
            || !self.image_size.is_multiple_of(self.patch_size)
            || self.num_channels == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_attention_heads)
        {
            return Err(EvalError::Config(format!(
                "invalid ClipVisionConfig: image_size={}, patch_size={}, channels={}, hidden={}, inter={}, layers={}, heads={}",
                self.image_size,
                self.patch_size,
                self.num_channels,
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.num_attention_heads,
            )));
        }
        if self.with_projection && self.projection_dim == 0 {
            return Err(EvalError::Config(
                "ClipVisionConfig with_projection=true requires projection_dim > 0".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn grid_size(&self) -> usize {
        self.image_size / self.patch_size
    }

    #[inline]
    pub fn num_patches(&self) -> usize {
        let g = self.grid_size();
        g * g
    }

    #[inline]
    pub fn num_tokens(&self) -> usize {
        self.num_patches() + 1
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Infer [`ClipVisionConfig`] from a normalized safetensors tensor map (keys prefixed with
    /// `vision_model.` and optional `visual_projection.weight`) plus optional HuggingFace `config.json`.
    ///
    /// Tensor shapes observed in the `.safetensors` file are authoritative and are never
    /// overwritten by `config.json`; `config.json` only supplies non-shape hyperparameters
    /// (`num_attention_heads`, `layer_norm_eps`, `hidden_act`) or fallback dimensions not present
    /// in the tensor header.
    pub fn infer_from_tensors(map: &TensorMap, config_json: Option<&Value>) -> Result<Self> {
        let mut cfg = Self::openai_vit_l_14();
        cfg.with_projection = false;
        let mut max_layer: Option<usize> = None;
        let mut pos_tokens: Option<usize> = None;
        let mut found_patch = false;
        let mut found_fc1 = false;
        let mut inferred_image_size = false;

        for (key, (_bytes, shape, _dtype)) in map {
            match (key.as_str(), shape.as_slice()) {
                ("vision_model.embeddings.patch_embedding.weight", &[h, ch, kh, _kw]) => {
                    cfg.hidden_size = h;
                    cfg.num_channels = ch;
                    cfg.patch_size = kh;
                    found_patch = true;
                }
                ("vision_model.embeddings.position_embedding.weight", &[n_pos, h]) => {
                    pos_tokens = Some(n_pos);
                    cfg.hidden_size = h;
                }
                ("vision_model.encoder.layers.0.mlp.fc1.weight", &[inter, h]) => {
                    cfg.intermediate_size = inter;
                    cfg.hidden_size = h;
                    found_fc1 = true;
                }
                ("visual_projection.weight", &[proj, _]) => {
                    cfg.projection_dim = proj;
                    cfg.with_projection = true;
                }
                _ => {}
            }
            if let Some(idx) = key
                .strip_prefix("vision_model.encoder.layers.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(s, _)| s.parse::<usize>().ok())
            {
                max_layer = Some(max_layer.map_or(idx, |m| m.max(idx)));
            }
        }

        if !found_patch {
            return Err(EvalError::Config(
                "CLIP vision safetensors missing `vision_model.embeddings.patch_embedding.weight`"
                    .into(),
            ));
        }

        if let Some(m) = max_layer {
            cfg.num_hidden_layers = m + 1;
        }
        if let Some(n_pos) = pos_tokens
            && n_pos > 1
        {
            let patches = n_pos - 1;
            let grid = (patches as f64).sqrt().round() as usize;
            if grid * grid == patches {
                cfg.image_size = grid * cfg.patch_size;
                inferred_image_size = true;
            }
        }
        if !cfg.with_projection {
            cfg.projection_dim = cfg.hidden_size;
        }

        // Standard CLIP head-count & activation heuristics before applying config.json overrides.
        cfg.num_attention_heads = infer_clip_vision_heads(cfg.hidden_size);
        cfg.activation = if cfg.hidden_size >= 1280 {
            ClipActivation::GeluErf
        } else {
            ClipActivation::QuickGelu
        };

        if let Some(root) = config_json {
            let vjson = root.get("vision_config").unwrap_or(root);
            let get_usize = |k: &str| vjson.get(k).and_then(Value::as_u64).map(|v| v as usize);
            // Non-shape hyperparameters from config.json
            if let Some(v) = get_usize("num_attention_heads") {
                cfg.num_attention_heads = v;
            }
            if let Some(v) = vjson.get("layer_norm_eps").and_then(Value::as_f64) {
                cfg.layer_norm_eps = v as f32;
            }
            if let Some(act) = vjson.get("hidden_act").and_then(Value::as_str) {
                cfg.activation = parse_clip_activation(act)?;
            }
            // Fallback dimensions ONLY when not already inferred from actual tensor shapes
            if !inferred_image_size
                && let Some(v) = get_usize("image_size")
            {
                cfg.image_size = v;
            }
            if !found_fc1
                && let Some(v) = get_usize("intermediate_size")
            {
                cfg.intermediate_size = v;
            }
            if max_layer.is_none()
                && let Some(v) = get_usize("num_hidden_layers")
            {
                cfg.num_hidden_layers = v;
            }
        }

        cfg.validate()?;
        Ok(cfg)
    }
}

/// Structural hyperparameters of a CLIP Text Transformer (`CLIPTextModel[WithProjection]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipTextConfig {
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub layer_norm_eps: f32,
    pub activation: ClipActivation,
    pub with_projection: bool,
    pub projection_dim: usize,
    pub eos_token_id: u32,
}

impl ClipTextConfig {
    /// OpenAI CLIP ViT-B/32 text tower (`hidden=512`, `12` layers, `projection_dim=512`, `QuickGELU`).
    pub fn openai_vit_b_32() -> Self {
        Self {
            vocab_size: 49408,
            max_position_embeddings: CLIP_MAX_SEQUENCE_LENGTH,
            hidden_size: 512,
            intermediate_size: 2048,
            num_hidden_layers: 12,
            num_attention_heads: 8,
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            activation: ClipActivation::QuickGelu,
            with_projection: true,
            projection_dim: 512,
            eos_token_id: CLIP_EOS_TOKEN_ID,
        }
    }

    /// OpenAI CLIP ViT-L/14 text tower (`hidden=768`, `12` layers, `projection_dim=768`, `QuickGELU`).
    pub fn openai_vit_l_14() -> Self {
        Self {
            vocab_size: 49408,
            max_position_embeddings: CLIP_MAX_SEQUENCE_LENGTH,
            hidden_size: 768,
            intermediate_size: 3072,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            activation: ClipActivation::QuickGelu,
            with_projection: true,
            projection_dim: 768,
            eos_token_id: CLIP_EOS_TOKEN_ID,
        }
    }

    /// LAION OpenCLIP ViT-H/14 text tower (`hidden=1024`, `24` layers, `projection_dim=1024`, `GELU(erf)`).
    pub fn openclip_vit_h_14() -> Self {
        Self {
            vocab_size: 49408,
            max_position_embeddings: CLIP_MAX_SEQUENCE_LENGTH,
            hidden_size: 1024,
            intermediate_size: 4096,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            activation: ClipActivation::GeluErf,
            with_projection: true,
            projection_dim: 1024,
            eos_token_id: CLIP_EOS_TOKEN_ID,
        }
    }

    /// Tiny deterministic CLIP text config for fast CPU unit tests (`vocab=64`, `max_pos=16`, `hidden=16`, `proj=12`).
    pub fn tiny_test() -> Self {
        Self {
            vocab_size: 64,
            max_position_embeddings: 16,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            activation: ClipActivation::QuickGelu,
            with_projection: true,
            projection_dim: 12,
            eos_token_id: 63,
        }
    }

    /// Validate structural invariants.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.max_position_embeddings == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_attention_heads)
        {
            return Err(EvalError::Config(format!(
                "invalid ClipTextConfig: vocab={}, max_pos={}, hidden={}, inter={}, layers={}, heads={}",
                self.vocab_size,
                self.max_position_embeddings,
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.num_attention_heads,
            )));
        }
        if self.with_projection && self.projection_dim == 0 {
            return Err(EvalError::Config(
                "ClipTextConfig with_projection=true requires projection_dim > 0".into(),
            ));
        }
        Ok(())
    }

    /// Infer [`ClipTextConfig`] from a normalized safetensors tensor map plus optional `config.json`.
    ///
    /// Tensor shapes observed in the `.safetensors` file are authoritative and are never
    /// overwritten by `config.json`; `config.json` only supplies non-shape hyperparameters
    /// (`num_attention_heads`, `layer_norm_eps`, `eos_token_id`, `hidden_act`) or fallback
    /// dimensions not present in the tensor header.
    pub fn infer_from_tensors(map: &TensorMap, config_json: Option<&Value>) -> Result<Self> {
        let mut cfg = Self::openai_vit_l_14();
        cfg.with_projection = false;
        let mut max_layer: Option<usize> = None;
        let mut found_tok = false;
        let mut found_pos = false;
        let mut found_fc1 = false;

        for (key, (_bytes, shape, _dtype)) in map {
            match (key.as_str(), shape.as_slice()) {
                ("text_model.embeddings.token_embedding.weight", &[v, h]) => {
                    cfg.vocab_size = v;
                    cfg.hidden_size = h;
                    found_tok = true;
                }
                ("text_model.embeddings.position_embedding.weight", &[p, h]) => {
                    cfg.max_position_embeddings = p;
                    cfg.hidden_size = h;
                    found_pos = true;
                }
                ("text_model.encoder.layers.0.mlp.fc1.weight", &[inter, h]) => {
                    cfg.intermediate_size = inter;
                    cfg.hidden_size = h;
                    found_fc1 = true;
                }
                ("text_projection.weight", &[proj, _]) => {
                    cfg.projection_dim = proj;
                    cfg.with_projection = true;
                }
                _ => {}
            }
            if let Some(idx) = key
                .strip_prefix("text_model.encoder.layers.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(s, _)| s.parse::<usize>().ok())
            {
                max_layer = Some(max_layer.map_or(idx, |m| m.max(idx)));
            }
        }

        if !found_tok {
            return Err(EvalError::Config(
                "CLIP text safetensors missing `text_model.embeddings.token_embedding.weight`"
                    .into(),
            ));
        }

        if let Some(m) = max_layer {
            cfg.num_hidden_layers = m + 1;
        }
        if !cfg.with_projection {
            cfg.projection_dim = cfg.hidden_size;
        }
        cfg.num_attention_heads = infer_clip_text_heads(cfg.hidden_size);
        cfg.activation = if cfg.hidden_size >= 1024 {
            ClipActivation::GeluErf
        } else {
            ClipActivation::QuickGelu
        };

        if let Some(root) = config_json {
            let tjson = root.get("text_config").unwrap_or(root);
            let get_usize = |k: &str| tjson.get(k).and_then(Value::as_u64).map(|v| v as usize);
            // Non-shape hyperparameters from config.json
            if let Some(v) = get_usize("num_attention_heads") {
                cfg.num_attention_heads = v;
            }
            if let Some(v) = tjson.get("layer_norm_eps").and_then(Value::as_f64) {
                cfg.layer_norm_eps = v as f32;
            }
            if let Some(v) = tjson.get("eos_token_id").and_then(Value::as_u64) {
                cfg.eos_token_id = v as u32;
            }
            if let Some(act) = tjson.get("hidden_act").and_then(Value::as_str) {
                cfg.activation = parse_clip_activation(act)?;
            }
            // Fallback dimensions ONLY when not already inferred from actual tensor shapes
            if !found_pos
                && let Some(v) = get_usize("max_position_embeddings")
            {
                cfg.max_position_embeddings = v;
            }
            if !found_fc1
                && let Some(v) = get_usize("intermediate_size")
            {
                cfg.intermediate_size = v;
            }
            if max_layer.is_none()
                && let Some(v) = get_usize("num_hidden_layers")
            {
                cfg.num_hidden_layers = v;
            }
        }

        cfg.validate()?;
        Ok(cfg)
    }
}

fn infer_clip_vision_heads(hidden_size: usize) -> usize {
    match hidden_size {
        768 => 12,
        1024 => 16,
        1280 => 16,
        1664 => 16,
        h if h.is_multiple_of(64) && h >= 64 => h / 64,
        h if h.is_multiple_of(80) && h >= 80 => h / 80,
        h if h.is_multiple_of(8) && h >= 16 => h / 8,
        _ => 1,
    }
}

fn infer_clip_text_heads(hidden_size: usize) -> usize {
    match hidden_size {
        512 => 8,
        768 => 12,
        1024 => 16,
        1280 => 20,
        h if h.is_multiple_of(64) && h >= 64 => h / 64,
        h if h.is_multiple_of(8) && h >= 16 => h / 8,
        _ => 1,
    }
}

fn parse_clip_activation(act: &str) -> Result<ClipActivation> {
    match act.trim().to_ascii_lowercase().as_str() {
        "quick_gelu" => Ok(ClipActivation::QuickGelu),
        "gelu" | "gelu_new" | "gelu_fast" => Ok(ClipActivation::GeluErf),
        other => Err(EvalError::Config(format!(
            "unsupported CLIP hidden_act `{other}`"
        ))),
    }
}

// ============================================================================
// Pure-Rust CLIP Tokenizer Loader
// ============================================================================

/// Return the first index attaining the maximum token ID in `input_ids` (`0` if empty).
#[inline]
pub fn argmax_token_pos(input_ids: &[u32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = 0u32;
    for (idx, &id) in input_ids.iter().enumerate() {
        if idx == 0 || id > best_val {
            best_val = id;
            best_idx = idx;
        }
    }
    best_idx
}

/// Pure-Rust CLIP BPE tokenizer wrapper supporting HuggingFace `tokenizer.json` or
/// `vocab.json` + `merges.txt` directories.
#[derive(Debug, Clone)]
pub struct ClipTokenizer {
    tokenizer: Tokenizer,
    bos_id: u32,
    eos_id: u32,
    pad_id: u32,
    max_len: usize,
}

impl ClipTokenizer {
    /// Load a CLIP tokenizer from either:
    /// - a `tokenizer.json` file path,
    /// - a directory containing `tokenizer.json`, or
    /// - a directory containing `vocab.json` + `merges.txt`.
    pub fn from_path(path: &Path, max_len: usize) -> Result<Self> {
        if max_len < 2 {
            return Err(EvalError::Config(format!(
                "CLIP tokenizer max_len must be >= 2, got {max_len}"
            )));
        }
        if path.is_file() {
            let bytes = fs::read(path).map_err(|e| {
                EvalError::Config(format!(
                    "failed to read CLIP tokenizer `{}`: {e}",
                    path.display()
                ))
            })?;
            return Self::from_tokenizer_json_bytes(&bytes, max_len);
        }
        if path.is_dir() {
            let tok_json = path.join("tokenizer.json");
            if tok_json.is_file() {
                let bytes = fs::read(&tok_json)?;
                return Self::from_tokenizer_json_bytes(&bytes, max_len);
            }
            let vocab = path.join("vocab.json");
            let merges = path.join("merges.txt");
            if vocab.is_file() && merges.is_file() {
                let vocab_bytes = fs::read(&vocab)?;
                let merges_bytes = fs::read(&merges)?;
                return Self::from_vocab_and_merges(&vocab_bytes, &merges_bytes, max_len);
            }
            return Err(EvalError::Config(format!(
                "CLIP tokenizer directory `{}` contains neither `tokenizer.json` nor `vocab.json` + `merges.txt`",
                path.display()
            )));
        }
        Err(EvalError::Config(format!(
            "CLIP tokenizer path `{}` does not exist",
            path.display()
        )))
    }

    /// Construct from HuggingFace `tokenizer.json` bytes.
    pub fn from_tokenizer_json_bytes(bytes: &[u8], max_len: usize) -> Result<Self> {
        if max_len < 2 {
            return Err(EvalError::Config(format!(
                "CLIP tokenizer max_len must be >= 2, got {max_len}"
            )));
        }
        let tokenizer = Tokenizer::from_json_bytes(bytes)
            .map_err(|e| EvalError::Config(format!("failed to parse CLIP tokenizer JSON: {e}")))?;
        let bos_id = tokenizer
            .special_tokens()
            .bos
            .as_ref()
            .map(|(_, id)| *id)
            .or_else(|| tokenizer.token_to_id("<|startoftext|>"))
            .unwrap_or(CLIP_BOS_TOKEN_ID);
        let eos_id = tokenizer
            .special_tokens()
            .eos
            .as_ref()
            .map(|(_, id)| *id)
            .or_else(|| tokenizer.token_to_id("<|endoftext|>"))
            .unwrap_or(CLIP_EOS_TOKEN_ID);
        let pad_id = tokenizer
            .special_tokens()
            .pad
            .as_ref()
            .map(|(_, id)| *id)
            .unwrap_or(eos_id);
        Ok(Self {
            tokenizer,
            bos_id,
            eos_id,
            pad_id,
            max_len,
        })
    }

    /// Construct from HuggingFace CLIP `vocab.json` + `merges.txt` bytes.
    pub fn from_vocab_and_merges(
        vocab_bytes: &[u8],
        merges_bytes: &[u8],
        max_len: usize,
    ) -> Result<Self> {
        if max_len < 2 {
            return Err(EvalError::Config(format!(
                "CLIP tokenizer max_len must be >= 2, got {max_len}"
            )));
        }
        let vocab_val: Value = serde_json::from_slice(vocab_bytes)?;
        let vocab_obj = vocab_val
            .as_object()
            .ok_or_else(|| EvalError::Config("CLIP vocab.json root must be a JSON object".into()))?;
        let lookup = |tok: &str| -> Option<u32> {
            vocab_obj
                .get(tok)
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
        };
        let bos_id = lookup("<|startoftext|>").unwrap_or(CLIP_BOS_TOKEN_ID);
        let eos_id = lookup("<|endoftext|>").unwrap_or(CLIP_EOS_TOKEN_ID);
        let pad_id = eos_id;

        let merges_str = std::str::from_utf8(merges_bytes)
            .map_err(|e| EvalError::Config(format!("CLIP merges.txt is not valid UTF-8: {e}")))?;
        let mut merges_json = Vec::new();
        for raw_line in merges_str.lines() {
            let line = raw_line.trim_end_matches('\r');
            if line.is_empty() || line.starts_with("#version") {
                continue;
            }
            if let Some((a, b)) = line.split_once(' ') {
                merges_json.push(json!([a, b]));
            }
        }

        let mut vocab_clone: Map<String, Value> = vocab_obj.clone();
        vocab_clone
            .entry("<|startoftext|>".to_owned())
            .or_insert_with(|| json!(bos_id));
        vocab_clone
            .entry("<|endoftext|>".to_owned())
            .or_insert_with(|| json!(eos_id));

        let doc = json!({
            "version": "1.0",
            "truncation": { "max_length": max_len },
            "padding": {
                "length": max_len,
                "pad_id": pad_id,
                "pad_token": "<|endoftext|>",
            },
            "added_tokens": [
                { "id": bos_id, "content": "<|startoftext|>", "special": true },
                { "id": eos_id, "content": "<|endoftext|>", "special": true },
            ],
            "normalizer": { "type": "Lowercase" },
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "use_regex": true,
            },
            "model": {
                "type": "BPE",
                "end_of_word_suffix": "</w>",
                "unk_token": "<|endoftext|>",
                "vocab": Value::Object(vocab_clone),
                "merges": Value::Array(merges_json),
            }
        });
        let tokenizer = Tokenizer::from_json_value(&doc)
            .map_err(|e| EvalError::Config(format!("failed to build CLIP BPE tokenizer: {e}")))?;
        Ok(Self {
            tokenizer,
            bos_id,
            eos_id,
            pad_id,
            max_len,
        })
    }

    /// Encode `prompt` into exact length-`max_len` padded CLIP token IDs `(input_ids, eos_pos)`.
    pub fn encode(&self, prompt: &str) -> (Vec<u32>, usize) {
        let mut body = self.tokenizer.encode(prompt);
        if body.first().copied() == Some(self.bos_id) {
            body.remove(0);
        }
        if body.last().copied() == Some(self.eos_id) {
            body.pop();
        }
        let body_cap = self.max_len.saturating_sub(2);
        let kept = &body[..body.len().min(body_cap)];
        let mut ids = Vec::with_capacity(self.max_len);
        ids.push(self.bos_id);
        ids.extend_from_slice(kept);
        let eos_pos = ids.len();
        ids.push(self.eos_id);
        ids.resize(self.max_len, self.pad_id);
        (ids, eos_pos)
    }
}

// ============================================================================
// Native Strassen CLIP Vision Tower
// ============================================================================

#[derive(Debug)]
struct ClipVisionAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    attn: Attention,
}

impl ClipVisionAttention {
    fn load(w: &WeightLoader, hidden_size: usize, num_heads: usize) -> strassen::Result<Self> {
        let head_dim = hidden_size / num_heads;
        Ok(Self {
            q_proj: w.linear_bias("q_proj", hidden_size, hidden_size)?,
            k_proj: w.linear_bias("k_proj", hidden_size, hidden_size)?,
            v_proj: w.linear_bias("v_proj", hidden_size, hidden_size)?,
            out_proj: w.linear_bias("out_proj", hidden_size, hidden_size)?,
            attn: Attention::new(num_heads, head_dim),
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let (n, seq, hidden) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        let (h, hd) = (self.attn.heads, self.attn.head_dim);
        ctx.scoped_out([n, seq, hidden], x.dtype(), |s, out| {
            let flat = x.view([n * seq, hidden])?;
            let q = self.q_proj.forward(s, &flat)?.view([n, seq, h, hd])?;
            let k = self.k_proj.forward(s, &flat)?.view([n, seq, h, hd])?;
            let v = self.v_proj.forward(s, &flat)?.view([n, seq, h, hd])?;
            let spec = AttnSpec::new().with_ulysses(UlyssesMode::Disabled);
            let ao = self
                .attn
                .forward(s, &q, &k, &v, spec)?
                .view([n * seq, hidden])?;
            let proj = self.out_proj.forward(s, &ao)?.view([n, seq, hidden])?;
            nn::copy_into(s, &proj, out)
        })
    }
}

#[derive(Debug)]
struct ClipVisionMlp {
    fc1: Linear,
    fc2: Linear,
    activation: ClipActivation,
}

impl ClipVisionMlp {
    fn load(
        w: &WeightLoader,
        hidden_size: usize,
        intermediate_size: usize,
        activation: ClipActivation,
    ) -> strassen::Result<Self> {
        Ok(Self {
            fc1: w.linear_bias("fc1", hidden_size, intermediate_size)?,
            fc2: w.linear_bias("fc2", intermediate_size, hidden_size)?,
            activation,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        ctx.scoped_out(x.dim_vec(), x.dtype(), |s, out| {
            let h = self.fc1.forward(s, x)?;
            let act = apply_clip_activation(s, &h, self.activation)?;
            self.fc2.forward_into(s, &act, out)
        })
    }
}

#[derive(Debug)]
struct ClipVisionEncoderLayer {
    layer_norm1: LayerNorm,
    self_attn: ClipVisionAttention,
    layer_norm2: LayerNorm,
    mlp: ClipVisionMlp,
}

impl ClipVisionEncoderLayer {
    fn load(cfg: &ClipVisionConfig, w: &WeightLoader) -> strassen::Result<Self> {
        Ok(Self {
            layer_norm1: w.layer_norm("layer_norm1", cfg.hidden_size, cfg.layer_norm_eps, true)?,
            self_attn: ClipVisionAttention::load(
                &w.pp("self_attn"),
                cfg.hidden_size,
                cfg.num_attention_heads,
            )?,
            layer_norm2: w.layer_norm("layer_norm2", cfg.hidden_size, cfg.layer_norm_eps, true)?,
            mlp: ClipVisionMlp::load(
                &w.pp("mlp"),
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.activation,
            )?,
        })
    }

    fn forward_in_place(&self, ctx: &StepCtx, x: &mut Tensor) -> strassen::Result<()> {
        ctx.scope(|s| {
            let n1 = self.layer_norm1.forward(s, x)?;
            let attn_out = self.self_attn.forward(s, &n1)?;
            nn::add_in_place(s, x, &attn_out)
        })?;
        ctx.scope(|s| {
            let n2 = self.layer_norm2.forward(s, x)?;
            let mlp_out = self.mlp.forward(s, &n2)?;
            nn::add_in_place(s, x, &mlp_out)
        })
    }
}

#[derive(Debug)]
struct ClipVisionInner {
    class_embedding: WeightTensor,
    patch_embedding: Conv2d,
    position_embedding: WeightTensor,
    pre_layrnorm: LayerNorm,
    layers: Vec<ClipVisionEncoderLayer>,
    post_layernorm: LayerNorm,
    visual_projection: Option<Linear>,
}

impl ClipVisionInner {
    fn load(cfg: &ClipVisionConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let vm = w.pp("vision_model");
        let emb = vm.pp("embeddings");
        let class_embedding = emb.tensor("class_embedding", [cfg.hidden_size])?;
        let patch_embedding = emb.conv2d(
            "patch_embedding",
            Conv2dConfig::new(
                cfg.num_channels,
                cfg.hidden_size,
                (cfg.patch_size, cfg.patch_size),
            )
            .with_stride((cfg.patch_size, cfg.patch_size))
            .with_bias(false),
        )?;
        let position_embedding =
            emb.tensor("position_embedding.weight", [cfg.num_tokens(), cfg.hidden_size])?;
        let pre_layrnorm = vm.layer_norm("pre_layrnorm", cfg.hidden_size, cfg.layer_norm_eps, true)?;
        let enc = vm.pp("encoder");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(ClipVisionEncoderLayer::load(
                cfg,
                &enc.pp(format!("layers.{i}")),
            )?);
        }
        let post_layernorm =
            vm.layer_norm("post_layernorm", cfg.hidden_size, cfg.layer_norm_eps, true)?;
        let visual_projection = if cfg.with_projection {
            Some(w.linear_no_quant("visual_projection", cfg.hidden_size, cfg.projection_dim)?)
        } else {
            None
        };
        Ok(Self {
            class_embedding,
            patch_embedding,
            position_embedding,
            pre_layrnorm,
            layers,
            post_layernorm,
            visual_projection,
        })
    }
}

#[derive(Debug)]
struct ClipVisionTower {
    config: ClipVisionConfig,
    dtype: DType,
    inner: PinnedModule<ClipVisionInner>,
}

impl ClipVisionTower {
    fn load(config: ClipVisionConfig, dtype: DType, w: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let inner = w
            .pinned_group("clip_vision_tower", |g| ClipVisionInner::load(&config, g))
            .map_err(|e| EvalError::Metric(format!("failed to load CLIP vision weights: {e}")))?;
        let _ = w.finish_manifest();
        Ok(Self {
            config,
            dtype,
            inner,
        })
    }

    /// Encode one preprocessed NCHW `[1, 3, image_size, image_size]` buffer and return
    /// `(pooled_output_f64, optional_projected_f64)`.
    fn encode_preprocessed(
        &self,
        ctx: &StepCtx,
        pixel_values_f32: &[f32],
    ) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
        let img_sz = self.config.image_size;
        let num_tokens = self.config.num_tokens();
        let num_patches = self.config.num_patches();
        let hidden = self.config.hidden_size;
        let shape = DimVec::from_slice(&[1, self.config.num_channels, img_sz, img_sz])
            .map_err(|e| EvalError::Metric(e.to_string()))?;

        let host_px = f32_slice_to_host_tensor(pixel_values_f32, shape, self.dtype)
            .map_err(|e| EvalError::Metric(e.to_string()))?
            .with_layout(Layout::Nchw);

        let (pooled_f32, proj_f32) = self
            .inner
            .with_pinned(ctx, |v| {
                let mut cur = ctx.alloc([1, num_tokens, hidden], self.dtype)?;
                ctx.scope(|s| {
                    let mut px = s.alloc(shape, self.dtype)?.with_layout(Layout::Nchw);
                    nn::copy_into(s, &host_px, &mut px)?;
                    let patches = v
                        .patch_embedding
                        .forward(s, &px)?
                        .to_layout(s, Layout::Nhwc)?
                        .view([1, num_patches, hidden])?;
                    let cls = v.class_embedding.as_tensor().view([1, 1, hidden])?;
                    let mut emb = Tensor::cat(s, &[&cls, &patches], 1)?;
                    let pos = v
                        .position_embedding
                        .as_tensor()
                        .view([1, num_tokens, hidden])?;
                    nn::add_in_place(s, &mut emb, &pos)?;
                    let pre = v.pre_layrnorm.forward(s, &emb)?;
                    nn::copy_into(s, &pre, &mut cur)
                })?;

                for layer in &v.layers {
                    layer.forward_in_place(ctx, &mut cur)?;
                }

                let pooled = ctx.scoped_out([1, hidden], self.dtype, |s, out| {
                    let cls = cur.narrow(1, 0, 1)?.contiguous(s)?.view([1, hidden])?;
                    let normed = v.post_layernorm.forward(s, &cls)?;
                    nn::copy_into(s, &normed, out)
                })?;
                let pooled_host = ctx.to_host_f32(&pooled)?;

                let proj_host = if let Some(ref proj) = v.visual_projection {
                    let projected = proj.forward(ctx, &pooled)?;
                    Some(ctx.to_host_f32(&projected)?)
                } else {
                    None
                };
                Ok((pooled_host, proj_host))
            })
            .map_err(|e| EvalError::Metric(format!("CLIP vision forward failed: {e}")))?;

        let pooled = pooled_f32.into_iter().map(f64::from).collect();
        let projected = proj_f32.map(|v| v.into_iter().map(f64::from).collect());
        Ok((pooled, projected))
    }
}

// ============================================================================
// Native Strassen CLIP Text Tower
// ============================================================================

#[derive(Debug)]
struct ClipTextAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    attn: Attention,
}

impl ClipTextAttention {
    fn load(w: &WeightLoader, hidden_size: usize, num_heads: usize) -> strassen::Result<Self> {
        let head_dim = hidden_size / num_heads;
        Ok(Self {
            q_proj: w.linear_bias("q_proj", hidden_size, hidden_size)?,
            k_proj: w.linear_bias("k_proj", hidden_size, hidden_size)?,
            v_proj: w.linear_bias("v_proj", hidden_size, hidden_size)?,
            out_proj: w.linear_bias("out_proj", hidden_size, hidden_size)?,
            attn: Attention::new(num_heads, head_dim),
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let (seq_len, hidden) = (x.dim(0)?, x.dim(1)?);
        let (h, hd) = (self.attn.heads, self.attn.head_dim);
        ctx.scoped_out([seq_len, hidden], x.dtype(), |s, out| {
            let q = self.q_proj.forward(s, x)?.view([1, seq_len, h, hd])?;
            let k = self.k_proj.forward(s, x)?.view([1, seq_len, h, hd])?;
            let v = self.v_proj.forward(s, x)?.view([1, seq_len, h, hd])?;
            let spec = AttnSpec::new()
                .with_causal(true)
                .with_ulysses(UlyssesMode::Disabled);
            let ao = match self.attn.forward(s, &q, &k, &v, spec) {
                Ok(t) => t.view([seq_len, hidden])?,
                Err(strassen::Error::Unsupported(_)) => {
                    causal_sdpa_fallback(s, &q, &k, &v, h, hd)?.view([seq_len, hidden])?
                }
                Err(err) => return Err(err),
            };
            self.out_proj.forward_into(s, &ao, out)
        })
    }
}

fn causal_sdpa_fallback(
    ctx: &StepCtx,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    heads: usize,
    head_dim: usize,
) -> strassen::Result<Tensor> {
    let (b, seq, h, d) = (q.dim(0)?, q.dim(1)?, q.dim(2)?, q.dim(3)?);
    debug_assert_eq!(h, heads);
    debug_assert_eq!(d, head_dim);
    let dtype = q.dtype();
    let scale = 1.0_f32 / (d as f32).sqrt();

    let q_vals = ctx.to_host_f32(&q.contiguous(ctx)?)?;
    let k_vals = ctx.to_host_f32(&k.contiguous(ctx)?)?;
    let v_vals = ctx.to_host_f32(&v.contiguous(ctx)?)?;

    let mut out_vals = vec![0.0_f32; b * seq * h * d];
    let mut scores = vec![0.0_f32; seq];

    for bi in 0..b {
        for hi in 0..h {
            for qi in 0..seq {
                let q_base = ((bi * seq + qi) * h + hi) * d;
                let max_ki = qi + 1;
                let mut max_score = f32::NEG_INFINITY;
                for (ki, slot) in scores.iter_mut().enumerate().take(max_ki) {
                    let k_base = ((bi * seq + ki) * h + hi) * d;
                    let mut dot = 0.0_f32;
                    for di in 0..d {
                        dot += q_vals[q_base + di] * k_vals[k_base + di];
                    }
                    let sc = dot * scale;
                    *slot = sc;
                    if sc > max_score {
                        max_score = sc;
                    }
                }
                let mut denom = 0.0_f32;
                for slot in scores.iter_mut().take(max_ki) {
                    let e = (*slot - max_score).exp();
                    *slot = e;
                    denom += e;
                }
                let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                let o_base = ((bi * seq + qi) * h + hi) * d;
                for di in 0..d {
                    let mut acc = 0.0_f32;
                    for (ki, &p) in scores.iter().enumerate().take(max_ki) {
                        let v_base = ((bi * seq + ki) * h + hi) * d;
                        acc += (p * inv_denom) * v_vals[v_base + di];
                    }
                    out_vals[o_base + di] = acc;
                }
            }
        }
    }

    let out_shape = q.dim_vec();
    let host = f32_slice_to_host_tensor(&out_vals, out_shape, dtype)?;
    ctx.scoped_out(out_shape, dtype, |s, out| nn::copy_into(s, &host, out))
}

#[derive(Debug)]
struct ClipTextMlp {
    fc1: Linear,
    fc2: Linear,
    activation: ClipActivation,
}

impl ClipTextMlp {
    fn load(
        w: &WeightLoader,
        hidden_size: usize,
        intermediate_size: usize,
        activation: ClipActivation,
    ) -> strassen::Result<Self> {
        Ok(Self {
            fc1: w.linear_bias("fc1", hidden_size, intermediate_size)?,
            fc2: w.linear_bias("fc2", intermediate_size, hidden_size)?,
            activation,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let (seq_len, hidden) = (x.dim(0)?, x.dim(1)?);
        ctx.scoped_out([seq_len, hidden], x.dtype(), |s, out| {
            let h = self.fc1.forward(s, x)?;
            let act = apply_clip_activation(s, &h, self.activation)?;
            self.fc2.forward_into(s, &act, out)
        })
    }
}

#[derive(Debug)]
struct ClipTextEncoderLayer {
    layer_norm1: LayerNorm,
    self_attn: ClipTextAttention,
    layer_norm2: LayerNorm,
    mlp: ClipTextMlp,
}

impl ClipTextEncoderLayer {
    fn load(cfg: &ClipTextConfig, w: &WeightLoader) -> strassen::Result<Self> {
        Ok(Self {
            layer_norm1: w.layer_norm("layer_norm1", cfg.hidden_size, cfg.layer_norm_eps, true)?,
            self_attn: ClipTextAttention::load(
                &w.pp("self_attn"),
                cfg.hidden_size,
                cfg.num_attention_heads,
            )?,
            layer_norm2: w.layer_norm("layer_norm2", cfg.hidden_size, cfg.layer_norm_eps, true)?,
            mlp: ClipTextMlp::load(
                &w.pp("mlp"),
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.activation,
            )?,
        })
    }

    fn forward_in_place(&self, ctx: &StepCtx, x: &mut Tensor) -> strassen::Result<()> {
        ctx.scope(|s| {
            let n1 = self.layer_norm1.forward(s, x)?;
            let attn_out = self.self_attn.forward(s, &n1)?;
            nn::add_in_place(s, x, &attn_out)
        })?;
        ctx.scope(|s| {
            let n2 = self.layer_norm2.forward(s, x)?;
            let mlp_out = self.mlp.forward(s, &n2)?;
            nn::add_in_place(s, x, &mlp_out)
        })
    }
}

#[derive(Debug)]
struct ClipTextInner {
    token_embedding: WeightTensor,
    position_embedding: WeightTensor,
    layers: Vec<ClipTextEncoderLayer>,
    final_layer_norm: LayerNorm,
    text_projection: Option<Linear>,
}

impl ClipTextInner {
    fn load(cfg: &ClipTextConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let tm = w.pp("text_model");
        let emb = tm.pp("embeddings");
        let token_embedding =
            emb.tensor("token_embedding.weight", [cfg.vocab_size, cfg.hidden_size])?;
        let position_embedding = emb.tensor(
            "position_embedding.weight",
            [cfg.max_position_embeddings, cfg.hidden_size],
        )?;
        let enc = tm.pp("encoder");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(ClipTextEncoderLayer::load(
                cfg,
                &enc.pp(format!("layers.{i}")),
            )?);
        }
        let final_layer_norm =
            tm.layer_norm("final_layer_norm", cfg.hidden_size, cfg.layer_norm_eps, true)?;
        let text_projection = if cfg.with_projection {
            Some(w.linear_no_quant("text_projection", cfg.hidden_size, cfg.projection_dim)?)
        } else {
            None
        };
        Ok(Self {
            token_embedding,
            position_embedding,
            layers,
            final_layer_norm,
            text_projection,
        })
    }
}

#[derive(Debug)]
struct ClipTextTower {
    config: ClipTextConfig,
    dtype: DType,
    inner: PinnedModule<ClipTextInner>,
    tokenizer: ClipTokenizer,
}

impl ClipTextTower {
    fn load(
        config: ClipTextConfig,
        dtype: DType,
        w: &WeightLoader,
        tokenizer: ClipTokenizer,
    ) -> Result<Self> {
        config.validate()?;
        let inner = w
            .pinned_group("clip_text_tower", |g| ClipTextInner::load(&config, g))
            .map_err(|e| EvalError::Metric(format!("failed to load CLIP text weights: {e}")))?;
        let _ = w.finish_manifest();
        Ok(Self {
            config,
            dtype,
            inner,
            tokenizer,
        })
    }

    /// Encode `input_ids` with EOS pooling at `eos_pos` and return the projected (or pooled)
    /// embedding vector in `f64`.
    fn encode_token_ids(&self, ctx: &StepCtx, input_ids: &[u32], eos_pos: usize) -> Result<Vec<f64>> {
        let seq_len = input_ids.len();
        if seq_len == 0 || seq_len > self.config.max_position_embeddings {
            return Err(EvalError::Metric(format!(
                "CLIP input_ids length {seq_len} out of range 1..={}",
                self.config.max_position_embeddings
            )));
        }
        if eos_pos >= seq_len {
            return Err(EvalError::Metric(format!(
                "CLIP eos_pos {eos_pos} out of range for seq_len {seq_len}"
            )));
        }
        for (pos, &id) in input_ids.iter().enumerate() {
            if (id as usize) >= self.config.vocab_size {
                return Err(EvalError::Metric(format!(
                    "CLIP input_ids[{pos}] = {id} out of range for vocab_size {}",
                    self.config.vocab_size
                )));
            }
        }

        let hidden = self.config.hidden_size;
        let pooled_dim = if self.config.with_projection {
            self.config.projection_dim
        } else {
            hidden
        };

        let out_f32 = self
            .inner
            .with_pinned(ctx, |enc| {
                let mut cur = ctx.alloc([seq_len, hidden], self.dtype)?;
                // Gather only the `seq_len` (<= 77) active token rows instead of converting the
                // entire `[vocab_size, hidden]` embedding table on every prompt.
                ctx.scope(|s| {
                    let tok_table = enc.token_embedding.as_tensor();
                    let mut rows = Vec::with_capacity(seq_len);
                    for &id in input_ids {
                        rows.push(tok_table.narrow(0, id as usize, 1)?);
                    }
                    let row_refs: Vec<&Tensor> = rows.iter().collect();
                    let mut embedded = Tensor::cat(s, &row_refs, 0)?;
                    let pos_slice = enc.position_embedding.as_tensor().narrow(0, 0, seq_len)?;
                    nn::add_in_place(s, &mut embedded, &pos_slice)?;
                    nn::copy_into(s, &embedded, &mut cur)
                })?;

                for layer in &enc.layers {
                    layer.forward_in_place(ctx, &mut cur)?;
                }

                let pooled = ctx.scoped_out([1, pooled_dim], self.dtype, |s, out| {
                    let final_normed = enc.final_layer_norm.forward(s, &cur)?;
                    let eos_row = final_normed.narrow(0, eos_pos, 1)?;
                    if let Some(ref proj) = enc.text_projection {
                        proj.forward_into(s, &eos_row, out)
                    } else {
                        nn::copy_into(s, &eos_row, out)
                    }
                })?;
                ctx.to_host_f32(&pooled)
            })
            .map_err(|e| EvalError::Metric(format!("CLIP text forward failed: {e}")))?;

        Ok(out_f32.into_iter().map(f64::from).collect())
    }
}

// ============================================================================
// High-Level NativeClipScorer (CLIP-I & CLIP-T)
// ============================================================================

/// Pure-Rust Strassen CLIP-I and CLIP-T similarity scorer.
///
/// - [`NativeClipScorer::clip_image_similarity`]: L2-normalized cosine similarity of CLIP vision
///   projected embeddings (`visual_projection(post_layernorm(CLS))`, falling back to
///   `post_layernorm(CLS)` when `visual_projection` is absent) (**CLIP-I**).
/// - [`NativeClipScorer::clip_text_similarity`]: L2-normalized cosine similarity of CLIP text and
///   vision projected embeddings (**CLIP-T**).
#[derive(Debug)]
pub struct NativeClipScorer {
    label: String,
    vision: ClipVisionTower,
    text: Option<ClipTextTower>,
    logit_scale_exp: f64,
    engine: Arc<Engine>,
    scratch_bytes: usize,
}

impl NativeClipScorer {
    /// Construct from already-built Strassen [`WeightLoader`] instances (ideal for synthetic tests
    /// and programmatic callers).
    pub fn from_strassen_weights(
        vision_wl: &WeightLoader,
        vision_cfg: ClipVisionConfig,
        vision_dtype: DType,
        text_components: Option<(&WeightLoader, ClipTextConfig, DType, ClipTokenizer)>,
        engine: Arc<Engine>,
    ) -> Result<Self> {
        let vision = ClipVisionTower::load(vision_cfg, vision_dtype, vision_wl)?;
        let text = match text_components {
            Some((twl, tcfg, tdtype, tok)) => {
                let v_dim = if vision.config.with_projection {
                    vision.config.projection_dim
                } else {
                    vision.config.hidden_size
                };
                let t_dim = if tcfg.with_projection {
                    tcfg.projection_dim
                } else {
                    tcfg.hidden_size
                };
                if v_dim != t_dim {
                    return Err(EvalError::Config(format!(
                        "CLIP vision projection dim ({v_dim}) != text projection dim ({t_dim}); CLIP-T requires a matched vision/text checkpoint pair"
                    )));
                }
                Some(ClipTextTower::load(tcfg, tdtype, twl, tok)?)
            }
            None => None,
        };
        let label = if text.is_some() {
            format!(
                "strassen:clip-i+t(vit-p{}-h{})",
                vision.config.patch_size, vision.config.hidden_size
            )
        } else {
            format!(
                "strassen:clip-i(vit-p{}-h{})",
                vision.config.patch_size, vision.config.hidden_size
            )
        };
        Ok(Self {
            label,
            vision,
            text,
            logit_scale_exp: DEFAULT_PICKSCORE_LOGIT_SCALE,
            engine,
            scratch_bytes: DEFAULT_CLIP_SCRATCH_BYTES,
        })
    }

    /// Load CLIP vision (required) and optional CLIP text + tokenizer directly from `.safetensors`
    /// files on `engine`, reusing hardened safetensors bounds.
    ///
    /// Supports both:
    /// - Separate vision (`--clip-vision-model`) and text (`--clip-text-model`) safetensors files,
    /// - Combined HuggingFace `CLIPModel` `model.safetensors` containing both `vision_model.*` and
    ///   `text_model.*` (if `--clip-tokenizer` is provided without `--clip-text-model`).
    pub fn from_safetensors_files(
        vision_path: &Path,
        text_path: Option<&Path>,
        tokenizer_path: Option<&Path>,
        engine: Arc<Engine>,
    ) -> Result<Self> {
        if text_path.is_some() && tokenizer_path.is_none() {
            return Err(EvalError::Config(
                "--clip-text-model requires --clip-tokenizer".into(),
            ));
        }

        let mut raw_vision =
            parse_safetensors_file_with_limit(vision_path, None, MAX_CLIP_SAFETENSORS_BYTES)?;
        let vision_config_json = load_sibling_config_json(vision_path);
        let checkpoint_logit_scale =
            extract_logit_scale_exp(&raw_vision, vision_config_json.as_ref());
        convert_float_tensors_to_bf16(&mut raw_vision);

        // Move-partition tensors without cloning weight buffers.
        let (vision_map, embedded_text_map) = partition_clip_vision_and_text_keys(raw_vision);
        let vision_cfg =
            ClipVisionConfig::infer_from_tensors(&vision_map, vision_config_json.as_ref())?;
        let vision_dtype = vision_map
            .get("vision_model.embeddings.patch_embedding.weight")
            .map(|(_, _, dt)| *dt)
            .unwrap_or(DType::Bf16);
        let vision_wl = WeightLoader::from_host_bytes_on_engine(engine.clone(), vision_map)
            .map_err(|e| EvalError::Metric(format!("failed to load CLIP vision weights: {e}")))?;

        let text_loaded = match (text_path, tokenizer_path) {
            (Some(tp), Some(tok_p)) => {
                drop(embedded_text_map);
                let mut raw_text =
                    parse_safetensors_file_with_limit(tp, None, MAX_CLIP_SAFETENSORS_BYTES)?;
                convert_float_tensors_to_bf16(&mut raw_text);
                let text_config_json = load_sibling_config_json(tp);
                let text_map = into_clip_text_keys(raw_text);
                let text_cfg =
                    ClipTextConfig::infer_from_tensors(&text_map, text_config_json.as_ref())?;
                let text_dtype = text_map
                    .get("text_model.embeddings.token_embedding.weight")
                    .map(|(_, _, dt)| *dt)
                    .unwrap_or(DType::Bf16);
                let tokenizer = ClipTokenizer::from_path(tok_p, text_cfg.max_position_embeddings)?;
                let text_wl = WeightLoader::from_host_bytes_on_engine(engine.clone(), text_map)
                    .map_err(|e| {
                        EvalError::Metric(format!("failed to load CLIP text weights: {e}"))
                    })?;
                Some((text_wl, text_cfg, text_dtype, tokenizer))
            }
            (None, Some(tok_p)) => {
                // Combined CLIPModel safetensors: consume moved `text_model.*` tensors directly.
                if !embedded_text_map.contains_key("text_model.embeddings.token_embedding.weight") {
                    return Err(EvalError::Config(format!(
                        "--clip-tokenizer was provided without --clip-text-model, and `{}` does not contain `text_model.*` weights",
                        vision_path.display()
                    )));
                }
                let text_cfg = ClipTextConfig::infer_from_tensors(
                    &embedded_text_map,
                    vision_config_json.as_ref(),
                )?;
                let text_dtype = embedded_text_map
                    .get("text_model.embeddings.token_embedding.weight")
                    .map(|(_, _, dt)| *dt)
                    .unwrap_or(DType::Bf16);
                let tokenizer = ClipTokenizer::from_path(tok_p, text_cfg.max_position_embeddings)?;
                let text_wl =
                    WeightLoader::from_host_bytes_on_engine(engine.clone(), embedded_text_map)
                        .map_err(|e| {
                            EvalError::Metric(format!("failed to load CLIP text weights: {e}"))
                        })?;
                Some((text_wl, text_cfg, text_dtype, tokenizer))
            }
            (None, None) => None,
            (Some(_), None) => unreachable!("handled above"),
        };

        let text_ref = text_loaded
            .as_ref()
            .map(|(wl, cfg, dt, tok)| (wl, cfg.clone(), *dt, tok.clone()));

        let mut scorer =
            Self::from_strassen_weights(&vision_wl, vision_cfg, vision_dtype, text_ref, engine)?;
        if let Some(ls) = checkpoint_logit_scale {
            scorer.logit_scale_exp = ls;
        }
        Ok(scorer)
    }

    /// Load a `PickScore_v1` (CLIP-ViT-H/14) checkpoint `.safetensors` and tokenizer on `engine`.
    ///
    /// Reads the checkpoint's `logit_scale` tensor when present (falling back to
    /// [`DEFAULT_PICKSCORE_LOGIT_SCALE`] = `100.0`) and labels the backend as
    /// `strassen:pickscore(...)`.
    pub fn from_pickscore_files(
        model_path: &Path,
        tokenizer_path: &Path,
        engine: Arc<Engine>,
    ) -> Result<Self> {
        let mut scorer =
            Self::from_safetensors_files(model_path, None, Some(tokenizer_path), engine)?;
        scorer.label = format!(
            "strassen:pickscore(vit-p{}-h{})",
            scorer.vision.config.patch_size, scorer.vision.config.hidden_size
        );
        Ok(scorer)
    }

    /// Override the exponential logit scale (`exp(logit_scale)`) used by [`Self::pick_score`].
    pub fn with_logit_scale(mut self, logit_scale_exp: f64) -> Result<Self> {
        if !logit_scale_exp.is_finite() || logit_scale_exp <= 0.0 {
            return Err(EvalError::Config(format!(
                "logit_scale_exp must be finite and positive, got {logit_scale_exp}"
            )));
        }
        self.logit_scale_exp = logit_scale_exp;
        Ok(self)
    }

    /// Effective exponential logit scale (`exp(logit_scale)`) used by [`Self::pick_score`].
    pub fn logit_scale(&self) -> f64 {
        self.logit_scale_exp
    }

    /// Override scratch workspace size (bytes) allocated per Strassen forward pass.
    pub fn with_scratch_bytes(mut self, scratch_bytes: usize) -> Self {
        self.scratch_bytes = scratch_bytes.max(1024 * 1024);
        self
    }

    /// Whether a CLIP text encoder + tokenizer are loaded (enabling CLIP-T).
    pub fn has_text_encoder(&self) -> bool {
        self.text.is_some()
    }

    /// Borrow the loaded CLIP vision configuration.
    pub fn vision_config(&self) -> &ClipVisionConfig {
        &self.vision.config
    }

    /// Borrow the loaded CLIP text configuration when present.
    pub fn text_config(&self) -> Option<&ClipTextConfig> {
        self.text.as_ref().map(|t| &t.config)
    }

    /// Backend identifier string for protocol provenance.
    pub fn backend_label(&self) -> &str {
        &self.label
    }

    fn encode_image_raw(&self, rgb: &RgbImage) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
        rgb.validate()?;
        let pre = preprocess_clip_image_rgb_u8(
            &rgb.data,
            rgb.width,
            rgb.height,
            self.vision.config.image_size,
        )?;
        let ctx = StepCtx::with_engine(self.engine.clone(), self.scratch_bytes)
            .map_err(|e| EvalError::Metric(format!("CLIP StepCtx init failed: {e}")))?;
        self.vision.encode_preprocessed(&ctx, &pre)
    }

    /// Extract raw unnormalized CLIP vision feature vector (`visual_projection(post_layernorm(CLS))`,
    /// falling back to `post_layernorm(CLS)` when `visual_projection` is absent), suitable for
    /// CLIP-FID and CLIP-KID distribution metrics.
    pub fn extract_image_features(&self, rgb: &RgbImage) -> Result<Vec<f64>> {
        let (pooled, projected) = self.encode_image_raw(rgb)?;
        Ok(projected.unwrap_or(pooled))
    }

    /// Extract L2-normalized CLIP vision pooled embedding (`post_layernorm(CLS)`).
    pub fn encode_image_pooled(&self, rgb: &RgbImage) -> Result<Vec<f64>> {
        let (pooled, _projected) = self.encode_image_raw(rgb)?;
        l2_normalize_f64(&pooled)
    }

    /// Extract L2-normalized CLIP vision projected embedding (`visual_projection(pooled)`, or
    /// `pooled` when the checkpoint has no separate `visual_projection`).
    pub fn encode_image_projected(&self, rgb: &RgbImage) -> Result<Vec<f64>> {
        let (pooled, projected) = self.encode_image_raw(rgb)?;
        l2_normalize_f64(projected.as_deref().unwrap_or(&pooled))
    }

    /// Extract L2-normalized CLIP text projected embedding (`text_projection(EOS)`).
    pub fn encode_text_projected(&self, prompt: &str) -> Result<Vec<f64>> {
        let text_tower = self.text.as_ref().ok_or_else(|| {
            EvalError::Config(
                "CLIP text encoder is not loaded (provide --clip-text-model and --clip-tokenizer)"
                    .into(),
            )
        })?;
        let (input_ids, eos_pos) = text_tower.tokenizer.encode(prompt);
        let ctx = StepCtx::with_engine(self.engine.clone(), self.scratch_bytes)
            .map_err(|e| EvalError::Metric(format!("CLIP text StepCtx init failed: {e}")))?;
        let raw = text_tower.encode_token_ids(&ctx, &input_ids, eos_pos)?;
        l2_normalize_f64(&raw)
    }

    /// Compute **CLIP-I**: L2-normalized cosine similarity of CLIP vision projected embeddings
    /// (`visual_projection(post_layernorm(CLS))`, falling back to `post_layernorm(CLS)` when
    /// `visual_projection` is absent) between `ref_rgb` and `out_rgb`.
    pub fn clip_image_similarity(&self, ref_rgb: &RgbImage, out_rgb: &RgbImage) -> Result<f64> {
        let emb_ref = self.encode_image_projected(ref_rgb)?;
        let emb_out = self.encode_image_projected(out_rgb)?;
        clip_cosine_similarity(&emb_ref, &emb_out)
    }

    /// Compute **CLIP-T**: L2-normalized cosine similarity between CLIP text projected embedding
    /// for `prompt` and CLIP vision projected embedding for `out_rgb`.
    pub fn clip_text_similarity(&self, prompt: &str, out_rgb: &RgbImage) -> Result<f64> {
        let emb_txt = self.encode_text_projected(prompt)?;
        let emb_img = self.encode_image_projected(out_rgb)?;
        clip_cosine_similarity(&emb_txt, &emb_img)
    }

    /// Compute **PickScore** (`logit_scale.exp() * cosine(text_emb, image_emb)`), matching
    /// official `yuvalkirstain/PickScore_v1`.
    pub fn pick_score(&self, prompt: &str, rgb: &RgbImage) -> Result<f64> {
        let emb_txt = self.encode_text_projected(prompt)?;
        let emb_img = self.encode_image_projected(rgb)?;
        let dot: f64 = emb_txt
            .iter()
            .zip(emb_img.iter())
            .map(|(&x, &y)| x * y)
            .sum();
        compute_pick_score(dot, self.logit_scale_exp)
    }
}

impl SubjectSimilarityScorer for NativeClipScorer {
    fn name(&self) -> &str {
        &self.label
    }

    fn score_subject_pair(&self, reference: &RgbImage, candidate: &RgbImage) -> Result<f64> {
        self.clip_image_similarity(reference, candidate)
    }
}

impl ImageTextScorer for NativeClipScorer {
    fn name(&self) -> &str {
        &self.label
    }

    fn score_image_text(&self, image: &RgbImage, prompt: &str) -> Result<f64> {
        self.clip_text_similarity(prompt, image)
    }
}

fn load_sibling_config_json(weights_path: &Path) -> Option<Value> {
    let dir = weights_path.parent()?;
    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file() {
        return None;
    }
    let raw = fs::read_to_string(cfg_path).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Extract scalar `exp(logit_scale)` from a safetensors tensor map (falling back to HuggingFace
/// `config.json` `logit_scale_init_value` when absent).
fn extract_logit_scale_exp(raw: &TensorMap, config_json: Option<&Value>) -> Option<f64> {
    if let Some((bytes, _shape, dtype)) = raw.get("logit_scale") {
        let log_scale = match *dtype {
            DType::F32 if bytes.len() >= 4 => {
                Some(f64::from(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])))
            }
            DType::Bf16 if bytes.len() >= 2 => {
                let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
                Some(f64::from(f32::from_bits(u32::from(bits) << 16)))
            }
            DType::Fp16 if bytes.len() >= 2 => {
                let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
                Some(f64::from(f16_bits_to_f32(bits)))
            }
            _ => None,
        };
        if let Some(ls) = log_scale
            && ls.is_finite()
        {
            let exp_val = ls.exp();
            if exp_val.is_finite() && exp_val > 0.0 {
                return Some(exp_val.min(1000.0));
            }
        }
    }
    if let Some(root) = config_json
        && let Some(init) = root.get("logit_scale_init_value").and_then(Value::as_f64)
        && init.is_finite()
    {
        let exp_val = init.exp();
        if exp_val.is_finite() && exp_val > 0.0 {
            return Some(exp_val.min(1000.0));
        }
    }
    None
}

fn partition_clip_vision_and_text_keys(raw: TensorMap) -> (TensorMap, TensorMap) {
    let has_vision_patch = raw.contains_key("vision_model.embeddings.patch_embedding.weight")
        || raw.contains_key("embeddings.patch_embedding.weight");
    let mut vision = BTreeMap::new();
    let mut text = BTreeMap::new();
    for (k, v) in raw {
        if k.starts_with("vision_model.") || k == "visual_projection.weight" {
            vision.insert(k, v);
        } else if k.starts_with("text_model.") || k == "text_projection.weight" {
            text.insert(k, v);
        } else if k.starts_with("embeddings.token_embedding.")
            || k.starts_with("embeddings.position_embedding.") && !has_vision_patch
            || k.starts_with("final_layer_norm.")
            || (k.starts_with("encoder.") && !has_vision_patch)
        {
            text.insert(format!("text_model.{k}"), v);
        } else if k.starts_with("embeddings.")
            || k.starts_with("encoder.")
            || k.starts_with("pre_layrnorm.")
            || k.starts_with("post_layernorm.")
        {
            vision.insert(format!("vision_model.{k}"), v);
        }
    }
    (vision, text)
}

fn into_clip_text_keys(raw: TensorMap) -> TensorMap {
    let has_vision_patch = raw.contains_key("vision_model.embeddings.patch_embedding.weight")
        || raw.contains_key("embeddings.patch_embedding.weight");
    let mut out = BTreeMap::new();
    for (k, v) in raw {
        if k.starts_with("text_model.") || k == "text_projection.weight" {
            out.insert(k, v);
        } else if k.starts_with("embeddings.token_embedding.")
            || k.starts_with("embeddings.position_embedding.")
            || k.starts_with("final_layer_norm.")
            || (k.starts_with("encoder.") && !has_vision_patch)
        {
            out.insert(format!("text_model.{k}"), v);
        }
    }
    out
}
