//! Native zero-Python Rust **Strassen CLIP-I** vision semantic similarity scorer.
//!
//! Runs OpenAI CLIP (`ViT-B/32`, `ViT-B/16`, `ViT-L/14`, `ViT-L/14@336`) and LAION OpenCLIP
//! (`ViT-H/14`, `ViT-bigG/14`) vision encoders directly on `strassen::v1` (CPU & CUDA,
//! `#![forbid(unsafe_code)]`, zero Python / PyTorch / ONNX):
//!
//! - **CLIP-I** ([`NativeClipScorer::clip_image_similarity`]): L2-normalized cosine similarity
//!   between CLIP vision projected embeddings (`visual_projection(post_layernorm(CLS))`, falling
//!   back to `post_layernorm(CLS)` when `visual_projection` is absent) of a reference image and a
//!   generated output image.
//! - Implements [`SubjectSimilarityScorer`] (CLIP-I) so it plugs straight into the evaluation
//!   pipeline.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use strassen::adapter::f16_bits_to_f32;
use strassen::ctx::StepCtx;
use strassen::nn::{
    self, AttnSpec, Attention, Conv2d, Conv2dConfig, LayerNorm, Linear, UlyssesMode,
};
use strassen::diffusion::f32_to_bf16_bits;
use strassen::engine::Engine;
use strassen::{DType, Layout};
use strassen::shape::DimVec;
use strassen::tensor::Tensor;
use strassen::weights::{PinnedModule, WeightLoader, WeightTensor};
use strassen_media::RgbImage;

use crate::metrics::face_id::{TensorMap, parse_safetensors_file_with_limit};
use crate::metrics::similarity::SubjectSimilarityScorer;
use crate::{EvalError, Result};

/// Exact CLIP / OpenCLIP RGB channel mean (`CLIPImageProcessor` default).
pub const CLIP_IMAGE_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];

/// Exact CLIP / OpenCLIP RGB channel standard deviation (`CLIPImageProcessor` default).
#[allow(clippy::excessive_precision)]
pub const CLIP_IMAGE_STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];

/// Standard CLIP LayerNorm epsilon (`1e-5`).
pub const CLIP_LAYER_NORM_EPS: f32 = 1e-5;

/// Hardened upper bound for CLIP `.safetensors` files (4 GiB covers full F32 CLIP-ViT-H/bigG
/// checkpoints while rejecting runaway allocations).
pub const MAX_CLIP_SAFETENSORS_BYTES: u64 = 4 * 1024 * 1024 * 1024;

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
    match activation {
        // Exact GELU(erf) via strassen::nn::gelu (UnaryOp::GeluErf on both CPU and CUDA for BF16/F32).
        ClipActivation::GeluErf => nn::gelu(ctx, x),
        ClipActivation::QuickGelu => {
            if ctx.engine().is_cuda() && x.dtype() == DType::Bf16 {
                let mut gate = ctx.alloc_like(x)?;
                nn::copy_into(ctx, x, &mut gate)?;
                nn::scale_in_place(ctx, &mut gate, 1.702)?;
                return nn::sigmoid_mul(ctx, x, &gate);
            }
            let x_c = x.contiguous(ctx)?;
            let dtype = x_c.dtype();
            let shape = x_c.dim_vec();
            ctx.scoped_out(shape, dtype, |s, out| {
                let vals = s.to_host_f32(&x_c)?;
                let activated: Vec<f32> = vals.into_iter().map(quick_gelu_f32).collect();
                let host = f32_slice_to_host_tensor(&activated, shape, dtype)?;
                nn::copy_into(s, &host, out)
            })
        }
    }
}

/// Convert F32 and FP16 weight tensors in `map` to little-endian BF16 for CUDA BF16 execution.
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

/// Keep F32 weights intact on CPU and upcast any BF16/FP16 tensors to F32 so CPU embeddings match
/// upstream FP32 precision without unnecessary BF16 truncation.
fn convert_float_tensors_to_f32(map: &mut TensorMap) {
    for (bytes, _shape, dtype) in map.values_mut() {
        match *dtype {
            DType::Bf16 => {
                let mut f32_bytes = Vec::with_capacity(bytes.len() * 2);
                for &chunk in bytes.as_chunks::<2>().0 {
                    let v = f32::from_bits(u32::from(u16::from_le_bytes(chunk)) << 16);
                    f32_bytes.extend_from_slice(&v.to_le_bytes());
                }
                *bytes = f32_bytes;
                *dtype = DType::F32;
            }
            DType::Fp16 => {
                let mut f32_bytes = Vec::with_capacity(bytes.len() * 2);
                for &chunk in bytes.as_chunks::<2>().0 {
                    let v = f16_bits_to_f32(u16::from_le_bytes(chunk));
                    f32_bytes.extend_from_slice(&v.to_le_bytes());
                }
                *bytes = f32_bytes;
                *dtype = DType::F32;
            }
            _ => {}
        }
    }
}

fn load_linear_dtype(
    w: &WeightLoader,
    name: &str,
    in_features: usize,
    out_features: usize,
    has_bias: bool,
    dtype: DType,
) -> strassen::Result<Linear> {
    if dtype == DType::Bf16 {
        return if has_bias {
            w.linear_bias(name, in_features, out_features)
        } else {
            w.linear_no_quant(name, in_features, out_features)
        };
    }
    let sub = w.pp(name);
    let weight = sub.tensor_dtype("weight", [out_features, in_features], dtype)?;
    let bias = if has_bias {
        Some(sub.tensor_dtype("bias", [out_features], dtype)?)
    } else {
        None
    };
    Ok(Linear {
        weight,
        bias,
        in_features,
        out_features,
        quantizable: false,
        lora_target: name.to_owned(),
    })
}

fn load_conv2d_dtype(
    w: &WeightLoader,
    name: &str,
    cfg: Conv2dConfig,
    dtype: DType,
) -> strassen::Result<Conv2d> {
    if dtype == DType::Bf16 {
        return w.conv2d(name, cfg);
    }
    let sub = w.pp(name);
    let weight = sub.tensor_dtype(
        "weight",
        [
            cfg.out_channels,
            cfg.in_channels / cfg.groups,
            cfg.kernel.0,
            cfg.kernel.1,
        ],
        dtype,
    )?;
    let bias = if cfg.bias {
        Some(sub.tensor_dtype("bias", [cfg.out_channels], dtype)?)
    } else {
        None
    };
    Ok(Conv2d {
        weight,
        bias,
        config: cfg,
        lora_target: name.to_owned(),
    })
}

fn load_layer_norm_dtype(
    w: &WeightLoader,
    name: &str,
    dim: usize,
    eps: f32,
    affine: bool,
    dtype: DType,
) -> strassen::Result<LayerNorm> {
    if dtype == DType::Bf16 {
        return w.layer_norm(name, dim, eps, affine);
    }
    let sub = w.pp(name);
    let (weight, bias) = if affine {
        (
            Some(sub.tensor_dtype("weight", [dim], dtype)?),
            Some(sub.tensor_dtype("bias", [dim], dtype)?),
        )
    } else {
        (None, None)
    };
    Ok(LayerNorm {
        weight,
        bias,
        dim,
        eps,
        affine,
    })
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
    fn load(
        w: &WeightLoader,
        hidden_size: usize,
        num_heads: usize,
        dtype: DType,
    ) -> strassen::Result<Self> {
        let head_dim = hidden_size / num_heads;
        Ok(Self {
            q_proj: load_linear_dtype(w, "q_proj", hidden_size, hidden_size, true, dtype)?,
            k_proj: load_linear_dtype(w, "k_proj", hidden_size, hidden_size, true, dtype)?,
            v_proj: load_linear_dtype(w, "v_proj", hidden_size, hidden_size, true, dtype)?,
            out_proj: load_linear_dtype(w, "out_proj", hidden_size, hidden_size, true, dtype)?,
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
        dtype: DType,
    ) -> strassen::Result<Self> {
        Ok(Self {
            fc1: load_linear_dtype(w, "fc1", hidden_size, intermediate_size, true, dtype)?,
            fc2: load_linear_dtype(w, "fc2", intermediate_size, hidden_size, true, dtype)?,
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
    fn load(cfg: &ClipVisionConfig, dtype: DType, w: &WeightLoader) -> strassen::Result<Self> {
        Ok(Self {
            layer_norm1: load_layer_norm_dtype(
                w,
                "layer_norm1",
                cfg.hidden_size,
                cfg.layer_norm_eps,
                true,
                dtype,
            )?,
            self_attn: ClipVisionAttention::load(
                &w.pp("self_attn"),
                cfg.hidden_size,
                cfg.num_attention_heads,
                dtype,
            )?,
            layer_norm2: load_layer_norm_dtype(
                w,
                "layer_norm2",
                cfg.hidden_size,
                cfg.layer_norm_eps,
                true,
                dtype,
            )?,
            mlp: ClipVisionMlp::load(
                &w.pp("mlp"),
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.activation,
                dtype,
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
    fn load(cfg: &ClipVisionConfig, dtype: DType, w: &WeightLoader) -> strassen::Result<Self> {
        let vm = w.pp("vision_model");
        let emb = vm.pp("embeddings");
        let class_embedding = emb.tensor_dtype("class_embedding", [cfg.hidden_size], dtype)?;
        let patch_embedding = load_conv2d_dtype(
            &emb,
            "patch_embedding",
            Conv2dConfig::new(
                cfg.num_channels,
                cfg.hidden_size,
                (cfg.patch_size, cfg.patch_size),
            )
            .with_stride((cfg.patch_size, cfg.patch_size))
            .with_bias(false),
            dtype,
        )?;
        let position_embedding = emb.tensor_dtype(
            "position_embedding.weight",
            [cfg.num_tokens(), cfg.hidden_size],
            dtype,
        )?;
        let pre_layrnorm = load_layer_norm_dtype(
            &vm,
            "pre_layrnorm",
            cfg.hidden_size,
            cfg.layer_norm_eps,
            true,
            dtype,
        )?;
        let enc = vm.pp("encoder");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(ClipVisionEncoderLayer::load(
                cfg,
                dtype,
                &enc.pp(format!("layers.{i}")),
            )?);
        }
        let post_layernorm = load_layer_norm_dtype(
            &vm,
            "post_layernorm",
            cfg.hidden_size,
            cfg.layer_norm_eps,
            true,
            dtype,
        )?;
        let visual_projection = if cfg.with_projection {
            Some(load_linear_dtype(
                w,
                "visual_projection",
                cfg.hidden_size,
                cfg.projection_dim,
                false,
                dtype,
            )?)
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
            .pinned_group("clip_vision_tower", |g| {
                ClipVisionInner::load(&config, dtype, g)
            })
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
// High-Level NativeClipScorer (Vision / CLIP-I)
// ============================================================================

/// Native zero-Python Rust Strassen CLIP-I vision scorer (`CLIPVisionModelWithProjection`).
#[derive(Debug)]
pub struct NativeClipScorer {
    label: String,
    vision: ClipVisionTower,
    engine: Arc<Engine>,
    scratch_bytes: usize,
}

impl NativeClipScorer {
    /// Construct from an already-built Strassen [`WeightLoader`] (ideal for synthetic tests
    /// and programmatic callers).
    pub fn from_strassen_weights(
        vision_wl: &WeightLoader,
        vision_cfg: ClipVisionConfig,
        vision_dtype: DType,
        engine: Arc<Engine>,
    ) -> Result<Self> {
        if engine.is_cuda() && vision_dtype != DType::Bf16 {
            return Err(EvalError::Config(format!(
                "CUDA CLIP execution requires BF16 weights, got {vision_dtype}"
            )));
        }
        let vision = ClipVisionTower::load(vision_cfg, vision_dtype, vision_wl)?;
        let label = format!(
            "strassen:clip-i(vit-p{}-h{})",
            vision.config.patch_size, vision.config.hidden_size
        );
        Ok(Self {
            label,
            vision,
            engine,
            scratch_bytes: DEFAULT_CLIP_SCRATCH_BYTES,
        })
    }

    /// Load CLIP vision weights directly from a `.safetensors` file on `engine`, reusing hardened
    /// safetensors bounds.
    ///
    /// Keeps full `F32` weights on CPU so CPU embeddings match upstream FP32 references, and casts
    /// floating-point weights to `BF16` only when running on CUDA.
    pub fn from_safetensors_file(vision_path: &Path, engine: Arc<Engine>) -> Result<Self> {
        let mut raw_vision =
            parse_safetensors_file_with_limit(vision_path, None, MAX_CLIP_SAFETENSORS_BYTES)?;
        let vision_config_json = load_sibling_config_json(vision_path);
        if engine.is_cuda() {
            convert_float_tensors_to_bf16(&mut raw_vision);
        } else {
            convert_float_tensors_to_f32(&mut raw_vision);
        }

        let vision_map = extract_clip_vision_keys(raw_vision);
        let vision_cfg =
            ClipVisionConfig::infer_from_tensors(&vision_map, vision_config_json.as_ref())?;
        let default_dtype = if engine.is_cuda() {
            DType::Bf16
        } else {
            DType::F32
        };
        let vision_dtype = vision_map
            .get("vision_model.embeddings.patch_embedding.weight")
            .map(|(_, _, dt)| *dt)
            .unwrap_or(default_dtype);
        let vision_wl = WeightLoader::from_host_bytes_on_engine(engine.clone(), vision_map)
            .map_err(|e| EvalError::Metric(format!("failed to load CLIP vision weights: {e}")))?;

        Self::from_strassen_weights(&vision_wl, vision_cfg, vision_dtype, engine)
    }

    /// Override scratch workspace size (bytes) allocated per Strassen forward pass.
    pub fn with_scratch_bytes(mut self, scratch_bytes: usize) -> Self {
        self.scratch_bytes = scratch_bytes.max(1024 * 1024);
        self
    }

    /// Borrow the loaded CLIP vision configuration.
    pub fn vision_config(&self) -> &ClipVisionConfig {
        &self.vision.config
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

    /// Compute **CLIP-I**: L2-normalized cosine similarity of CLIP vision projected embeddings
    /// (`visual_projection(post_layernorm(CLS))`, falling back to `post_layernorm(CLS)` when
    /// `visual_projection` is absent) between `ref_rgb` and `out_rgb`.
    pub fn clip_image_similarity(&self, ref_rgb: &RgbImage, out_rgb: &RgbImage) -> Result<f64> {
        let emb_ref = self.encode_image_projected(ref_rgb)?;
        let emb_out = self.encode_image_projected(out_rgb)?;
        clip_cosine_similarity(&emb_ref, &emb_out)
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

fn load_sibling_config_json(weights_path: &Path) -> Option<Value> {
    let dir = weights_path.parent()?;
    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file() {
        return None;
    }
    let raw = fs::read_to_string(cfg_path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn extract_clip_vision_keys(raw: TensorMap) -> TensorMap {
    let has_vision_patch = raw.contains_key("vision_model.embeddings.patch_embedding.weight")
        || raw.contains_key("embeddings.patch_embedding.weight");
    let mut vision = BTreeMap::new();
    for (k, v) in raw {
        if k.starts_with("vision_model.") || k == "visual_projection.weight" {
            vision.insert(k, v);
        } else if has_vision_patch
            && (k.starts_with("embeddings.")
                || k.starts_with("encoder.")
                || k.starts_with("pre_layrnorm.")
                || k.starts_with("post_layernorm."))
        {
            vision.insert(format!("vision_model.{k}"), v);
        }
    }
    vision
}
