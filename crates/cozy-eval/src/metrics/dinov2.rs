//! Native zero-Python Rust **Strassen DINOv2** vision encoder & subject consistency scorer.
//!
//! Runs HuggingFace `facebook/dinov2-base` (ViT-B/14), `facebook/dinov2-large` (ViT-L/14),
//! `facebook/dinov2-with-registers-base`, `facebook/dinov2-with-registers-large`, and SwiGLU
//! variants (`facebook/dinov2-giant`, `facebook/dinov2-with-registers-giant`) directly on
//! `strassen::v1` (CPU & CUDA, `#![forbid(unsafe_code)]`, zero Python / PyTorch / ONNX):
//!
//! - **Zero `config.json` required**: auto-detects `hidden_size`, `num_hidden_layers`,
//!   `patch_size`, `num_attention_heads`, `num_register_tokens`, `use_swiglu_ffn`, and source
//!   2D position-embedding grid directly from `.safetensors` tensor shapes and keys.
//! - **Exact 2D position-embedding interpolation**: smoothly bicubic-interpolates 518×518
//!   (`37×37` patches, `[1, 1370, D]`) checkpoints to 224×224 (`16×16` patches) or any target
//!   patch grid at load time without clamping.
//! - **DINOv2-I** ([`NativeDinov2Scorer::dinov2_i`]): L2-normalized CLS cosine similarity
//!   between a reference image and a generated output image (DreamBench++ / subject consistency).
//! - **Video Subject Consistency** ([`NativeDinov2Scorer::dinov2_video_consistency`]): VBench /
//!   VBench-2.0 DINOv2 temporal subject consistency across sampled video keyframes.
//! - **Raw Features** ([`NativeDinov2Scorer::extract_features`]): unnormalized post-`layernorm`
//!   CLS feature vectors for DINOv2-FID / DINOv2-KID distribution metrics.
//! - Implements [`SubjectSimilarityScorer`] so it plugs directly into evaluation pipelines.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen::adapter::f16_bits_to_f32;
use strassen::ctx::StepCtx;
use strassen::nn::{
    self, AttnSpec, Attention, Conv2d, Conv2dConfig, LayerNorm, LayerScale, Linear, UlyssesMode,
};
use strassen::diffusion::f32_to_bf16_bits;
use strassen::engine::Engine;
use strassen::{DType, Layout};
use strassen::shape::DimVec;
use strassen::tensor::Tensor;
use strassen::weights::{PinnedModule, WeightLoader, WeightTensor};
use strassen_media::RgbImage;

use crate::metrics::clip::{clip_cosine_similarity, l2_normalize_f64};
use crate::metrics::face_id::{TensorMap, parse_safetensors_file_with_limit};
use crate::metrics::similarity::SubjectSimilarityScorer;
use crate::{EvalError, Result};

/// Standard ImageNet RGB channel mean used by DINOv2 (`BitImageProcessor` default).
pub const DINOV2_IMAGE_MEAN: [f32; 3] = [0.485, 0.456, 0.406];

/// Standard ImageNet RGB channel standard deviation used by DINOv2 (`BitImageProcessor` default).
pub const DINOV2_IMAGE_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Standard DINOv2 LayerNorm epsilon (`1e-6`, matching HuggingFace `Dinov2Config`).
pub const DINOV2_LAYER_NORM_EPS: f32 = 1e-6;

/// Default DINOv2 evaluation crop size (`224x224`, `16x16` patches for patch size 14).
pub const DEFAULT_DINOV2_IMAGE_SIZE: usize = 224;

/// Default DINOv2 shortest-edge resize before 224×224 center crop (`256`, matching HuggingFace
/// `BitImageProcessor`).
pub const DEFAULT_DINOV2_RESIZE_SHORTEST_EDGE: usize = 256;

/// Hardened upper bound for DINOv2 `.safetensors` files (5 GiB covers full F32 DINOv2-giant
/// checkpoints while rejecting runaway allocations).
pub const MAX_DINOV2_SAFETENSORS_BYTES: u64 = 5 * 1024 * 1024 * 1024;

/// Default Strassen scratch buffer size per forward step (128 MiB).
const DEFAULT_DINOV2_SCRATCH_BYTES: usize = 128 * 1024 * 1024;

// ============================================================================
// Pure-Rust DINOv2 Image Preprocessor
// ============================================================================

/// Compute DINOv2 shortest-edge aspect-preserving resize target `(new_height, new_width)`.
#[inline]
pub fn dinov2_shortest_edge_resize_hw(
    src_width: usize,
    src_height: usize,
    shortest_edge: usize,
) -> Result<(usize, usize)> {
    if src_width == 0 || src_height == 0 || shortest_edge == 0 {
        return Err(EvalError::Config(
            "DINOv2 image preprocessor requires non-zero source and target dimensions".into(),
        ));
    }
    let (short, long) = if src_width <= src_height {
        (src_width, src_height)
    } else {
        (src_height, src_width)
    };
    // Transformers 4.52.4 image_transforms.get_resize_output_image_size
    // uses int(shortest_edge * long / short), before the BiT center crop.
    let new_long = usize::try_from((shortest_edge as u128 * long as u128) / short as u128)
        .map_err(|_| EvalError::Config("DINOv2 resize dimension overflow".into()))?;
    let (new_h, new_w) = if src_width <= src_height {
        (new_long, shortest_edge)
    } else {
        (shortest_edge, new_long)
    };
    Ok((new_h, new_w))
}

/// Preprocess one interleaved 8-bit RGB image into a DINOv2 ImageNet-normalized planar NCHW `f32`
/// buffer of shape `[1, 3, crop_size, crop_size]`:
/// 1. Rescale `u8` pixels to `[0.0, 1.0]`.
/// 2. Bicubic resize shortest edge to `resize_shortest_edge` (`>= crop_size`) preserving aspect ratio.
/// 3. Center crop to `crop_size x crop_size`.
/// 4. Normalize each RGB channel by [`DINOV2_IMAGE_MEAN`] and [`DINOV2_IMAGE_STD`].
pub fn preprocess_dinov2_image_rgb_u8(
    rgb: &[u8],
    src_width: usize,
    src_height: usize,
    resize_shortest_edge: usize,
    crop_size: usize,
) -> Result<Vec<f32>> {
    if crop_size == 0 || resize_shortest_edge < crop_size {
        return Err(EvalError::Config(format!(
            "DINOv2 preprocessor requires resize_shortest_edge ({resize_shortest_edge}) >= crop_size ({crop_size}) > 0"
        )));
    }
    let (new_h, new_w) = dinov2_shortest_edge_resize_hw(src_width, src_height, resize_shortest_edge)?;
    let expected = src_width
        .checked_mul(src_height)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| EvalError::Config("DINOv2 input image dimensions overflow".into()))?;
    if rgb.len() != expected {
        return Err(EvalError::Config(format!(
            "DINOv2 RGB buffer length {} != expected {} ({src_width}x{src_height}x3)",
            rgb.len(),
            expected
        )));
    }
    let plane = crop_size
        .checked_mul(crop_size)
        .ok_or_else(|| EvalError::Config("DINOv2 crop_size overflow".into()))?;
    let out_len = plane
        .checked_mul(3)
        .ok_or_else(|| EvalError::Config("DINOv2 output buffer size overflow".into()))?;

    let src_f32: Vec<f32> = rgb.iter().map(|&b| f32::from(b) / 255.0).collect();
    let resized = strassen_media::resize::resize_bicubic_interleaved_f32(
        &src_f32, src_width, src_height, new_w, new_h, 3,
    )?;

    let top = (new_h - crop_size) / 2;
    let left = (new_w - crop_size) / 2;
    let mut chw = vec![0.0_f32; out_len];
    for y in 0..crop_size {
        for x in 0..crop_size {
            let src_idx = ((top + y) * new_w + (left + x)) * 3;
            let dst_idx = y * crop_size + x;
            chw[dst_idx] = (resized[src_idx] - DINOV2_IMAGE_MEAN[0]) / DINOV2_IMAGE_STD[0];
            chw[plane + dst_idx] =
                (resized[src_idx + 1] - DINOV2_IMAGE_MEAN[1]) / DINOV2_IMAGE_STD[1];
            chw[2 * plane + dst_idx] =
                (resized[src_idx + 2] - DINOV2_IMAGE_MEAN[2]) / DINOV2_IMAGE_STD[2];
        }
    }
    Ok(chw)
}

// ============================================================================
// Unclamped 2D Bicubic Position-Embedding Interpolation
// ============================================================================

/// Keys cubic kernel (`a = -0.75`, matching PyTorch `F.interpolate(..., mode="bicubic")`).
#[inline]
fn cubic_weight_pytorch(x: f64) -> f64 {
    const A: f64 = -0.75;
    let ax = x.abs();
    if ax <= 1.0 {
        ((A + 2.0) * ax - (A + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        (((A * ax - 5.0 * A) * ax) + 8.0 * A) * ax - 4.0 * A
    } else {
        0.0
    }
}

/// Build separable 1D bicubic weights (`align_corners=False`, `antialias=False`, unclamped) for
/// resizing `src_len -> dst_len` (matching HuggingFace `Dinov2Embeddings` / PyTorch
/// `F.interpolate(..., mode="bicubic", align_corners=False)` with 4-tap Keys kernel `a = -0.75`).
fn build_unclamped_bicubic_taps(src_len: usize, dst_len: usize) -> Vec<Vec<(usize, f64)>> {
    let scale = (src_len as f64) / (dst_len as f64);
    let support_scale = 1.0_f64;
    let radius = 2.0 * support_scale;
    let inv_scale = 1.0 / support_scale;

    let mut table = Vec::with_capacity(dst_len);
    for dst_i in 0..dst_len {
        let center = ((dst_i as f64) + 0.5) * scale - 0.5;
        let left = (center - radius).floor() as isize;
        let right = (center + radius).ceil() as isize;
        let mut taps = Vec::with_capacity((right - left + 1).max(1) as usize);
        let mut w_sum = 0.0_f64;
        for src_i in left..=right {
            let w = cubic_weight_pytorch(((src_i as f64) - center) * inv_scale);
            if w != 0.0 {
                let clamped = src_i.clamp(0, (src_len - 1) as isize) as usize;
                taps.push((clamped, w));
                w_sum += w;
            }
        }
        if w_sum.abs() > 1e-12 {
            for (_, w) in &mut taps {
                *w /= w_sum;
            }
        } else {
            let nearest = center.round().clamp(0.0, (src_len - 1) as f64) as usize;
            taps.clear();
            taps.push((nearest, 1.0));
        }
        table.push(taps);
    }
    table
}

/// Interpolate DINOv2 `embeddings.position_embeddings` from `[1, 1 + src_grid^2, hidden_size]`
/// to `[1, 1 + dst_grid^2, hidden_size]`.
///
/// - Token `0` (CLS position embedding) is preserved verbatim.
/// - Patch tokens `1..1 + src_grid^2` are reshaped to `[src_grid, src_grid, hidden_size]` and
///   resized to `[dst_grid, dst_grid, hidden_size]` via unclamped separable 2D bicubic
///   interpolation (`align_corners=False`, `antialias=False`, matching HuggingFace
///   `Dinov2Embeddings`; exact identity when `src_grid == dst_grid`).
pub fn interpolate_dinov2_pos_embeddings(
    src_pos: &[f32],
    src_grid: usize,
    dst_grid: usize,
    hidden_size: usize,
) -> Result<Vec<f32>> {
    if src_grid == 0 || dst_grid == 0 || hidden_size == 0 {
        return Err(EvalError::Config(format!(
            "invalid DINOv2 position embedding grid dimensions: src_grid={src_grid}, dst_grid={dst_grid}, hidden={hidden_size}"
        )));
    }
    let src_tokens = src_grid
        .checked_mul(src_grid)
        .and_then(|p| p.checked_add(1))
        .ok_or_else(|| EvalError::Config("DINOv2 src position grid overflow".into()))?;
    let expected_len = src_tokens
        .checked_mul(hidden_size)
        .ok_or_else(|| EvalError::Config("DINOv2 src position embedding length overflow".into()))?;
    if src_pos.len() != expected_len {
        return Err(EvalError::Config(format!(
            "DINOv2 position_embeddings length {} != expected {} ((1 + {src_grid}^2) * {hidden_size})",
            src_pos.len(),
            expected_len
        )));
    }
    if src_grid == dst_grid {
        return Ok(src_pos.to_vec());
    }

    let dst_patches = dst_grid
        .checked_mul(dst_grid)
        .ok_or_else(|| EvalError::Config("DINOv2 dst position grid overflow".into()))?;
    let dst_len = (1 + dst_patches)
        .checked_mul(hidden_size)
        .ok_or_else(|| EvalError::Config("DINOv2 dst position embedding length overflow".into()))?;

    let mut out = vec![0.0_f32; dst_len];
    // Copy CLS position embedding verbatim.
    out[..hidden_size].copy_from_slice(&src_pos[..hidden_size]);

    let patches = &src_pos[hidden_size..];
    let h_taps = build_unclamped_bicubic_taps(src_grid, dst_grid);
    let v_taps = build_unclamped_bicubic_taps(src_grid, dst_grid);

    // Horizontal pass: [src_grid, src_grid, D] -> [src_grid, dst_grid, D]
    let mut tmp = vec![0.0_f64; src_grid * dst_grid * hidden_size];
    for sy in 0..src_grid {
        for (dx, taps) in h_taps.iter().enumerate() {
            let dst_base = (sy * dst_grid + dx) * hidden_size;
            for &(sx, w) in taps {
                let src_base = (sy * src_grid + sx) * hidden_size;
                for c in 0..hidden_size {
                    tmp[dst_base + c] += f64::from(patches[src_base + c]) * w;
                }
            }
        }
    }

    // Vertical pass: [src_grid, dst_grid, D] -> [dst_grid, dst_grid, D]
    let out_patches = &mut out[hidden_size..];
    for (dy, taps) in v_taps.iter().enumerate() {
        for dx in 0..dst_grid {
            let dst_base = (dy * dst_grid + dx) * hidden_size;
            let mut acc = vec![0.0_f64; hidden_size];
            for &(sy, w) in taps {
                let src_base = (sy * dst_grid + dx) * hidden_size;
                for c in 0..hidden_size {
                    acc[c] += tmp[src_base + c] * w;
                }
            }
            for c in 0..hidden_size {
                out_patches[dst_base + c] = acc[c] as f32;
            }
        }
    }

    Ok(out)
}

// ============================================================================
// Tensor Dtype Conversion Helpers
// ============================================================================

fn decode_tensor_bytes_to_f32(bytes: &[u8], dtype: DType) -> Result<Vec<f32>> {
    match dtype {
        DType::F32 => {
            let (chunks, rem) = bytes.as_chunks::<4>();
            if !rem.is_empty() {
                return Err(EvalError::Config(format!(
                    "DINOv2 F32 tensor byte length {} is not divisible by 4",
                    bytes.len()
                )));
            }
            Ok(chunks
                .iter()
                .map(|&chunk| f32::from_le_bytes(chunk))
                .collect())
        }
        DType::Bf16 => {
            let (chunks, rem) = bytes.as_chunks::<2>();
            if !rem.is_empty() {
                return Err(EvalError::Config(format!(
                    "DINOv2 BF16 tensor byte length {} is not divisible by 2",
                    bytes.len()
                )));
            }
            Ok(chunks
                .iter()
                .map(|&chunk| f32::from_bits(u32::from(u16::from_le_bytes(chunk)) << 16))
                .collect())
        }
        DType::Fp16 => {
            let (chunks, rem) = bytes.as_chunks::<2>();
            if !rem.is_empty() {
                return Err(EvalError::Config(format!(
                    "DINOv2 FP16 tensor byte length {} is not divisible by 2",
                    bytes.len()
                )));
            }
            Ok(chunks
                .iter()
                .map(|&chunk| f16_bits_to_f32(u16::from_le_bytes(chunk)))
                .collect())
        }
        other => Err(EvalError::Config(format!(
            "unsupported DINOv2 floating-point tensor dtype `{other}`"
        ))),
    }
}

fn encode_f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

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
            w.linear(name, in_features, out_features)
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

fn f32_slice_to_host_tensor(
    values: &[f32],
    shape: DimVec,
    dtype: DType,
) -> strassen::Result<Tensor> {
    match dtype {
        DType::Bf16 => {
            let bytes = encode_f32_to_bf16_bytes(values);
            Tensor::from_host_bf16(&bytes, shape)
        }
        DType::F32 => Tensor::from_host_f32(values, shape),
        other => Err(strassen::Error::Unsupported(format!(
            "DINOv2 tensor conversion expects F32 or BF16, got {other}"
        ))),
    }
}

// ============================================================================
// DINOv2 Configuration (Auto-Detected from .safetensors Shapes & Keys)
// ============================================================================

/// Structural hyperparameters of a DINOv2 Vision Transformer (`Dinov2Model` /
/// `Dinov2WithRegistersModel`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dinov2Config {
    /// Target evaluation crop size in pixels (must be divisible by `patch_size`, e.g. `224`).
    pub image_size: usize,
    /// Shortest-edge resize target prior to center-cropping (`>= image_size`, e.g. `256` for
    /// `224x224` eval).
    pub resize_shortest_edge: usize,
    /// Patch size in pixels (`14` for all official DINOv2 ViT checkpoints).
    pub patch_size: usize,
    /// Input channel count (`3` for RGB).
    pub num_channels: usize,
    /// Transformer hidden dimension (`384`, `768`, `1024`, or `1536`).
    pub hidden_size: usize,
    /// MLP hidden dimension (`4 * hidden_size` for standard GELU MLP; SwiGLU inner projection dim
    /// where `weights_in` outputs `2 * intermediate_size`).
    pub intermediate_size: usize,
    /// Number of Transformer encoder blocks (`12` for base, `24` for large, `40` for giant).
    pub num_hidden_layers: usize,
    /// Multi-head self-attention head count (`hidden_size / 64` for all official DINOv2 models).
    pub num_attention_heads: usize,
    /// Number of register tokens (`0` for standard DINOv2, `4` for `dinov2-with-registers-*`).
    pub num_register_tokens: usize,
    /// Whether encoder MLPs use SwiGLU (`mlp.weights_in` + `mlp.weights_out`) instead of GELU
    /// (`mlp.fc1` + `mlp.fc2`).
    pub use_swiglu_ffn: bool,
    /// Whether attention Q/K/V projections include bias vectors (`true` for standard DINOv2).
    pub qkv_bias: bool,
    /// Whether patch projection conv includes a bias vector (`true` for standard DINOv2).
    pub patch_bias: bool,
    /// Grid side stored in the loaded `embeddings.position_embeddings` tensor (`37` for 518×518
    /// checkpoints, or `image_size / patch_size` after load-time interpolation).
    pub pos_grid_size: usize,
    /// LayerNorm epsilon (`1e-6`).
    pub layer_norm_eps: f32,
}

impl Dinov2Config {
    /// `facebook/dinov2-base` (ViT-B/14, `hidden=768`, `12` layers, `12` heads, `0` registers).
    pub fn dinov2_base() -> Self {
        Self {
            image_size: DEFAULT_DINOV2_IMAGE_SIZE,
            resize_shortest_edge: DEFAULT_DINOV2_RESIZE_SHORTEST_EDGE,
            patch_size: 14,
            num_channels: 3,
            hidden_size: 768,
            intermediate_size: 3072,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            num_register_tokens: 0,
            use_swiglu_ffn: false,
            qkv_bias: true,
            patch_bias: true,
            pos_grid_size: 16,
            layer_norm_eps: DINOV2_LAYER_NORM_EPS,
        }
    }

    /// `facebook/dinov2-large` (ViT-L/14, `hidden=1024`, `24` layers, `16` heads, `0` registers).
    pub fn dinov2_large() -> Self {
        Self {
            image_size: DEFAULT_DINOV2_IMAGE_SIZE,
            resize_shortest_edge: DEFAULT_DINOV2_RESIZE_SHORTEST_EDGE,
            patch_size: 14,
            num_channels: 3,
            hidden_size: 1024,
            intermediate_size: 4096,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            num_register_tokens: 0,
            use_swiglu_ffn: false,
            qkv_bias: true,
            patch_bias: true,
            pos_grid_size: 16,
            layer_norm_eps: DINOV2_LAYER_NORM_EPS,
        }
    }

    /// `facebook/dinov2-with-registers-base` (ViT-B/14 + 4 register tokens).
    pub fn dinov2_with_registers_base() -> Self {
        Self {
            num_register_tokens: 4,
            ..Self::dinov2_base()
        }
    }

    /// `facebook/dinov2-with-registers-large` (ViT-L/14 + 4 register tokens).
    pub fn dinov2_with_registers_large() -> Self {
        Self {
            num_register_tokens: 4,
            ..Self::dinov2_large()
        }
    }

    /// Tiny deterministic DINOv2 config for fast CPU unit tests (`16x16`, patch `4`, `hidden=16`,
    /// `2` layers, `2` heads).
    pub fn tiny_test(num_register_tokens: usize, use_swiglu_ffn: bool) -> Self {
        Self {
            image_size: 16,
            resize_shortest_edge: 16,
            patch_size: 4,
            num_channels: 3,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_register_tokens,
            use_swiglu_ffn,
            qkv_bias: true,
            patch_bias: true,
            pos_grid_size: 4,
            layer_norm_eps: DINOV2_LAYER_NORM_EPS,
        }
    }

    /// Validate structural invariants (non-zero sizes, exact patch & head divisibility).
    pub fn validate(&self) -> Result<()> {
        if self.image_size == 0
            || self.resize_shortest_edge < self.image_size
            || self.patch_size == 0
            || !self.image_size.is_multiple_of(self.patch_size)
            || self.num_channels == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_attention_heads)
            || self.pos_grid_size == 0
        {
            return Err(EvalError::Config(format!(
                "invalid Dinov2Config: image_size={}, resize={}, patch={}, ch={}, hidden={}, inter={}, layers={}, heads={}, regs={}, pos_grid={}",
                self.image_size,
                self.resize_shortest_edge,
                self.patch_size,
                self.num_channels,
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.num_attention_heads,
                self.num_register_tokens,
                self.pos_grid_size,
            )));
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
        1 + self.num_register_tokens + self.num_patches()
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Auto-detect [`Dinov2Config`] directly from a normalized `.safetensors` tensor map (no
    /// `config.json` required!).
    ///
    /// - Detects `hidden_size`, `num_channels`, `patch_size` from
    ///   `embeddings.patch_embeddings.projection.weight`.
    /// - Detects `pos_grid_size` from `embeddings.position_embeddings` (`sqrt(n_pos - 1)`).
    /// - Detects `num_register_tokens` from `embeddings.register_tokens` when present.
    /// - Detects `num_hidden_layers` from the maximum `encoder.layer.{i}.*` index.
    /// - Detects `use_swiglu_ffn` and `intermediate_size` from `encoder.layer.0.mlp.{fc1,weights_in}.weight`.
    /// - When `eval_image_size_override` is `None`: standard `518x518` (`37x37`, `patch=14`)
    ///   checkpoints default to `image_size=224, resize_shortest_edge=256` (exact HuggingFace
    ///   `BitImageProcessor` eval setting); other grid sizes default to their native size
    ///   (`pos_grid_size * patch_size`).
    pub fn infer_from_tensors(
        map: &TensorMap,
        eval_image_size_override: Option<usize>,
    ) -> Result<Self> {
        let mut cfg = Self::dinov2_base();
        let mut found_patch = false;
        let mut found_pos = false;
        let mut found_mlp = false;
        let mut inferred_hidden: Option<usize> = None;
        let mut max_layer: Option<usize> = None;

        let check_hidden = |slot: &mut Option<usize>, h: usize, key: &str| -> Result<()> {
            if let Some(prev) = *slot {
                if prev != h {
                    return Err(EvalError::Config(format!(
                        "DINOv2 hidden_size mismatch on `{key}`: got {h}, previously inferred {prev}"
                    )));
                }
            } else {
                *slot = Some(h);
            }
            Ok(())
        };

        cfg.patch_bias = map.contains_key("embeddings.patch_embeddings.projection.bias");
        cfg.qkv_bias = map.contains_key("encoder.layer.0.attention.attention.query.bias");
        cfg.num_register_tokens = 0;
        cfg.use_swiglu_ffn = false;

        for (key, (_bytes, shape, _dtype)) in map {
            match (key.as_str(), shape.as_slice()) {
                ("embeddings.patch_embeddings.projection.weight", &[h, ch, kh, kw]) => {
                    if kh != kw {
                        return Err(EvalError::Config(format!(
                            "DINOv2 patch projection must be square, got {kh}x{kw}"
                        )));
                    }
                    check_hidden(&mut inferred_hidden, h, key)?;
                    cfg.hidden_size = h;
                    cfg.num_channels = ch;
                    cfg.patch_size = kh;
                    found_patch = true;
                }
                ("embeddings.position_embeddings", &[1, n_pos, h])
                | ("embeddings.position_embeddings", &[n_pos, h]) => {
                    if n_pos <= 1 {
                        return Err(EvalError::Config(format!(
                            "DINOv2 position_embeddings must have > 1 token, got {n_pos}"
                        )));
                    }
                    let patches = n_pos - 1;
                    let grid = (patches as f64).sqrt().round() as usize;
                    if grid * grid != patches {
                        return Err(EvalError::Config(format!(
                            "DINOv2 position_embeddings patch count {patches} is not a perfect square"
                        )));
                    }
                    check_hidden(&mut inferred_hidden, h, key)?;
                    cfg.pos_grid_size = grid;
                    cfg.hidden_size = h;
                    found_pos = true;
                }
                ("embeddings.register_tokens", &[1, r, h])
                | ("embeddings.register_tokens", &[r, h]) => {
                    check_hidden(&mut inferred_hidden, h, key)?;
                    cfg.num_register_tokens = r;
                }
                ("encoder.layer.0.mlp.fc1.weight", &[inter, h]) => {
                    check_hidden(&mut inferred_hidden, h, key)?;
                    cfg.intermediate_size = inter;
                    cfg.hidden_size = h;
                    cfg.use_swiglu_ffn = false;
                    found_mlp = true;
                }
                ("encoder.layer.0.mlp.weights_in.weight", &[two_inter, h]) => {
                    if !two_inter.is_multiple_of(2) || two_inter == 0 {
                        return Err(EvalError::Config(format!(
                            "DINOv2 SwiGLU weights_in out dim must be positive and even, got {two_inter}"
                        )));
                    }
                    check_hidden(&mut inferred_hidden, h, key)?;
                    cfg.intermediate_size = two_inter / 2;
                    cfg.hidden_size = h;
                    cfg.use_swiglu_ffn = true;
                    found_mlp = true;
                }
                _ => {}
            }
            if let Some(idx) = key
                .strip_prefix("encoder.layer.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(s, _)| s.parse::<usize>().ok())
            {
                max_layer = Some(max_layer.map_or(idx, |m| m.max(idx)));
            }
        }

        if !found_patch {
            return Err(EvalError::Config(
                "DINOv2 safetensors missing `embeddings.patch_embeddings.projection.weight`".into(),
            ));
        }
        if !found_pos {
            return Err(EvalError::Config(
                "DINOv2 safetensors missing `embeddings.position_embeddings`".into(),
            ));
        }
        if !found_mlp {
            return Err(EvalError::Config(
                "DINOv2 safetensors missing `encoder.layer.0.mlp.{fc1,weights_in}.weight`".into(),
            ));
        }
        let Some(last_layer) = max_layer else {
            return Err(EvalError::Config(
                "DINOv2 safetensors contains zero `encoder.layer.*` blocks".into(),
            ));
        };
        cfg.num_hidden_layers = last_layer + 1;
        cfg.num_attention_heads = infer_dinov2_heads(cfg.hidden_size);

        let native_size = cfg
            .pos_grid_size
            .checked_mul(cfg.patch_size)
            .ok_or_else(|| EvalError::Config("DINOv2 native image size overflow".into()))?;
        let eval_size = match eval_image_size_override {
            Some(sz) => sz,
            None if native_size == 518 && cfg.patch_size == 14 => DEFAULT_DINOV2_IMAGE_SIZE,
            None => native_size,
        };
        cfg.image_size = eval_size;
        cfg.resize_shortest_edge = if eval_size == DEFAULT_DINOV2_IMAGE_SIZE {
            DEFAULT_DINOV2_RESIZE_SHORTEST_EDGE
        } else {
            eval_size
        };

        cfg.validate()?;
        Ok(cfg)
    }
}

fn infer_dinov2_heads(hidden_size: usize) -> usize {
    match hidden_size {
        384 => 6,
        768 => 12,
        1024 => 16,
        1536 => 24,
        h if h.is_multiple_of(64) && h >= 64 => h / 64,
        h if h.is_multiple_of(8) && h >= 16 => h / 8,
        _ => 1,
    }
}

// ============================================================================
// Native Strassen DINOv2 Encoder Blocks
// ============================================================================

#[derive(Debug)]
struct Dinov2Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    out_proj: Linear,
    attn: Attention,
}

impl Dinov2Attention {
    fn load(
        w: &WeightLoader,
        hidden_size: usize,
        num_heads: usize,
        qkv_bias: bool,
        dtype: DType,
    ) -> strassen::Result<Self> {
        let head_dim = hidden_size / num_heads;
        let qkv = w.pp("attention");
        Ok(Self {
            query: load_linear_dtype(&qkv, "query", hidden_size, hidden_size, qkv_bias, dtype)?,
            key: load_linear_dtype(&qkv, "key", hidden_size, hidden_size, qkv_bias, dtype)?,
            value: load_linear_dtype(&qkv, "value", hidden_size, hidden_size, qkv_bias, dtype)?,
            out_proj: load_linear_dtype(
                &w.pp("output"),
                "dense",
                hidden_size,
                hidden_size,
                true,
                dtype,
            )?,
            attn: Attention::new(num_heads, head_dim),
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let (n, seq, hidden) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        let (h, hd) = (self.attn.heads, self.attn.head_dim);
        ctx.scoped_out([n, seq, hidden], x.dtype(), |s, out| {
            let flat = x.view([n * seq, hidden])?;
            let q = self.query.forward(s, &flat)?.view([n, seq, h, hd])?;
            let k = self.key.forward(s, &flat)?.view([n, seq, h, hd])?;
            let v = self.value.forward(s, &flat)?.view([n, seq, h, hd])?;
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
enum Dinov2Mlp {
    Gelu {
        fc1: Linear,
        fc2: Linear,
    },
    SwiGlu {
        weights_in: Linear,
        weights_out: Linear,
    },
}

impl Dinov2Mlp {
    fn load(
        w: &WeightLoader,
        hidden_size: usize,
        intermediate_size: usize,
        use_swiglu_ffn: bool,
        dtype: DType,
    ) -> strassen::Result<Self> {
        if use_swiglu_ffn {
            Ok(Self::SwiGlu {
                weights_in: load_linear_dtype(
                    w,
                    "weights_in",
                    hidden_size,
                    2 * intermediate_size,
                    true,
                    dtype,
                )?,
                weights_out: load_linear_dtype(
                    w,
                    "weights_out",
                    intermediate_size,
                    hidden_size,
                    true,
                    dtype,
                )?,
            })
        } else {
            Ok(Self::Gelu {
                fc1: load_linear_dtype(w, "fc1", hidden_size, intermediate_size, true, dtype)?,
                fc2: load_linear_dtype(w, "fc2", intermediate_size, hidden_size, true, dtype)?,
            })
        }
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        ctx.scoped_out(x.dim_vec(), x.dtype(), |s, out| match self {
            Self::Gelu { fc1, fc2 } => {
                let h = fc1.forward(s, x)?;
                let act = match nn::gelu(s, &h) {
                    Ok(t) => t,
                    Err(strassen::Error::Kernel(_)) => nn::gelu_tanh(s, &h)?,
                    Err(e) => return Err(e),
                };
                fc2.forward_into(s, &act, out)
            }
            Self::SwiGlu {
                weights_in,
                weights_out,
            } => {
                let h = weights_in.forward(s, x)?;
                // HF Dinov2SwiGLUFFN: x1, x2 = chunk(2); silu(x1) * x2 => gate_first = true.
                let act = nn::swiglu(s, &h, true)?;
                weights_out.forward_into(s, &act, out)
            }
        })
    }
}

#[derive(Debug)]
struct Dinov2EncoderLayer {
    norm1: LayerNorm,
    attention: Dinov2Attention,
    layer_scale1: LayerScale,
    norm2: LayerNorm,
    mlp: Dinov2Mlp,
    layer_scale2: LayerScale,
}

impl Dinov2EncoderLayer {
    fn load(cfg: &Dinov2Config, dtype: DType, w: &WeightLoader) -> strassen::Result<Self> {
        Ok(Self {
            norm1: load_layer_norm_dtype(
                w,
                "norm1",
                cfg.hidden_size,
                cfg.layer_norm_eps,
                true,
                dtype,
            )?,
            attention: Dinov2Attention::load(
                &w.pp("attention"),
                cfg.hidden_size,
                cfg.num_attention_heads,
                cfg.qkv_bias,
                dtype,
            )?,
            layer_scale1: w.layer_scale_dtype("layer_scale1.lambda1", cfg.hidden_size, dtype)?,
            norm2: load_layer_norm_dtype(
                w,
                "norm2",
                cfg.hidden_size,
                cfg.layer_norm_eps,
                true,
                dtype,
            )?,
            mlp: Dinov2Mlp::load(
                &w.pp("mlp"),
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.use_swiglu_ffn,
                dtype,
            )?,
            layer_scale2: w.layer_scale_dtype("layer_scale2.lambda1", cfg.hidden_size, dtype)?,
        })
    }

    fn forward_in_place(&self, ctx: &StepCtx, x: &mut Tensor) -> strassen::Result<()> {
        ctx.scope(|s| {
            let n1 = self.norm1.forward(s, x)?;
            let attn_out = self.attention.forward(s, &n1)?;
            self.layer_scale1.apply_residual_in_place(s, x, &attn_out)
        })?;
        ctx.scope(|s| {
            let n2 = self.norm2.forward(s, x)?;
            let mlp_out = self.mlp.forward(s, &n2)?;
            self.layer_scale2.apply_residual_in_place(s, x, &mlp_out)
        })
    }
}

#[derive(Debug)]
struct Dinov2Inner {
    cls_token: WeightTensor,
    register_tokens: Option<WeightTensor>,
    patch_embedding: Conv2d,
    position_embeddings: WeightTensor,
    layers: Vec<Dinov2EncoderLayer>,
    layernorm: LayerNorm,
}

impl Dinov2Inner {
    fn load(cfg: &Dinov2Config, dtype: DType, w: &WeightLoader) -> strassen::Result<Self> {
        let emb = w.pp("embeddings");
        let cls_token = emb.tensor_dtype("cls_token", [1, 1, cfg.hidden_size], dtype)?;
        let register_tokens = if cfg.num_register_tokens > 0 {
            Some(emb.tensor_dtype(
                "register_tokens",
                [1, cfg.num_register_tokens, cfg.hidden_size],
                dtype,
            )?)
        } else {
            None
        };
        let patch_embedding = load_conv2d_dtype(
            &emb.pp("patch_embeddings"),
            "projection",
            Conv2dConfig::new(
                cfg.num_channels,
                cfg.hidden_size,
                (cfg.patch_size, cfg.patch_size),
            )
            .with_stride((cfg.patch_size, cfg.patch_size))
            .with_bias(cfg.patch_bias),
            dtype,
        )?;
        let pos_tokens = 1 + cfg.pos_grid_size * cfg.pos_grid_size;
        let position_embeddings =
            emb.tensor_dtype("position_embeddings", [1, pos_tokens, cfg.hidden_size], dtype)?;

        let enc = w.pp("encoder");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Dinov2EncoderLayer::load(
                cfg,
                dtype,
                &enc.pp(format!("layer.{i}")),
            )?);
        }
        let layernorm = load_layer_norm_dtype(
            w,
            "layernorm",
            cfg.hidden_size,
            cfg.layer_norm_eps,
            true,
            dtype,
        )?;

        Ok(Self {
            cls_token,
            register_tokens,
            patch_embedding,
            position_embeddings,
            layers,
            layernorm,
        })
    }
}

#[derive(Debug)]
struct Dinov2VisionTower {
    config: Dinov2Config,
    dtype: DType,
    inner: PinnedModule<Dinov2Inner>,
}

impl Dinov2VisionTower {
    fn load(config: Dinov2Config, dtype: DType, w: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let inner = w
            .pinned_group("dinov2_vision_tower", |g| {
                Dinov2Inner::load(&config, dtype, g)
            })
            .map_err(|e| EvalError::Metric(format!("failed to load DINOv2 vision weights: {e}")))?;
        let _ = w.finish_manifest();
        Ok(Self {
            config,
            dtype,
            inner,
        })
    }

    /// Encode one preprocessed NCHW `[1, 3, image_size, image_size]` buffer and return the raw
    /// unnormalized post-`layernorm` CLS feature vector (`[hidden_size]`).
    fn encode_preprocessed(&self, ctx: &StepCtx, pixel_values_f32: &[f32]) -> Result<Vec<f32>> {
        let img_sz = self.config.image_size;
        let dst_grid = self.config.grid_size();
        let num_patches = self.config.num_patches();
        let num_tokens = self.config.num_tokens();
        let hidden = self.config.hidden_size;
        let shape = DimVec::from_slice(&[1, self.config.num_channels, img_sz, img_sz])
            .map_err(|e| EvalError::Metric(e.to_string()))?;

        let host_px = f32_slice_to_host_tensor(pixel_values_f32, shape, self.dtype)
            .map_err(|e| EvalError::Metric(e.to_string()))?
            .with_layout(Layout::Nchw);

        let cls_f32 = self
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
                    let cls = v.cls_token.as_tensor().view([1, 1, hidden])?;
                    // Exact HF Dinov2Embeddings / Dinov2WithRegistersEmbeddings order:
                    // 1. cat([cls, patches], dim=1)
                    // 2. add interpolated position_embeddings to [cls, patches]
                    // 3. insert register_tokens right after cls and before patches (no pos emb on registers)
                    let mut cls_and_patches = Tensor::cat(s, &[&cls, &patches], 1)?;

                    if self.config.pos_grid_size == dst_grid {
                        let pos = v.position_embeddings.as_tensor().view([
                            1,
                            1 + num_patches,
                            hidden,
                        ])?;
                        nn::add_in_place(s, &mut cls_and_patches, &pos)?;
                    } else {
                        // Programmatic fallback when WeightLoader carries un-interpolated pos_emb.
                        let pos_host = s.to_host_f32(v.position_embeddings.as_tensor())?;
                        let interp = interpolate_dinov2_pos_embeddings(
                            &pos_host,
                            self.config.pos_grid_size,
                            dst_grid,
                            hidden,
                        )
                        .map_err(|e| strassen::Error::Config(e.to_string()))?;
                        let pos_shape = DimVec::from_slice(&[1, 1 + num_patches, hidden])?;
                        let host_pos = f32_slice_to_host_tensor(&interp, pos_shape, self.dtype)?;
                        let mut dev_pos = s.alloc(pos_shape, self.dtype)?;
                        nn::copy_into(s, &host_pos, &mut dev_pos)?;
                        nn::add_in_place(s, &mut cls_and_patches, &dev_pos)?;
                    }

                    if let Some(ref regs) = v.register_tokens {
                        let cls_tok = cls_and_patches.narrow(1, 0, 1)?.contiguous(s)?;
                        let patch_toks = cls_and_patches.narrow(1, 1, num_patches)?.contiguous(s)?;
                        let reg_toks = regs
                            .as_tensor()
                            .view([1, self.config.num_register_tokens, hidden])?;
                        let full = Tensor::cat(s, &[&cls_tok, &reg_toks, &patch_toks], 1)?;
                        nn::copy_into(s, &full, &mut cur)
                    } else {
                        nn::copy_into(s, &cls_and_patches, &mut cur)
                    }
                })?;

                for layer in &v.layers {
                    layer.forward_in_place(ctx, &mut cur)?;
                }

                // Final layernorm over CLS token (exact equivalence to layernorm(cur)[:, 0, :] since
                // LayerNorm operates independently per token along the last dimension).
                let cls_normed = ctx.scoped_out([1, hidden], self.dtype, |s, out| {
                    let cls = cur.narrow(1, 0, 1)?.contiguous(s)?.view([1, hidden])?;
                    let normed = v.layernorm.forward(s, &cls)?;
                    nn::copy_into(s, &normed, out)
                })?;
                ctx.to_host_f32(&cls_normed)
            })
            .map_err(|e| EvalError::Metric(format!("DINOv2 vision forward failed: {e}")))?;

        for &val in &cls_f32 {
            if !val.is_finite() {
                return Err(EvalError::Metric(
                    "DINOv2 forward produced non-finite activation".into(),
                ));
            }
        }
        Ok(cls_f32)
    }
}

// ============================================================================
// High-Level NativeDinov2Scorer
// ============================================================================

/// Pure-Rust Strassen DINOv2 Vision Encoder & Subject Consistency Scorer.
///
/// - [`NativeDinov2Scorer::extract_features`]: raw unnormalized post-`layernorm` CLS vector
///   (used for DINOv2-FID & DINOv2-KID).
/// - [`NativeDinov2Scorer::embed_image`]: L2-normalized unit-sphere CLS embedding.
/// - [`NativeDinov2Scorer::dinov2_i`]: cosine similarity between reference and output image
///   (DreamBench++ / subject consistency).
/// - [`NativeDinov2Scorer::dinov2_video_consistency`]: VBench / VBench-2.0 temporal subject
///   consistency across sampled video keyframes.
#[derive(Debug)]
pub struct NativeDinov2Scorer {
    label: String,
    vision: Dinov2VisionTower,
    engine: Arc<Engine>,
    scratch_bytes: usize,
}

impl NativeDinov2Scorer {
    /// Construct from an already-built Strassen [`WeightLoader`] (ideal for synthetic tests and
    /// programmatic callers).
    pub fn from_strassen_weights(
        wl: &WeightLoader,
        cfg: Dinov2Config,
        dtype: DType,
        engine: Arc<Engine>,
    ) -> Result<Self> {
        if engine.is_cuda() && dtype != DType::Bf16 {
            return Err(EvalError::Config(format!(
                "CUDA DINOv2 execution requires BF16 weights, got {dtype}"
            )));
        }
        let vision = Dinov2VisionTower::load(cfg, dtype, wl)?;
        let reg_suffix = if vision.config.num_register_tokens > 0 {
            format!("-reg{}", vision.config.num_register_tokens)
        } else {
            String::new()
        };
        let label = format!(
            "strassen:dinov2(vit-p{}-h{}-l{}{})",
            vision.config.patch_size,
            vision.config.hidden_size,
            vision.config.num_hidden_layers,
            reg_suffix
        );
        Ok(Self {
            label,
            vision,
            engine,
            scratch_bytes: DEFAULT_DINOV2_SCRATCH_BYTES,
        })
    }

    /// Load a HuggingFace `facebook/dinov2-*` or `facebook/dinov2-with-registers-*` `.safetensors`
    /// checkpoint directly on `engine` (zero `config.json` required!).
    pub fn from_safetensors_file(path: &Path, engine: Arc<Engine>) -> Result<Self> {
        Self::from_safetensors_file_with_image_size(path, None, engine)
    }

    /// Load a DINOv2 `.safetensors` checkpoint with an explicit target evaluation `image_size`
    /// override (e.g. `Some(224)` or `Some(518)`). Position embeddings are bicubic-interpolated
    /// once at load time in full `f64`/`f32` precision before BF16 upload.
    pub fn from_safetensors_file_with_image_size(
        path: &Path,
        eval_image_size_override: Option<usize>,
        engine: Arc<Engine>,
    ) -> Result<Self> {
        let raw = parse_safetensors_file_with_limit(path, None, MAX_DINOV2_SAFETENSORS_BYTES)?;
        let mut map = normalize_dinov2_keys(raw)?;
        let mut cfg = Dinov2Config::infer_from_tensors(&map, eval_image_size_override)?;

        // Interpolate 2D position embeddings once at load time in full precision before BF16 cast.
        let dst_grid = cfg.grid_size();
        if cfg.pos_grid_size != dst_grid {
            let (bytes, _shape, dt) = map
                .get("embeddings.position_embeddings")
                .ok_or_else(|| {
                    EvalError::Config(
                        "DINOv2 safetensors missing `embeddings.position_embeddings`".into(),
                    )
                })?;
            let src_f32 = decode_tensor_bytes_to_f32(bytes, *dt)?;
            let interp_f32 = interpolate_dinov2_pos_embeddings(
                &src_f32,
                cfg.pos_grid_size,
                dst_grid,
                cfg.hidden_size,
            )?;
            let new_tokens = 1 + dst_grid * dst_grid;
            let new_shape = DimVec::from_slice(&[1, new_tokens, cfg.hidden_size])
                .map_err(|e| EvalError::Config(format!("invalid interpolated pos shape: {e}")))?;
            let mut f32_bytes = Vec::with_capacity(interp_f32.len() * 4);
            for &v in &interp_f32 {
                f32_bytes.extend_from_slice(&v.to_le_bytes());
            }
            map.insert(
                "embeddings.position_embeddings".to_owned(),
                (f32_bytes, new_shape, DType::F32),
            );
            cfg.pos_grid_size = dst_grid;
        }

        // Keep full F32 precision on CPU so CPU embeddings match upstream FP32 references;
        // downcast to BF16 only when running on CUDA BF16.
        if engine.is_cuda() {
            convert_float_tensors_to_bf16(&mut map);
        } else {
            convert_float_tensors_to_f32(&mut map);
        }
        let default_dtype = if engine.is_cuda() {
            DType::Bf16
        } else {
            DType::F32
        };
        let dtype = map
            .get("embeddings.patch_embeddings.projection.weight")
            .map(|(_, _, dt)| *dt)
            .unwrap_or(default_dtype);
        let wl = WeightLoader::from_host_bytes_on_engine(engine.clone(), map)
            .map_err(|e| EvalError::Metric(format!("failed to load DINOv2 weights: {e}")))?;
        Self::from_strassen_weights(&wl, cfg, dtype, engine)
    }

    /// Override scratch workspace size (bytes) allocated per Strassen forward pass.
    pub fn with_scratch_bytes(mut self, scratch_bytes: usize) -> Self {
        self.scratch_bytes = scratch_bytes.max(1024 * 1024);
        self
    }

    /// Borrow the loaded [`Dinov2Config`].
    pub fn config(&self) -> &Dinov2Config {
        &self.vision.config
    }

    /// Backend identifier string for protocol provenance.
    pub fn backend_label(&self) -> &str {
        &self.label
    }

    /// Allocate a reusable Strassen [`StepCtx`] sized for this DINOv2 encoder so batch / video
    /// callers can amortize scratch buffer allocation across frames via [`Self::extract_features_with_ctx`].
    pub fn new_step_ctx(&self) -> Result<StepCtx> {
        StepCtx::with_engine(self.engine.clone(), self.scratch_bytes)
            .map_err(|e| EvalError::Metric(format!("DINOv2 StepCtx init failed: {e}")))
    }

    /// Extract the raw unnormalized post-`layernorm` CLS feature vector (`[hidden_size]`),
    /// reusing a caller-owned [`StepCtx`] across multiple images (`ctx.begin_step()` resets scratch
    /// between calls).
    pub fn extract_features_with_ctx(&self, ctx: &StepCtx, rgb: &RgbImage) -> Result<Vec<f32>> {
        rgb.validate()?;
        let pre = preprocess_dinov2_image_rgb_u8(
            &rgb.data,
            rgb.width,
            rgb.height,
            self.vision.config.resize_shortest_edge,
            self.vision.config.image_size,
        )?;
        let _ = ctx.begin_step();
        self.vision.encode_preprocessed(ctx, &pre)
    }

    /// Extract the raw unnormalized post-`layernorm` CLS feature vector (`[hidden_size]`),
    /// suitable for DINOv2-FID and DINOv2-KID population drift computation.
    pub fn extract_features(&self, rgb: &RgbImage) -> Result<Vec<f32>> {
        let ctx = self.new_step_ctx()?;
        self.extract_features_with_ctx(&ctx, rgb)
    }

    /// Extract the L2-normalized unit-sphere CLS embedding vector (`[hidden_size]`).
    pub fn embed_image(&self, rgb: &RgbImage) -> Result<Vec<f32>> {
        let raw = self.extract_features(rgb)?;
        let raw_f64: Vec<f64> = raw.iter().map(|&v| f64::from(v)).collect();
        let normed = l2_normalize_f64(&raw_f64)?;
        Ok(normed.into_iter().map(|v| v as f32).collect())
    }

    /// Compute **DINOv2-I**: L2-normalized CLS cosine similarity in `[-1.0, 1.0]` between
    /// `reference` and `output` (rounded to 4 decimal places).
    pub fn dinov2_i(&self, reference: &RgbImage, output: &RgbImage) -> Result<f64> {
        let ctx = self.new_step_ctx()?;
        let emb_ref: Vec<f64> = self
            .extract_features_with_ctx(&ctx, reference)?
            .into_iter()
            .map(f64::from)
            .collect();
        let emb_out: Vec<f64> = self
            .extract_features_with_ctx(&ctx, output)?
            .into_iter()
            .map(f64::from)
            .collect();
        clip_cosine_similarity(&emb_ref, &emb_out)
    }

    /// Compute **DINOv2 Video Subject Consistency** across sampled keyframes (VBench / VBench-2.0
    /// standard formulation):
    ///
    /// $$\frac{1}{T - 1} \sum_{t=1}^{T-1} \frac{1}{2} \left(\cos(d_0, d_t) + \cos(d_{t-1}, d_t)\right)$$
    ///
    /// - Returns `Ok(1.0)` for a single frame (`T == 1`), matching `compute_video_frame_metrics`.
    /// - Returns `Err` if `frames` is empty.
    pub fn dinov2_video_consistency(&self, frames: &[RgbImage]) -> Result<f64> {
        if frames.is_empty() {
            return Err(EvalError::Metric(
                "dinov2_video_consistency requires at least 1 keyframe".into(),
            ));
        }
        if frames.len() == 1 {
            frames[0].validate()?;
            return Ok(1.0);
        }
        let ctx = self.new_step_ctx()?;
        let mut embs: Vec<Vec<f64>> = Vec::with_capacity(frames.len());
        for frame in frames {
            let raw = self.extract_features_with_ctx(&ctx, frame)?;
            let raw_f64: Vec<f64> = raw.into_iter().map(f64::from).collect();
            embs.push(l2_normalize_f64(&raw_f64)?);
        }
        Ok(dinov2_video_consistency_from_unit_embs(&embs))
    }
}

fn dinov2_video_consistency_from_unit_embs(embs: &[Vec<f64>]) -> f64 {
    if embs.len() <= 1 {
        return 1.0;
    }
    let transitions = embs.len() - 1;
    let mut sum = 0.0_f64;
    for t in 1..embs.len() {
        let dot_first: f64 = embs[0]
            .iter()
            .zip(embs[t].iter())
            .map(|(&a, &b)| a * b)
            .sum::<f64>()
            .clamp(-1.0, 1.0);
        let dot_prev: f64 = embs[t - 1]
            .iter()
            .zip(embs[t].iter())
            .map(|(&a, &b)| a * b)
            .sum::<f64>()
            .clamp(-1.0, 1.0);
        sum += 0.5 * (dot_first + dot_prev);
    }
    let mean = (sum / (transitions as f64)).clamp(-1.0, 1.0);
    (mean * 10_000.0).round() / 10_000.0
}

impl SubjectSimilarityScorer for NativeDinov2Scorer {
    fn name(&self) -> &str {
        &self.label
    }

    fn score_subject_pair(&self, reference: &RgbImage, candidate: &RgbImage) -> Result<f64> {
        self.dinov2_i(reference, candidate)
    }
}

/// Normalize HuggingFace `Dinov2Model` / `Dinov2WithRegistersModel` / `Dinov2ForImageClassification`
/// tensor keys and canonicalize 1D/2D embedding token shapes to 3D `[1, N, D]`.
fn normalize_dinov2_keys(raw: TensorMap) -> Result<TensorMap> {
    let mut out = BTreeMap::new();
    for (raw_key, (bytes, mut shape, dtype)) in raw {
        let stripped = raw_key
            .strip_prefix("dinov2.")
            .or_else(|| raw_key.strip_prefix("model."))
            .unwrap_or(raw_key.as_str());

        // Skip unused mask tokens or downstream classification heads.
        if stripped == "embeddings.mask_token"
            || stripped.starts_with("classifier.")
            || stripped.starts_with("head.")
        {
            continue;
        }

        // Support official DINOv2 / timm SwiGLU key aliases (`mlp.w12` -> `mlp.weights_in`, `mlp.w3` -> `mlp.weights_out`).
        let key = stripped
            .replace(".mlp.w12.", ".mlp.weights_in.")
            .replace(".mlp.w3.", ".mlp.weights_out.");

        // Canonicalize token shapes to 3D `[1, N, D]`.
        match (key.as_str(), shape.as_slice()) {
            ("embeddings.cls_token", &[h]) | ("embeddings.cls_token", &[1, h]) => {
                shape = DimVec::from_slice(&[1, 1, h]).map_err(|e| {
                    EvalError::Config(format!("invalid cls_token shape: {e}"))
                })?;
            }
            ("embeddings.register_tokens", &[r, h]) => {
                shape = DimVec::from_slice(&[1, r, h]).map_err(|e| {
                    EvalError::Config(format!("invalid register_tokens shape: {e}"))
                })?;
            }
            ("embeddings.position_embeddings", &[n, h]) => {
                shape = DimVec::from_slice(&[1, n, h]).map_err(|e| {
                    EvalError::Config(format!("invalid position_embeddings shape: {e}"))
                })?;
            }
            _ => {}
        }

        if out.contains_key(&key) {
            return Err(EvalError::Config(format!(
                "DINOv2 safetensors normalized key collision for `{key}` (from `{raw_key}`)"
            )));
        }
        out.insert(key, (bytes, shape, dtype));
    }
    Ok(out)
}
