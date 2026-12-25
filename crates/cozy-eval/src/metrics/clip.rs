//! Native zero-Python Rust **Strassen CLIP-I** vision semantic similarity scorer.
//!
//! Runs OpenAI CLIP (`ViT-B/32`, `ViT-B/16`, `ViT-L/14`, `ViT-L/14@336`) and LAION OpenCLIP
//! (`ViT-H/14`, `ViT-bigG/14`) vision encoders on Strassen (CPU & CUDA,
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
use serde_json::Value as JsonValue;
use strassen::author::{AuthorResult, BiasMode, CheckpointWeightStore, HostNet, Net, OperationId, Value};
use strassen::exec::TensorDesc;
use strassen::{DType, Engine, Layout};
use strassen_media::RgbImage;

use crate::metrics::face_id::{TensorMap, parse_safetensors_file_with_limit};
use crate::metrics::similarity::SubjectSimilarityScorer;
use crate::metrics::vit::{
    author_err, cast_float_tensors, compute_dtype, pixel_tensor, self_attention, weight_store,
};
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
    pub fn infer_from_tensors(map: &TensorMap, config_json: Option<&JsonValue>) -> Result<Self> {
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
            let get_usize = |k: &str| vjson.get(k).and_then(JsonValue::as_u64).map(|v| v as usize);
            // Non-shape hyperparameters from config.json
            if let Some(v) = get_usize("num_attention_heads") {
                cfg.num_attention_heads = v;
            }
            if let Some(v) = vjson.get("layer_norm_eps").and_then(JsonValue::as_f64) {
                cfg.layer_norm_eps = v as f32;
            }
            if let Some(act) = vjson.get("hidden_act").and_then(JsonValue::as_str) {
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

/// Record the vision tower over `[1, C, image_size, image_size]` pixels. Outputs
/// `post_layernorm(CLS)`, then `visual_projection` of it when the checkpoint has one.
fn clip_vision_forward<'p>(
    net: &Net<'p>,
    pixels: Value<'p>,
    cfg: &ClipVisionConfig,
) -> AuthorResult<Vec<Value<'p>>> {
    let (hidden, tokens, patch, eps) =
        (cfg.hidden_size, cfg.num_tokens(), cfg.patch_size, cfg.layer_norm_eps);
    let dtype = net.dtype(pixels)?;
    let vm = net.sub("vision_model");

    let emb = vm.sub("embeddings");
    let grid = emb.conv2d_grouped(
        "patch_embedding",
        pixels,
        hidden,
        [patch, patch],
        [patch, patch],
        [0, 0],
        1,
        BiasMode::None,
    )?;
    let patches = emb.permute(emb.reshape(grid, [1, hidden, cfg.num_patches()])?, &[0, 2, 1])?;
    let cls = emb.weight_tensor("class_embedding", &[hidden], dtype)?;
    let pos = emb.weight_tensor("position_embedding.weight", &[tokens, hidden], dtype)?;
    let x = emb.concat(&[emb.reshape(cls, [1, 1, hidden])?, patches], 1)?;
    let x = emb.add(x, emb.reshape(pos, [1, tokens, hidden])?)?;
    let mut x = vm.layer_norm("pre_layrnorm", x, eps, true)?;

    let encoder = vm.sub("encoder");
    for i in 0..cfg.num_hidden_layers {
        x = encoder.block(i, "layers", |blk| {
            let attn = blk.sub("self_attn");
            let normed = blk.layer_norm("layer_norm1", x, eps, true)?;
            let names = ["q_proj", "k_proj", "v_proj"];
            let attended = self_attention(&attn, names, normed, cfg.num_attention_heads, true)?;
            let h = blk.add(x, attn.linear_bias("out_proj", attended, hidden)?)?;

            let mlp = blk.sub("mlp");
            let normed = blk.layer_norm("layer_norm2", h, eps, true)?;
            let up = mlp.linear_bias("fc1", normed, cfg.intermediate_size)?;
            let act = match cfg.activation {
                ClipActivation::QuickGelu => mlp.quick_gelu(up)?,
                ClipActivation::GeluErf => mlp.gelu_erf(up)?,
            };
            blk.add(h, mlp.linear_bias("fc2", act, hidden)?)
        })?;
    }

    let cls = vm.reshape(vm.slice(x, 1, 0, 1)?, [1, hidden])?;
    let pooled = vm.layer_norm("post_layernorm", cls, eps, true)?;
    let mut outputs = vec![pooled];
    if cfg.with_projection {
        outputs.push(net.linear("visual_projection", pooled, cfg.projection_dim)?);
    }
    Ok(outputs)
}

// ============================================================================
// High-Level NativeClipScorer (Vision / CLIP-I)
// ============================================================================

/// Native zero-Python Rust Strassen CLIP-I vision scorer (`CLIPVisionModelWithProjection`).
#[derive(Debug)]
pub struct NativeClipScorer {
    label: String,
    config: ClipVisionConfig,
    dtype: DType,
    net: HostNet,
}

impl NativeClipScorer {
    /// Bind `store` (HuggingFace `CLIPVisionModelWithProjection` keys, floats in `dtype`) to
    /// `engine`, checking every weight the tower reads.
    pub fn from_store(
        store: Arc<CheckpointWeightStore>,
        config: ClipVisionConfig,
        dtype: DType,
        engine: Arc<Engine>,
    ) -> Result<Self> {
        config.validate()?;
        if engine.is_cuda() && dtype != DType::Bf16 {
            return Err(EvalError::Config(format!(
                "CUDA CLIP execution requires BF16 weights, got {dtype}"
            )));
        }
        let net = HostNet::new(engine, store, OperationId::new("cozy_eval", "clip_vision"));
        let side = config.image_size;
        let pixels = TensorDesc::new(vec![1, config.num_channels, side, side], dtype, Layout::Nchw);
        net.check(&[("pixels", pixels)], |net, x| clip_vision_forward(net, x[0], &config))
            .map_err(author_err("load CLIP vision weights"))?;
        let label = format!("strassen:clip-i(vit-p{}-h{})", config.patch_size, config.hidden_size);
        Ok(Self { label, config, dtype, net })
    }

    /// Load CLIP vision weights directly from a `.safetensors` file on `engine`, reusing hardened
    /// safetensors bounds.
    ///
    /// Keeps full `F32` weights on CPU so CPU embeddings match upstream FP32 references, and casts
    /// floating-point weights to `BF16` only when running on CUDA.
    pub fn from_safetensors_file(vision_path: &Path, engine: Arc<Engine>) -> Result<Self> {
        let raw = parse_safetensors_file_with_limit(vision_path, None, MAX_CLIP_SAFETENSORS_BYTES)?;
        let config_json = load_sibling_config_json(vision_path);
        let mut weights = extract_clip_vision_keys(raw);
        let config = ClipVisionConfig::infer_from_tensors(&weights, config_json.as_ref())?;
        let dtype = compute_dtype(&engine);
        cast_float_tensors(&mut weights, dtype)?;
        Self::from_store(weight_store(weights)?, config, dtype, engine)
    }

    /// Borrow the loaded CLIP vision configuration.
    pub fn vision_config(&self) -> &ClipVisionConfig {
        &self.config
    }

    /// Backend identifier string for protocol provenance.
    pub fn backend_label(&self) -> &str {
        &self.label
    }

    fn encode_image_raw(&self, rgb: &RgbImage) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
        rgb.validate()?;
        let side = self.config.image_size;
        let chw = preprocess_clip_image_rgb_u8(&rgb.data, rgb.width, rgb.height, side)?;
        let pixels = pixel_tensor(&chw, self.config.num_channels, side, self.dtype)?;
        let (outputs, _) = self
            .net
            .run(&[("pixels", &pixels)], None, |net, x| clip_vision_forward(net, x[0], &self.config))
            .map_err(author_err("run CLIP vision tower"))?;
        let mut features = outputs.iter().map(|t| {
            let values = t.to_f32().map_err(author_err("read CLIP features"))?;
            Ok(values.into_iter().map(f64::from).collect::<Vec<f64>>())
        });
        let pooled = features
            .next()
            .unwrap_or_else(|| Err(EvalError::Metric("CLIP vision tower returned no output".into())))?;
        Ok((pooled, features.next().transpose()?))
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

fn load_sibling_config_json(weights_path: &Path) -> Option<JsonValue> {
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
