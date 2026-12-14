//! Native zero-Python SDXL **IP-Adapter Plus** (`h94/ip-adapter-plus-sdxl-vit-h`) built cleanly on
//! `strassen::v1` (`#![forbid(unsafe_code)]`):
//!
//! 1. **LAION OpenCLIP ViT-H/14 Vision Encoder** ([`ClipVisionEncoder`], `520` tensors with
//!    `visual_projection` / `519` without; `image_size=224`, `patch_size=14` -> `257` tokens,
//!    `hidden_size=1280`, `16` heads, `head_dim=80`, `32` layers, exact `GELU(erf)`,
//!    `pre_layrnorm` + `post_layernorm`) with penultimate hidden-state (`hidden_states[-2]`)
//!    extraction and pure-Rust CLIP image preprocessing ([`preprocess_clip_image_rgb_u8`]).
//! 2. **Perceiver Resampler** ([`PerceiverResampler`], `dim=1280`, `depth=4`, `dim_head=64`,
//!    `heads=20`, `num_queries=16`, `embed_dims=1280`, `output_dims=2048`, `ffn_ratio=4`) supporting
//!    both TensorFS/Diffusers split-KV layout (`55` tensors, `crates/tensorfs/converters/ipadapter.sdxl.json`)
//!    and raw `h94` fused-`to_kv` layout (`51` tensors, `ip-adapter-plus_sdxl_vit-h.safetensors`),
//!    multi-image token concatenation (`[1, N * 16, 2048]`), and CFG unconditional embedding packing.
//! 3. **70-Site `to_k_ip` / `to_v_ip` Cross-Attention Steering** ([`IpAdapterAttnWeights`],
//!    [`IpAdapterSteering`], [`IpAdapterScale`]) mapped 1-to-1 to SDXL `UNet2DConditionModel`'s 70
//!    `attn2` transformer blocks in exact Diffusers/h94 odd-index order (`1, 3, ..., 139`, with
//!    `up_blocks` preceding `mid_block`).
//!
//! **Owner decision (2026-12-07):** Trimmed SDXL parity implements **IP-Adapter Plus**
//! (`h94/ip-adapter-plus-sdxl-vit-h`) ONLY. `IP-Adapter-FaceID` / `IP-Adapter-FaceID-PlusV2`
//! (ONNX/ArcFace/SCRFD/FaceLoRA) checkpoints are explicitly refused with `Error::Config` rather
//! than silently ignored.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tensorfs::format::Component;

use strassen::ctx::StepCtx;
use strassen::models::ExpectedTensor;
use strassen::nn::{
    self, AttnSpec, Attention, Conv2d, Conv2dConfig, LayerNorm, Linear, UlyssesMode,
};
use strassen::v1::tensor::{DType, Layout, Tensor};
use strassen::v1::weights::{
    PinnedModule, StreamedBlocks, WeightLoader, WeightManifest, WeightTensor,
};

use crate::clip::{CLIP_LAYER_NORM_EPS, ClipActivation, apply_clip_activation};
use crate::controlnet::resize_bicubic_interleaved_f32;
use crate::{Result, SdxlConfig, SdxlError, SdxlStageKind};

/// Standard OpenCLIP ViT-H/14 input resolution (`224x224`).
pub const CLIP_VISION_IMAGE_SIZE: usize = 224;
/// Standard OpenCLIP ViT-H/14 patch size (`14x14`).
pub const CLIP_VISION_PATCH_SIZE: usize = 14;
/// Standard OpenCLIP ViT-H/14 patch count (`(224 / 14)^2 = 256`).
pub const CLIP_VISION_NUM_PATCHES: usize = 256;
/// Standard OpenCLIP ViT-H/14 token count (`1` class token + `256` patches = `257`).
pub const CLIP_VISION_NUM_TOKENS: usize = 257;
/// Exact safetensors key count of `CLIPVisionModelWithProjection` (LAION OpenCLIP ViT-H/14).
pub const CLIP_VISION_VIT_H_TENSOR_COUNT: usize = 520;
/// Exact CLIP / OpenCLIP RGB channel mean (`CLIPImageProcessor` default).
pub const CLIP_IMAGE_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
/// Exact CLIP / OpenCLIP RGB channel standard deviation (`CLIPImageProcessor` default).
#[allow(clippy::excessive_precision)]
pub const CLIP_IMAGE_STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];

/// Exact number of SDXL UNet `attn2` cross-attention steering sites (`70`).
pub const IP_ADAPTER_PLUS_SDXL_NUM_SITES: usize = 70;
/// Exact key count of raw `h94` `image_proj.*` Perceiver Resampler (`51` tensors with fused `to_kv`).
pub const IP_ADAPTER_PLUS_SDXL_RESAMPLER_RAW_TENSOR_COUNT: usize = 51;
/// Exact key count of Diffusers / TensorFS `ipadapter.sdxl` `image_proj` (`55` tensors with split `to_k`/`to_v`).
pub const IP_ADAPTER_PLUS_SDXL_RESAMPLER_DIFFUSERS_TENSOR_COUNT: usize = 55;
/// Exact key count of SDXL IP-Adapter cross-attention projections (`70 * 2 = 140` tensors).
pub const IP_ADAPTER_PLUS_SDXL_ATTN_TENSOR_COUNT: usize = 140;
/// Exact total key count of raw `h94/ip-adapter-plus_sdxl_vit-h.safetensors` (`51 + 140 = 191`).
pub const IP_ADAPTER_PLUS_SDXL_RAW_TOTAL_TENSOR_COUNT: usize = 191;

const FACEID_REFUSAL_MSG: &str = "IP-Adapter FaceID and FaceLoRA checkpoints are not supported on SDXL. Use IP-Adapter Plus ViT-H (h94/ip-adapter-plus-sdxl-vit-h) instead.";

// ============================================================================
// Explicit Refusal for FaceID / FaceID-PlusV2 / Unsupported Adapter Checkpoints
// ============================================================================

/// Apply [`ClipActivation`] keeping CUDA BF16 execution 100% GPU-native (zero D2H/H2D
/// round-trips) while preserving exact `GELU(erf)` / `QuickGELU` on CPU and F32 paths.
fn apply_vision_activation(
    ctx: &StepCtx,
    x: &Tensor,
    activation: ClipActivation,
) -> strassen::Result<Tensor> {
    if ctx.engine().is_cuda() && x.dtype() == DType::Bf16 {
        match activation {
            ClipActivation::GeluErf => nn::gelu_tanh(ctx, x),
            ClipActivation::QuickGelu => {
                let mut gate = ctx.alloc_like(x)?;
                nn::copy_into(ctx, x, &mut gate)?;
                nn::scale_in_place(ctx, &mut gate, 1.702)?;
                nn::sigmoid_mul(ctx, x, &gate)
            }
        }
    } else {
        apply_clip_activation(ctx, x, activation)
    }
}

/// Allocate a zero-filled scratch tensor (`BF16` or `F32`) in `ctx` without persistent allocation churn.
fn alloc_zero_tensor(
    ctx: &StepCtx,
    shape: impl strassen::v1::tensor::IntoShape,
    dtype: DType,
) -> strassen::Result<Tensor> {
    let shape = shape.into_shape()?;
    let numel = shape.numel()?;
    let mut dst = ctx.alloc(shape, dtype)?;
    let host = match dtype {
        DType::Bf16 => {
            let byte_len = numel.checked_mul(2).ok_or_else(|| {
                strassen::Error::Config("IP-Adapter zero BF16 buffer byte length overflow".into())
            })?;
            Tensor::from_host_bf16(&vec![0u8; byte_len], shape)?
        }
        DType::F32 => Tensor::from_host_f32(&vec![0.0f32; numel], shape)?,
        other => {
            return Err(strassen::Error::Unsupported(format!(
                "IP-Adapter zero tensor requires BF16 or F32, got {other}"
            )));
        }
    };
    nn::copy_into(ctx, &host, &mut dst)?;
    Ok(dst)
}

/// Reject FaceID / FaceID-PlusV2 / FaceLoRA adapter keys or class names loudly with
/// [`SdxlError::Config`] citing the owner decision (never silently ignore unsupported keys).
pub fn reject_unsupported_ip_adapter_keys<'a>(
    keys: impl IntoIterator<Item = &'a str>,
    class_name: Option<&str>,
) -> Result<()> {
    if let Some(cls) = class_name {
        let lower = cls.to_ascii_lowercase();
        if lower.contains("faceid") || lower.contains("arcface") || lower.contains("scrfd") {
            return Err(SdxlError::Config(format!(
                "{FACEID_REFUSAL_MSG} (rejected class_name={cls:?})"
            )));
        }
    }

    let mut has_latents = false;
    let mut has_face_mlp_proj = false;

    for key in keys {
        let lower = key.to_ascii_lowercase();
        let trimmed = key.strip_prefix("image_proj.").unwrap_or(key);

        if lower.contains("faceid")
            || lower.contains("arcface")
            || lower.contains("scrfd")
            || lower.contains("id_embeds")
            || lower.contains("perceiver_resampler")
            || lower.contains("to_q_lora")
            || lower.contains("to_k_lora")
            || lower.contains("to_v_lora")
            || lower.contains("to_out_lora")
            || lower.starts_with("lora_weights.")
        {
            return Err(SdxlError::Config(format!(
                "{FACEID_REFUSAL_MSG} (detected unsupported key {key:?})"
            )));
        }
        if trimmed == "latents" {
            has_latents = true;
        }
        if trimmed.starts_with("proj.0.") || trimmed.starts_with("proj.2.") {
            has_face_mlp_proj = true;
        }
    }

    if has_face_mlp_proj && !has_latents {
        return Err(SdxlError::Config(format!(
            "{FACEID_REFUSAL_MSG} (detected FaceID MLP projection keys `proj.0.*`/`proj.2.*` without Perceiver Resampler `latents`)"
        )));
    }

    Ok(())
}

/// Reject FaceID / FaceID-PlusV2 / FaceLoRA keys on a `tensorfs::format::Component`.
pub fn reject_unsupported_ip_adapter_component(component: &Component) -> Result<()> {
    let json: Value = serde_json::from_slice(&tensorfs::format::config_json(&component.config))
        .unwrap_or_else(|_| Value::Object(Default::default()));
    let cfg_class = json.get("_class_name").and_then(Value::as_str);
    reject_unsupported_ip_adapter_keys(
        component.tensors.iter().map(|t| t.key.as_str()),
        cfg_class.or(Some(component.class.name.as_str())),
    )
}

// ============================================================================
// Pure-Rust CLIP Image Preprocessor (Shortest-Edge Bicubic Resize + Center Crop + Normalize)
// ============================================================================

/// Compute HuggingFace `CLIPImageProcessor` (`size={"shortest_edge": image_size}`) resize target
/// `(new_height, new_width)` preserving aspect ratio (`new_long = floor(size * long / short)`).
#[inline]
pub fn clip_shortest_edge_resize_hw(
    src_width: usize,
    src_height: usize,
    image_size: usize,
) -> Result<(usize, usize)> {
    if src_width == 0 || src_height == 0 || image_size == 0 {
        return Err(SdxlError::Config(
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

/// Preprocess one interleaved 8-bit RGB image (`[src_height, src_width, 3]`) into a CLIP-normalized
/// planar NCHW `f32` buffer of shape `[1, 3, image_size, image_size]`:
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
        .ok_or_else(|| SdxlError::Config("CLIP input image dimensions overflow".into()))?;
    if rgb.len() != expected {
        return Err(SdxlError::Config(format!(
            "CLIP RGB buffer length {} != expected {} ({src_width}x{src_height}x3)",
            rgb.len(),
            expected
        )));
    }
    let _ = new_h
        .checked_mul(new_w)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| SdxlError::Config("CLIP resized image dimensions overflow".into()))?;
    let plane = image_size
        .checked_mul(image_size)
        .ok_or_else(|| SdxlError::Config("CLIP target image_size overflow".into()))?;
    let out_len = plane
        .checked_mul(3)
        .ok_or_else(|| SdxlError::Config("CLIP output buffer size overflow".into()))?;

    let src_f32: Vec<f32> = rgb.iter().map(|&b| f32::from(b) / 255.0).collect();
    let resized = resize_bicubic_interleaved_f32(&src_f32, src_width, src_height, new_w, new_h, 3);

    let top = (new_h - image_size) / 2;
    let left = (new_w - image_size) / 2;
    let mut chw = vec![0.0f32; out_len];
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

/// Preprocess a non-empty batch of `N` RGB reference images into a contiguous `[N, 3, image_size, image_size]`
/// planar NCHW `f32` buffer ready for [`ClipVisionEncoder::forward`].
pub fn preprocess_clip_images_rgb_u8(
    images: &[(&[u8], usize, usize)],
    image_size: usize,
) -> Result<Vec<f32>> {
    if images.is_empty() {
        return Err(SdxlError::Config(
            "preprocess_clip_images_rgb_u8 requires at least one reference image".into(),
        ));
    }
    let single_len = image_size
        .checked_mul(image_size)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| SdxlError::Config("CLIP batch output size overflow".into()))?;
    let total_len = single_len
        .checked_mul(images.len())
        .ok_or_else(|| SdxlError::Config("CLIP batch total size overflow".into()))?;
    let mut out = Vec::with_capacity(total_len);
    for &(rgb, w, h) in images {
        out.extend_from_slice(&preprocess_clip_image_rgb_u8(rgb, w, h, image_size)?);
    }
    Ok(out)
}

// ============================================================================
// LAION OpenCLIP ViT-H/14 Vision Encoder (CLIPVisionModelWithProjection)
// ============================================================================

/// Structural hyperparameters of an OpenCLIP / HuggingFace `CLIPVisionModelWithProjection`
/// (canonical preset: LAION OpenCLIP ViT-H/14 for `h94/ip-adapter-plus-sdxl-vit-h`).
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
    /// Canonical LAION OpenCLIP ViT-H/14 (`laion/CLIP-ViT-H-14-laion2B-s32B-b79K`, 520 tensors,
    /// `hidden_size=1280`, `16` heads, `head_dim=80`, `32` layers, exact `GELU(erf)`).
    pub fn openclip_vit_h_14() -> Self {
        Self {
            image_size: CLIP_VISION_IMAGE_SIZE,
            patch_size: CLIP_VISION_PATCH_SIZE,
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

    /// Infer exact [`ClipVisionConfig`] from a `tensorfs::format::Component`.
    pub fn from_component(component: &Component) -> Result<Self> {
        let json: Value = serde_json::from_slice(&tensorfs::format::config_json(&component.config))
            .unwrap_or_else(|_| Value::Object(Default::default()));
        let has_proj = component
            .tensors
            .iter()
            .any(|t| t.key == "visual_projection.weight")
            || component.class.name == "CLIPVisionModelWithProjection";
        let mut cfg = Self::openclip_vit_h_14();
        cfg.with_projection = has_proj;

        let mut max_layer: Option<usize> = None;
        let mut pos_tokens: Option<usize> = None;
        for t in &component.tensors {
            match (t.key.as_str(), t.shape.as_slice()) {
                ("vision_model.embeddings.patch_embedding.weight", &[h, ch, kh, _kw]) => {
                    cfg.hidden_size = h as usize;
                    cfg.num_channels = ch as usize;
                    cfg.patch_size = kh as usize;
                }
                ("vision_model.embeddings.position_embedding.weight", &[n_pos, h]) => {
                    pos_tokens = Some(n_pos as usize);
                    cfg.hidden_size = h as usize;
                }
                ("vision_model.encoder.layers.0.mlp.fc1.weight", &[inter, h]) => {
                    cfg.intermediate_size = inter as usize;
                    cfg.hidden_size = h as usize;
                }
                ("visual_projection.weight", &[proj, _]) => {
                    cfg.projection_dim = proj as usize;
                    cfg.with_projection = true;
                }
                _ => {}
            }
            if let Some(idx) = t
                .key
                .strip_prefix("vision_model.encoder.layers.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(s, _)| s.parse::<usize>().ok())
            {
                max_layer = Some(max_layer.map_or(idx, |m| m.max(idx)));
            }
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
            }
        }

        let vision_json = json.get("vision_config").unwrap_or(&json);
        let get_usize = |k: &str| vision_json.get(k).and_then(Value::as_u64).map(|v| v as usize);
        if let Some(v) = get_usize("image_size") {
            cfg.image_size = v;
        }
        if let Some(v) = get_usize("patch_size") {
            cfg.patch_size = v;
        }
        if let Some(v) = get_usize("num_channels") {
            cfg.num_channels = v;
        }
        if let Some(v) = get_usize("hidden_size") {
            cfg.hidden_size = v;
        }
        if let Some(v) = get_usize("intermediate_size") {
            cfg.intermediate_size = v;
        }
        if let Some(v) = get_usize("num_hidden_layers") {
            cfg.num_hidden_layers = v;
        }
        if let Some(v) = get_usize("num_attention_heads") {
            cfg.num_attention_heads = v;
        }
        if let Some(v) = get_usize("projection_dim") {
            cfg.projection_dim = v;
        }
        if let Some(v) = vision_json.get("layer_norm_eps").and_then(Value::as_f64) {
            cfg.layer_norm_eps = v as f32;
        }
        if let Some(act) = vision_json.get("hidden_act").and_then(Value::as_str) {
            cfg.activation = match act.trim().to_ascii_lowercase().as_str() {
                "quick_gelu" => ClipActivation::QuickGelu,
                "gelu" | "gelu_new" => ClipActivation::GeluErf,
                other => {
                    return Err(SdxlError::Config(format!(
                        "unsupported CLIP vision hidden_act {other:?}"
                    )));
                }
            };
        }

        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate structural invariants of this [`ClipVisionConfig`].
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
            return Err(SdxlError::Config(format!(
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
            return Err(SdxlError::Config(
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

    /// Total expected safetensors key count (`520` for ViT-H/14 with `visual_projection`, `519` without).
    #[inline]
    pub fn expected_tensor_count(&self) -> usize {
        // embeddings (3) + pre_layrnorm (2) + layers (16 * L) + post_layernorm (2) + optional visual_projection (1)
        7 + self.num_hidden_layers * 16 + usize::from(self.with_projection)
    }
}

/// Quick structural check identifying a LAION OpenCLIP ViT-H/14 vision encoder component.
pub fn looks_like_clip_vision_vit_h(component: &Component) -> bool {
    let has = |k: &str| component.tensors.iter().any(|t| t.key == k);
    let has_vit_h_patch = component.tensors.iter().any(|t| {
        t.key == "vision_model.embeddings.patch_embedding.weight"
            && t.shape.as_slice() == [1280, 3, 14, 14]
    });
    has("vision_model.embeddings.class_embedding")
        && has_vit_h_patch
        && has("vision_model.pre_layrnorm.weight")
        && has("vision_model.encoder.layers.31.mlp.fc2.weight")
        && !has("vision_model.encoder.layers.32.mlp.fc2.weight")
}

/// Patch + class + positional embedding block for `CLIPVisionModel` (`3` tensors).
#[derive(Debug)]
pub struct ClipVisionEmbeddings {
    pub class_embedding: WeightTensor,
    pub patch_embedding: Conv2d,
    pub position_embedding: WeightTensor,
    pub image_size: usize,
    pub patch_size: usize,
    pub hidden_size: usize,
    pub num_tokens: usize,
}

impl ClipVisionEmbeddings {
    pub fn load(cfg: &ClipVisionConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let num_tokens = cfg.num_tokens();
        let class_embedding = w.tensor("class_embedding", [cfg.hidden_size])?;
        let patch_embedding = w.conv2d(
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
            w.tensor("position_embedding.weight", [num_tokens, cfg.hidden_size])?;
        Ok(Self {
            class_embedding,
            patch_embedding,
            position_embedding,
            image_size: cfg.image_size,
            patch_size: cfg.patch_size,
            hidden_size: cfg.hidden_size,
            num_tokens,
        })
    }

    /// Encode `pixel_values` (`[N, C, image_size, image_size]`, `Layout::Nchw`) into
    /// `[N, 1 + num_patches, hidden_size]`.
    pub fn forward(&self, ctx: &StepCtx, pixel_values: &Tensor) -> strassen::Result<Tensor> {
        pixel_values.validate_live()?;
        if pixel_values.ndim() != 4 {
            return Err(strassen::Error::Config(format!(
                "ClipVisionEmbeddings expects 4D [N, C, H, W] pixel_values, got {:?}",
                pixel_values.shape()
            )));
        }
        let (n, c, h, w) = (
            pixel_values.dim(0)?,
            pixel_values.dim(1)?,
            pixel_values.dim(2)?,
            pixel_values.dim(3)?,
        );
        if n == 0 || c != self.patch_embedding.config.in_channels || h != self.image_size || w != self.image_size {
            return Err(strassen::Error::Config(format!(
                "ClipVisionEmbeddings pixel_values shape {:?} != expected [N>=1, {}, {}, {}]",
                pixel_values.shape(),
                self.patch_embedding.config.in_channels,
                self.image_size,
                self.image_size
            )));
        }
        let num_patches = self.num_tokens - 1;
        let hidden = self.hidden_size;
        ctx.scoped_out([n, self.num_tokens, hidden], pixel_values.dtype(), |s, out| {
            let patches_nchw = self.patch_embedding.forward(s, pixel_values)?;
            let patches = patches_nchw
                .to_layout(s, Layout::Nhwc)?
                .view([n, num_patches, hidden])?;

            let cls_one = self.class_embedding.as_tensor().view([1, 1, hidden])?;
            let cls_batch = if n == 1 {
                cls_one
            } else {
                let refs: Vec<&Tensor> = vec![&cls_one; n];
                Tensor::cat(s, &refs, 0)?
            };
            let mut emb = Tensor::cat(s, &[&cls_batch, &patches], 1)?;

            let pos_one = self
                .position_embedding
                .as_tensor()
                .view([1, self.num_tokens, hidden])?;
            let pos_batch = if n == 1 {
                pos_one
            } else {
                let refs: Vec<&Tensor> = vec![&pos_one; n];
                Tensor::cat(s, &refs, 0)?
            };
            nn::add_in_place(s, &mut emb, &pos_batch)?;
            nn::copy_into(s, &emb, out)
        })
    }
}

/// Non-causal multi-head self-attention inside a CLIP vision encoder layer.
#[derive(Debug)]
pub struct ClipVisionAttention {
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub q_proj: Linear,
    pub out_proj: Linear,
    pub attn: Attention,
}

impl ClipVisionAttention {
    pub fn load(w: &WeightLoader, hidden_size: usize, num_heads: usize) -> strassen::Result<Self> {
        let head_dim = hidden_size / num_heads;
        Ok(Self {
            k_proj: w.linear_bias("k_proj", hidden_size, hidden_size)?,
            v_proj: w.linear_bias("v_proj", hidden_size, hidden_size)?,
            q_proj: w.linear_bias("q_proj", hidden_size, hidden_size)?,
            out_proj: w.linear_bias("out_proj", hidden_size, hidden_size)?,
            attn: Attention::new(num_heads, head_dim),
        })
    }

    /// Execute non-causal self-attention on `[N, S, hidden] -> [N, S, hidden]`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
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

/// Two-layer MLP inside a CLIP vision encoder layer (`fc1 -> GELU(erf) -> fc2`).
#[derive(Debug)]
pub struct ClipVisionMlp {
    pub fc1: Linear,
    pub fc2: Linear,
    pub activation: ClipActivation,
}

impl ClipVisionMlp {
    pub fn load(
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

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        ctx.scoped_out(x.dim_vec(), x.dtype(), |s, out| {
            let h = self.fc1.forward(s, x)?;
            let act = apply_vision_activation(s, &h, self.activation)?;
            self.fc2.forward_into(s, &act, out)
        })
    }
}

/// One pre-LayerNorm transformer layer of `CLIPVisionModel` (`16` tensors).
#[derive(Debug)]
pub struct ClipVisionEncoderLayer {
    pub self_attn: ClipVisionAttention,
    pub layer_norm1: LayerNorm,
    pub mlp: ClipVisionMlp,
    pub layer_norm2: LayerNorm,
}

impl ClipVisionEncoderLayer {
    pub fn load(cfg: &ClipVisionConfig, w: &WeightLoader) -> strassen::Result<Self> {
        Ok(Self {
            self_attn: ClipVisionAttention::load(
                &w.pp("self_attn"),
                cfg.hidden_size,
                cfg.num_attention_heads,
            )?,
            layer_norm1: w.layer_norm("layer_norm1", cfg.hidden_size, cfg.layer_norm_eps, true)?,
            mlp: ClipVisionMlp::load(
                &w.pp("mlp"),
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.activation,
            )?,
            layer_norm2: w.layer_norm("layer_norm2", cfg.hidden_size, cfg.layer_norm_eps, true)?,
        })
    }

    pub fn forward_in_place(&self, ctx: &StepCtx, x: &mut Tensor) -> strassen::Result<()> {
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

/// Pinned embeddings, `pre_layrnorm`, `post_layernorm`, and optional `visual_projection`.
#[derive(Debug)]
pub struct ClipVisionPinned {
    pub embeddings: ClipVisionEmbeddings,
    /// Exact HuggingFace `CLIPVisionModel` attribute spelling (`vision_model.pre_layrnorm`).
    pub pre_layrnorm: LayerNorm,
    pub post_layernorm: LayerNorm,
    pub visual_projection: Option<Linear>,
}

impl ClipVisionPinned {
    pub fn load(cfg: &ClipVisionConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let vm = w.pp("vision_model");
        let embeddings = ClipVisionEmbeddings::load(cfg, &vm.pp("embeddings"))?;
        let pre_layrnorm = vm.layer_norm("pre_layrnorm", cfg.hidden_size, cfg.layer_norm_eps, true)?;
        let post_layernorm =
            vm.layer_norm("post_layernorm", cfg.hidden_size, cfg.layer_norm_eps, true)?;
        let visual_projection = if cfg.with_projection {
            Some(w.linear_no_quant("visual_projection", cfg.hidden_size, cfg.projection_dim)?)
        } else {
            None
        };
        Ok(Self {
            embeddings,
            pre_layrnorm,
            post_layernorm,
            visual_projection,
        })
    }
}

/// Output of [`ClipVisionEncoder::forward`].
#[derive(Debug)]
pub struct ClipVisionEncoderOutput {
    /// Penultimate encoder hidden states (`hidden_states[-2]`, shape `[N, 257, 1280]`), consumed by
    /// IP-Adapter Plus's [`PerceiverResampler`].
    pub penultimate_hidden_states: Tensor,
    /// Final encoder layer hidden states (`hidden_states[-1]`, shape `[N, 257, 1280]`).
    pub last_hidden_state: Tensor,
    /// `post_layernorm(last_hidden_state[:, 0, :])` (`[N, 1280]`).
    pub pooled_output: Tensor,
    /// `visual_projection(pooled_output)` (`[N, 1024]`) when `with_projection == true`.
    pub image_embeds: Option<Tensor>,
}

/// Complete executable LAION OpenCLIP ViT-H/14 Vision Encoder on `strassen::v1`.
#[derive(Debug)]
pub struct ClipVisionEncoder {
    pub config: ClipVisionConfig,
    pub pinned: PinnedModule<ClipVisionPinned>,
    pub layers: StreamedBlocks<ClipVisionEncoderLayer>,
    pub manifest: WeightManifest,
}

impl ClipVisionEncoder {
    pub fn load(config: ClipVisionConfig, w: &WeightLoader) -> strassen::Result<Self> {
        config
            .validate()
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let pinned = w.pinned_group("clip_vision_pinned", |g| ClipVisionPinned::load(&config, g))?;
        let layers = w.streamed_blocks(
            config.num_hidden_layers,
            |i| format!("vision_model.encoder.layers.{i}"),
            |i, loader| {
                ClipVisionEncoderLayer::load(
                    &config,
                    &loader.pp(format!("vision_model.encoder.layers.{i}")),
                )
            },
        )?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config,
            pinned,
            layers,
            manifest,
        })
    }

    /// Encode `pixel_values` (`[N, 3, image_size, image_size]`, `Layout::Nchw`) and return
    /// penultimate hidden states (`hidden_states[-2]`), `last_hidden_state`, `pooled_output`, and
    /// optional `image_embeds`.
    pub fn forward(
        &mut self,
        ctx: &mut StepCtx,
        pixel_values: &Tensor,
    ) -> strassen::Result<ClipVisionEncoderOutput> {
        pixel_values.validate_live()?;
        if pixel_values.ndim() != 4 {
            return Err(strassen::Error::Config(format!(
                "ClipVisionEncoder::forward expects 4D [N, C, H, W] pixel_values, got {:?}",
                pixel_values.shape()
            )));
        }
        let (n, c, h, w) = (
            pixel_values.dim(0)?,
            pixel_values.dim(1)?,
            pixel_values.dim(2)?,
            pixel_values.dim(3)?,
        );
        if n == 0
            || c != self.config.num_channels
            || h != self.config.image_size
            || w != self.config.image_size
        {
            return Err(strassen::Error::Config(format!(
                "ClipVisionEncoder::forward pixel_values shape {:?} != expected [N>=1, {}, {}, {}]",
                pixel_values.shape(),
                self.config.num_channels,
                self.config.image_size,
                self.config.image_size
            )));
        }
        let num_tokens = self.config.num_tokens();
        let hidden = self.config.hidden_size;
        let dtype = pixel_values.dtype();

        let mut cur = ctx.alloc([n, num_tokens, hidden], dtype)?;
        let mut penultimate = ctx.alloc([n, num_tokens, hidden], dtype)?;

        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                let emb = p.embeddings.forward(s, pixel_values)?;
                let pre = p.pre_layrnorm.forward(s, &emb)?;
                nn::copy_into(s, &pre, &mut cur)
            })
        })?;

        let penultimate_after_layer = self.config.num_hidden_layers.checked_sub(2);
        if penultimate_after_layer.is_none() {
            // When num_hidden_layers == 1, hidden_states[-2] is hidden_states[0] (pre_layrnorm).
            nn::copy_into(ctx, &cur, &mut penultimate)?;
        }

        let _plan_guard = ctx.engine().denoise_plan_guard();
        self.layers.for_each(ctx, None, |c, idx, layer| {
            layer.forward_in_place(c, &mut cur)?;
            if penultimate_after_layer == Some(idx) {
                nn::copy_into(c, &cur, &mut penultimate)?;
            }
            Ok(())
        })?;
        drop(_plan_guard);

        let (pooled_output, image_embeds) = self.pinned.with_pinned(ctx, |p| {
            let pooled = ctx.scoped_out([n, hidden], dtype, |s, out| {
                // Extract CLS token (index 0) for each image in batch -> [N, hidden].
                let cls = cur.narrow(1, 0, 1)?.contiguous(s)?.view([n, hidden])?;
                let normed = p.post_layernorm.forward(s, &cls)?;
                nn::copy_into(s, &normed, out)
            })?;
            let img_embeds = if let Some(ref proj) = p.visual_projection {
                Some(proj.forward(ctx, &pooled)?)
            } else {
                None
            };
            Ok((pooled, img_embeds))
        })?;

        Ok(ClipVisionEncoderOutput {
            penultimate_hidden_states: penultimate,
            last_hidden_state: cur,
            pooled_output,
            image_embeds,
        })
    }
}

/// Offline single-source-of-truth manifest descriptor for [`ClipVisionEncoder`].
#[derive(Debug, Clone)]
pub struct ClipVisionEncoderModel {
    pub config: ClipVisionConfig,
}

impl ClipVisionEncoderModel {
    pub fn new(config: ClipVisionConfig) -> Self {
        Self { config }
    }

    pub fn openclip_vit_h_14() -> Self {
        Self::new(ClipVisionConfig::openclip_vit_h_14())
    }

    pub fn weight_manifest(&self) -> WeightManifest {
        let loader = WeightLoader::manifest();
        ClipVisionEncoder::load(self.config.clone(), &loader)
            .expect("valid ClipVisionConfig manifest dry-run")
            .manifest
    }

    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.weight_manifest().to_expected_tensors()
    }
}

// ============================================================================
// Perceiver Resampler (h94/ip-adapter-plus-sdxl-vit-h `image_proj`)
// ============================================================================

/// Weight key layout of the IP-Adapter Plus Perceiver Resampler (`image_proj`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IpAdapterLayout {
    /// Diffusers / TensorFS `ipadapter.sdxl` converted layout (`55` tensors: split `attn.to_k` /
    /// `attn.to_v`, `ln0`/`ln1`, `ff.0`, `ff.1.net.0.proj`, `ff.1.net.2`).
    Diffusers,
    /// Raw `h94/IP-Adapter` safetensors layout (`51` tensors: fused `layers.{i}.0.to_kv.weight`,
    /// `norm1`/`norm2`, `to_out`, `layers.{i}.1.{0,1,3}`).
    H94Raw,
}

/// Structural hyperparameters of the IP-Adapter Plus Perceiver Resampler.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerceiverResamplerConfig {
    /// Input CLIP vision hidden size (`1280` for OpenCLIP ViT-H/14).
    pub embed_dims: usize,
    /// Output UNet cross-attention dimension (`2048` for SDXL).
    pub output_dims: usize,
    /// Internal Perceiver latent hidden dimension (`1280`).
    pub hidden_dims: usize,
    /// Number of Perceiver attention + FFN blocks (`4`).
    pub depth: usize,
    /// Per-head dimension (`64`).
    pub dim_head: usize,
    /// Parallel attention heads (`20` -> `inner_dim = 1280`).
    pub heads: usize,
    /// Number of learned query tokens per reference image (`16`).
    pub num_queries: usize,
    /// Feed-forward hidden expansion multiplier (`4` -> `5120`).
    pub ffn_ratio: usize,
    /// LayerNorm epsilon (`1e-5`).
    pub layer_norm_eps: f32,
    /// Weight key layout (`Diffusers` or `H94Raw`).
    pub layout: IpAdapterLayout,
}

impl PerceiverResamplerConfig {
    /// Canonical `h94/ip-adapter-plus-sdxl-vit-h` Resampler config in TensorFS/Diffusers layout (`55` keys).
    pub fn sdxl_plus() -> Self {
        Self {
            embed_dims: 1280,
            output_dims: 2048,
            hidden_dims: 1280,
            depth: 4,
            dim_head: 64,
            heads: 20,
            num_queries: 16,
            ffn_ratio: 4,
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            layout: IpAdapterLayout::Diffusers,
        }
    }

    /// Canonical `h94/ip-adapter-plus-sdxl-vit-h` Resampler config in raw `h94` safetensors layout (`51` keys).
    pub fn sdxl_plus_raw() -> Self {
        Self {
            layout: IpAdapterLayout::H94Raw,
            ..Self::sdxl_plus()
        }
    }

    /// Infer exact [`PerceiverResamplerConfig`] from a `tensorfs::format::Component` (`image_proj`),
    /// explicitly refusing FaceID / FaceID-PlusV2 checkpoints.
    pub fn from_component(component: &Component) -> Result<Self> {
        reject_unsupported_ip_adapter_component(component)?;
        let json: Value = serde_json::from_slice(&tensorfs::format::config_json(&component.config))
            .unwrap_or_else(|_| Value::Object(Default::default()));
        let mut cfg = Self::from_tensor_shapes(
            component
                .tensors
                .iter()
                .map(|t| (t.key.as_str(), t.shape.as_slice())),
        )?;

        let get_usize = |k: &str| json.get(k).and_then(Value::as_u64).map(|v| v as usize);
        if let Some(v) = get_usize("embed_dims") {
            cfg.embed_dims = v;
        }
        if let Some(v) = get_usize("output_dims") {
            cfg.output_dims = v;
        }
        if let Some(v) = get_usize("hidden_dims") {
            cfg.hidden_dims = v;
        }
        if let Some(v) = get_usize("depth") {
            cfg.depth = v;
        }
        if let Some(v) = get_usize("dim_head") {
            cfg.dim_head = v;
        }
        if let Some(v) = get_usize("heads") {
            cfg.heads = v;
        }
        if let Some(v) = get_usize("num_queries") {
            cfg.num_queries = v;
        }
        if let Some(v) = get_usize("ffn_ratio") {
            cfg.ffn_ratio = v;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Infer exact [`PerceiverResamplerConfig`] from a list of `(key, shape)` pairs (accepts both
    /// bare `image_proj` keys and `"image_proj."`-prefixed keys), refusing FaceID checkpoints.
    pub fn from_tensor_shapes<'a>(
        tensors: impl IntoIterator<Item = (&'a str, &'a [u64])>,
    ) -> Result<Self> {
        let collected: Vec<(&'a str, &'a [u64])> = tensors.into_iter().collect();
        reject_unsupported_ip_adapter_keys(collected.iter().map(|&(k, _)| k), None)?;

        let mut cfg = Self::sdxl_plus();
        let mut saw_raw = false;
        let mut saw_diffusers = false;
        let mut max_layer: Option<usize> = None;
        let mut inner_dim: Option<usize> = None;
        let mut ff_inner: Option<usize> = None;

        for &(raw_key, shape) in &collected {
            let key = raw_key.strip_prefix("image_proj.").unwrap_or(raw_key);
            match (key, shape) {
                ("latents", &[1, q, h]) => {
                    cfg.num_queries = q as usize;
                    cfg.hidden_dims = h as usize;
                }
                ("proj_in.weight", &[h, e]) => {
                    cfg.hidden_dims = h as usize;
                    cfg.embed_dims = e as usize;
                }
                ("proj_out.weight", &[o, h]) => {
                    cfg.output_dims = o as usize;
                    cfg.hidden_dims = h as usize;
                }
                ("layers.0.0.to_q.weight", &[inner, _]) => {
                    saw_raw = true;
                    inner_dim = Some(inner as usize);
                }
                ("layers.0.attn.to_q.weight", &[inner, _]) => {
                    saw_diffusers = true;
                    inner_dim = Some(inner as usize);
                }
                ("layers.0.1.1.weight", &[ff, _]) => {
                    saw_raw = true;
                    ff_inner = Some(ff as usize);
                }
                ("layers.0.ff.1.net.0.proj.weight", &[ff, _]) => {
                    saw_diffusers = true;
                    ff_inner = Some(ff as usize);
                }
                _ => {}
            }
            if key.contains(".0.to_kv.") || key.contains(".0.norm1.") {
                saw_raw = true;
            }
            if key.contains(".attn.to_k.") || key.contains(".ln0.") {
                saw_diffusers = true;
            }
            if let Some(idx) = key
                .strip_prefix("layers.")
                .and_then(|r| r.split_once('.'))
                .and_then(|(s, _)| s.parse::<usize>().ok())
            {
                max_layer = Some(max_layer.map_or(idx, |m| m.max(idx)));
            }
        }

        if saw_raw && saw_diffusers {
            return Err(SdxlError::Config(
                "mixed raw h94 and Diffusers Perceiver Resampler tensor keys in same component"
                    .into(),
            ));
        }
        if saw_raw {
            cfg.layout = IpAdapterLayout::H94Raw;
        }
        if let Some(m) = max_layer {
            cfg.depth = m + 1;
        }
        if let Some(inner) = inner_dim {
            if inner.is_multiple_of(cfg.dim_head) {
                cfg.heads = inner / cfg.dim_head;
            } else if inner.is_multiple_of(cfg.heads) {
                cfg.dim_head = inner / cfg.heads;
            }
        }
        if let Some(ff) = ff_inner
            && cfg.hidden_dims > 0
            && ff.is_multiple_of(cfg.hidden_dims)
        {
            cfg.ffn_ratio = ff / cfg.hidden_dims;
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.embed_dims == 0
            || self.output_dims == 0
            || self.hidden_dims == 0
            || self.depth == 0
            || self.dim_head == 0
            || self.heads == 0
            || self.num_queries == 0
            || self.ffn_ratio == 0
        {
            return Err(SdxlError::Config(format!(
                "invalid PerceiverResamplerConfig: embed={}, output={}, hidden={}, depth={}, dim_head={}, heads={}, num_queries={}, ffn_ratio={}",
                self.embed_dims,
                self.output_dims,
                self.hidden_dims,
                self.depth,
                self.dim_head,
                self.heads,
                self.num_queries,
                self.ffn_ratio,
            )));
        }
        Ok(())
    }

    #[inline]
    pub fn inner_dim(&self) -> usize {
        self.heads * self.dim_head
    }

    #[inline]
    pub fn ff_inner_dim(&self) -> usize {
        self.hidden_dims * self.ffn_ratio
    }

    /// Expected tensor count (`55` for `Diffusers`, `51` for `H94Raw` at `depth=4`).
    #[inline]
    pub fn expected_tensor_count(&self) -> usize {
        let per_layer = match self.layout {
            IpAdapterLayout::Diffusers => 12,
            IpAdapterLayout::H94Raw => 11,
        };
        // latents (1) + proj_in (2) + proj_out (2) + norm_out (2) = 7
        7 + self.depth * per_layer
    }
}

/// Key/Value projection storage inside [`PerceiverAttentionBlock`]: split (`Diffusers`) or fused (`H94Raw`).
#[derive(Debug)]
pub enum PerceiverKvProj {
    Split {
        to_k: Box<Linear>,
        to_v: Box<Linear>,
    },
    Fused {
        to_kv: Box<Linear>,
    },
}

/// One Perceiver Resampler layer (`ln0(x) + ln1(latents) -> cross-attn([x, latents]) + residual -> LN+FFN + residual`).
#[derive(Debug)]
pub struct PerceiverAttentionBlock {
    pub ln0: LayerNorm,
    pub ln1: LayerNorm,
    pub to_q: Linear,
    pub kv: PerceiverKvProj,
    pub to_out: Linear,
    pub attn: Attention,
    pub ff_norm: LayerNorm,
    pub ff_fc1: Linear,
    pub ff_fc2: Linear,
}

impl PerceiverAttentionBlock {
    pub fn load(cfg: &PerceiverResamplerConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let dim = cfg.hidden_dims;
        let inner = cfg.inner_dim();
        let ff_inner = cfg.ff_inner_dim();
        let eps = cfg.layer_norm_eps;

        match cfg.layout {
            IpAdapterLayout::Diffusers => {
                let attn_w = w.pp("attn");
                let ff_w = w.pp("ff");
                let ff_net = ff_w.pp("1.net");
                Ok(Self {
                    ln0: w.layer_norm("ln0", dim, eps, true)?,
                    ln1: w.layer_norm("ln1", dim, eps, true)?,
                    to_q: attn_w.linear("to_q", dim, inner)?,
                    kv: PerceiverKvProj::Split {
                        to_k: Box::new(attn_w.linear("to_k", dim, inner)?),
                        to_v: Box::new(attn_w.linear("to_v", dim, inner)?),
                    },
                    to_out: attn_w.pp("to_out").linear("0", inner, dim)?,
                    attn: Attention::new(cfg.heads, cfg.dim_head),
                    ff_norm: ff_w.layer_norm("0", dim, eps, true)?,
                    ff_fc1: ff_net.pp("0").linear("proj", dim, ff_inner)?,
                    ff_fc2: ff_net.linear("2", ff_inner, dim)?,
                })
            }
            IpAdapterLayout::H94Raw => {
                let attn_w = w.pp("0");
                let ff_w = w.pp("1");
                Ok(Self {
                    ln0: attn_w.layer_norm("norm1", dim, eps, true)?,
                    ln1: attn_w.layer_norm("norm2", dim, eps, true)?,
                    to_q: attn_w.linear("to_q", dim, inner)?,
                    kv: PerceiverKvProj::Fused {
                        to_kv: Box::new(attn_w.linear("to_kv", dim, 2 * inner)?),
                    },
                    to_out: attn_w.linear("to_out", inner, dim)?,
                    attn: Attention::new(cfg.heads, cfg.dim_head),
                    ff_norm: ff_w.layer_norm("0", dim, eps, true)?,
                    ff_fc1: ff_w.linear("1", dim, ff_inner)?,
                    ff_fc2: ff_w.linear("3", ff_inner, dim)?,
                })
            }
        }
    }

    /// Execute one Perceiver block in-place on `latents` (`[N, Q, hidden]`) attending over
    /// `[ln0(x); ln1(latents)]` (`[N, S_img + Q, hidden]`).
    pub fn forward_in_place(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        latents: &mut Tensor,
    ) -> strassen::Result<()> {
        let (n, s_img, hidden) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        let q_len = latents.dim(1)?;
        let kv_len = s_img + q_len;
        let (h, hd) = (self.attn.heads, self.attn.head_dim);
        let inner = h * hd;

        // 1. Perceiver cross-attention over [ln0(x), ln1(latents)] + residual.
        ctx.scope(|s| {
            let x_norm = self.ln0.forward(s, x)?;
            let lat_norm = self.ln1.forward(s, latents)?;
            let kv_in = Tensor::cat(s, &[&x_norm, &lat_norm], 1)?.view([n * kv_len, hidden])?;
            let q = self
                .to_q
                .forward(s, &lat_norm.view([n * q_len, hidden])?)?
                .view([n, q_len, h, hd])?;
            let (k, v) = match &self.kv {
                PerceiverKvProj::Split { to_k, to_v } => (
                    to_k.forward(s, &kv_in)?.view([n, kv_len, h, hd])?,
                    to_v.forward(s, &kv_in)?.view([n, kv_len, h, hd])?,
                ),
                PerceiverKvProj::Fused { to_kv } => {
                    let kv = to_kv.forward(s, &kv_in)?;
                    let k = kv
                        .narrow(1, 0, inner)?
                        .contiguous(s)?
                        .view([n, kv_len, h, hd])?;
                    let v = kv
                        .narrow(1, inner, inner)?
                        .contiguous(s)?
                        .view([n, kv_len, h, hd])?;
                    (k, v)
                }
            };
            let ao = self
                .attn
                .forward(s, &q, &k, &v, AttnSpec::new().with_ulysses(UlyssesMode::Disabled))?
                .view([n * q_len, inner])?;
            let proj = self.to_out.forward(s, &ao)?.view([n, q_len, hidden])?;
            nn::add_in_place(s, latents, &proj)
        })?;

        // 2. Pre-LN GELU FFN + residual.
        ctx.scope(|s| {
            let normed = self.ff_norm.forward(s, latents)?;
            let h1 = self.ff_fc1.forward(s, &normed)?;
            let act = apply_vision_activation(s, &h1, ClipActivation::GeluErf)?;
            let out = self.ff_fc2.forward(s, &act)?;
            nn::add_in_place(s, latents, &out)
        })
    }
}

/// Pinned modules of [`PerceiverResampler`].
#[derive(Debug)]
pub struct PerceiverResamplerModules {
    pub latents: WeightTensor,
    pub proj_in: Linear,
    pub proj_out: Linear,
    pub norm_out: LayerNorm,
    pub layers: Vec<PerceiverAttentionBlock>,
}

impl PerceiverResamplerModules {
    pub fn load(cfg: &PerceiverResamplerConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let latents = w.tensor("latents", [1, cfg.num_queries, cfg.hidden_dims])?;
        let proj_in = w.linear_bias("proj_in", cfg.embed_dims, cfg.hidden_dims)?;
        let proj_out = w.linear_bias("proj_out", cfg.hidden_dims, cfg.output_dims)?;
        let norm_out = w.layer_norm("norm_out", cfg.output_dims, cfg.layer_norm_eps, true)?;
        let mut layers = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            layers.push(PerceiverAttentionBlock::load(
                cfg,
                &w.pp(format!("layers.{i}")),
            )?);
        }
        Ok(Self {
            latents,
            proj_in,
            proj_out,
            norm_out,
            layers,
        })
    }
}

/// Executable IP-Adapter Plus Perceiver Resampler (`h94/ip-adapter-plus-sdxl-vit-h`).
///
/// Maps `[N, S_img, embed_dims]` visual hidden states -> `[N, num_queries, output_dims]` (or
/// concatenated `[1, N * num_queries, output_dims]` / CFG `[2, N * num_queries, output_dims]`).
#[derive(Debug)]
pub struct PerceiverResampler {
    pub config: PerceiverResamplerConfig,
    pub pinned: PinnedModule<PerceiverResamplerModules>,
    pub manifest: WeightManifest,
}

impl PerceiverResampler {
    pub fn load(config: PerceiverResamplerConfig, w: &WeightLoader) -> strassen::Result<Self> {
        config
            .validate()
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let pinned = w.pinned_group("ip_adapter_image_proj", |g| {
            PerceiverResamplerModules::load(&config, g)
        })?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config,
            pinned,
            manifest,
        })
    }

    /// Project `image_hidden_states` (`[N, S_img, embed_dims]`) -> `[N, num_queries, output_dims]`.
    pub fn forward(
        &self,
        ctx: &StepCtx,
        image_hidden_states: &Tensor,
    ) -> strassen::Result<Tensor> {
        image_hidden_states.validate_live()?;
        if image_hidden_states.ndim() != 3 {
            return Err(strassen::Error::Config(format!(
                "PerceiverResampler::forward expects 3D [N, S_img, embed_dims], got {:?}",
                image_hidden_states.shape()
            )));
        }
        let (n, s_img, embed) = (
            image_hidden_states.dim(0)?,
            image_hidden_states.dim(1)?,
            image_hidden_states.dim(2)?,
        );
        if n == 0 || s_img == 0 || embed != self.config.embed_dims {
            return Err(strassen::Error::Config(format!(
                "PerceiverResampler::forward input shape {:?} incompatible with embed_dims={}",
                image_hidden_states.shape(),
                self.config.embed_dims
            )));
        }
        let q = self.config.num_queries;
        let out_dim = self.config.output_dims;
        let dtype = image_hidden_states.dtype();

        self.pinned.with_pinned(ctx, |m| {
            ctx.scoped_out([n, q, out_dim], dtype, |s, out| {
                let x = m.proj_in.forward(s, image_hidden_states)?;
                let lat_one = m.latents.as_tensor();
                let mut latents = if n == 1 {
                    let mut buf = s.alloc([1, q, self.config.hidden_dims], dtype)?;
                    nn::copy_into(s, lat_one, &mut buf)?;
                    buf
                } else {
                    let refs: Vec<&Tensor> = vec![lat_one; n];
                    Tensor::cat(s, &refs, 0)?
                };

                for block in &m.layers {
                    block.forward_in_place(s, &x, &mut latents)?;
                }

                let proj = m.proj_out.forward(s, &latents)?;
                let normed = m.norm_out.forward(s, &proj)?;
                nn::copy_into(s, &normed, out)
            })
        })
    }

    /// Project `N` reference images (`[N, S_img, embed_dims]`) and concatenate their query tokens
    /// along the sequence axis into `[1, N * num_queries, output_dims]`.
    pub fn forward_concat_images(
        &self,
        ctx: &StepCtx,
        image_hidden_states: &Tensor,
    ) -> strassen::Result<Tensor> {
        let per_img = self.forward(ctx, image_hidden_states)?;
        let n = per_img.dim(0)?;
        let q = per_img.dim(1)?;
        let d = per_img.dim(2)?;
        per_img.view([1, n * q, d])
    }

    /// Build CFG-ready `[2, N * num_queries, output_dims]` IP-Adapter image tokens (`[uncond, cond]`):
    /// - When `uncond_hidden_states` is `None`: batch `0` is exact all-zero unconditional image
    ///   embeddings (`0.0` across all `N * num_queries * output_dims` elements), and batch `1` is
    ///   the concatenated resampled reference tokens.
    /// - When `uncond_hidden_states` is `Some(u)`: batch `0` is `forward_concat_images(u)` (matching
    ///   Diffusers' zero-pixel vision-encoder unconditional path) and batch `1` is `cond`.
    pub fn forward_for_cfg(
        &self,
        ctx: &StepCtx,
        cond_hidden_states: &Tensor,
        uncond_hidden_states: Option<&Tensor>,
    ) -> strassen::Result<Tensor> {
        let cond = self.forward_concat_images(ctx, cond_hidden_states)?;
        let seq = cond.dim(1)?;
        let dim = cond.dim(2)?;
        let dtype = cond.dtype();

        ctx.scoped_out([2, seq, dim], dtype, |s, out| {
            let uncond = match uncond_hidden_states {
                Some(u) => {
                    let u_tok = self.forward_concat_images(s, u)?;
                    if u_tok.shape() != cond.shape() {
                        return Err(strassen::Error::Config(format!(
                            "PerceiverResampler::forward_for_cfg uncond shape {:?} != cond shape {:?}",
                            u_tok.shape(),
                            cond.shape()
                        )));
                    }
                    u_tok
                }
                None => alloc_zero_tensor(s, [1, seq, dim], dtype)?,
            };
            let cat = Tensor::cat(s, &[&uncond, &cond], 0)?;
            nn::copy_into(s, &cat, out)
        })
    }
}

/// Offline single-source-of-truth manifest descriptor for [`PerceiverResampler`].
#[derive(Debug, Clone)]
pub struct PerceiverResamplerModel {
    pub config: PerceiverResamplerConfig,
}

impl PerceiverResamplerModel {
    pub fn new(config: PerceiverResamplerConfig) -> Self {
        Self { config }
    }

    /// Canonical TensorFS/Diffusers layout (`55` keys, matching `ipadapter.sdxl.json`).
    pub fn sdxl_plus() -> Self {
        Self::new(PerceiverResamplerConfig::sdxl_plus())
    }

    /// Canonical raw `h94` safetensors layout (`51` keys, matching `ip-adapter-plus_sdxl_vit-h.safetensors`).
    pub fn sdxl_plus_raw() -> Self {
        Self::new(PerceiverResamplerConfig::sdxl_plus_raw())
    }

    pub fn weight_manifest(&self) -> WeightManifest {
        let loader = WeightLoader::manifest();
        PerceiverResampler::load(self.config.clone(), &loader)
            .expect("valid PerceiverResamplerConfig manifest dry-run")
            .manifest
    }

    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.weight_manifest().to_expected_tensors()
    }
}

// ============================================================================
// 70-Site UNet `attn2` Cross-Attention Steering (`to_k_ip` / `to_v_ip`)
// ============================================================================

/// Metadata mapping one `ip_adapter.{ip_index}.to_{k,v}_ip.weight` projection pair to its exact
/// SDXL UNet `attn2` transformer block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IpAdapterSiteSpec {
    /// Exact odd index in `ip_adapter.{ip_index}.to_{k,v}_ip.weight` (`1, 3, 5, ..., 139`).
    pub ip_index: usize,
    /// Zero-based ordinal (`0..70`) in Diffusers `attn_processors` registration order.
    pub site_ordinal: usize,
    /// Owning [`SdxlStageKind`] stage in [`crate::SdxlUnet`].
    pub stage: SdxlStageKind,
    /// Transformer block index within `stage`'s `Transformer2DModel::blocks`.
    pub block_idx: usize,
    /// Full Diffusers UNet block prefix (e.g. `"down_blocks.1.attentions.0.transformer_blocks.0"`).
    pub unet_prefix: String,
    /// Projection output channels (`640` or `1280` for canonical SDXL).
    pub channels: usize,
    /// Projection input channels (`2048` for canonical SDXL).
    pub cross_attention_dim: usize,
}

/// Build the exact SDXL UNet cross-attention site table in Diffusers `UNet2DConditionModel`
/// registration order (`down_blocks` -> `up_blocks` -> `mid_block`, odd indices `1, 3, ..., 139`).
///
/// For canonical SDXL (`SdxlConfig::base_1_0()`), this produces exactly `70` sites:
/// - `1, 3, 5, 7`: `down_blocks.1.attentions.{0,1}` (`640` ch)
/// - `9..=47`: `down_blocks.2.attentions.{0,1}` (`1280` ch)
/// - `49..=107`: `up_blocks.0.attentions.{0,1,2}` (`1280` ch)
/// - `109..=119`: `up_blocks.1.attentions.{0,1,2}` (`640` ch)
/// - `121..=139`: `mid_block.attentions.0` (`1280` ch)
pub fn sdxl_ip_adapter_site_map(cfg: &SdxlConfig) -> Vec<IpAdapterSiteSpec> {
    let c1 = cfg.block_out_channels[1] as usize;
    let c2 = cfg.block_out_channels[2] as usize;
    let cross = cfg.cross_attention_dim as usize;
    let l1 = cfg.transformer_layers_per_block[1];
    let l2 = cfg.transformer_layers_per_block[2];
    let lmid = cfg.mid_block_transformer_layers;

    // Exact PyTorch / Diffusers `UNet2DConditionModel` registration order:
    // `down_blocks`, then `up_blocks`, then `mid_block`!
    let stage_table: [(SdxlStageKind, &str, usize, usize); 11] = [
        (SdxlStageKind::Down1Stage0, "down_blocks.1.attentions.0", l1, c1),
        (SdxlStageKind::Down1Stage1, "down_blocks.1.attentions.1", l1, c1),
        (SdxlStageKind::Down2Stage0, "down_blocks.2.attentions.0", l2, c2),
        (SdxlStageKind::Down2Stage1, "down_blocks.2.attentions.1", l2, c2),
        (SdxlStageKind::Up0Stage0, "up_blocks.0.attentions.0", l2, c2),
        (SdxlStageKind::Up0Stage1, "up_blocks.0.attentions.1", l2, c2),
        (SdxlStageKind::Up0Stage2, "up_blocks.0.attentions.2", l2, c2),
        (SdxlStageKind::Up1Stage0, "up_blocks.1.attentions.0", l1, c1),
        (SdxlStageKind::Up1Stage1, "up_blocks.1.attentions.1", l1, c1),
        (SdxlStageKind::Up1Stage2, "up_blocks.1.attentions.2", l1, c1),
        (SdxlStageKind::MidBlock, "mid_block.attentions.0", lmid, c2),
    ];

    let total: usize = stage_table.iter().map(|&(_, _, layers, _)| layers).sum();
    let mut sites = Vec::with_capacity(total);
    let mut ordinal = 0usize;
    for (stage, attn_prefix, layers, channels) in stage_table {
        for block_idx in 0..layers {
            sites.push(IpAdapterSiteSpec {
                ip_index: 2 * ordinal + 1,
                site_ordinal: ordinal,
                stage,
                block_idx,
                unet_prefix: format!("{attn_prefix}.transformer_blocks.{block_idx}"),
                channels,
                cross_attention_dim: cross,
            });
            ordinal += 1;
        }
    }
    sites
}

/// Per-request IP-Adapter steering scale schedule across SDXL UNet cross-attention blocks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum IpAdapterScale {
    /// Uniform scalar strength applied to all cross-attention sites (`0.0` cleanly skips steering).
    Uniform(f32),
    /// Per-[`SdxlStageKind`] scale map (stages not in map receive `0.0`). Enables SDXL style-only
    /// (`Up0Stage1`) and layout/composition-only (`Down2Stage1`) steering recipes.
    PerStage(BTreeMap<SdxlStageKind, f32>),
    /// Explicit per-site scale vector indexed by `site_ordinal` (`0..num_sites`).
    PerSite(Vec<f32>),
}

impl IpAdapterScale {
    /// Uniform scalar strength across all 70 cross-attention sites.
    #[inline]
    pub fn uniform(scale: f32) -> Self {
        Self::Uniform(scale)
    }

    /// SDXL InstantX style-only recipe: steers `up_blocks.0.attentions.1` (`Up0Stage1`).
    pub fn style_only(scale: f32) -> Self {
        let mut map = BTreeMap::new();
        map.insert(SdxlStageKind::Up0Stage1, scale);
        Self::PerStage(map)
    }

    /// SDXL InstantX composition/layout-only recipe: steers `down_blocks.2.attentions.1` (`Down2Stage1`).
    pub fn layout_only(scale: f32) -> Self {
        let mut map = BTreeMap::new();
        map.insert(SdxlStageKind::Down2Stage1, scale);
        Self::PerStage(map)
    }

    /// SDXL InstantX combined style + composition recipe (`Up0Stage1` + `Down2Stage1`).
    pub fn style_and_layout(style_scale: f32, layout_scale: f32) -> Self {
        let mut map = BTreeMap::new();
        map.insert(SdxlStageKind::Up0Stage1, style_scale);
        map.insert(SdxlStageKind::Down2Stage1, layout_scale);
        Self::PerStage(map)
    }

    /// Custom per-stage scale map.
    pub fn per_stage(map: BTreeMap<SdxlStageKind, f32>) -> Self {
        Self::PerStage(map)
    }

    /// Explicit per-site scale vector (`len == num_sites`).
    pub fn per_site(scales: Vec<f32>) -> Self {
        Self::PerSite(scales)
    }

    /// Validate that all scale values are finite and `PerSite` matches `num_sites`.
    pub fn validate(&self, num_sites: usize) -> strassen::Result<()> {
        match self {
            Self::Uniform(s) => {
                if !s.is_finite() {
                    return Err(strassen::Error::Config(format!(
                        "IpAdapterScale::Uniform must be finite, got {s}"
                    )));
                }
            }
            Self::PerStage(map) => {
                for (&stage, &s) in map {
                    if !s.is_finite() {
                        return Err(strassen::Error::Config(format!(
                            "IpAdapterScale::PerStage({stage:?}) must be finite, got {s}"
                        )));
                    }
                }
            }
            Self::PerSite(scales) => {
                if scales.len() != num_sites {
                    return Err(strassen::Error::Config(format!(
                        "IpAdapterScale::PerSite length {} != expected UNet site count {num_sites}",
                        scales.len()
                    )));
                }
                for (i, &s) in scales.iter().enumerate() {
                    if !s.is_finite() {
                        return Err(strassen::Error::Config(format!(
                            "IpAdapterScale::PerSite[{i}] must be finite, got {s}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Returns `true` when every active site has scale `0.0` (so IP-Adapter attention can be skipped).
    pub fn is_all_zero(&self) -> bool {
        match self {
            Self::Uniform(s) => *s == 0.0,
            Self::PerStage(map) => map.values().all(|&s| s == 0.0),
            Self::PerSite(scales) => scales.iter().all(|&s| s == 0.0),
        }
    }

    /// Look up the steering scale for `(stage, site_ordinal)`.
    #[inline]
    pub fn scale_for(&self, stage: SdxlStageKind, site_ordinal: usize) -> f32 {
        match self {
            Self::Uniform(s) => *s,
            Self::PerStage(map) => map.get(&stage).copied().unwrap_or(0.0),
            Self::PerSite(scales) => scales.get(site_ordinal).copied().unwrap_or(0.0),
        }
    }

    /// Deterministic 64-bit fingerprint of this scale schedule for [`strassen::v1::graph::StepGraph`]
    /// geometry keying.
    ///
    /// Canonicalizes `-0.0` to `+0.0` and omits zero-valued `PerStage` entries so equivalent
    /// schedules share a single fingerprint while any active scale or stage/site change triggers
    /// `StepGraph` invalidation.
    pub fn fingerprint(&self) -> u64 {
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0100_0000_01b3;
        let mix_u64 = |mut h: u64, v: u64| -> u64 {
            for b in v.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(FNV_PRIME);
            }
            h
        };
        let norm_bits = |s: f32| -> u32 {
            if s == 0.0 {
                0.0f32.to_bits()
            } else {
                s.to_bits()
            }
        };
        if self.is_all_zero() {
            return 0;
        }
        let mut h = FNV_OFFSET;
        match self {
            Self::Uniform(s) => {
                h = mix_u64(h, 1);
                h = mix_u64(h, u64::from(norm_bits(*s)));
            }
            Self::PerStage(map) => {
                h = mix_u64(h, 2);
                for (&stage, &s) in map {
                    if s == 0.0 {
                        continue;
                    }
                    h = mix_u64(h, stage_index(stage) as u64);
                    h = mix_u64(h, u64::from(norm_bits(s)));
                }
            }
            Self::PerSite(scales) => {
                h = mix_u64(h, 3);
                h = mix_u64(h, scales.len() as u64);
                for &s in scales {
                    h = mix_u64(h, u64::from(norm_bits(s)));
                }
            }
        }
        h
    }
}

/// One cross-attention IP-Adapter projection site (`to_k_ip` + `to_v_ip`, no bias).
#[derive(Debug)]
pub struct IpAdapterAttnSite {
    pub ip_index: usize,
    pub site_ordinal: usize,
    pub to_k_ip: Linear,
    pub to_v_ip: Linear,
}

/// Pinned table of all SDXL UNet `attn2` IP-Adapter sites, pre-indexed by [`SdxlStageKind`] ordinal (`0..13`).
#[derive(Debug)]
pub struct IpAdapterAttnModules {
    by_stage: [Vec<IpAdapterAttnSite>; 13],
}

impl IpAdapterAttnModules {
    pub fn load(cfg: &SdxlConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let specs = sdxl_ip_adapter_site_map(cfg);
        let mut by_stage: [Vec<IpAdapterAttnSite>; 13] = std::array::from_fn(|_| Vec::new());
        for spec in specs {
            let site_w = w.pp(spec.ip_index.to_string());
            let to_k_ip = site_w.linear("to_k_ip", spec.cross_attention_dim, spec.channels)?;
            let to_v_ip = site_w.linear("to_v_ip", spec.cross_attention_dim, spec.channels)?;
            by_stage[stage_index(spec.stage)].push(IpAdapterAttnSite {
                ip_index: spec.ip_index,
                site_ordinal: spec.site_ordinal,
                to_k_ip,
                to_v_ip,
            });
        }
        Ok(Self { by_stage })
    }

    /// Return the ordered slice of [`IpAdapterAttnSite`] projections for UNet stage `stage_idx` (`0..13`).
    #[inline]
    pub fn stage_sites(&self, stage_idx: usize) -> &[IpAdapterAttnSite] {
        self.by_stage.get(stage_idx).map_or(&[], Vec::as_slice)
    }
}

#[inline]
fn stage_index(stage: SdxlStageKind) -> usize {
    match stage {
        SdxlStageKind::Down0Conv => 0,
        SdxlStageKind::Down1Stage0 => 1,
        SdxlStageKind::Down1Stage1 => 2,
        SdxlStageKind::Down2Stage0 => 3,
        SdxlStageKind::Down2Stage1 => 4,
        SdxlStageKind::MidBlock => 5,
        SdxlStageKind::Up0Stage0 => 6,
        SdxlStageKind::Up0Stage1 => 7,
        SdxlStageKind::Up0Stage2 => 8,
        SdxlStageKind::Up1Stage0 => 9,
        SdxlStageKind::Up1Stage1 => 10,
        SdxlStageKind::Up1Stage2 => 11,
        SdxlStageKind::Up2Conv => 12,
    }
}

/// Loaded 70-site `to_k_ip` / `to_v_ip` cross-attention projections for [`crate::SdxlUnet`].
#[derive(Debug)]
pub struct IpAdapterAttnWeights {
    pub config: SdxlConfig,
    pub num_sites: usize,
    pub pinned: PinnedModule<IpAdapterAttnModules>,
    pub manifest: WeightManifest,
}

impl IpAdapterAttnWeights {
    /// Load all SDXL `attn2` IP-Adapter projections using bare keys (`"{k}.to_{k,v}_ip.weight"`,
    /// matching TensorFS component `"ip_adapter"`). For raw `h94` checkpoints with `"ip_adapter."`
    /// prefix, pass `&loader.pp("ip_adapter")`.
    pub fn load(config: SdxlConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let num_sites = sdxl_ip_adapter_site_map(&config).len();
        let pinned = w.pinned_group("ip_adapter_attn", |g| {
            IpAdapterAttnModules::load(&config, g)
        })?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config,
            num_sites,
            pinned,
            manifest,
        })
    }

    /// Validate a `tensorfs::format::Component` (`ip_adapter`) before loading: rejects FaceID /
    /// FaceLoRA keys loudly and verifies exact shape compatibility against `unet_config`.
    pub fn validate_component(component: &Component, unet_config: &SdxlConfig) -> Result<()> {
        reject_unsupported_ip_adapter_component(component)?;
        let expected: BTreeMap<String, Vec<u64>> = IpAdapterAttnModel::new(unet_config.clone())
            .expected_tensors()
            .into_iter()
            .map(|t| (t.key, t.shape))
            .collect();
        let actual: BTreeMap<String, Vec<u64>> = component
            .tensors
            .iter()
            .map(|t| {
                let k = t
                    .key
                    .strip_prefix("ip_adapter.")
                    .unwrap_or(t.key.as_str())
                    .to_owned();
                (k, t.shape.clone())
            })
            .collect();
        if actual != expected {
            return Err(SdxlError::Config(format!(
                "IP-Adapter attention component key/shape mismatch: got {} tensors, expected {} matching SDXL UNet cross_attention_dim={}",
                actual.len(),
                expected.len(),
                unet_config.cross_attention_dim
            )));
        }
        Ok(())
    }
}

/// Offline single-source-of-truth manifest descriptor for [`IpAdapterAttnWeights`].
#[derive(Debug, Clone)]
pub struct IpAdapterAttnModel {
    pub config: SdxlConfig,
}

impl IpAdapterAttnModel {
    pub fn new(config: SdxlConfig) -> Self {
        Self { config }
    }

    pub fn sdxl_base_1_0() -> Self {
        Self::new(SdxlConfig::base_1_0())
    }

    pub fn weight_manifest(&self) -> WeightManifest {
        let loader = WeightLoader::manifest();
        IpAdapterAttnWeights::load(self.config.clone(), &loader)
            .expect("valid SdxlConfig IP-Adapter manifest dry-run")
            .manifest
    }

    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.weight_manifest().to_expected_tensors()
    }
}

/// Per-step IP-Adapter steering payload passed to [`crate::SdxlUnet::forward_with_ip_adapter`] or
/// [`crate::SdxlUnet::forward_with_conditioning`].
#[derive(Debug, Clone)]
pub struct IpAdapterSteering<'a> {
    /// Loaded 70-site `to_k_ip` / `to_v_ip` cross-attention projections.
    pub weights: &'a IpAdapterAttnWeights,
    /// Resampled IP-Adapter image tokens of shape `[batch, ip_tokens, cross_attention_dim]` or
    /// `[batch * ip_tokens, cross_attention_dim]` (BF16).
    pub image_tokens: &'a Tensor,
    /// Uniform or per-block/per-site steering scale schedule.
    pub scale: IpAdapterScale,
}

impl<'a> IpAdapterSteering<'a> {
    pub fn new(
        weights: &'a IpAdapterAttnWeights,
        image_tokens: &'a Tensor,
        scale: IpAdapterScale,
    ) -> Self {
        Self {
            weights,
            image_tokens,
            scale,
        }
    }

    /// Validate steering compatibility against `unet_cfg` and `batch`, returning the flattened
    /// `[batch * ip_tokens, cross_attention_dim]` token view and `ip_tokens`.
    pub fn validate_for_unet(
        &self,
        unet_cfg: &SdxlConfig,
        batch: usize,
    ) -> strassen::Result<(Tensor, usize)> {
        self.scale.validate(self.weights.num_sites)?;
        if self.weights.config.block_out_channels != unet_cfg.block_out_channels
            || self.weights.config.transformer_layers_per_block
                != unet_cfg.transformer_layers_per_block
            || self.weights.config.mid_block_transformer_layers
                != unet_cfg.mid_block_transformer_layers
            || self.weights.config.cross_attention_dim != unet_cfg.cross_attention_dim
        {
            return Err(strassen::Error::Config(format!(
                "IpAdapterSteering weights config {:?} does not match UNet config {:?}",
                self.weights.config, unet_cfg
            )));
        }
        self.image_tokens.validate_live()?;
        let cross = unet_cfg.cross_attention_dim as usize;
        match self.image_tokens.ndim() {
            3 => {
                let (b, ip_len, d) = (
                    self.image_tokens.dim(0)?,
                    self.image_tokens.dim(1)?,
                    self.image_tokens.dim(2)?,
                );
                if b != batch || ip_len == 0 || d != cross {
                    return Err(strassen::Error::Config(format!(
                        "IpAdapterSteering 3D image_tokens shape {:?} != expected [{batch}, ip_len>=1, {cross}]",
                        self.image_tokens.shape()
                    )));
                }
                Ok((self.image_tokens.view([batch * ip_len, cross])?, ip_len))
            }
            2 => {
                let (rows, d) = (self.image_tokens.dim(0)?, self.image_tokens.dim(1)?);
                if rows == 0 || !rows.is_multiple_of(batch) || d != cross {
                    return Err(strassen::Error::Config(format!(
                        "IpAdapterSteering 2D image_tokens shape {:?} != expected [{batch}*ip_len, {cross}]",
                        self.image_tokens.shape()
                    )));
                }
                Ok((self.image_tokens.clone(), rows / batch))
            }
            other => Err(strassen::Error::Config(format!(
                "IpAdapterSteering image_tokens must be 2D or 3D, got rank {other} ({:?})",
                self.image_tokens.shape()
            ))),
        }
    }
}

/// Pre-encoded IP-Adapter Plus conditioning tokens ready for UNet denoising (`[batch, N*16, 2048]`).
#[derive(Debug)]
pub struct IpAdapterConditioning {
    /// Image prompt tokens (`[1, N*16, 2048]` when `cfg == false`, `[2, N*16, 2048]` `[uncond, cond]` when `cfg == true`).
    pub image_tokens: Tensor,
    /// Number of reference images encoded.
    pub num_images: usize,
    /// Number of tokens per batch item (`num_images * num_queries`).
    pub tokens_per_batch: usize,
}

/// End-to-end IP-Adapter Plus image encoder pairing [`ClipVisionEncoder`] + [`PerceiverResampler`].
#[derive(Debug)]
pub struct IpAdapterPlusEncoder {
    pub vision: ClipVisionEncoder,
    pub resampler: PerceiverResampler,
}

impl IpAdapterPlusEncoder {
    pub fn new(vision: ClipVisionEncoder, resampler: PerceiverResampler) -> Result<Self> {
        if vision.config.hidden_size != resampler.config.embed_dims {
            return Err(SdxlError::Config(format!(
                "IpAdapterPlusEncoder vision hidden_size ({}) != resampler embed_dims ({})",
                vision.config.hidden_size, resampler.config.embed_dims
            )));
        }
        Ok(Self { vision, resampler })
    }

    /// Encode `N` preprocessed CLIP pixel tensors (`[N, 3, image_size, image_size]`, `Layout::Nchw`)
    /// through OpenCLIP ViT-H/14 (`hidden_states[-2]`) and the Perceiver Resampler into
    /// [`IpAdapterConditioning`]:
    /// - `classifier_free == false`: `[1, N * num_queries, output_dims]`
    /// - `classifier_free == true` & `zero_uncond_embeds == true`: `[2, N * num_queries, output_dims]`
    ///   with exact all-zero unconditional image embeds in batch 0.
    /// - `classifier_free == true` & `zero_uncond_embeds == false`: `[2, N * num_queries, output_dims]`
    ///   with zero-pixel vision-encoded unconditional embeds in batch 0 (Diffusers `encode_image`).
    pub fn encode_pixels(
        &mut self,
        ctx: &mut StepCtx,
        pixel_values: &Tensor,
        classifier_free: bool,
        zero_uncond_embeds: bool,
    ) -> strassen::Result<IpAdapterConditioning> {
        pixel_values.validate_live()?;
        if pixel_values.ndim() != 4 {
            return Err(strassen::Error::Config(format!(
                "IpAdapterPlusEncoder::encode_pixels expects 4D [N, C, H, W], got {:?}",
                pixel_values.shape()
            )));
        }
        let num_images = pixel_values.dim(0)?;
        let vis_out = self.vision.forward(ctx, pixel_values)?;
        let tokens = if !classifier_free {
            self.resampler
                .forward_concat_images(ctx, &vis_out.penultimate_hidden_states)?
        } else if zero_uncond_embeds {
            self.resampler
                .forward_for_cfg(ctx, &vis_out.penultimate_hidden_states, None)?
        } else {
            let zero_px = alloc_zero_tensor(ctx, pixel_values.dim_vec(), pixel_values.dtype())?
                .with_layout(Layout::Nchw);
            let uncond_vis = self.vision.forward(ctx, &zero_px)?;
            self.resampler.forward_for_cfg(
                ctx,
                &vis_out.penultimate_hidden_states,
                Some(&uncond_vis.penultimate_hidden_states),
            )?
        };
        let tokens_per_batch = tokens.dim(1)?;
        Ok(IpAdapterConditioning {
            image_tokens: tokens,
            num_images,
            tokens_per_batch,
        })
    }
}

// ============================================================================
// Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use strassen::engine::Engine;
    use strassen::kernels::{QuantLane, SmArch};
    use strassen::v1::graph::StepGraph;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfTensor};

    use super::*;
    use crate::{
        ControlNetCondition, ControlNetUnionConfig, ControlNetUnionMode, ControlNetUnionModel,
        SdxlStepState, SdxlUnet, deterministic_f32_vec,
    };

    fn read_safetensors_header(path: &str) -> BTreeMap<String, Vec<u64>> {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let hdr_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        let hdr: Value = serde_json::from_slice(&bytes[8..8 + hdr_len]).unwrap();
        let mut map = BTreeMap::new();
        for (k, v) in hdr.as_object().unwrap() {
            if k == "__metadata__" {
                continue;
            }
            let shape: Vec<u64> = v["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap())
                .collect();
            map.insert(k.clone(), shape);
        }
        map
    }

    fn make_component(class: &str, tensors: BTreeMap<String, Vec<u64>>) -> Component {
        Component {
            name: "comp".into(),
            class: ClassRef::new("diffusers", "0.36.0", class),
            config: Config::new(),
            tensors: tensors
                .into_iter()
                .map(|(key, shape)| TfTensor {
                    key,
                    dtype: Dtype::BF16,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: Dtype::BF16.byte_len(&shape).unwrap_or(0),
                    }),
                    shape,
                })
                .collect(),
            assets: BTreeMap::new(),
            config_file: None,
        }
    }

    fn mini_vision_config() -> ClipVisionConfig {
        ClipVisionConfig {
            image_size: 8,
            patch_size: 4, // 2x2 = 4 patches + 1 CLS = 5 tokens
            num_channels: 3,
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 3,
            num_attention_heads: 2, // head_dim = 4
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            activation: ClipActivation::GeluErf,
            with_projection: true,
            projection_dim: 6,
        }
    }

    fn mini_resampler_config(layout: IpAdapterLayout) -> PerceiverResamplerConfig {
        PerceiverResamplerConfig {
            embed_dims: 8,
            output_dims: 8, // matches mini_sdxl_config cross_attention_dim = 8
            hidden_dims: 8,
            depth: 2,
            dim_head: 4,
            heads: 2,
            num_queries: 3,
            ffn_ratio: 2,
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            layout,
        }
    }

    fn mini_sdxl_config() -> SdxlConfig {
        SdxlConfig {
            in_channels: 4,
            out_channels: 4,
            block_out_channels: [4, 8, 16],
            transformer_layers_per_block: [0, 1, 1],
            mid_block_transformer_layers: 1,
            head_dim: 4,
            cross_attention_dim: 8,
            time_embed_dim: 8,
            add_embed_in_dim: 20,
            addition_time_embed_dim: 2,
            layers_per_block: 2,
            norm_num_groups: 2,
        }
    }

    #[test]
    fn openclip_vit_h_14_manifest_bijection_and_config_inference() {
        let cfg = ClipVisionConfig::openclip_vit_h_14();
        assert_eq!(cfg.grid_size(), 16);
        assert_eq!(cfg.num_patches(), 256);
        assert_eq!(cfg.num_tokens(), 257);
        assert_eq!(cfg.head_dim(), 80);
        assert_eq!(cfg.expected_tensor_count(), CLIP_VISION_VIT_H_TENSOR_COUNT);

        // Build exact canonical HuggingFace CLIPVisionModelWithProjection ViT-H/14 key map.
        let mut expected_hf: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        expected_hf.insert("vision_model.embeddings.class_embedding".into(), vec![1280]);
        expected_hf.insert(
            "vision_model.embeddings.patch_embedding.weight".into(),
            vec![1280, 3, 14, 14],
        );
        expected_hf.insert(
            "vision_model.embeddings.position_embedding.weight".into(),
            vec![257, 1280],
        );
        expected_hf.insert("vision_model.pre_layrnorm.weight".into(), vec![1280]);
        expected_hf.insert("vision_model.pre_layrnorm.bias".into(), vec![1280]);
        for i in 0..32 {
            let p = format!("vision_model.encoder.layers.{i}");
            for proj in ["k_proj", "v_proj", "q_proj", "out_proj"] {
                expected_hf.insert(format!("{p}.self_attn.{proj}.weight"), vec![1280, 1280]);
                expected_hf.insert(format!("{p}.self_attn.{proj}.bias"), vec![1280]);
            }
            expected_hf.insert(format!("{p}.layer_norm1.weight"), vec![1280]);
            expected_hf.insert(format!("{p}.layer_norm1.bias"), vec![1280]);
            expected_hf.insert(format!("{p}.mlp.fc1.weight"), vec![5120, 1280]);
            expected_hf.insert(format!("{p}.mlp.fc1.bias"), vec![5120]);
            expected_hf.insert(format!("{p}.mlp.fc2.weight"), vec![1280, 5120]);
            expected_hf.insert(format!("{p}.mlp.fc2.bias"), vec![1280]);
            expected_hf.insert(format!("{p}.layer_norm2.weight"), vec![1280]);
            expected_hf.insert(format!("{p}.layer_norm2.bias"), vec![1280]);
        }
        expected_hf.insert("vision_model.post_layernorm.weight".into(), vec![1280]);
        expected_hf.insert("vision_model.post_layernorm.bias".into(), vec![1280]);
        expected_hf.insert("visual_projection.weight".into(), vec![1024, 1280]);
        assert_eq!(expected_hf.len(), 520);

        let model = ClipVisionEncoderModel::openclip_vit_h_14();
        let actual: BTreeMap<String, Vec<u64>> = model
            .expected_tensors()
            .into_iter()
            .map(|t| (t.key, t.shape))
            .collect();
        assert_eq!(actual, expected_hf);

        // Verify without visual_projection (519 keys)
        let mut no_proj_cfg = cfg.clone();
        no_proj_cfg.with_projection = false;
        assert_eq!(
            ClipVisionEncoderModel::new(no_proj_cfg).expected_tensors().len(),
            519
        );

        // Verify Component inference & structural detector
        let comp = make_component("CLIPVisionModelWithProjection", expected_hf.clone());
        assert!(looks_like_clip_vision_vit_h(&comp));
        assert_eq!(ClipVisionConfig::from_component(&comp).unwrap(), cfg);

        // Tightened detector rejects deeper (>32 layer) towers and non-ViT-H patch shapes.
        let mut deeper = expected_hf.clone();
        deeper.insert(
            "vision_model.encoder.layers.32.mlp.fc2.weight".into(),
            vec![1280, 5120],
        );
        assert!(!looks_like_clip_vision_vit_h(&make_component(
            "CLIPVisionModelWithProjection",
            deeper
        )));
        let mut wrong_patch = expected_hf;
        wrong_patch.insert(
            "vision_model.embeddings.patch_embedding.weight".into(),
            vec![1664, 3, 14, 14],
        );
        assert!(!looks_like_clip_vision_vit_h(&make_component(
            "CLIPVisionModelWithProjection",
            wrong_patch
        )));
    }

    #[test]
    fn clip_image_preprocessor_resize_center_crop_and_normalize() {
        // Non-square 4x8 solid image with exact RGB (128, 64, 255) -> shortest edge 4 scaled to 4,
        // resized to 4x8, center-cropped to 4x4, normalized by CLIP mean/std.
        let mut rgb = Vec::with_capacity(4 * 8 * 3);
        for _ in 0..(4 * 8) {
            rgb.extend_from_slice(&[128u8, 64u8, 255u8]);
        }
        assert_eq!(clip_shortest_edge_resize_hw(4, 8, 4).unwrap(), (8, 4));
        assert_eq!(clip_shortest_edge_resize_hw(8, 4, 4).unwrap(), (4, 8));

        let chw = preprocess_clip_image_rgb_u8(&rgb, 4, 8, 4).unwrap();
        assert_eq!(chw.len(), 3 * 4 * 4);
        let exp_r = (128.0 / 255.0 - CLIP_IMAGE_MEAN[0]) / CLIP_IMAGE_STD[0];
        let exp_g = (64.0 / 255.0 - CLIP_IMAGE_MEAN[1]) / CLIP_IMAGE_STD[1];
        let exp_b = (255.0 / 255.0 - CLIP_IMAGE_MEAN[2]) / CLIP_IMAGE_STD[2];
        for i in 0..16 {
            assert!((chw[i] - exp_r).abs() < 1e-4);
            assert!((chw[16 + i] - exp_g).abs() < 1e-4);
            assert!((chw[32 + i] - exp_b).abs() < 1e-4);
        }

        // Batch of 2 images
        let batch = preprocess_clip_images_rgb_u8(&[(&rgb, 4, 8), (&rgb, 4, 8)], 4).unwrap();
        assert_eq!(batch.len(), 2 * 3 * 4 * 4);
        assert_eq!(&batch[..48], &batch[48..]);

        // Invalid dimensions & buffer lengths return Config error
        assert!(preprocess_clip_image_rgb_u8(&rgb, 0, 8, 4).is_err());
        assert!(preprocess_clip_image_rgb_u8(&rgb[..10], 4, 8, 4).is_err());
        assert!(preprocess_clip_images_rgb_u8(&[], 4).is_err());
    }

    #[test]
    fn openclip_vision_encoder_synthetic_forward_extracts_penultimate_hidden_states() {
        let cfg = mini_vision_config();
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 101);
        let mut encoder = ClipVisionEncoder::load(cfg.clone(), &loader).unwrap();
        let mut ctx = StepCtx::with_engine(engine, 256 * 1024).unwrap();
        ctx.begin_step();

        let px = ctx
            .from_host_f32_as_bf16(&deterministic_f32_vec(7, 2 * 3 * 8 * 8, 0.5), [2, 3, 8, 8])
            .unwrap()
            .with_layout(Layout::Nchw);
        let out = encoder.forward(&mut ctx, &px).unwrap();
        assert_eq!(out.penultimate_hidden_states.shape(), &[2, 5, 8]);
        assert_eq!(out.last_hidden_state.shape(), &[2, 5, 8]);
        assert_eq!(out.pooled_output.shape(), &[2, 8]);
        assert_eq!(out.image_embeds.as_ref().unwrap().shape(), &[2, 6]);

        let pen_vals = ctx.to_host_f32(&out.penultimate_hidden_states).unwrap();
        let last_vals = ctx.to_host_f32(&out.last_hidden_state).unwrap();
        assert!(pen_vals.iter().all(|v| v.is_finite()));
        assert!(last_vals.iter().all(|v| v.is_finite()));
        // Penultimate (`hidden_states[-2]`) must genuinely differ from final layer (`hidden_states[-1]`).
        let max_diff = pen_vals
            .iter()
            .zip(last_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1e-3, "penultimate vs last diff too small: {max_diff}");

        // Verify single-layer ClipVisionEncoder extracts pre_layrnorm as hidden_states[-2]
        let one_layer_cfg = ClipVisionConfig {
            num_hidden_layers: 1,
            ..cfg
        };
        let one_loader = WeightLoader::synthetic_on(
            Arc::clone(ctx.engine()),
            QuantLane::Bf16,
            202,
        );
        let mut one_enc = ClipVisionEncoder::load(one_layer_cfg, &one_loader).unwrap();
        let one_out = one_enc.forward(&mut ctx, &px).unwrap();
        assert_eq!(one_out.penultimate_hidden_states.shape(), &[2, 5, 8]);
        assert_ne!(
            ctx.to_host_f32(&one_out.penultimate_hidden_states).unwrap(),
            ctx.to_host_f32(&one_out.last_hidden_state).unwrap()
        );

        // Invalid spatial size returns Error::Config
        let bad_px = ctx
            .from_host_f32_as_bf16(&[0.0f32; 3 * 4 * 4], [1, 3, 4, 4])
            .unwrap()
            .with_layout(Layout::Nchw);
        assert!(matches!(
            encoder.forward(&mut ctx, &bad_px),
            Err(strassen::Error::Config(_))
        ));
    }

    #[test]
    fn perceiver_resampler_and_70_site_ip_adapter_biject_100_percent_with_tensorfs_and_h94_header() {
        // 1. Exact bijection against banked raw `h94/ip-adapter-plus_sdxl_vit-h.safetensors.header` (191 keys)!
        let hdr_path = format!(
            "{}/../../tensorfs/vectors/ip-adapter-headers/ip-adapter-plus_sdxl_vit-h.safetensors.header",
            env!("CARGO_MANIFEST_DIR")
        );
        let raw_hdr = read_safetensors_header(&hdr_path);
        assert_eq!(raw_hdr.len(), IP_ADAPTER_PLUS_SDXL_RAW_TOTAL_TENSOR_COUNT);

        let raw_image_proj: BTreeMap<String, Vec<u64>> = raw_hdr
            .iter()
            .filter_map(|(k, s)| k.strip_prefix("image_proj.").map(|r| (r.to_owned(), s.clone())))
            .collect();
        let raw_ip_adapter: BTreeMap<String, Vec<u64>> = raw_hdr
            .iter()
            .filter_map(|(k, s)| k.strip_prefix("ip_adapter.").map(|r| (r.to_owned(), s.clone())))
            .collect();
        assert_eq!(raw_image_proj.len(), IP_ADAPTER_PLUS_SDXL_RESAMPLER_RAW_TENSOR_COUNT);
        assert_eq!(raw_ip_adapter.len(), IP_ADAPTER_PLUS_SDXL_ATTN_TENSOR_COUNT);

        // Raw Resampler bijection + shape inference
        let rust_raw_proj: BTreeMap<String, Vec<u64>> = PerceiverResamplerModel::sdxl_plus_raw()
            .expected_tensors()
            .into_iter()
            .map(|t| (t.key, t.shape))
            .collect();
        assert_eq!(rust_raw_proj, raw_image_proj);

        let inferred_raw = PerceiverResamplerConfig::from_tensor_shapes(
            raw_image_proj.iter().map(|(k, s)| (k.as_str(), s.as_slice())),
        )
        .unwrap();
        assert_eq!(inferred_raw, PerceiverResamplerConfig::sdxl_plus_raw());

        // 70-site UNet attn2 bijection (including exact [640, 2048] vs [1280, 2048] & up_blocks before mid_block!)
        let sites = sdxl_ip_adapter_site_map(&SdxlConfig::base_1_0());
        assert_eq!(sites.len(), IP_ADAPTER_PLUS_SDXL_NUM_SITES);
        assert_eq!(sites[0].ip_index, 1);
        assert_eq!(sites[0].stage, SdxlStageKind::Down1Stage0);
        assert_eq!(sites[24].ip_index, 49);
        assert_eq!(sites[24].stage, SdxlStageKind::Up0Stage0);
        assert_eq!(sites[60].ip_index, 121);
        assert_eq!(sites[60].stage, SdxlStageKind::MidBlock);
        assert_eq!(sites[69].ip_index, 139);
        assert_eq!(sites[69].stage, SdxlStageKind::MidBlock);

        let rust_ip_attn: BTreeMap<String, Vec<u64>> = IpAdapterAttnModel::sdxl_base_1_0()
            .expected_tensors()
            .into_iter()
            .map(|t| (t.key, t.shape))
            .collect();
        assert_eq!(rust_ip_attn, raw_ip_adapter);

        // 2. Exact bijection against `crates/tensorfs/converters/ipadapter.sdxl.json` (55 + 140 keys)!
        let conv_path = format!(
            "{}/../../tensorfs/converters/ipadapter.sdxl.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let conv_json: Value =
            serde_json::from_str(&std::fs::read_to_string(&conv_path).unwrap()).unwrap();
        let comps = conv_json["components"].as_array().unwrap();
        let diff_proj_keys: Vec<String> = comps[0]["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r[0].as_str().unwrap().to_owned())
            .collect();
        let diff_attn_keys: Vec<String> = comps[1]["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r[0].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(
            diff_proj_keys.len(),
            IP_ADAPTER_PLUS_SDXL_RESAMPLER_DIFFUSERS_TENSOR_COUNT
        );
        assert_eq!(diff_attn_keys.len(), IP_ADAPTER_PLUS_SDXL_ATTN_TENSOR_COUNT);

        let rust_diff_proj_keys: Vec<String> = PerceiverResamplerModel::sdxl_plus()
            .expected_tensors()
            .into_iter()
            .map(|t| t.key)
            .collect();
        let mut s1 = rust_diff_proj_keys;
        let mut s2 = diff_proj_keys;
        s1.sort();
        s2.sort();
        assert_eq!(s1, s2);

        let rust_diff_attn_keys: Vec<String> = IpAdapterAttnModel::sdxl_base_1_0()
            .expected_tensors()
            .into_iter()
            .map(|t| t.key)
            .collect();
        assert_eq!(rust_diff_attn_keys, diff_attn_keys);
    }

    #[test]
    fn perceiver_resampler_diffusers_and_raw_h94_layouts_match_bit_for_bit_and_concat_multi_image() {
        // Build identical synthetic weights in H94Raw format and split to_kv into Diffusers format,
        // proving both layouts produce bit-exact identical outputs!
        let raw_cfg = mini_resampler_config(IpAdapterLayout::H94Raw);
        let diff_cfg = mini_resampler_config(IpAdapterLayout::Diffusers);
        let engine = Engine::cpu(SmArch::Sm89);

        let raw_manifest = PerceiverResamplerModel::new(raw_cfg.clone()).weight_manifest();
        let mut raw_bytes: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for (i, w) in raw_manifest.weights.iter().enumerate() {
            let numel: usize = w.shape.as_slice().iter().product();
            let vals = deterministic_f32_vec(1000 + i as u64, numel, 0.15);
            let mut b = Vec::with_capacity(numel * 2);
            for v in vals {
                b.extend_from_slice(&strassen::scheduler::f32_to_bf16_bits(v).to_le_bytes());
            }
            raw_bytes.insert(w.key.clone(), b);
        }

        // Convert raw_bytes -> diffusers_bytes using the exact `ipadapter.sdxl.json` mapping.
        let mut diff_bytes: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for key in [
            "latents",
            "proj_in.weight",
            "proj_in.bias",
            "proj_out.weight",
            "proj_out.bias",
            "norm_out.weight",
            "norm_out.bias",
        ] {
            diff_bytes.insert(key.into(), raw_bytes[key].clone());
        }
        for i in 0..raw_cfg.depth {
            for (dst, src) in [
                (format!("layers.{i}.ln0.weight"), format!("layers.{i}.0.norm1.weight")),
                (format!("layers.{i}.ln0.bias"), format!("layers.{i}.0.norm1.bias")),
                (format!("layers.{i}.ln1.weight"), format!("layers.{i}.0.norm2.weight")),
                (format!("layers.{i}.ln1.bias"), format!("layers.{i}.0.norm2.bias")),
                (format!("layers.{i}.attn.to_q.weight"), format!("layers.{i}.0.to_q.weight")),
                (format!("layers.{i}.attn.to_out.0.weight"), format!("layers.{i}.0.to_out.weight")),
                (format!("layers.{i}.ff.0.weight"), format!("layers.{i}.1.0.weight")),
                (format!("layers.{i}.ff.0.bias"), format!("layers.{i}.1.0.bias")),
                (
                    format!("layers.{i}.ff.1.net.0.proj.weight"),
                    format!("layers.{i}.1.1.weight"),
                ),
                (format!("layers.{i}.ff.1.net.2.weight"), format!("layers.{i}.1.3.weight")),
            ] {
                diff_bytes.insert(dst, raw_bytes[&src].clone());
            }
            let kv = &raw_bytes[&format!("layers.{i}.0.to_kv.weight")];
            let half = kv.len() / 2;
            diff_bytes.insert(format!("layers.{i}.attn.to_k.weight"), kv[..half].to_vec());
            diff_bytes.insert(format!("layers.{i}.attn.to_v.weight"), kv[half..].to_vec());
        }

        let raw_loader =
            WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), raw_bytes, 1);
        let diff_loader =
            WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), diff_bytes, 1);
        let raw_resampler = PerceiverResampler::load(raw_cfg, &raw_loader).unwrap();
        let diff_resampler = PerceiverResampler::load(diff_cfg, &diff_loader).unwrap();

        let ctx = StepCtx::with_engine(engine, 256 * 1024).unwrap();
        ctx.begin_step();

        // Multi-image input: N=2 reference images, S_img=5 tokens, embed=8 -> [1, 6, 8] and CFG [2, 6, 8]
        let x = ctx
            .from_host_f32_as_bf16(&deterministic_f32_vec(77, 2 * 5 * 8, 0.3), [2, 5, 8])
            .unwrap();
        let out_raw = raw_resampler.forward_concat_images(&ctx, &x).unwrap();
        let out_diff = diff_resampler.forward_concat_images(&ctx, &x).unwrap();
        assert_eq!(out_raw.shape(), &[1, 6, 8]);
        assert_eq!(out_diff.shape(), &[1, 6, 8]);

        let v_raw = ctx.to_host_f32(&out_raw).unwrap();
        let v_diff = ctx.to_host_f32(&out_diff).unwrap();
        assert_eq!(v_raw, v_diff);
        assert!(v_raw.iter().all(|v| v.is_finite()));
        assert!(v_raw.iter().any(|v| v.abs() > 1e-3));

        // CFG with exact all-zero unconditional image embeds: batch 0 is all 0.0, batch 1 == out_diff
        let cfg_zero = diff_resampler.forward_for_cfg(&ctx, &x, None).unwrap();
        assert_eq!(cfg_zero.shape(), &[2, 6, 8]);
        let cfg_vals = ctx.to_host_f32(&cfg_zero).unwrap();
        assert!(cfg_vals[..48].iter().all(|&v| v == 0.0));
        assert_eq!(&cfg_vals[48..], v_diff.as_slice());
    }

    #[test]
    fn sdxl_unet_ip_adapter_steering_scale_zero_exact_parity_nonzero_delta_and_stage_scales() {
        let cfg = mini_sdxl_config();
        let engine = Engine::cpu(SmArch::Sm89);
        let unet_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
        let ip_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 99);
        let vis_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 123);
        let res_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 456);

        let mut unet = SdxlUnet::load(cfg.clone(), &unet_loader).unwrap();
        let ip_weights = IpAdapterAttnWeights::load(cfg.clone(), &ip_loader).unwrap();
        assert_eq!(ip_weights.num_sites, 11); // mini config: 1*2 + 1*2 + 1*3 + 1*3 + 1 = 11 sites

        let vision = ClipVisionEncoder::load(mini_vision_config(), &vis_loader).unwrap();
        let resampler =
            PerceiverResampler::load(mini_resampler_config(IpAdapterLayout::Diffusers), &res_loader)
                .unwrap();
        let mut ip_encoder = IpAdapterPlusEncoder::new(vision, resampler).unwrap();

        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 512 * 1024).unwrap();
        let mut state = SdxlStepState::allocate(&ctx, &cfg, 2, 4, 4, 3).unwrap();
        ctx.upload_f32_as_bf16_into(&mut state.prompt_embeds, &deterministic_f32_vec(2, 2 * 3 * 8, 0.2))
            .unwrap();
        ctx.upload_f32_as_bf16_into(&mut state.add_emb_in, &deterministic_f32_vec(3, 2 * 20, 0.1))
            .unwrap();

        let sample = ctx.alloc_persistent([2, 4, 4, 4], DType::Bf16).unwrap().with_layout(Layout::Nchw);
        let mut sample_mut = sample.clone();
        ctx.upload_f32_as_bf16_into(&mut sample_mut, &deterministic_f32_vec(1, 2 * 4 * 4 * 4, 0.4))
            .unwrap();

        // Encode 2 reference images through Vision Encoder -> Perceiver Resampler -> CFG [2, 6, 8]
        ctx.begin_step();
        let px = ctx
            .from_host_f32_as_bf16(&deterministic_f32_vec(88, 2 * 3 * 8 * 8, 0.5), [2, 3, 8, 8])
            .unwrap()
            .with_layout(Layout::Nchw);
        let cond_tmp = ip_encoder.encode_pixels(&mut ctx, &px, true, true).unwrap();
        assert_eq!(cond_tmp.num_images, 2);
        assert_eq!(cond_tmp.tokens_per_batch, 6);
        assert_eq!(cond_tmp.image_tokens.shape(), &[2, 6, 8]);
        // Also verify zero-pixel Diffusers uncond path (`zero_uncond_embeds = false`)
        let cond_zero_px = ip_encoder.encode_pixels(&mut ctx, &px, true, false).unwrap();
        assert_eq!(cond_zero_px.image_tokens.shape(), &[2, 6, 8]);
        let zero_px_vals = ctx.to_host_f32(&cond_zero_px.image_tokens).unwrap();
        assert!(zero_px_vals.iter().all(|v| v.is_finite()));
        assert_eq!(&zero_px_vals[48..], &ctx.to_host_f32(&cond_tmp.image_tokens).unwrap()[48..]);

        let ip_bytes = ctx.to_host_bytes(&cond_tmp.image_tokens).unwrap();
        let mut ip_tokens = ctx.alloc_persistent([2, 6, 8], DType::Bf16).unwrap();
        ctx.upload_bf16_into(&mut ip_tokens, &ip_bytes).unwrap();

        // 1. Baseline UNet forward (no IP-Adapter)
        ctx.begin_step();
        let base_out = unet.forward(&mut ctx, &mut state, None, &sample, 500.0).unwrap();
        let base_vals = ctx.to_host_f32(&base_out).unwrap();
        assert!(base_vals.iter().all(|v| v.is_finite()));

        // 2. scale = 0.0 must match baseline UNet bit-for-bit!
        ctx.begin_step();
        let steer_zero = IpAdapterSteering::new(&ip_weights, &ip_tokens, IpAdapterScale::uniform(0.0));
        let zero_out = unet
            .forward_with_ip_adapter(&mut ctx, &mut state, None, &sample, 500.0, Some(&steer_zero))
            .unwrap();
        let zero_vals = ctx.to_host_f32(&zero_out).unwrap();
        assert_eq!(zero_vals, base_vals, "scale=0.0 must match baseline UNet bit-for-bit");

        // 3. scale > 0.0 produces deterministic non-zero steering delta
        let steer_pos = IpAdapterSteering::new(&ip_weights, &ip_tokens, IpAdapterScale::uniform(0.75));
        ctx.begin_step();
        let pos_out_a = unet
            .forward_with_ip_adapter(&mut ctx, &mut state, None, &sample, 500.0, Some(&steer_pos))
            .unwrap();
        let pos_vals_a = ctx.to_host_f32(&pos_out_a).unwrap();
        ctx.begin_step();
        let pos_out_b = unet
            .forward_with_ip_adapter(&mut ctx, &mut state, None, &sample, 500.0, Some(&steer_pos))
            .unwrap();
        let pos_vals_b = ctx.to_host_f32(&pos_out_b).unwrap();
        assert_eq!(pos_vals_a, pos_vals_b);
        assert!(pos_vals_a.iter().all(|v| v.is_finite()));
        let max_delta = pos_vals_a
            .iter()
            .zip(base_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_delta > 1e-3, "scale=0.75 must produce non-zero delta (got {max_delta})");

        // 4. Style-only vs layout-only produce distinct non-zero deltas from baseline and each other
        ctx.begin_step();
        let style_steer =
            IpAdapterSteering::new(&ip_weights, &ip_tokens, IpAdapterScale::style_only(1.0));
        let style_out = unet
            .forward_with_ip_adapter(
                &mut ctx,
                &mut state,
                None,
                &sample,
                500.0,
                Some(&style_steer),
            )
            .unwrap();
        let style_vals = ctx.to_host_f32(&style_out).unwrap();
        ctx.begin_step();
        let layout_steer =
            IpAdapterSteering::new(&ip_weights, &ip_tokens, IpAdapterScale::layout_only(1.0));
        let layout_out = unet
            .forward_with_ip_adapter(
                &mut ctx,
                &mut state,
                None,
                &sample,
                500.0,
                Some(&layout_steer),
            )
            .unwrap();
        let layout_vals = ctx.to_host_f32(&layout_out).unwrap();
        assert_ne!(style_vals, base_vals);
        assert_ne!(layout_vals, base_vals);
        assert_ne!(style_vals, layout_vals);

        // 5. Combined ControlNet + IP-Adapter + StepGraph capture/replay + 0-byte scratch rewind!
        let cn_cfg = ControlNetUnionConfig {
            in_channels: 4,
            conditioning_channels: 3,
            conditioning_embedding_out_channels: vec![4, 4, 8], // 4x downsample (16x16 -> 4x4)
            block_out_channels: [4, 8, 16],
            transformer_layers_per_block: [0, 1, 1],
            mid_block_transformer_layers: 1,
            head_dim: 4,
            cross_attention_dim: 8,
            time_embed_dim: 8,
            add_embed_in_dim: 20,
            addition_time_embed_dim: 2,
            layers_per_block: 2,
            norm_num_groups: 2,
            num_control_type: 8,
            num_trans_channel: 4,
            num_trans_head: 2,
            num_trans_layer: 1,
            num_proj_channel: 4,
        };
        let cn_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 777);
        let mut cn = ControlNetUnionModel::load(cn_cfg, &cn_loader).unwrap();
        ctx.upload_f32_as_bf16_into(&mut state.latent_x, &deterministic_f32_vec(5, 4 * 4 * 4, 0.5))
            .unwrap();
        let mut graph = StepGraph::new(true);
        for &(t, s0, s1) in &[(900.0, 5.0, 3.0), (500.0, 3.0, 1.0), (100.0, 1.0, 0.0)] {
            ctx.begin_step();
            let ctrl_img = ControlNetCondition::from_chw_f32(
                &ctx,
                ControlNetUnionMode::Depth,
                &deterministic_f32_vec(19, 3 * 16 * 16, 0.5),
                16,
                16,
                0.8,
            )
            .unwrap();
            let residuals = cn
                .forward(
                    &mut ctx,
                    &sample,
                    t,
                    &state.prompt_embeds,
                    &state.add_emb_in,
                    &[ctrl_img],
                )
                .unwrap();
            unet.denoise_step_with_conditioning(
                &mut ctx,
                &mut state,
                Some(&mut graph),
                t,
                s0,
                s1,
                7.0,
                Some(&residuals),
                Some(&steer_pos),
            )
            .unwrap();
        }
        let st = graph.stats();
        assert_eq!((st.warmups, st.captures, st.replays), (13, 13, 13));
        assert!(ctx.to_host_f32(&state.latent_x).unwrap().iter().all(|v| v.is_finite()));

        // 6. Standalone `denoise_step_with_ip_adapter` achieves exact 0-byte scratch rewind.
        ctx.begin_step();
        unet.denoise_step_with_ip_adapter(
            &mut ctx,
            &mut state,
            None,
            400.0,
            2.0,
            1.0,
            7.0,
            Some(&steer_pos),
        )
        .unwrap();
        assert_eq!(
            ctx.scratch().cursor(),
            0,
            "0-byte scratch rewind after denoise_step_with_ip_adapter"
        );
    }

    #[test]
    fn ip_adapter_rejects_faceid_checkpoints_and_invalid_shapes_loudly() {
        // 1. FaceID / FaceID-PlusV2 / FaceLoRA key patterns MUST fail loudly citing Owner decision (2026-12-07).
        for bad_keys in [
            vec!["image_proj.proj.0.weight", "image_proj.proj.2.weight", "image_proj.norm.weight"],
            vec!["image_proj.perceiver_resampler.latents", "image_proj.proj.0.weight"],
            vec!["ip_adapter.1.to_k_ip.weight", "ip_adapter.1.to_k_lora.down.weight"],
            vec!["ip_adapter.1.to_v_lora.up.weight"],
            vec!["lora_weights.down_blocks.1.attentions.0.weight"],
        ] {
            let err = reject_unsupported_ip_adapter_keys(bad_keys, None).unwrap_err();
            let msg = err.to_string();
            assert!(
                msg.contains("FaceID") && msg.contains("IP-Adapter Plus"),
                "FaceID refusal must explain IP-Adapter Plus alternative, got: {msg}"
            );
            assert!(
                !msg.contains("Owner decision") && !msg.contains("2026-"),
                "FaceID refusal must not leak internal metadata, got: {msg}"
            );
        }

        // Class-name rejection
        let cls_err = reject_unsupported_ip_adapter_keys(
            std::iter::empty::<&str>(),
            Some("IPAdapterFaceIDPlusImageProjection"),
        )
        .unwrap_err();
        let cls_msg = cls_err.to_string();
        assert!(cls_msg.contains("FaceID") && cls_msg.contains("IP-Adapter Plus"));
        assert!(!cls_msg.contains("Owner decision"));

        // Component rejection via PerceiverResamplerConfig::from_component & IpAdapterAttnWeights::validate_component
        let mut faceid_map = BTreeMap::new();
        faceid_map.insert("image_proj.proj.0.weight".into(), vec![512, 512]);
        faceid_map.insert("image_proj.perceiver_resampler.latents".into(), vec![1, 16, 1280]);
        let faceid_comp = make_component("IPAdapterFaceIDPlusImageProjection", faceid_map);
        assert!(PerceiverResamplerConfig::from_component(&faceid_comp).is_err());

        let mut facelora_map = BTreeMap::new();
        facelora_map.insert("1.to_k_ip.weight".into(), vec![640, 2048]);
        facelora_map.insert("1.to_k_lora.down.weight".into(), vec![4, 2048]);
        let facelora_comp = make_component("IPAdapterAttn", facelora_map);
        assert!(IpAdapterAttnWeights::validate_component(&facelora_comp, &SdxlConfig::base_1_0()).is_err());

        // Valid 70-site component passes, whereas wrong cross_attention_dim (e.g. SD1.5 768) fails.
        let valid_attn_map: BTreeMap<String, Vec<u64>> = IpAdapterAttnModel::sdxl_base_1_0()
            .expected_tensors()
            .into_iter()
            .map(|t| (format!("ip_adapter.{}", t.key), t.shape))
            .collect();
        let valid_comp = make_component("IPAdapterAttn", valid_attn_map);
        IpAdapterAttnWeights::validate_component(&valid_comp, &SdxlConfig::base_1_0()).unwrap();

        let sd15_attn_map: BTreeMap<String, Vec<u64>> = IpAdapterAttnModel::sdxl_base_1_0()
            .expected_tensors()
            .into_iter()
            .map(|t| (t.key, vec![t.shape[0], 768]))
            .collect();
        let sd15_comp = make_component("IPAdapterAttn", sd15_attn_map);
        assert!(IpAdapterAttnWeights::validate_component(&sd15_comp, &SdxlConfig::base_1_0()).is_err());

        // 2. Invalid steering shapes, non-finite scale, wrong PerSite length -> Error::Config
        let cfg = mini_sdxl_config();
        let engine = Engine::cpu(SmArch::Sm89);
        let ip_weights = IpAdapterAttnWeights::load(
            cfg.clone(),
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 1),
        )
        .unwrap();
        let ctx = StepCtx::with_engine(engine, 64 * 1024).unwrap();
        ctx.begin_step();

        let good_tok = ctx.from_host_f32_as_bf16(&[0.1f32; 2 * 6 * 8], [2, 6, 8]).unwrap();
        let bad_dim_tok = ctx.from_host_f32_as_bf16(&[0.1f32; 2 * 6 * 12], [2, 6, 12]).unwrap();
        let bad_batch_tok = ctx.from_host_f32_as_bf16(&[0.1f32; 6 * 8], [1, 6, 8]).unwrap();

        assert!(matches!(
            IpAdapterSteering::new(&ip_weights, &bad_dim_tok, IpAdapterScale::uniform(0.5))
                .validate_for_unet(&cfg, 2),
            Err(strassen::Error::Config(_))
        ));
        assert!(matches!(
            IpAdapterSteering::new(&ip_weights, &bad_batch_tok, IpAdapterScale::uniform(0.5))
                .validate_for_unet(&cfg, 2),
            Err(strassen::Error::Config(_))
        ));
        assert!(matches!(
            IpAdapterSteering::new(&ip_weights, &good_tok, IpAdapterScale::uniform(f32::NAN))
                .validate_for_unet(&cfg, 2),
            Err(strassen::Error::Config(_))
        ));
        assert!(matches!(
            IpAdapterSteering::new(&ip_weights, &good_tok, IpAdapterScale::per_site(vec![0.5; 3]))
                .validate_for_unet(&cfg, 2),
            Err(strassen::Error::Config(_))
        ));
    }

    #[test]
    fn ip_adapter_scale_change_invalidates_step_graph_and_canonicalizes_fingerprint() {
        // 1. Fingerprint canonicalization (-0.0 -> +0.0, zero PerStage entries skipped)
        assert_eq!(
            IpAdapterScale::uniform(-0.0).fingerprint(),
            IpAdapterScale::uniform(0.0).fingerprint()
        );
        assert_eq!(IpAdapterScale::uniform(0.0).fingerprint(), 0);
        let mut style_with_zero = BTreeMap::new();
        style_with_zero.insert(SdxlStageKind::Up0Stage1, 1.0);
        style_with_zero.insert(SdxlStageKind::Down1Stage0, -0.0);
        assert_eq!(
            IpAdapterScale::per_stage(style_with_zero).fingerprint(),
            IpAdapterScale::style_only(1.0).fingerprint()
        );
        assert_ne!(
            IpAdapterScale::uniform(0.8).fingerprint(),
            IpAdapterScale::uniform(0.3).fingerprint()
        );
        assert_ne!(
            IpAdapterScale::style_only(1.0).fingerprint(),
            IpAdapterScale::layout_only(1.0).fingerprint()
        );

        // 2. Live StepGraph invalidation regression test across scalar change & recipe switch
        let cfg = mini_sdxl_config();
        let engine = Engine::cpu(SmArch::Sm89);
        let mut unet = SdxlUnet::load(
            cfg.clone(),
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42),
        )
        .unwrap();
        let ip_weights = IpAdapterAttnWeights::load(
            cfg.clone(),
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 99),
        )
        .unwrap();
        let mut ctx = StepCtx::with_engine(engine, 512 * 1024).unwrap();
        let mut state = SdxlStepState::allocate(&ctx, &cfg, 2, 4, 4, 3).unwrap();
        ctx.upload_f32_as_bf16_into(&mut state.prompt_embeds, &deterministic_f32_vec(2, 2 * 3 * 8, 0.2))
            .unwrap();
        ctx.upload_f32_as_bf16_into(&mut state.add_emb_in, &deterministic_f32_vec(3, 2 * 20, 0.1))
            .unwrap();

        let mut sample = ctx
            .alloc_persistent([2, 4, 4, 4], DType::Bf16)
            .unwrap()
            .with_layout(Layout::Nchw);
        ctx.upload_f32_as_bf16_into(&mut sample, &deterministic_f32_vec(1, 2 * 4 * 4 * 4, 0.4))
            .unwrap();
        let mut ip_tokens = ctx.alloc_persistent([2, 6, 8], DType::Bf16).unwrap();
        ctx.upload_f32_as_bf16_into(&mut ip_tokens, &deterministic_f32_vec(8, 2 * 6 * 8, 0.2))
            .unwrap();

        let mut graph = StepGraph::new(true);
        let steer_08 = IpAdapterSteering::new(&ip_weights, &ip_tokens, IpAdapterScale::uniform(0.8));
        // Warmup + capture + replay at Uniform(0.8) -> 0 invalidations
        for _ in 0..3 {
            ctx.begin_step();
            unet.forward_with_ip_adapter(&mut ctx, &mut state, Some(&mut graph), &sample, 500.0, Some(&steer_08))
                .unwrap();
        }
        assert_eq!(graph.stats().invalidations, 0);
        assert_eq!(graph.stats().replays, 13);

        // Changing Uniform(0.8) -> Uniform(0.3) MUST invalidate the captured StepGraph!
        let steer_03 = IpAdapterSteering::new(&ip_weights, &ip_tokens, IpAdapterScale::uniform(0.3));
        ctx.begin_step();
        unet.forward_with_ip_adapter(&mut ctx, &mut state, Some(&mut graph), &sample, 500.0, Some(&steer_03))
            .unwrap();
        let inv_after_scalar = graph.stats().invalidations;
        assert!(
            inv_after_scalar > 0,
            "changing Uniform(0.8) -> Uniform(0.3) must invalidate StepGraph"
        );

        // Re-capture at style_only(1.0), then switch to layout_only(1.0) -> MUST invalidate again!
        let steer_style =
            IpAdapterSteering::new(&ip_weights, &ip_tokens, IpAdapterScale::style_only(1.0));
        for _ in 0..2 {
            ctx.begin_step();
            unet.forward_with_ip_adapter(&mut ctx, &mut state, Some(&mut graph), &sample, 500.0, Some(&steer_style))
                .unwrap();
        }
        let inv_before_recipe_switch = graph.stats().invalidations;
        let steer_layout =
            IpAdapterSteering::new(&ip_weights, &ip_tokens, IpAdapterScale::layout_only(1.0));
        ctx.begin_step();
        unet.forward_with_ip_adapter(&mut ctx, &mut state, Some(&mut graph), &sample, 500.0, Some(&steer_layout))
            .unwrap();
        assert!(
            graph.stats().invalidations > inv_before_recipe_switch,
            "switching style_only(1.0) -> layout_only(1.0) must invalidate StepGraph"
        );
    }
}
