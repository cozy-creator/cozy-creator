//! Native zero-Python SDXL **IP-Adapter Plus** (`h94/ip-adapter-plus-sdxl-vit-h`) built cleanly on
//! `strassen::author::Net` + `strassen::exec::CudaExecBackend` + `OomStepDownRunner`
//! (`#![forbid(unsafe_code)]`):
//!
//! 1. **LAION OpenCLIP ViT-H/14 Vision Encoder** ([`ClipVisionEncoder`], `520` tensors with
//!    `visual_projection` / `519` without; `image_size=224`, `patch_size=14` -> `257` tokens,
//!    `hidden_size=1280`, `16` heads, `head_dim=80`, `32` layers, exact `GELU(erf)`,
//!    `pre_layrnorm` + `post_layernorm`) — 100% inside `cuda_bind.rs` (zero `Permute`, zero `WeightConst`).
//! 2. **Perceiver Resampler** ([`PerceiverResampler`], `dim=1280`, `depth=4`, `dim_head=64`,
//!    `heads=20`, `num_queries=16`, `embed_dims=1280`, `output_dims=2048`, `ffn_ratio=4`) supporting
//!    both Diffusers split-KV layout (`55` tensors) and raw `h94` fused-`to_kv` layout (`51` tensors)
//!    — 100% inside `cuda_bind.rs` (zero `Permute`, zero `WeightConst`).
//! 3. **70-Site `to_k_ip` / `to_v_ip` Cross-Attention Steering** ([`IpAdapterAttnWeights`],
//!    [`IpAdapterSteering`], [`IpAdapterScale`]) composed directly into [`crate::SdxlUnet`] via
//!    `net.slot("ip_adapter")?`.
//!
//! **Owner decision (2026-12-07):** Trimmed SDXL parity implements **IP-Adapter Plus**
//! (`h94/ip-adapter-plus-sdxl-vit-h`) ONLY. `IP-Adapter-FaceID` / `IP-Adapter-FaceID-PlusV2`
//! checkpoints are explicitly refused with `SdxlError::Config`.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tensorfs::format::Component;
use tensorfs::store::Checkpoint;

use strassen::DType;
use strassen::adapter::LoraSet;
use strassen::author::{
    AuthorResult, MemoryWeightResolver, Net, Value as NetValue, WeightMeta, WeightResolver,
    compile_plan_for,
};
use strassen::engine::Engine;
use strassen::exec::{
    AttentionMask, AttentionParams, CudaExecBackend, ExecBackend, HardwareBudget, OpGraph,
    PlanLadder, TensorDesc, WeightByteSource, WeightEncoding,
};
use strassen::models::ExpectedTensor;

use crate::clip::{CLIP_LAYER_NORM_EPS, ClipActivation, apply_clip_activation_net};
use crate::controlnet::resize_bicubic_interleaved_f32;
use crate::{
    ManifestProbeResolver, Result, SdxlConfig, SdxlError, SdxlStageKind, SdxlWeightSource,
    decode_f32_slice, default_hw_budget, derive_manifest_from_graph, encode_f32_slice,
    run_plan_ladder,
};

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

/// Reject FaceID / FaceID-PlusV2 / FaceLoRA adapter keys or class names loudly with
/// [`SdxlError::Config`] (never silently ignore unsupported keys).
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

    #[inline]
    pub fn expected_tensor_count(&self) -> usize {
        7 + self.num_hidden_layers * 16 + usize::from(self.with_projection)
    }
}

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

/// Pure `strassen::author::Net` CLIP Vision forward pass (ZERO `Permute`, ZERO `WeightConst`).
///
/// Takes host-patchified `patches` `[N, num_patches, C * p * p]`, `cls_tok` `[N, 1, hidden]`,
/// `pos_emb` `[N, num_tokens, hidden]` and emits `[penultimate, last, pooled, (optional image_embeds)]`.
pub fn clip_vision_forward<'p>(
    net: &Net<'p>,
    patches: NetValue<'p>,
    cls_tok: NetValue<'p>,
    pos_emb: NetValue<'p>,
    cfg: &ClipVisionConfig,
) -> AuthorResult<Vec<NetValue<'p>>> {
    let sh = net.shape(patches)?;
    let n = sh[0];
    let hidden = cfg.hidden_size;
    let num_tokens = cfg.num_tokens();
    let heads = cfg.num_attention_heads;
    let head_dim = cfg.head_dim();
    let eps = cfg.layer_norm_eps;

    let vm = net.sub("vision_model");
    let patch_proj = vm
        .sub("embeddings")
        .linear("patch_embedding", patches, hidden)?; // [N, num_patches, hidden]
    let emb = vm.add(vm.concat(&[cls_tok, patch_proj], 1)?, pos_emb)?;
    let mut cur = vm.layer_norm("pre_layrnorm", emb, eps, true)?;

    let mut penultimate = cur;
    let penultimate_after = cfg.num_hidden_layers.checked_sub(2);
    let enc = vm.sub("encoder");
    for idx in 0..cfg.num_hidden_layers {
        cur = enc.block(idx, "layers", |blk| {
            let n1 = blk.layer_norm("layer_norm1", cur, eps, true)?;
            let attn = blk.sub("self_attn");
            let q = attn.reshape(attn.linear_bias("q_proj", n1, hidden)?, [n, num_tokens, heads, head_dim])?;
            let k = attn.reshape(attn.linear_bias("k_proj", n1, hidden)?, [n, num_tokens, heads, head_dim])?;
            let v = attn.reshape(attn.linear_bias("v_proj", n1, hidden)?, [n, num_tokens, heads, head_dim])?;
            let ao = attn.attention(
                q,
                k,
                v,
                AttentionParams {
                    heads,
                    kv_heads: heads,
                    head_dim,
                    mask: AttentionMask::Dense,
                    scale: None,
                },
            )?;
            let attn_out = attn.linear_bias("out_proj", attn.reshape(ao, [n, num_tokens, hidden])?, hidden)?;
            let h = blk.add(cur, attn_out)?;

            let n2 = blk.layer_norm("layer_norm2", h, eps, true)?;
            let mlp = blk.sub("mlp");
            let fc1 = mlp.linear_bias("fc1", n2, cfg.intermediate_size)?;
            let act = apply_clip_activation_net(&mlp, fc1, cfg.activation)?;
            let fc2 = mlp.linear_bias("fc2", act, hidden)?;
            blk.add(h, fc2)
        })?;
        if penultimate_after == Some(idx) {
            penultimate = cur;
        }
    }

    let cls = vm.reshape(vm.slice(cur, 1, 0, 1)?, [n, hidden])?;
    let pooled = vm.layer_norm("post_layernorm", cls, eps, true)?;
    let mut outs = vec![penultimate, cur, pooled];
    if cfg.with_projection {
        outs.push(net.linear("visual_projection", pooled, cfg.projection_dim)?);
    }
    Ok(outs)
}

/// Patchify `[N, C, image_size, image_size]` NCHW pixels on host into `[N, num_patches, C*p*p]`
/// matching the exact memory order of `Conv2d(C, hidden, kernel=(p, p), stride=(p, p))`.
fn patchify_nchw_f32(pixels: &[f32], n: usize, cfg: &ClipVisionConfig) -> Vec<f32> {
    let c = cfg.num_channels;
    let h = cfg.image_size;
    let w = cfg.image_size;
    let p = cfg.patch_size;
    let grid = cfg.grid_size();
    let patch_dim = c * p * p;
    let mut out = Vec::with_capacity(n * grid * grid * patch_dim);
    for bi in 0..n {
        let img_base = bi * c * h * w;
        for py in 0..grid {
            for px in 0..grid {
                for ci in 0..c {
                    let ch_base = img_base + ci * h * w;
                    for ky in 0..p {
                        let row_base = ch_base + (py * p + ky) * w + px * p;
                        out.extend_from_slice(&pixels[row_base..row_base + p]);
                    }
                }
            }
        }
    }
    out
}

/// Output host FP32 buffers of [`ClipVisionEncoder::forward`].
#[derive(Debug, Clone)]
pub struct ClipVisionEncoderOutput {
    /// Penultimate encoder hidden states (`[N, num_tokens, hidden_size]`).
    pub penultimate_hidden_states: Vec<f32>,
    /// Final encoder hidden states (`[N, num_tokens, hidden_size]`).
    pub last_hidden_state: Vec<f32>,
    /// `post_layernorm(last_hidden_state[:, 0, :])` (`[N, hidden_size]`).
    pub pooled_output: Vec<f32>,
    /// `visual_projection(pooled_output)` (`[N, projection_dim]`) when `with_projection == true`.
    pub image_embeds: Option<Vec<f32>>,
    pub batch: usize,
    pub num_tokens: usize,
    pub hidden_size: usize,
}

/// Resolver wrapper exposing 4D `patch_embedding.weight` (`[hidden, C, p, p]`) as 2D
/// `[hidden, C*p*p]` (identical contiguous row-major bytes) so `ClipVisionEncoder` uses pure
/// `net.linear` with zero `Permute`.
struct VisionPatchResolver<'a> {
    inner: &'a MemoryWeightResolver,
    hidden_size: usize,
    patch_dim: usize,
}

impl WeightResolver for VisionPatchResolver<'_> {
    fn resolve(&self, slot: &str, key: &str) -> AuthorResult<WeightMeta> {
        let mut meta = self.inner.resolve(slot, key)?;
        if key == "vision_model.embeddings.patch_embedding.weight" {
            meta.shape = Some(vec![self.hidden_size, self.patch_dim]);
        }
        Ok(meta)
    }

    fn contains(&self, slot: &str, key: &str) -> bool {
        self.inner.contains(slot, key)
    }
}

/// Executable LAION OpenCLIP ViT-H/14 Vision Encoder on `strassen::author` + `CudaExecBackend`.
pub struct ClipVisionEncoder {
    pub config: ClipVisionConfig,
    resolver: MemoryWeightResolver,
    source: Arc<SdxlWeightSource>,
    backend: CudaExecBackend,
    hw_budget: HardwareBudget,
    dtype: DType,
    plan_cache: BTreeMap<(usize, u64, Option<u64>), (OpGraph, PlanLadder)>,
}

impl std::fmt::Debug for ClipVisionEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClipVisionEncoder")
            .field("config", &self.config)
            .field("dtype", &self.dtype)
            .finish()
    }
}

impl ClipVisionEncoder {
    pub fn from_checkpoint(
        config: ClipVisionConfig,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        engine: Arc<Engine>,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        config.validate()?;
        let dtype = DType::Bf16;
        let (source, resolver) = SdxlWeightSource::from_checkpoint(
            checkpoint,
            component,
            None,
            dtype,
            LoraSet::empty_arc(),
            None,
        )?;
        Ok(Self::from_parts(
            config,
            resolver,
            Arc::new(source),
            engine,
            hw_budget,
            dtype,
        ))
    }

    pub fn synthetic(config: ClipVisionConfig, engine: Arc<Engine>, seed: u64) -> Result<Self> {
        config.validate()?;
        let shapes: BTreeMap<String, Vec<usize>> = ClipVisionEncoderModel::new(config.clone())
            .expected_tensors()
            .into_iter()
            .map(|t| (t.key, t.shape.into_iter().map(|d| d as usize).collect()))
            .collect();
        let dtype = DType::Bf16;
        let (source, resolver) =
            SdxlWeightSource::synthetic(shapes, seed, dtype, LoraSet::empty_arc(), None)?;
        Ok(Self::from_parts(
            config,
            resolver,
            Arc::new(source),
            engine,
            default_hw_budget(1),
            dtype,
        ))
    }

    fn from_parts(
        config: ClipVisionConfig,
        resolver: MemoryWeightResolver,
        source: Arc<SdxlWeightSource>,
        engine: Arc<Engine>,
        hw_budget: HardwareBudget,
        dtype: DType,
    ) -> Self {
        let mut backend = CudaExecBackend::new(engine);
        backend.bind_weight_source(Arc::clone(&source) as Arc<dyn WeightByteSource>);
        Self {
            config,
            resolver,
            source,
            backend,
            hw_budget,
            dtype,
            plan_cache: BTreeMap::new(),
        }
    }

    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        self.hw_budget = hw_budget;
    }

    pub fn release_ephemera(&mut self) {
        self.backend.drain_and_release_ephemeral();
    }

    /// Encode `pixel_values_nchw` (`[batch, num_channels, image_size, image_size]`).
    pub fn forward(
        &mut self,
        pixel_values_nchw: &[f32],
        batch: usize,
        channels: usize,
        height: usize,
        width: usize,
    ) -> Result<ClipVisionEncoderOutput> {
        if batch == 0
            || channels != self.config.num_channels
            || height != self.config.image_size
            || width != self.config.image_size
            || pixel_values_nchw.len() != batch * channels * height * width
        {
            return Err(SdxlError::Config(format!(
                "ClipVisionEncoder::forward pixel_values shape [{batch}, {channels}, {height}, {width}] (len={}) != expected [N>=1, {}, {}, {}]",
                pixel_values_nchw.len(),
                self.config.num_channels,
                self.config.image_size,
                self.config.image_size
            )));
        }
        let hidden = self.config.hidden_size;
        let num_patches = self.config.num_patches();
        let num_tokens = self.config.num_tokens();
        let patch_dim = self.config.num_channels * self.config.patch_size * self.config.patch_size;

        let patches_f32 = patchify_nchw_f32(pixel_values_nchw, batch, &self.config);
        let (cls_one, _) = self
            .source
            .read_raw_f32("vision_model.embeddings.class_embedding")?;
        let (pos_one, _) = self
            .source
            .read_raw_f32("vision_model.embeddings.position_embedding.weight")?;
        let mut cls_batch = Vec::with_capacity(batch * hidden);
        let mut pos_batch = Vec::with_capacity(batch * num_tokens * hidden);
        for _ in 0..batch {
            cls_batch.extend_from_slice(&cls_one);
            pos_batch.extend_from_slice(&pos_one);
        }

        let cache_key = (
            batch,
            self.hw_budget.usable_vram_bytes,
            self.hw_budget.vram_cap_bytes,
        );
        if !self.plan_cache.contains_key(&cache_key) {
            let rec_resolver = VisionPatchResolver {
                inner: &self.resolver,
                hidden_size: hidden,
                patch_dim,
            };
            let inputs = [
                (
                    "patches",
                    TensorDesc::contiguous(vec![batch, num_patches, patch_dim], self.dtype),
                ),
                (
                    "cls_tok",
                    TensorDesc::contiguous(vec![batch, 1, hidden], self.dtype),
                ),
                (
                    "pos_emb",
                    TensorDesc::contiguous(vec![batch, num_tokens, hidden], self.dtype),
                ),
            ];
            let graph = Net::record_multi(&inputs, &rec_resolver, |net, xs| {
                clip_vision_forward(net, xs[0], xs[1], xs[2], &self.config)
            })?;
            let ladder = compile_plan_for(&graph, &self.backend, &self.hw_budget)?;
            if self.plan_cache.len() >= 4 {
                self.plan_cache.clear();
            }
            self.plan_cache.insert(cache_key, (graph, ladder));
        }

        let (graph, ladder) = self.plan_cache.get(&cache_key).expect("cached vision plan");
        let mut in_map = BTreeMap::new();
        in_map.insert(graph.inputs[0], encode_f32_slice(&patches_f32, self.dtype));
        in_map.insert(graph.inputs[1], encode_f32_slice(&cls_batch, self.dtype));
        in_map.insert(graph.inputs[2], encode_f32_slice(&pos_batch, self.dtype));

        let (out, _) = run_plan_ladder(graph, ladder, &mut self.backend, &in_map)?;
        let penultimate_hidden_states =
            decode_f32_slice(&out.outputs[&graph.outputs[0]], self.dtype)?;
        let last_hidden_state = decode_f32_slice(&out.outputs[&graph.outputs[1]], self.dtype)?;
        let pooled_output = decode_f32_slice(&out.outputs[&graph.outputs[2]], self.dtype)?;
        let image_embeds = if self.config.with_projection {
            Some(decode_f32_slice(&out.outputs[&graph.outputs[3]], self.dtype)?)
        } else {
            None
        };

        Ok(ClipVisionEncoderOutput {
            penultimate_hidden_states,
            last_hidden_state,
            pooled_output,
            image_embeds,
            batch,
            num_tokens,
            hidden_size: hidden,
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

    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        let probe = ManifestProbeResolver {
            encoding: WeightEncoding::Bf16,
        };
        let patch_dim = self.config.num_channels * self.config.patch_size * self.config.patch_size;
        let inputs = [
            (
                "patches",
                TensorDesc::contiguous(vec![1, self.config.num_patches(), patch_dim], DType::Bf16),
            ),
            (
                "cls_tok",
                TensorDesc::contiguous(vec![1, 1, self.config.hidden_size], DType::Bf16),
            ),
            (
                "pos_emb",
                TensorDesc::contiguous(
                    vec![1, self.config.num_tokens(), self.config.hidden_size],
                    DType::Bf16,
                ),
            ),
        ];
        let graph = Net::record_multi(&inputs, &probe, |net, xs| {
            clip_vision_forward(net, xs[0], xs[1], xs[2], &self.config)
        })
        .expect("valid ClipVisionConfig forward recording");
        let layer_names: Vec<String> = (0..self.config.num_hidden_layers)
            .map(|i| format!("vision_model.encoder.layers.{i}"))
            .collect();
        let stage_refs: Vec<&str> = layer_names.iter().map(String::as_str).collect();
        let extra_pinned = [
            (
                "vision_model.embeddings.class_embedding",
                vec![self.config.hidden_size as u64],
                false,
            ),
            (
                "vision_model.embeddings.position_embedding.weight",
                vec![
                    self.config.num_tokens() as u64,
                    self.config.hidden_size as u64,
                ],
                false,
            ),
        ];
        let (mut tensors, _) = derive_manifest_from_graph(
            &graph,
            "clip_vision_pinned",
            &stage_refs,
            &extra_pinned,
            |key, _| {
                key != "visual_projection.weight"
                    && key != "vision_model.embeddings.patch_embedding.weight"
            },
        );
        // Restore canonical 4D conv kernel shape for patch_embedding.weight!
        for t in &mut tensors {
            if t.key == "vision_model.embeddings.patch_embedding.weight" {
                t.shape = vec![
                    self.config.hidden_size as u64,
                    self.config.num_channels as u64,
                    self.config.patch_size as u64,
                    self.config.patch_size as u64,
                ];
            }
        }
        tensors
    }
}

// ============================================================================
// Perceiver Resampler (h94/ip-adapter-plus-sdxl-vit-h `image_proj`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IpAdapterLayout {
    Diffusers,
    H94Raw,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerceiverResamplerConfig {
    pub embed_dims: usize,
    pub output_dims: usize,
    pub hidden_dims: usize,
    pub depth: usize,
    pub dim_head: usize,
    pub heads: usize,
    pub num_queries: usize,
    pub ffn_ratio: usize,
    pub layer_norm_eps: f32,
    pub layout: IpAdapterLayout,
}

impl PerceiverResamplerConfig {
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

    pub fn sdxl_plus_raw() -> Self {
        Self {
            layout: IpAdapterLayout::H94Raw,
            ..Self::sdxl_plus()
        }
    }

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

    #[inline]
    pub fn expected_tensor_count(&self) -> usize {
        let per_layer = match self.layout {
            IpAdapterLayout::Diffusers => 12,
            IpAdapterLayout::H94Raw => 11,
        };
        7 + self.depth * per_layer
    }
}

/// Pure `strassen::author::Net` Perceiver Resampler forward pass (ZERO `Permute`, ZERO `WeightConst`).
pub fn perceiver_resampler_forward<'p>(
    net: &Net<'p>,
    image_hidden_states: NetValue<'p>,
    mut latents: NetValue<'p>,
    cfg: &PerceiverResamplerConfig,
) -> AuthorResult<NetValue<'p>> {
    let sh = net.shape(image_hidden_states)?;
    let (n, s_img) = (sh[0], sh[1]);
    let q_len = cfg.num_queries;
    let kv_len = s_img + q_len;
    let dim = cfg.hidden_dims;
    let inner = cfg.inner_dim();
    let ff_inner = cfg.ff_inner_dim();
    let eps = cfg.layer_norm_eps;

    let x = net.linear_bias("proj_in", image_hidden_states, dim)?;
    for i in 0..cfg.depth {
        latents = net.block(i, "layers", |blk| {
            let (x_norm, lat_norm, q, k, v, attn_out) = match cfg.layout {
                IpAdapterLayout::Diffusers => {
                    let xn = blk.layer_norm("ln0", x, eps, true)?;
                    let ln = blk.layer_norm("ln1", latents, eps, true)?;
                    let kv_in = blk.concat(&[xn, ln], 1)?;
                    let attn = blk.sub("attn");
                    let q = attn.reshape(attn.linear("to_q", ln, inner)?, [n, q_len, cfg.heads, cfg.dim_head])?;
                    let k = attn.reshape(attn.linear("to_k", kv_in, inner)?, [n, kv_len, cfg.heads, cfg.dim_head])?;
                    let v = attn.reshape(attn.linear("to_v", kv_in, inner)?, [n, kv_len, cfg.heads, cfg.dim_head])?;
                    let ao = attn.attention(
                        q,
                        k,
                        v,
                        AttentionParams {
                            heads: cfg.heads,
                            kv_heads: cfg.heads,
                            head_dim: cfg.dim_head,
                            mask: AttentionMask::Dense,
                            scale: None,
                        },
                    )?;
                    let proj = attn
                        .sub("to_out")
                        .linear("0", attn.reshape(ao, [n, q_len, inner])?, dim)?;
                    (xn, ln, q, k, v, proj)
                }
                IpAdapterLayout::H94Raw => {
                    let attn = blk.sub("0");
                    let xn = attn.layer_norm("norm1", x, eps, true)?;
                    let ln = attn.layer_norm("norm2", latents, eps, true)?;
                    let kv_in = attn.concat(&[xn, ln], 1)?;
                    let q = attn.reshape(attn.linear("to_q", ln, inner)?, [n, q_len, cfg.heads, cfg.dim_head])?;
                    let kv = attn.linear("to_kv", kv_in, 2 * inner)?;
                    let k = attn.reshape(attn.slice(kv, 2, 0, inner)?, [n, kv_len, cfg.heads, cfg.dim_head])?;
                    let v = attn.reshape(attn.slice(kv, 2, inner, inner)?, [n, kv_len, cfg.heads, cfg.dim_head])?;
                    let ao = attn.attention(
                        q,
                        k,
                        v,
                        AttentionParams {
                            heads: cfg.heads,
                            kv_heads: cfg.heads,
                            head_dim: cfg.dim_head,
                            mask: AttentionMask::Dense,
                            scale: None,
                        },
                    )?;
                    let proj = attn.linear("to_out", attn.reshape(ao, [n, q_len, inner])?, dim)?;
                    (xn, ln, q, k, v, proj)
                }
            };
            let _ = (x_norm, lat_norm, q, k, v);
            let h = blk.add(latents, attn_out)?;

            let ff_out = match cfg.layout {
                IpAdapterLayout::Diffusers => {
                    let ff = blk.sub("ff");
                    let n_ff = ff.layer_norm("0", h, eps, true)?;
                    let ff_net = ff.sub("1.net");
                    let h1 = ff_net.sub("0").linear("proj", n_ff, ff_inner)?;
                    let act = ff_net.gelu_erf(h1)?;
                    ff_net.linear("2", act, dim)?
                }
                IpAdapterLayout::H94Raw => {
                    let ff = blk.sub("1");
                    let n_ff = ff.layer_norm("0", h, eps, true)?;
                    let h1 = ff.linear("1", n_ff, ff_inner)?;
                    let act = ff.gelu_erf(h1)?;
                    ff.linear("3", act, dim)?
                }
            };
            blk.add(h, ff_out)
        })?;
    }
    let proj = net.linear_bias("proj_out", latents, cfg.output_dims)?;
    net.layer_norm("norm_out", proj, eps, true)
}

/// Executable IP-Adapter Plus Perceiver Resampler on `strassen::author` + `CudaExecBackend`.
pub struct PerceiverResampler {
    pub config: PerceiverResamplerConfig,
    resolver: MemoryWeightResolver,
    source: Arc<SdxlWeightSource>,
    backend: CudaExecBackend,
    hw_budget: HardwareBudget,
    dtype: DType,
    plan_cache: BTreeMap<(usize, usize, u64, Option<u64>), (OpGraph, PlanLadder)>,
}

impl std::fmt::Debug for PerceiverResampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PerceiverResampler")
            .field("config", &self.config)
            .field("dtype", &self.dtype)
            .finish()
    }
}

impl PerceiverResampler {
    pub fn from_checkpoint(
        config: PerceiverResamplerConfig,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        key_prefix: Option<&str>,
        engine: Arc<Engine>,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        config.validate()?;
        let dtype = DType::Bf16;
        let (source, resolver) = SdxlWeightSource::from_checkpoint(
            checkpoint,
            component,
            key_prefix,
            dtype,
            LoraSet::empty_arc(),
            None,
        )?;
        Ok(Self::from_parts(
            config,
            resolver,
            Arc::new(source),
            engine,
            hw_budget,
            dtype,
        ))
    }

    pub fn from_host_bf16(
        config: PerceiverResamplerConfig,
        weights: BTreeMap<String, Vec<u8>>,
        engine: Arc<Engine>,
    ) -> Result<Self> {
        config.validate()?;
        let shapes: BTreeMap<String, Vec<usize>> = PerceiverResamplerModel::new(config.clone())
            .expected_tensors()
            .into_iter()
            .map(|t| (t.key, t.shape.into_iter().map(|d| d as usize).collect()))
            .collect();
        let dtype = DType::Bf16;
        let (source, resolver) = SdxlWeightSource::from_host_map(
            weights,
            shapes,
            DType::Bf16,
            dtype,
            LoraSet::empty_arc(),
            None,
        )?;
        Ok(Self::from_parts(
            config,
            resolver,
            Arc::new(source),
            engine,
            default_hw_budget(1),
            dtype,
        ))
    }

    pub fn synthetic(
        config: PerceiverResamplerConfig,
        engine: Arc<Engine>,
        seed: u64,
    ) -> Result<Self> {
        config.validate()?;
        let shapes: BTreeMap<String, Vec<usize>> = PerceiverResamplerModel::new(config.clone())
            .expected_tensors()
            .into_iter()
            .map(|t| (t.key, t.shape.into_iter().map(|d| d as usize).collect()))
            .collect();
        let dtype = DType::Bf16;
        let (source, resolver) =
            SdxlWeightSource::synthetic(shapes, seed, dtype, LoraSet::empty_arc(), None)?;
        Ok(Self::from_parts(
            config,
            resolver,
            Arc::new(source),
            engine,
            default_hw_budget(1),
            dtype,
        ))
    }

    fn from_parts(
        config: PerceiverResamplerConfig,
        resolver: MemoryWeightResolver,
        source: Arc<SdxlWeightSource>,
        engine: Arc<Engine>,
        hw_budget: HardwareBudget,
        dtype: DType,
    ) -> Self {
        let mut backend = CudaExecBackend::new(engine);
        backend.bind_weight_source(Arc::clone(&source) as Arc<dyn WeightByteSource>);
        Self {
            config,
            resolver,
            source,
            backend,
            hw_budget,
            dtype,
            plan_cache: BTreeMap::new(),
        }
    }

    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        self.hw_budget = hw_budget;
    }

    pub fn release_ephemera(&mut self) {
        self.backend.drain_and_release_ephemeral();
    }

    /// Project `image_hidden_states` (`[n, s_img, embed_dims]`) -> `[n, num_queries, output_dims]`.
    pub fn forward(
        &mut self,
        image_hidden_states: &[f32],
        n: usize,
        s_img: usize,
        embed_dims: usize,
    ) -> Result<Vec<f32>> {
        if n == 0
            || s_img == 0
            || embed_dims != self.config.embed_dims
            || image_hidden_states.len() != n * s_img * embed_dims
        {
            return Err(SdxlError::Config(format!(
                "PerceiverResampler::forward shape [{n}, {s_img}, {embed_dims}] incompatible with embed_dims={}",
                self.config.embed_dims
            )));
        }
        let (lat_one, _) = self.source.read_raw_f32("latents")?;
        let mut lat_batch = Vec::with_capacity(n * self.config.num_queries * self.config.hidden_dims);
        for _ in 0..n {
            lat_batch.extend_from_slice(&lat_one);
        }

        let cache_key = (
            n,
            s_img,
            self.hw_budget.usable_vram_bytes,
            self.hw_budget.vram_cap_bytes,
        );
        if !self.plan_cache.contains_key(&cache_key) {
            let inputs = [
                (
                    "image_hidden_states",
                    TensorDesc::contiguous(vec![n, s_img, embed_dims], self.dtype),
                ),
                (
                    "latents",
                    TensorDesc::contiguous(
                        vec![n, self.config.num_queries, self.config.hidden_dims],
                        self.dtype,
                    ),
                ),
            ];
            let graph = Net::record(&inputs, &self.resolver, |net, xs| {
                perceiver_resampler_forward(net, xs[0], xs[1], &self.config)
            })?;
            let ladder = compile_plan_for(&graph, &self.backend, &self.hw_budget)?;
            if self.plan_cache.len() >= 4 {
                self.plan_cache.clear();
            }
            self.plan_cache.insert(cache_key, (graph, ladder));
        }

        let (graph, ladder) = self.plan_cache.get(&cache_key).expect("cached resampler plan");
        let mut in_map = BTreeMap::new();
        in_map.insert(
            graph.inputs[0],
            encode_f32_slice(image_hidden_states, self.dtype),
        );
        in_map.insert(graph.inputs[1], encode_f32_slice(&lat_batch, self.dtype));
        let (out, _) = run_plan_ladder(graph, ladder, &mut self.backend, &in_map)?;
        decode_f32_slice(&out.outputs[&graph.outputs[0]], self.dtype)
    }

    /// Project `N` reference images -> concatenated `[1, N * num_queries, output_dims]`.
    pub fn forward_concat_images(
        &mut self,
        image_hidden_states: &[f32],
        n: usize,
        s_img: usize,
        embed_dims: usize,
    ) -> Result<Vec<f32>> {
        self.forward(image_hidden_states, n, s_img, embed_dims)
    }

    /// Build CFG-ready `[2, N * num_queries, output_dims]` IP-Adapter tokens (`[uncond, cond]`).
    pub fn forward_for_cfg(
        &mut self,
        cond_hidden_states: &[f32],
        n: usize,
        s_img: usize,
        embed_dims: usize,
        uncond_hidden_states: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let cond = self.forward_concat_images(cond_hidden_states, n, s_img, embed_dims)?;
        let uncond = match uncond_hidden_states {
            Some(u) => self.forward_concat_images(u, n, s_img, embed_dims)?,
            None => vec![0.0_f32; cond.len()],
        };
        let mut out = Vec::with_capacity(cond.len() * 2);
        out.extend_from_slice(&uncond);
        out.extend_from_slice(&cond);
        Ok(out)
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

    pub fn sdxl_plus() -> Self {
        Self::new(PerceiverResamplerConfig::sdxl_plus())
    }

    pub fn sdxl_plus_raw() -> Self {
        Self::new(PerceiverResamplerConfig::sdxl_plus_raw())
    }

    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        let probe = ManifestProbeResolver {
            encoding: WeightEncoding::Bf16,
        };
        let inputs = [
            (
                "image_hidden_states",
                TensorDesc::contiguous(vec![1, 4, self.config.embed_dims], DType::Bf16),
            ),
            (
                "latents",
                TensorDesc::contiguous(
                    vec![1, self.config.num_queries, self.config.hidden_dims],
                    DType::Bf16,
                ),
            ),
        ];
        let graph = Net::record(&inputs, &probe, |net, xs| {
            perceiver_resampler_forward(net, xs[0], xs[1], &self.config)
        })
        .expect("valid PerceiverResamplerConfig forward recording");
        let layer_names: Vec<String> = (0..self.config.depth)
            .map(|i| format!("layers.{i}"))
            .collect();
        let stage_refs: Vec<&str> = layer_names.iter().map(String::as_str).collect();
        let extra_pinned = [(
            "latents",
            vec![
                1u64,
                self.config.num_queries as u64,
                self.config.hidden_dims as u64,
            ],
            false,
        )];
        derive_manifest_from_graph(
            &graph,
            "ip_adapter_image_proj",
            &stage_refs,
            &extra_pinned,
            |_, _| true,
        )
        .0
    }
}

// ============================================================================
// 70-Site UNet `attn2` Cross-Attention Steering (`to_k_ip` / `to_v_ip`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IpAdapterSiteSpec {
    pub ip_index: usize,
    pub site_ordinal: usize,
    pub stage: SdxlStageKind,
    pub block_idx: usize,
    pub unet_prefix: String,
    pub channels: usize,
    pub cross_attention_dim: usize,
}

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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum IpAdapterScale {
    Uniform(f32),
    PerStage(BTreeMap<SdxlStageKind, f32>),
    PerSite(Vec<f32>),
}

impl IpAdapterScale {
    #[inline]
    pub fn uniform(scale: f32) -> Self {
        Self::Uniform(scale)
    }

    pub fn style_only(scale: f32) -> Self {
        let mut map = BTreeMap::new();
        map.insert(SdxlStageKind::Up0Stage1, scale);
        Self::PerStage(map)
    }

    pub fn layout_only(scale: f32) -> Self {
        let mut map = BTreeMap::new();
        map.insert(SdxlStageKind::Down2Stage1, scale);
        Self::PerStage(map)
    }

    pub fn style_and_layout(style_scale: f32, layout_scale: f32) -> Self {
        let mut map = BTreeMap::new();
        map.insert(SdxlStageKind::Up0Stage1, style_scale);
        map.insert(SdxlStageKind::Down2Stage1, layout_scale);
        Self::PerStage(map)
    }

    pub fn per_stage(map: BTreeMap<SdxlStageKind, f32>) -> Self {
        Self::PerStage(map)
    }

    pub fn per_site(scales: Vec<f32>) -> Self {
        Self::PerSite(scales)
    }

    pub fn validate(&self, num_sites: usize) -> Result<()> {
        match self {
            Self::Uniform(s) => {
                if !s.is_finite() {
                    return Err(SdxlError::Config(format!(
                        "IpAdapterScale::Uniform must be finite, got {s}"
                    )));
                }
            }
            Self::PerStage(map) => {
                for (&stage, &s) in map {
                    if !s.is_finite() {
                        return Err(SdxlError::Config(format!(
                            "IpAdapterScale::PerStage({stage:?}) must be finite, got {s}"
                        )));
                    }
                }
            }
            Self::PerSite(scales) => {
                if scales.len() != num_sites {
                    return Err(SdxlError::Config(format!(
                        "IpAdapterScale::PerSite length {} != expected UNet site count {num_sites}",
                        scales.len()
                    )));
                }
                for (i, &s) in scales.iter().enumerate() {
                    if !s.is_finite() {
                        return Err(SdxlError::Config(format!(
                            "IpAdapterScale::PerSite[{i}] must be finite, got {s}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn is_all_zero(&self) -> bool {
        match self {
            Self::Uniform(s) => *s == 0.0,
            Self::PerStage(map) => map.values().all(|&s| s == 0.0),
            Self::PerSite(scales) => scales.iter().all(|&s| s == 0.0),
        }
    }

    #[inline]
    pub fn scale_for(&self, stage: SdxlStageKind, site_ordinal: usize) -> f32 {
        match self {
            Self::Uniform(s) => *s,
            Self::PerStage(map) => map.get(&stage).copied().unwrap_or(0.0),
            Self::PerSite(scales) => scales.get(site_ordinal).copied().unwrap_or(0.0),
        }
    }

    /// Deterministic 64-bit fingerprint of this scale schedule for `strassen::author` plan-cache
    /// keying and `OpGraph` invalidation.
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

/// Loaded 70-site `to_k_ip` / `to_v_ip` cross-attention weight source composed into
/// [`crate::SdxlUnet`] via `net.slot("ip_adapter")?`.
#[derive(Debug)]
pub struct IpAdapterAttnWeights {
    pub config: SdxlConfig,
    pub num_sites: usize,
    pub(crate) resolver: MemoryWeightResolver,
    pub(crate) source: Arc<SdxlWeightSource>,
}

impl IpAdapterAttnWeights {
    pub fn from_checkpoint(
        config: SdxlConfig,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        key_prefix: Option<&str>,
    ) -> Result<Self> {
        let comp = checkpoint
            .component(component)
            .map_err(|e| SdxlError::Weights(e.to_string()))?;
        reject_unsupported_ip_adapter_component(comp)?;
        let num_sites = sdxl_ip_adapter_site_map(&config).len();
        let dtype = DType::Bf16;
        let (source, resolver) = SdxlWeightSource::from_checkpoint(
            checkpoint,
            component,
            key_prefix,
            dtype,
            LoraSet::empty_arc(),
            None,
        )?;
        Ok(Self {
            config,
            num_sites,
            resolver,
            source: Arc::new(source),
        })
    }

    pub fn synthetic(config: SdxlConfig, seed: u64) -> Result<Self> {
        let num_sites = sdxl_ip_adapter_site_map(&config).len();
        let shapes: BTreeMap<String, Vec<usize>> = IpAdapterAttnModel::new(config.clone())
            .expected_tensors()
            .into_iter()
            .map(|t| (t.key, t.shape.into_iter().map(|d| d as usize).collect()))
            .collect();
        let dtype = DType::Bf16;
        let (source, resolver) =
            SdxlWeightSource::synthetic(shapes, seed, dtype, LoraSet::empty_arc(), None)?;
        Ok(Self {
            config,
            num_sites,
            resolver,
            source: Arc::new(source),
        })
    }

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

    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        let sites = sdxl_ip_adapter_site_map(&self.config);
        let mut out = Vec::with_capacity(sites.len() * 2);
        for s in sites {
            out.push(ExpectedTensor {
                key: format!("{}.to_k_ip.weight", s.ip_index),
                shape: vec![s.channels as u64, s.cross_attention_dim as u64],
                quantizable: true,
                optional: false,
            });
            out.push(ExpectedTensor {
                key: format!("{}.to_v_ip.weight", s.ip_index),
                shape: vec![s.channels as u64, s.cross_attention_dim as u64],
                quantizable: true,
                optional: false,
            });
        }
        out
    }
}

/// Per-step IP-Adapter steering payload passed to [`crate::SdxlUnet::forward_with_conditioning`].
#[derive(Debug, Clone)]
pub struct IpAdapterSteering<'a> {
    pub weights: &'a IpAdapterAttnWeights,
    /// Host FP32 image tokens `[batch, tokens_per_batch, cross_attention_dim]`.
    pub image_tokens_f32: &'a [f32],
    pub batch: usize,
    pub tokens_per_batch: usize,
    pub scale: IpAdapterScale,
}

impl<'a> IpAdapterSteering<'a> {
    pub fn new(
        weights: &'a IpAdapterAttnWeights,
        image_tokens_f32: &'a [f32],
        batch: usize,
        tokens_per_batch: usize,
        scale: IpAdapterScale,
    ) -> Self {
        Self {
            weights,
            image_tokens_f32,
            batch,
            tokens_per_batch,
            scale,
        }
    }

    pub fn validate_for_unet(&self, unet_cfg: &SdxlConfig, batch: usize) -> Result<usize> {
        self.scale.validate(self.weights.num_sites)?;
        if self.weights.config.block_out_channels != unet_cfg.block_out_channels
            || self.weights.config.transformer_layers_per_block
                != unet_cfg.transformer_layers_per_block
            || self.weights.config.mid_block_transformer_layers
                != unet_cfg.mid_block_transformer_layers
            || self.weights.config.cross_attention_dim != unet_cfg.cross_attention_dim
        {
            return Err(SdxlError::Config(format!(
                "IpAdapterSteering weights config {:?} does not match UNet config {:?}",
                self.weights.config, unet_cfg
            )));
        }
        let cross = unet_cfg.cross_attention_dim as usize;
        if self.batch != batch
            || self.tokens_per_batch == 0
            || self.image_tokens_f32.len() != batch * self.tokens_per_batch * cross
        {
            return Err(SdxlError::Config(format!(
                "IpAdapterSteering tokens shape [{}, {}, {cross}] (len={}) != expected [{batch}, >=1, {cross}]",
                self.batch,
                self.tokens_per_batch,
                self.image_tokens_f32.len()
            )));
        }
        Ok(self.tokens_per_batch)
    }
}

/// Pre-encoded IP-Adapter Plus conditioning tokens ready for UNet denoising (`[batch, N*16, 2048]`).
#[derive(Debug, Clone)]
pub struct IpAdapterConditioning {
    pub image_tokens: Vec<f32>,
    pub batch: usize,
    pub num_images: usize,
    pub tokens_per_batch: usize,
    pub cross_dim: usize,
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

    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        self.vision.set_hw_budget(hw_budget.clone());
        self.resampler.set_hw_budget(hw_budget);
    }

    pub fn release_ephemera(&mut self) {
        self.vision.release_ephemera();
        self.resampler.release_ephemera();
    }

    pub fn encode_pixels(
        &mut self,
        pixel_values_nchw: &[f32],
        num_images: usize,
        classifier_free: bool,
        zero_uncond_embeds: bool,
    ) -> Result<IpAdapterConditioning> {
        let c = self.vision.config.num_channels;
        let sz = self.vision.config.image_size;
        let vis_out = self.vision.forward(pixel_values_nchw, num_images, c, sz, sz)?;
        let s_img = vis_out.num_tokens;
        let embed = vis_out.hidden_size;
        let tokens_per_batch = num_images * self.resampler.config.num_queries;
        let cross_dim = self.resampler.config.output_dims;
        let (image_tokens, batch) = if !classifier_free {
            (
                self.resampler.forward_concat_images(
                    &vis_out.penultimate_hidden_states,
                    num_images,
                    s_img,
                    embed,
                )?,
                1usize,
            )
        } else if zero_uncond_embeds {
            (
                self.resampler.forward_for_cfg(
                    &vis_out.penultimate_hidden_states,
                    num_images,
                    s_img,
                    embed,
                    None,
                )?,
                2usize,
            )
        } else {
            let zero_px = vec![0.0_f32; pixel_values_nchw.len()];
            let uncond_vis = self.vision.forward(&zero_px, num_images, c, sz, sz)?;
            (
                self.resampler.forward_for_cfg(
                    &vis_out.penultimate_hidden_states,
                    num_images,
                    s_img,
                    embed,
                    Some(&uncond_vis.penultimate_hidden_states),
                )?,
                2usize,
            )
        };
        Ok(IpAdapterConditioning {
            image_tokens,
            batch,
            num_images,
            tokens_per_batch,
            cross_dim,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use strassen::SmArch;
    use strassen::engine::Engine;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfTensor};

    use super::*;
    use crate::{
        ControlNetCondition, ControlNetUnionConfig, ControlNetUnionMode, ControlNetUnionModel,
        SdxlUnet, deterministic_f32_vec,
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
            patch_size: 4,
            num_channels: 3,
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 3,
            num_attention_heads: 2,
            layer_norm_eps: CLIP_LAYER_NORM_EPS,
            activation: ClipActivation::GeluErf,
            with_projection: true,
            projection_dim: 6,
        }
    }

    fn mini_resampler_config(layout: IpAdapterLayout) -> PerceiverResamplerConfig {
        PerceiverResamplerConfig {
            embed_dims: 8,
            output_dims: 8,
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

        let mut no_proj_cfg = cfg.clone();
        no_proj_cfg.with_projection = false;
        assert_eq!(
            ClipVisionEncoderModel::new(no_proj_cfg).expected_tensors().len(),
            519
        );

        let comp = make_component("CLIPVisionModelWithProjection", expected_hf.clone());
        assert!(looks_like_clip_vision_vit_h(&comp));
        assert_eq!(ClipVisionConfig::from_component(&comp).unwrap(), cfg);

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

        let batch = preprocess_clip_images_rgb_u8(&[(&rgb, 4, 8), (&rgb, 4, 8)], 4).unwrap();
        assert_eq!(batch.len(), 2 * 3 * 4 * 4);
        assert_eq!(&batch[..48], &batch[48..]);

        assert!(preprocess_clip_image_rgb_u8(&rgb, 0, 8, 4).is_err());
        assert!(preprocess_clip_image_rgb_u8(&rgb[..10], 4, 8, 4).is_err());
        assert!(preprocess_clip_images_rgb_u8(&[], 4).is_err());
    }

    #[test]
    fn openclip_vision_encoder_synthetic_forward_extracts_penultimate_hidden_states() {
        let cfg = mini_vision_config();
        let engine = Engine::cpu(SmArch::Sm89);
        let mut encoder = ClipVisionEncoder::synthetic(cfg.clone(), Arc::clone(&engine), 101).unwrap();

        let px = deterministic_f32_vec(7, 2 * 3 * 8 * 8, 0.5);
        let out = encoder.forward(&px, 2, 3, 8, 8).unwrap();
        assert_eq!(out.penultimate_hidden_states.len(), 2 * 5 * 8);
        assert_eq!(out.last_hidden_state.len(), 2 * 5 * 8);
        assert_eq!(out.pooled_output.len(), 2 * 8);
        assert_eq!(out.image_embeds.as_ref().unwrap().len(), 2 * 6);
        assert!(out.penultimate_hidden_states.iter().all(|v| v.is_finite()));
        assert!(out.last_hidden_state.iter().all(|v| v.is_finite()));

        let max_diff = out
            .penultimate_hidden_states
            .iter()
            .zip(out.last_hidden_state.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1e-3, "penultimate vs last diff too small: {max_diff}");

        let one_layer_cfg = ClipVisionConfig {
            num_hidden_layers: 1,
            ..cfg
        };
        let mut one_enc = ClipVisionEncoder::synthetic(one_layer_cfg, engine, 202).unwrap();
        let one_out = one_enc.forward(&px, 2, 3, 8, 8).unwrap();
        assert_ne!(one_out.penultimate_hidden_states, one_out.last_hidden_state);

        assert!(matches!(
            encoder.forward(&[0.0f32; 3 * 4 * 4], 1, 3, 4, 4),
            Err(SdxlError::Config(_))
        ));
    }

    #[test]
    fn perceiver_resampler_and_70_site_ip_adapter_biject_100_percent_with_tensorfs_and_h94_header() {
        let hdr_path = format!(
            "{}/../../tensorfs-tools/vectors/ip-adapter-headers/ip-adapter-plus_sdxl_vit-h.safetensors.header",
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

        let conv_path = format!(
            "{}/../../tensorfs-tools/converters/ipadapter.sdxl.json",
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

        let mut s1: Vec<String> = PerceiverResamplerModel::sdxl_plus()
            .expected_tensors()
            .into_iter()
            .map(|t| t.key)
            .collect();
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
        let raw_cfg = mini_resampler_config(IpAdapterLayout::H94Raw);
        let diff_cfg = mini_resampler_config(IpAdapterLayout::Diffusers);
        let engine = Engine::cpu(SmArch::Sm89);

        let raw_expected = PerceiverResamplerModel::new(raw_cfg.clone()).expected_tensors();
        let mut raw_bytes: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for (i, w) in raw_expected.iter().enumerate() {
            let numel: usize = w.shape.iter().map(|&d| d as usize).product();
            let vals = deterministic_f32_vec(1000 + i as u64, numel, 0.15);
            raw_bytes.insert(w.key.clone(), encode_f32_slice(&vals, DType::Bf16));
        }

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

        let mut raw_resampler =
            PerceiverResampler::from_host_bf16(raw_cfg, raw_bytes, Arc::clone(&engine)).unwrap();
        let mut diff_resampler =
            PerceiverResampler::from_host_bf16(diff_cfg, diff_bytes, engine).unwrap();

        let x = deterministic_f32_vec(77, 2 * 5 * 8, 0.3);
        let v_raw = raw_resampler.forward_concat_images(&x, 2, 5, 8).unwrap();
        let v_diff = diff_resampler.forward_concat_images(&x, 2, 5, 8).unwrap();
        assert_eq!(v_raw.len(), 6 * 8);
        assert_eq!(v_raw, v_diff);
        assert!(v_raw.iter().all(|v| v.is_finite()));
        assert!(v_raw.iter().any(|v| v.abs() > 1e-3));

        let cfg_vals = diff_resampler.forward_for_cfg(&x, 2, 5, 8, None).unwrap();
        assert_eq!(cfg_vals.len(), 2 * 6 * 8);
        assert!(cfg_vals[..48].iter().all(|&v| v == 0.0));
        assert_eq!(&cfg_vals[48..], v_diff.as_slice());
    }

    #[test]
    fn sdxl_unet_ip_adapter_steering_scale_zero_exact_parity_nonzero_delta_and_stage_scales() {
        let cfg = mini_sdxl_config();
        let engine = Engine::cpu(SmArch::Sm89);

        let mut unet = SdxlUnet::synthetic(cfg.clone(), Arc::clone(&engine), 42).unwrap();
        let ip_weights = IpAdapterAttnWeights::synthetic(cfg.clone(), 99).unwrap();
        assert_eq!(ip_weights.num_sites, 11);

        let vision = ClipVisionEncoder::synthetic(mini_vision_config(), Arc::clone(&engine), 123).unwrap();
        let resampler = PerceiverResampler::synthetic(
            mini_resampler_config(IpAdapterLayout::Diffusers),
            Arc::clone(&engine),
            456,
        )
        .unwrap();
        let mut ip_encoder = IpAdapterPlusEncoder::new(vision, resampler).unwrap();

        let prompt_embeds = deterministic_f32_vec(2, 2 * 3 * 8, 0.2);
        let add_emb = deterministic_f32_vec(3, 2 * 20, 0.1);
        let sample = deterministic_f32_vec(1, 2 * 4 * 4 * 4, 0.4);

        let px = deterministic_f32_vec(88, 2 * 3 * 8 * 8, 0.5);
        let cond_tmp = ip_encoder.encode_pixels(&px, 2, true, true).unwrap();
        assert_eq!(cond_tmp.num_images, 2);
        assert_eq!(cond_tmp.tokens_per_batch, 6);
        assert_eq!(cond_tmp.image_tokens.len(), 2 * 6 * 8);
        let cond_zero_px = ip_encoder.encode_pixels(&px, 2, true, false).unwrap();
        assert!(cond_zero_px.image_tokens.iter().all(|v| v.is_finite()));
        assert_eq!(&cond_zero_px.image_tokens[48..], &cond_tmp.image_tokens[48..]);

        // 1. Baseline UNet forward (no IP-Adapter)
        let base_vals = unet
            .forward(&sample, 2, 4, 4, 500.0, &prompt_embeds, 3, &add_emb)
            .unwrap();
        assert!(base_vals.iter().all(|v| v.is_finite()));

        // 2. scale = 0.0 must match baseline UNet bit-for-bit!
        let steer_zero = IpAdapterSteering::new(
            &ip_weights,
            &cond_tmp.image_tokens,
            2,
            6,
            IpAdapterScale::uniform(0.0),
        );
        let zero_vals = unet
            .forward_with_conditioning(
                &sample,
                2,
                4,
                4,
                500.0,
                &prompt_embeds,
                3,
                &add_emb,
                None,
                Some(&steer_zero),
                None,
                None,
            )
            .unwrap();
        assert_eq!(zero_vals, base_vals, "scale=0.0 must match baseline UNet bit-for-bit");

        // 3. scale > 0.0 produces deterministic non-zero steering delta
        let steer_pos = IpAdapterSteering::new(
            &ip_weights,
            &cond_tmp.image_tokens,
            2,
            6,
            IpAdapterScale::uniform(0.75),
        );
        let pos_vals_a = unet
            .forward_with_conditioning(
                &sample,
                2,
                4,
                4,
                500.0,
                &prompt_embeds,
                3,
                &add_emb,
                None,
                Some(&steer_pos),
                None,
                None,
            )
            .unwrap();
        let pos_vals_b = unet
            .forward_with_conditioning(
                &sample,
                2,
                4,
                4,
                500.0,
                &prompt_embeds,
                3,
                &add_emb,
                None,
                Some(&steer_pos),
                None,
                None,
            )
            .unwrap();
        assert_eq!(pos_vals_a, pos_vals_b);
        let max_delta = pos_vals_a
            .iter()
            .zip(base_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_delta > 1e-3, "scale=0.75 must produce non-zero delta (got {max_delta})");

        // 4. Style-only vs layout-only produce distinct non-zero deltas from baseline and each other
        let style_steer = IpAdapterSteering::new(
            &ip_weights,
            &cond_tmp.image_tokens,
            2,
            6,
            IpAdapterScale::style_only(1.0),
        );
        let style_vals = unet
            .forward_with_conditioning(
                &sample,
                2,
                4,
                4,
                500.0,
                &prompt_embeds,
                3,
                &add_emb,
                None,
                Some(&style_steer),
                None,
                None,
            )
            .unwrap();
        let layout_steer = IpAdapterSteering::new(
            &ip_weights,
            &cond_tmp.image_tokens,
            2,
            6,
            IpAdapterScale::layout_only(1.0),
        );
        let layout_vals = unet
            .forward_with_conditioning(
                &sample,
                2,
                4,
                4,
                500.0,
                &prompt_embeds,
                3,
                &add_emb,
                None,
                Some(&layout_steer),
                None,
                None,
            )
            .unwrap();
        assert_ne!(style_vals, base_vals);
        assert_ne!(layout_vals, base_vals);
        assert_ne!(style_vals, layout_vals);

        // 5. Combined ControlNet + IP-Adapter + warm plan-cache reuse!
        let cn_cfg = ControlNetUnionConfig {
            in_channels: 4,
            conditioning_channels: 3,
            conditioning_embedding_out_channels: vec![4, 4, 8],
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
        let mut cn = ControlNetUnionModel::synthetic(cn_cfg, engine, 777).unwrap();
        let mut latent = deterministic_f32_vec(5, 4 * 4 * 4, 0.5);
        let hits_before = unet.plan_cache_stats().hits;
        for &(t, s0, s1) in &[(900.0, 5.0, 3.0), (500.0, 3.0, 1.0), (100.0, 1.0, 0.0)] {
            let ctrl_img = ControlNetCondition::from_chw_f32(
                ControlNetUnionMode::Depth,
                &deterministic_f32_vec(19, 3 * 16 * 16, 0.5),
                16,
                16,
                0.8,
            );
            let residuals = cn
                .forward(&sample, 2, 4, 4, t, &prompt_embeds, 3, &add_emb, &[ctrl_img])
                .unwrap();
            unet.denoise_step(
                &mut latent,
                2,
                4,
                4,
                t,
                s0,
                s1,
                7.0,
                &prompt_embeds,
                3,
                &add_emb,
                Some(&residuals),
                Some(&steer_pos),
            )
            .unwrap();
        }
        assert!(
            unet.plan_cache_stats().hits >= hits_before + 2,
            "repeated ControlNet+IP-Adapter steps must hit warm compiled PlanLadder"
        );
        assert!(latent.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn ip_adapter_rejects_faceid_checkpoints_and_invalid_shapes_loudly() {
        for bad_keys in [
            vec!["image_proj.proj.0.weight", "image_proj.proj.2.weight", "image_proj.norm.weight"],
            vec!["image_proj.perceiver_resampler.latents", "image_proj.proj.0.weight"],
            vec!["ip_adapter.1.to_k_ip.weight", "ip_adapter.1.to_k_lora.down.weight"],
            vec!["ip_adapter.1.to_v_lora.up.weight"],
            vec!["lora_weights.down_blocks.1.attentions.0.weight"],
        ] {
            let err = reject_unsupported_ip_adapter_keys(bad_keys, None).unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains("FaceID") && msg.contains("IP-Adapter Plus"));
            assert!(!msg.contains("Owner decision") && !msg.contains("2026-"));
        }

        let cls_err = reject_unsupported_ip_adapter_keys(
            std::iter::empty::<&str>(),
            Some("IPAdapterFaceIDPlusImageProjection"),
        )
        .unwrap_err();
        let cls_msg = cls_err.to_string();
        assert!(cls_msg.contains("FaceID") && cls_msg.contains("IP-Adapter Plus"));
        assert!(!cls_msg.contains("Owner decision"));

        let mut faceid_map = BTreeMap::new();
        faceid_map.insert("image_proj.proj.0.weight".into(), vec![512, 512]);
        faceid_map.insert("image_proj.perceiver_resampler.latents".into(), vec![1, 16, 1280]);
        let faceid_comp = make_component("IPAdapterFaceIDPlusImageProjection", faceid_map);
        assert!(PerceiverResamplerConfig::from_component(&faceid_comp).is_err());

        let mut facelora_map = BTreeMap::new();
        facelora_map.insert("1.to_k_ip.weight".into(), vec![640, 2048]);
        facelora_map.insert("1.to_k_lora.down.weight".into(), vec![4, 2048]);
        let facelora_comp = make_component("IPAdapterAttn", facelora_map);
        assert!(
            IpAdapterAttnWeights::validate_component(&facelora_comp, &SdxlConfig::base_1_0()).is_err()
        );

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
        assert!(
            IpAdapterAttnWeights::validate_component(&sd15_comp, &SdxlConfig::base_1_0()).is_err()
        );

        let cfg = mini_sdxl_config();
        let ip_weights = IpAdapterAttnWeights::synthetic(cfg.clone(), 1).unwrap();
        let good_tok = vec![0.1f32; 2 * 6 * 8];
        let bad_dim_tok = vec![0.1f32; 2 * 6 * 12];
        let bad_batch_tok = vec![0.1f32; 6 * 8];

        assert!(matches!(
            IpAdapterSteering::new(&ip_weights, &bad_dim_tok, 2, 6, IpAdapterScale::uniform(0.5))
                .validate_for_unet(&cfg, 2),
            Err(SdxlError::Config(_))
        ));
        assert!(matches!(
            IpAdapterSteering::new(&ip_weights, &bad_batch_tok, 1, 6, IpAdapterScale::uniform(0.5))
                .validate_for_unet(&cfg, 2),
            Err(SdxlError::Config(_))
        ));
        assert!(matches!(
            IpAdapterSteering::new(&ip_weights, &good_tok, 2, 6, IpAdapterScale::uniform(f32::NAN))
                .validate_for_unet(&cfg, 2),
            Err(SdxlError::Config(_))
        ));
        assert!(matches!(
            IpAdapterSteering::new(&ip_weights, &good_tok, 2, 6, IpAdapterScale::per_site(vec![0.5; 3]))
                .validate_for_unet(&cfg, 2),
            Err(SdxlError::Config(_))
        ));
    }

    #[test]
    fn ip_adapter_scale_change_invalidates_plan_cache_and_canonicalizes_fingerprint() {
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

        let cfg = mini_sdxl_config();
        let engine = Engine::cpu(SmArch::Sm89);
        let mut unet = SdxlUnet::synthetic(cfg.clone(), engine, 42).unwrap();
        let ip_weights = IpAdapterAttnWeights::synthetic(cfg, 99).unwrap();

        let prompt_embeds = deterministic_f32_vec(2, 2 * 3 * 8, 0.2);
        let add_emb = deterministic_f32_vec(3, 2 * 20, 0.1);
        let sample = deterministic_f32_vec(1, 2 * 4 * 4 * 4, 0.4);
        let ip_tokens = deterministic_f32_vec(8, 2 * 6 * 8, 0.2);

        let steer_08 =
            IpAdapterSteering::new(&ip_weights, &ip_tokens, 2, 6, IpAdapterScale::uniform(0.8));
        for _ in 0..3 {
            unet.forward_with_conditioning(
                &sample,
                2,
                4,
                4,
                500.0,
                &prompt_embeds,
                3,
                &add_emb,
                None,
                Some(&steer_08),
                None,
                None,
            )
            .unwrap();
        }
        let st_08 = unet.plan_cache_stats();
        assert_eq!(st_08.misses, 1);
        assert_eq!(st_08.hits, 2);
        let fp_08 = st_08.last_graph_fingerprint;

        // Changing Uniform(0.8) -> Uniform(0.3) MUST produce a new OpGraph & cache miss!
        let steer_03 =
            IpAdapterSteering::new(&ip_weights, &ip_tokens, 2, 6, IpAdapterScale::uniform(0.3));
        unet.forward_with_conditioning(
            &sample,
            2,
            4,
            4,
            500.0,
            &prompt_embeds,
            3,
            &add_emb,
            None,
            Some(&steer_03),
            None,
            None,
        )
        .unwrap();
        let st_03 = unet.plan_cache_stats();
        assert_eq!(st_03.misses, 2, "Uniform(0.8) -> Uniform(0.3) must recompile OpGraph");
        assert_ne!(st_03.last_graph_fingerprint, fp_08);

        // Switching style_only(1.0) -> layout_only(1.0) MUST produce distinct OpGraph & miss!
        let steer_style =
            IpAdapterSteering::new(&ip_weights, &ip_tokens, 2, 6, IpAdapterScale::style_only(1.0));
        unet.forward_with_conditioning(
            &sample,
            2,
            4,
            4,
            500.0,
            &prompt_embeds,
            3,
            &add_emb,
            None,
            Some(&steer_style),
            None,
            None,
        )
        .unwrap();
        let fp_style = unet.plan_cache_stats().last_graph_fingerprint;
        let misses_style = unet.plan_cache_stats().misses;

        let steer_layout =
            IpAdapterSteering::new(&ip_weights, &ip_tokens, 2, 6, IpAdapterScale::layout_only(1.0));
        unet.forward_with_conditioning(
            &sample,
            2,
            4,
            4,
            500.0,
            &prompt_embeds,
            3,
            &add_emb,
            None,
            Some(&steer_layout),
            None,
            None,
        )
        .unwrap();
        let st_layout = unet.plan_cache_stats();
        assert_eq!(st_layout.misses, misses_style + 1);
        assert_ne!(st_layout.last_graph_fingerprint, fp_style);
    }
}
