//! Parameterized 4-for-1 MiniMax-H3 ViT Decoder (`H3ViTDecoder`), serving:
//! - `H3DecoderMode::Video3d` (`minimax-h3`, `orbit`, Regenerate-2K): 36L, dim 2048 (32×64),
//!   3D RoPE (`theta = 100.0`, 48/64 rotated), `Conv3d post_quant_conv`, `patch_size_t = 4`.
//! - `H3DecoderMode::Image2d` (`minimax-h3-image`): 24L, dim 2048 (32×64),
//!   2D RoPE (`theta = 100.0`, 32/64 rotated), `Conv2d post_quant_conv`, `patch_size_t = 1`.
//! - `H3DecoderMode::PH3Image3d` (`p-h3-image`): 36L, dim 2048 (32×64),
//!   3D RoPE with fixed temporal coord `PH3_IMAGE_FRAME_POSITION = 2.0 * (0.5 / 7.0) - 1.0`,
//!   `Conv3d post_quant_conv`, `patch_size_t = 1`.
//!
//! Strictly `#![forbid(unsafe_code)]`, using only `strassen::v1::*` primitives.

use std::sync::{Arc, OnceLock, Weak};
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use strassen::adapter::{AttentionPolicy, InferenceProfile, QuantPolicy, QuantPreference};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::graph::{GraphStats, StepGraph, geometry_hash};
use strassen::{QuantLane, SmArch};
use strassen::nn::{
    AdalnTable, AttnSpec, Attention, Conv2d, Conv2dConfig, Conv3d, Conv3dConfig, LayerNorm,
    LayerScale, Linear, RMSNorm, RopeLayout, RopeTable, UlyssesMode, cat, copy_into, to_dtype,
    to_layout,
};
use strassen::tensor::{DType, Layout, Tensor};
use strassen::weights::{PinnedModule, StreamedBlocks, WeightLoader};
use tensorfs::format::Component;

use crate::video_vae::tiling::{
    CLIP_LENGTH, DEFAULT_LATENT_CHANNELS, H3_VIDEO_LATENTS_MEAN, H3_VIDEO_LATENTS_STD,
    H3SpatialDecodePlan, LatentStats, MIN_OVERLAP, PIXEL_MEAN, PIXEL_STD, SPATIAL_RATIO,
    TEMPORAL_RATIO, TILE_SIZE, TOKEN_DROP, TemporalDecodePlan, TileGridPlan, blend_tensors,
    denormalize_ncthw_to_rgb8_frames, stitch_tiles, upload_tensor_matching_dtype,
};
use crate::{MinimaxH3Error, Result};

/// Distinct engine-level `StepGraph` slot namespace reserved for [`H3ViTDecoder`] (`"HV"`),
/// preventing CUDA graph slot collisions with co-resident DiT (`0`) or Steppe (`0x5354`) graphs.
pub const H3_VAE_DECODER_GRAPH_SLOT_NAMESPACE: u16 = 0x4856;

/// Fixed rotary temporal coordinate used by `p-h3-image` (`PH3ImageViTDecoder`):
/// `2.0 * (0.5 / 7.0) - 1.0 = -6.0 / 7.0`.
pub const PH3_IMAGE_FRAME_POSITION: f64 = 2.0 * (0.5 / 7.0) - 1.0;

/// Minimum tile token count required to engage consumer INT8 H3 Video VAE (`h3a-096`).
///
/// Video3d tiles carry `1,797` tokens (`7 × 16 × 16 + 5 >= 1024`), where `int8.convrot` on the
/// 216 block linears delivers `1.91×` speedup on RTX 4090 at `56.9–59.8 dB` PSNR. Image2d and
/// PH3Image3d tiles carry only `261` tokens (`1 × 16 × 16 + 5 < 1024`) and MUST stay 16-bit.
pub const H3_VAE_INT8_MIN_TILE_TOKENS: usize = 1024;

/// Whether `arch` is a consumer/prosumer GPU architecture eligible for opt-in INT8 H3 Video VAE
/// (`sm_80`, `sm_86`, `sm_89`, `sm_120`, `sm_121`). Datacenter GPUs (`sm_90`, `sm_100`, `sm_103`)
/// ALWAYS stay 16-bit.
#[inline]
pub const fn is_consumer_int8_vae_arch(arch: SmArch) -> bool {
    matches!(
        arch,
        SmArch::Sm80 | SmArch::Sm86 | SmArch::Sm89 | SmArch::Sm120 | SmArch::Sm121
    )
}

/// Resolve the [`QuantPolicy`] for H3 ViT decoder transformer blocks (`h3a-096` gating):
/// - `Video3d` tiles with `seq_len >= H3_VAE_INT8_MIN_TILE_TOKENS` (`1024`) on consumer GPUs
///   (`is_consumer_int8_vae_arch(arch)`) when `profile` is `Fast | Aggressive` -> [`QuantPolicy::auto()`]
///   (`int8.convrot` on the 216 block linears).
/// - Every other combination (default `Quality`, `Exact`, `Image2d`, `PH3Image3d`, `< 1024`-token
///   tiles, and datacenter `Sm90`/`Sm100`/`Sm103`) -> [`QuantPolicy::force_bf16()`] (100% lossless 16-bit).
#[inline]
pub fn resolve_h3_vae_quant_policy(
    mode: H3DecoderMode,
    seq_len: usize,
    profile: InferenceProfile,
    arch: SmArch,
) -> QuantPolicy {
    if mode == H3DecoderMode::Video3d
        && seq_len >= H3_VAE_INT8_MIN_TILE_TOKENS
        && is_consumer_int8_vae_arch(arch)
        && profile.allows_consumer_int8_vae()
    {
        QuantPolicy::auto()
    } else {
        QuantPolicy::force_bf16()
    }
}

/// Resolve the per-chunk runtime [`QuantPolicy`] for an already-loaded [`H3ViTDecoder`].
///
/// When `weights_are_int8` is `true` (the 216 `Video3d` block linears were loaded into VRAM as
/// `QuantLane::Int8ConvRot` / `DType::I8` with no BF16 copy), every chunk of that video —
/// including short temporal tail chunks (`T <= 3` -> `seq_len < 1024`) — MUST keep
/// [`QuantPolicy::auto()`] so `Linear::forward_cuda_into` never tries to pass `DType::I8` weights
/// into `linear_bf16` and fail at runtime.
#[inline]
pub fn resolve_h3_vae_block_quant_policy(
    mode: H3DecoderMode,
    seq_len: usize,
    profile: InferenceProfile,
    arch: SmArch,
    weights_are_int8: bool,
) -> QuantPolicy {
    if weights_are_int8 {
        QuantPolicy::auto()
    } else {
        resolve_h3_vae_quant_policy(mode, seq_len, profile, arch)
    }
}

/// Operating mode of the 4-for-1 parameterized [`H3ViTDecoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum H3DecoderMode {
    /// 3D video ViT decoder (`minimax-h3`, `orbit`, Regenerate-2K).
    Video3d,
    /// 2D image ViT decoder (`minimax-h3-image`).
    Image2d,
    /// 1-frame 3D image ViT decoder with fixed temporal coordinate (`p-h3-image`).
    PH3Image3d,
}

impl H3DecoderMode {
    /// Number of rotary coordinate axes (`3` for 3D video/PH3, `2` for 2D image).
    #[inline]
    pub const fn num_axes(self) -> usize {
        match self {
            Self::Video3d | Self::PH3Image3d => 3,
            Self::Image2d => 2,
        }
    }

    /// True if `post_quant_conv` is a 3D `1×1×1` conv (false for 2D `1×1` conv).
    #[inline]
    pub const fn uses_conv3d_post_quant(self) -> bool {
        match self {
            Self::Video3d | Self::PH3Image3d => true,
            Self::Image2d => false,
        }
    }
}

/// Unified configuration for [`H3ViTDecoder`] covering all 4 MiniMax-H3 family models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct H3ViTDecoderConfig {
    pub mode: H3DecoderMode,
    pub latent_channels: usize,
    pub out_channels: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub ffn_mult: usize,
    pub num_register_tokens: usize,
    pub rope_theta: f64,
    pub rope_dim_ratio: f32,
    pub norm_eps: f32,
    pub patch_size_t: usize,
    pub patch_size_s: usize,
    pub clip_length: usize,
    pub token_drop: usize,
    pub tile_size: usize,
    pub min_overlap: usize,
    /// Maximum spatial tiles processed simultaneously inside each transformer block
    /// (block-by-block tile batching to fit 6–24 GiB VRAM cleanly).
    pub tile_batch_size: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl H3ViTDecoderConfig {
    /// Canonical `minimax-h3` / `orbit` / Regenerate-2K 3D video ViT decoder
    /// (585 tensors; 36L, dim 2048, 32×64, 3D RoPE `theta=100` 48/64 rot, `patch_size_t=4`).
    pub fn video_3d() -> Self {
        Self {
            mode: H3DecoderMode::Video3d,
            latent_channels: DEFAULT_LATENT_CHANNELS,
            out_channels: 3,
            num_layers: 36,
            num_attention_heads: 32,
            attention_head_dim: 64,
            ffn_mult: 4,
            num_register_tokens: 4,
            rope_theta: 100.0,
            rope_dim_ratio: 0.75,
            norm_eps: 1e-5,
            patch_size_t: TEMPORAL_RATIO,
            patch_size_s: SPATIAL_RATIO,
            clip_length: CLIP_LENGTH,
            token_drop: TOKEN_DROP,
            tile_size: TILE_SIZE,
            min_overlap: MIN_OVERLAP,
            tile_batch_size: 4,
            latents_mean: H3_VIDEO_LATENTS_MEAN.to_vec(),
            latents_std: H3_VIDEO_LATENTS_STD.to_vec(),
        }
    }

    /// Canonical `minimax-h3-image` 2D ViT decoder (`AutoencoderKLMiniMaxH3Image`:
    /// 24L, dim 2048, 32×64, 2D RoPE `theta=100` 32/64 rot, `Conv2d post_quant_conv`, `patch_size_t=1`).
    pub fn image_2d() -> Self {
        Self {
            mode: H3DecoderMode::Image2d,
            latent_channels: DEFAULT_LATENT_CHANNELS,
            out_channels: 3,
            num_layers: 24,
            num_attention_heads: 32,
            attention_head_dim: 64,
            ffn_mult: 4,
            num_register_tokens: 4,
            rope_theta: 100.0,
            rope_dim_ratio: 0.5,
            norm_eps: 1e-5,
            patch_size_t: 1,
            patch_size_s: SPATIAL_RATIO,
            clip_length: 1,
            token_drop: 0,
            tile_size: TILE_SIZE,
            min_overlap: MIN_OVERLAP,
            tile_batch_size: 4,
            latents_mean: H3_VIDEO_LATENTS_MEAN.to_vec(),
            latents_std: H3_VIDEO_LATENTS_STD.to_vec(),
        }
    }

    /// Infer [`H3ViTDecoderConfig`] from a `tensorfs` VAE [`Component`] by reading config fields
    /// and verifying/inferring `dim`, `latent_channels`, `num_layers`, `num_register_tokens`, and
    /// `ffn_mult` directly from the checkpoint's stored tensor shapes.
    pub fn from_component(comp: &Component, mode: H3DecoderMode) -> Result<Self> {
        let mut cfg = match mode {
            H3DecoderMode::Video3d => Self::video_3d(),
            H3DecoderMode::Image2d => Self::image_2d(),
            H3DecoderMode::PH3Image3d => Self::ph3_image_3d(),
        };

        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&comp.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let get_usize = |keys: &[&str]| -> Option<usize> {
            keys.iter()
                .find_map(|k| json.get(*k).and_then(serde_json::Value::as_u64))
                .map(|v| v as usize)
        };
        let get_f64 = |keys: &[&str]| -> Option<f64> {
            keys.iter()
                .find_map(|k| json.get(*k).and_then(serde_json::Value::as_f64))
        };
        let get_f32_vec = |key: &str| -> Option<Vec<f32>> {
            json.get(key)
                .and_then(serde_json::Value::as_array)
                .and_then(|arr| {
                    arr.iter()
                        .map(|v| v.as_f64().map(|x| x as f32))
                        .collect::<Option<Vec<f32>>>()
                })
        };

        if let Some(v) = get_usize(&["latent_channels"]) {
            cfg.latent_channels = v;
        }
        if let Some(v) = get_usize(&["out_channels"]) {
            cfg.out_channels = v;
        }
        if let Some(v) = get_usize(&["decoder_num_layers", "num_layers"]) {
            cfg.num_layers = v;
        }
        if let Some(v) = get_usize(&["decoder_num_attention_heads", "num_attention_heads"]) {
            cfg.num_attention_heads = v;
        }
        if let Some(v) = get_usize(&["decoder_attention_head_dim", "attention_head_dim"]) {
            cfg.attention_head_dim = v;
        }
        if let Some(v) = get_usize(&["decoder_ffn_mult", "ffn_mult"]) {
            cfg.ffn_mult = v;
        }
        if let Some(v) = get_usize(&["decoder_num_register_tokens", "num_register_tokens"]) {
            cfg.num_register_tokens = v;
        }
        if let Some(v) = get_f64(&["decoder_rope_theta", "rope_theta"]) {
            cfg.rope_theta = v;
        }
        if let Some(v) = get_f64(&["decoder_rope_dim_ratio", "rope_dim_ratio"]) {
            cfg.rope_dim_ratio = v as f32;
        }
        if let Some(v) = get_f64(&["decoder_norm_eps", "norm_eps"]) {
            cfg.norm_eps = v as f32;
        }
        if let Some(v) = get_usize(&["spatial_compression_ratio", "patch_size_s"]) {
            cfg.patch_size_s = v;
        } else if let Some(factors) = json
            .get("spatial_downsample_factors")
            .and_then(serde_json::Value::as_array)
            && !factors.is_empty()
            && let Some(prod) = factors.iter().try_fold(1usize, |acc, v| {
                let f = usize::try_from(v.as_u64()?).ok()?;
                acc.checked_mul(f)
            })
            && prod > 0
        {
            cfg.patch_size_s = prod;
        }
        if let Some(v) = get_usize(&["patch_size_t"]) {
            cfg.patch_size_t = v;
        }
        if let Some(v) = get_usize(&["clip_length"]) {
            cfg.clip_length = v;
        }
        if let Some(v) = get_usize(&["token_drop"]) {
            cfg.token_drop = v;
        }
        if let Some(v) = get_f32_vec("latents_mean") {
            cfg.latents_mean = v;
        }
        if let Some(v) = get_f32_vec("latents_std") {
            cfg.latents_std = v;
        }

        // Ground-truth tensor shape inference overrides stale/omitted config fields.
        let mut max_block_idx: Option<usize> = None;
        let mut proj_in_dim: Option<usize> = None;
        let mut proj_out_dims: Option<(usize, usize)> = None;
        let mut ff_down_dims: Option<(usize, usize)> = None;
        for t in &comp.tensors {
            if t.key == "decoder.proj_in.weight" && t.shape.len() == 2 {
                proj_in_dim = Some(t.shape[0] as usize);
                cfg.latent_channels = t.shape[1] as usize;
            } else if t.key == "decoder.proj_out.weight" && t.shape.len() == 2 {
                proj_out_dims = Some((t.shape[0] as usize, t.shape[1] as usize));
            } else if t.key == "decoder.register_tokens" {
                if t.shape.len() == 3 {
                    cfg.num_register_tokens = t.shape[1] as usize;
                } else if t.shape.len() == 2 {
                    cfg.num_register_tokens = t.shape[0] as usize;
                }
            } else if let Some(rest) = t.key.strip_prefix("decoder.transformer_blocks.")
                && let Some((idx_str, suffix)) = rest.split_once('.')
                && let Ok(idx) = idx_str.parse::<usize>()
            {
                max_block_idx = Some(max_block_idx.map_or(idx, |m| m.max(idx)));
                if idx == 0 && suffix == "ff.net.2.weight" && t.shape.len() == 2 {
                    ff_down_dims = Some((t.shape[0] as usize, t.shape[1] as usize));
                }
            }
        }

        if let Some(max_idx) = max_block_idx {
            cfg.num_layers = max_idx + 1;
        }
        if let Some(dim) = proj_in_dim {
            if cfg.attention_head_dim == 0 || !dim.is_multiple_of(cfg.attention_head_dim) {
                return Err(MinimaxH3Error::Config(format!(
                    "H3ViTDecoderConfig: decoder.proj_in.weight dim ({dim}) is not divisible by attention_head_dim ({})",
                    cfg.attention_head_dim
                )));
            }
            cfg.num_attention_heads = dim / cfg.attention_head_dim;
        }
        if let Some((dim, ffn_dim)) = ff_down_dims
            && dim > 0
            && ffn_dim.is_multiple_of(dim)
        {
            cfg.ffn_mult = ffn_dim / dim;
        }

        cfg.validate()?;

        if let Some((out_dim, in_dim)) = proj_out_dims {
            let expected_out = cfg.proj_out_dim();
            let expected_in = cfg.dim();
            if in_dim != expected_in {
                return Err(MinimaxH3Error::Config(format!(
                    "H3ViTDecoderConfig ({:?}): component `{}` decoder.proj_out.weight shape [{out_dim}, {in_dim}] has input dim {in_dim} != expected hidden dim {expected_in}",
                    cfg.mode, comp.name,
                )));
            }
            if out_dim != expected_out {
                let per_frame_dim = cfg.out_channels * cfg.patch_size_s * cfg.patch_size_s;
                let inferred_pt = (per_frame_dim > 0 && out_dim.is_multiple_of(per_frame_dim))
                    .then_some(out_dim / per_frame_dim);
                let hint = if cfg.mode == H3DecoderMode::Image2d && inferred_pt == Some(TEMPORAL_RATIO)
                {
                    format!(
                        "; looks like a 3D `video_vae` checkpoint (patch_size_t = {TEMPORAL_RATIO}) was passed to H3DecoderMode::Image2d (expected 2D `vae_decoder`/`vae` with patch_size_t = 1)"
                    )
                } else {
                    String::new()
                };
                return Err(MinimaxH3Error::Config(format!(
                    "H3ViTDecoderConfig ({:?}): component `{}` decoder.proj_out.weight shape [{out_dim}, {in_dim}] has out_dim {out_dim} != expected {expected_out} (out_channels={} * patch_size_t={} * patch_size_s={}²){hint}",
                    cfg.mode,
                    comp.name,
                    cfg.out_channels,
                    cfg.patch_size_t,
                    cfg.patch_size_s,
                )));
            }
        }

        Ok(cfg)
    }

    /// Canonical `p-h3-image` 1-frame 3D ViT decoder
    /// (36L, dim 2048, 32×64, 3D RoPE fixed `t = -6/7`, `Conv3d post_quant_conv`, `patch_size_t=1`).
    pub fn ph3_image_3d() -> Self {
        Self {
            mode: H3DecoderMode::PH3Image3d,
            latent_channels: DEFAULT_LATENT_CHANNELS,
            out_channels: 3,
            num_layers: 36,
            num_attention_heads: 32,
            attention_head_dim: 64,
            ffn_mult: 4,
            num_register_tokens: 4,
            rope_theta: 100.0,
            rope_dim_ratio: 0.75,
            norm_eps: 1e-5,
            patch_size_t: 1,
            patch_size_s: SPATIAL_RATIO,
            clip_length: 1,
            token_drop: 0,
            tile_size: TILE_SIZE,
            min_overlap: MIN_OVERLAP,
            tile_batch_size: 4,
            latents_mean: H3_VIDEO_LATENTS_MEAN.to_vec(),
            latents_std: H3_VIDEO_LATENTS_STD.to_vec(),
        }
    }

    /// Transformer hidden dimension (`num_attention_heads * attention_head_dim`).
    #[inline]
    pub fn dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    /// SwiGLU inner width (`dim * ffn_mult`).
    #[inline]
    pub fn ffn_dim(&self) -> usize {
        self.dim() * self.ffn_mult
    }

    /// Rotated channel count per attention head (`round(attention_head_dim * rope_dim_ratio)`).
    #[inline]
    pub fn rotary_dim(&self) -> usize {
        (f64::from(self.attention_head_dim as u32) * f64::from(self.rope_dim_ratio)).round() as usize
    }

    /// Total unrotated suffix tokens appended per sequence (`num_register_tokens + 1` for zero `cls_token`).
    #[inline]
    pub fn num_suffix_tokens(&self) -> usize {
        self.num_register_tokens + 1
    }

    /// Output projection width (`out_channels * patch_size_t * patch_size_s * patch_size_s`).
    #[inline]
    pub fn proj_out_dim(&self) -> usize {
        self.out_channels * self.patch_size_t * self.patch_size_s * self.patch_size_s
    }

    /// Latent frames processed per temporal decode window (`tokens_chunk_size + token_overlap`,
    /// which is `7` for canonical `Video3d` and `1` for image modes).
    #[inline]
    pub const fn temporal_window_latents(&self) -> usize {
        if self.patch_size_t == 0 {
            return 1;
        }
        let chunk = self.clip_length.div_ceil(self.patch_size_t);
        if chunk == 0 {
            return 1;
        }
        let overlap = (chunk - (self.token_drop % chunk)) % chunk;
        chunk + overlap
    }

    /// Validate structural invariants before loading weights or running inference.
    pub fn validate(&self) -> Result<()> {
        if self.latent_channels == 0
            || self.out_channels == 0
            || self.num_layers == 0
            || self.num_attention_heads == 0
            || self.attention_head_dim == 0
            || self.ffn_mult == 0
            || self.patch_size_t == 0
            || self.patch_size_s == 0
            || self.tile_size == 0
            || self.tile_batch_size == 0
        {
            return Err(MinimaxH3Error::Config(
                "H3ViTDecoderConfig dimensions, layers, patch sizes, and tile_batch_size must be positive"
                    .into(),
            ));
        }
        if self.mode == H3DecoderMode::Image2d && self.patch_size_t != 1 {
            return Err(MinimaxH3Error::Config(format!(
                "Image2d mode requires patch_size_t == 1 (got {})",
                self.patch_size_t
            )));
        }
        let num_axes = self.mode.num_axes();
        let rotary_dim = self.rotary_dim();
        if rotary_dim == 0
            || rotary_dim > self.attention_head_dim
            || !rotary_dim.is_multiple_of(2 * num_axes)
        {
            return Err(MinimaxH3Error::Config(format!(
                "H3ViTDecoderConfig rotary_dim ({rotary_dim}) must be in (0, {}] and divisible by 2 * num_axes ({})",
                self.attention_head_dim,
                2 * num_axes
            )));
        }
        if self.latents_mean.len() != self.latent_channels
            || self.latents_std.len() != self.latent_channels
        {
            return Err(MinimaxH3Error::Config(format!(
                "H3ViTDecoderConfig latents_mean/std lengths ({}, {}) must match latent_channels ({})",
                self.latents_mean.len(),
                self.latents_std.len(),
                self.latent_channels
            )));
        }
        Ok(())
    }

    pub fn latent_stats(&self) -> Result<LatentStats> {
        LatentStats::new(self.latents_mean.clone(), self.latents_std.clone())
    }
}

/// Either `Conv3d` (`Video3d`, `PH3Image3d`) or `Conv2d` (`Image2d`) `1×1` post-quantization conv.
#[derive(Debug, Clone)]
pub enum PostQuantConv {
    Conv3d(Conv3d),
    Conv2d(Conv2d),
}

impl PostQuantConv {
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Conv3d(c) => Ok(c.forward(ctx, x)?),
            Self::Conv2d(c) => Ok(c.forward(ctx, x)?),
        }
    }
}

/// Pinned non-block parameters of [`H3ViTDecoder`]: `post_quant_conv`, `proj_in`,
/// `register_tokens`, `norm_out`, and `proj_out`.
#[derive(Debug, Clone)]
pub struct H3ViTDecoderPinned {
    pub post_quant_conv: PostQuantConv,
    pub proj_in: Linear,
    pub register_tokens: AdalnTable,
    pub norm_out: LayerNorm,
    pub proj_out: Linear,
}

/// One `MiniMaxH3VideoTransformerBlock` (16 tensors):
/// BF16 affine `norm1` (FP32 internal RMS accumulation via `rms_norm_fp32_preserve_dtype` zero-cast
/// CUDA kernel) -> Q/K/V/O attention with bias, affine-less QK-RMSNorm, partial SplitHalf RoPE with
/// unrotated suffix -> FP32 `scale1` -> residual -> BF16 affine `norm2` -> value-first SwiGLU with
/// bias -> FP32 `scale2` -> residual.
#[derive(Debug, Clone)]
pub struct H3ViTDecoderBlock {
    pub norm1: RMSNorm,
    pub to_q: Linear,
    pub to_k: Linear,
    pub to_v: Linear,
    pub to_out: Linear,
    pub norm_q: RMSNorm,
    pub norm_k: RMSNorm,
    pub attn: Attention,
    pub scale1: LayerScale,
    pub norm2: RMSNorm,
    pub ff_proj: Linear,
    pub ff_down: Linear,
    pub scale2: LayerScale,
}

impl H3ViTDecoderBlock {
    fn load(loader: &WeightLoader, cfg: &H3ViTDecoderConfig) -> strassen::Result<Self> {
        let dim = cfg.dim();
        let heads = cfg.num_attention_heads;
        let head_dim = cfg.attention_head_dim;
        let ffn_dim = cfg.ffn_dim();
        let eps = cfg.norm_eps;

        // Load `norm1` and `norm2` in the decoder execution dtype (BF16) so
        // `rms_norm_fp32_preserve_dtype` hits the zero-cast CUDA `strassen_rms_norm_bf16` kernel
        // (which accumulates sum-of-squares, `rsqrtf`, and `* weight` in FP32 directly), avoiding
        // 4 Bf16<->F32 casts per block across all 36 decoder blocks.
        let norm1 = loader.rms_norm("norm1", dim, eps)?;
        // Enforce the h3a-096 consumer INT8 VAE gate at load time too: `Image2d`, `PH3Image3d`,
        // and datacenter arches (`Sm90`/`Sm100`/`Sm103`) ALWAYS load 16-bit lossless weights even
        // if a caller supplies a permissive `WeightLoader`.
        let allow_int8_blocks = cfg.mode == H3DecoderMode::Video3d
            && is_consumer_int8_vae_arch(loader.target_arch());
        let load_linear = |l: &WeightLoader, name: &str, in_f: usize, out_f: usize| {
            if allow_int8_blocks {
                l.linear_bias(name, in_f, out_f)
            } else {
                l.linear_bias_no_quant(name, in_f, out_f)
            }
        };
        let attn_l = loader.pp("attn");
        let to_q = load_linear(&attn_l, "to_q", dim, dim)?;
        let to_k = load_linear(&attn_l, "to_k", dim, dim)?;
        let to_v = load_linear(&attn_l, "to_v", dim, dim)?;
        let to_out = load_linear(&attn_l.pp("to_out"), "0", dim, dim)?;
        let scale1 = loader.layer_scale_dtype("scale1", dim, DType::F32)?;

        let norm2 = loader.rms_norm("norm2", dim, eps)?;
        let ff_l = loader.pp("ff.net");
        let ff_proj = load_linear(&ff_l.pp("0"), "proj", dim, 2 * ffn_dim)?;
        let ff_down = load_linear(&ff_l, "2", ffn_dim, dim)?;
        let scale2 = loader.layer_scale_dtype("scale2", dim, DType::F32)?;

        Ok(Self {
            norm1,
            to_q,
            to_k,
            to_v,
            to_out,
            norm_q: RMSNorm::no_affine(head_dim, eps),
            norm_k: RMSNorm::no_affine(head_dim, eps),
            attn: Attention::new(heads, head_dim),
            scale1,
            norm2,
            ff_proj,
            ff_down,
            scale2,
        })
    }

    /// Execute one transformer block over `[tile_batch, seq_len, dim]` activations, returning a
    /// newly populated tensor.
    pub fn forward(
        &self,
        ctx: &StepCtx,
        hidden: &Tensor,
        rope: &RopeTable,
        num_suffix_tokens: usize,
        layer_idx: usize,
    ) -> Result<Tensor> {
        let mut h = ctx.alloc(hidden.shape(), hidden.dtype())?;
        copy_into(ctx, hidden, &mut h)?;
        self.forward_in_place(ctx, &mut h, rope, num_suffix_tokens, layer_idx)?;
        Ok(h)
    }

    /// Execute one transformer block in-place over contiguous `[tile_batch, seq_len, dim]`
    /// activations (avoiding redundant self-aliasing `copy_into` D2D copies across all 36 blocks
    /// × temporal windows).
    pub fn forward_in_place(
        &self,
        ctx: &StepCtx,
        h: &mut Tensor,
        rope: &RopeTable,
        num_suffix_tokens: usize,
        layer_idx: usize,
    ) -> Result<()> {
        let act_dtype = h.dtype();
        let (batch, seq_len, dim) = (h.dim(0)?, h.dim(1)?, h.dim(2)?);
        let heads = self.attn.heads;
        let head_dim = self.attn.head_dim;

        // 1. Pre-norm attention with BF16 affine RMSNorm (FP32 internal RMS accumulation) +
        //    shared `QuantActCache` QKV projections (`n1` + cached INT8 activation reclaimed
        //    immediately after `to_q`/`to_k`/`to_v` finish, saving ~300 MiB peak scratch at 28
        //    tiles and guaranteeing 1 `rotate_quantize` + 2 cache hits per block) + affine-less
        //    QK-RMSNorm + partial RoPE.
        let attn_out = ctx.scoped_out([batch, seq_len, dim], act_dtype, |s, out| {
            let (mut q_lin, mut k_lin, mut v_lin) = (
                s.alloc([batch, seq_len, dim], act_dtype)?,
                s.alloc([batch, seq_len, dim], act_dtype)?,
                s.alloc([batch, seq_len, dim], act_dtype)?,
            );
            s.scope(|qkv_s| {
                let n1 = rms_norm_fp32_preserve_dtype(qkv_s, &self.norm1, h, act_dtype)?;
                self.to_q.forward_into(qkv_s, &n1, &mut q_lin)?;
                self.to_k.forward_into(qkv_s, &n1, &mut k_lin)?;
                self.to_v.forward_into(qkv_s, &n1, &mut v_lin)
            })?;

            let q_4d = q_lin.view([batch, seq_len, heads, head_dim])?;
            let k_4d = k_lin.view([batch, seq_len, heads, head_dim])?;
            let v_4d = v_lin.view([batch, seq_len, heads, head_dim])?;

            let mut q = rms_norm_fp32_preserve_dtype(s, &self.norm_q, &q_4d, act_dtype)?;
            let mut k = rms_norm_fp32_preserve_dtype(s, &self.norm_k, &k_4d, act_dtype)?;

            rope.apply_qk_with_suffix_in_place(s, &mut q, Some(&mut k), num_suffix_tokens)?;

            let spec = AttnSpec::new()
                .with_layer(layer_idx)
                .with_ulysses(UlyssesMode::Disabled);
            let sdpa = self.attn.forward(s, &q, &k, &v_4d, spec)?;
            let flat = sdpa.contiguous(s)?.view([batch, seq_len, dim])?;
            self.to_out.forward_into(s, &flat, out)
        })?;
        self.scale1.apply_residual_in_place(ctx, h, &attn_out)?;

        // 2. Pre-norm value-first SwiGLU FFN (fused `SwiGlu { gate_first: false }` prologue on
        //    quantized lanes, zero-overhead fallback on BF16/CPU) + FP32 LayerScale residual.
        let ff_out = ctx.scoped_out([batch, seq_len, dim], act_dtype, |s, out| {
            let n2 = rms_norm_fp32_preserve_dtype(s, &self.norm2, h, act_dtype)?;
            let proj = self.ff_proj.forward(s, &n2)?;
            // Diffusers `FeedForward(..., activation_fn="swiglu")` is value-first (`gate_first = false`).
            self.ff_down
                .forward_with_swiglu_prologue_into(s, &proj, false, out)
        })?;
        self.scale2.apply_residual_in_place(ctx, h, &ff_out)?;

        Ok(())
    }
}

/// One emitted chunk of interleaved `RGB8` frames (`[num_frames, height, width, 3]`) produced
/// by [`H3ViTDecoder::decode_video_streaming_rgb8`] or [`H3ViTDecoder::decode_image_rgb8`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgb8FrameChunk {
    pub num_frames: usize,
    pub height: usize,
    pub width: usize,
    /// Interleaved RGB8 bytes (`len == num_frames * height * width * 3`).
    pub data: Vec<u8>,
}

/// Centralized VRAM-aware tile batch selector shared by [`estimate_h3_video_decode_working_set_bytes`]
/// and [`H3ViTDecoder::decode_tiles_batch`].
///
/// Reserves 2 GiB headroom and uses at most 1/3 of remaining free VRAM for active block scratch
/// (capped at 32 tiles/launch), collapsing all 28 spatial tiles of 1344×768 `Video3d` into a
/// single batched launch on 12–32 GiB GPUs (cutting 3,024 -> 756 VAE SDPA launches and 4× fewer
/// HBM weight reads across all 36 blocks × 21 windows while staying conservative on 6–8 GiB GPUs).
fn resolve_h3_vae_tile_batch_size(
    cfg: &H3ViTDecoderConfig,
    seq_len: usize,
    tiles: usize,
    free_vram_bytes: u64,
) -> usize {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let min_batch = cfg.tile_batch_size.max(1);
    let raw_batch = if free_vram_bytes >= 3 * GIB {
        let dim = cfg.dim() as u64;
        let ffn_dim = cfg.ffn_dim() as u64;
        let per_tile_bytes = (seq_len.max(1) as u64)
            .saturating_mul(dim.saturating_mul(4).saturating_add(ffn_dim.saturating_mul(3)))
            .saturating_mul(2)
            .max(1);
        let scratch_budget = free_vram_bytes.saturating_sub(1536 * MIB) / 2;
        let vram_fit = (scratch_budget / per_tile_bytes) as usize;
        vram_fit.clamp(min_batch, 32)
    } else {
        min_batch
    };
    raw_batch.max(1).min(tiles.max(1))
}

/// Slab-aware wrapper around [`resolve_h3_vae_tile_batch_size`] used when [`H3ViTDecoder`]
/// borrows an already-mapped multi-GiB `StepCtx` scratch slab (e.g. `MinimaxH3Pipeline`'s warm
/// DiT `cached_ctx`):
/// - Counts idle `scratch_avail_bytes` already mapped in `ctx.scratch()` as available headroom.
/// - When `preserve_slab_capacity` is `true` and `scratch_avail_bytes >= 1 GiB`, caps the tile
///   batch so block scratch fits inside the existing slab (reserving `1 GiB` for post-block
///   `unpatchify`/`stitch_tiles`) without growing the slab — keeping DiT's
///   `warm_ref2va_graph.captured_scratch_capacity` valid for 100% warm graph replay on Run #2+.
fn resolve_h3_vae_tile_batch_size_with_slab(
    cfg: &H3ViTDecoderConfig,
    seq_len: usize,
    tiles: usize,
    free_vram_bytes: u64,
    scratch_avail_bytes: u64,
    preserve_slab_capacity: bool,
) -> usize {
    const MIB: u64 = 1024 * 1024;
    let effective_free = free_vram_bytes.saturating_add(scratch_avail_bytes);
    let base = resolve_h3_vae_tile_batch_size(cfg, seq_len, tiles, effective_free);
    if !preserve_slab_capacity || scratch_avail_bytes < 1024 * MIB {
        return base;
    }
    let dim = cfg.dim() as u64;
    let ffn_dim = cfg.ffn_dim() as u64;
    let per_tile_bytes = (seq_len.max(1) as u64)
        .saturating_mul(dim.saturating_mul(4).saturating_add(ffn_dim.saturating_mul(3)))
        .saturating_mul(2)
        .max(1);
    let slab_budget = scratch_avail_bytes.saturating_sub(1024 * MIB);
    let slab_fit = (slab_budget / per_tile_bytes) as usize;
    let min_batch = cfg.tile_batch_size.max(1);
    base.min(slab_fit.clamp(min_batch, 32))
        .max(1)
        .min(tiles.max(1))
}

/// Estimate the peak GPU working set (bytes) required by [`H3ViTDecoder`] to decode one video of
/// pixel dimensions `(pix_h, pix_w)` under `plan` with `free_vram_bytes` available for tile
/// batching (`0` = conservative 4-tile batch).
///
/// Accounts for persistent `[tiles, seq_len, dim]` tokens, active block scratch (`4*dim + 3*ffn_dim`
/// BF16 across `eff_tile_batch`), temporal `clip_length`-frame output/crossfade buffers, 2x peak
/// allocator headroom, and a `512 MiB` cuDNN/FA3/CUDA-graph cushion.
pub fn estimate_h3_video_decode_working_set_bytes(
    cfg: &H3ViTDecoderConfig,
    pix_h: usize,
    pix_w: usize,
    plan: H3SpatialDecodePlan,
    free_vram_bytes: u64,
) -> u64 {
    const MIB: u64 = 1024 * 1024;

    let ratio = cfg.patch_size_s.max(1);
    let safe_h = pix_h.max(ratio);
    let safe_w = pix_w.max(ratio);
    let (num_tiles, max_tile_h_px, max_tile_w_px) = match plan {
        H3SpatialDecodePlan::Untiled => (1usize, safe_h, safe_w),
        H3SpatialDecodePlan::Tiled {
            tile_size,
            min_overlap,
        } => match TileGridPlan::build(safe_h, safe_w, tile_size, min_overlap, ratio) {
            Ok(grid) => (
                grid.num_tiles().max(1),
                grid.y.lengths.iter().copied().max().unwrap_or(safe_h),
                grid.x.lengths.iter().copied().max().unwrap_or(safe_w),
            ),
            Err(_) => (1usize, safe_h, safe_w),
        },
    };
    let tile_lat_h = max_tile_h_px.div_ceil(ratio).max(1) as u64;
    let tile_lat_w = max_tile_w_px.div_ceil(ratio).max(1) as u64;
    let tile_frames = cfg.temporal_window_latents().max(1) as u64;
    let seq_len = tile_frames
        .saturating_mul(tile_lat_h)
        .saturating_mul(tile_lat_w)
        .saturating_add(cfg.num_suffix_tokens() as u64);

    let dim = cfg.dim() as u64;
    let ffn_dim = cfg.ffn_dim() as u64;
    let eff_batch =
        resolve_h3_vae_tile_batch_size(cfg, seq_len as usize, num_tiles, free_vram_bytes) as u64;

    let hidden_buf_bytes = (num_tiles as u64)
        .saturating_mul(seq_len)
        .saturating_mul(dim)
        .saturating_mul(2);
    let block_scratch_bytes = eff_batch
        .saturating_mul(seq_len)
        .saturating_mul(dim.saturating_mul(4).saturating_add(ffn_dim.saturating_mul(3)))
        .saturating_mul(2);
    let clip_frames = cfg.clip_length.max(cfg.patch_size_t).max(1) as u64;
    let clip_buf_bytes = clip_frames
        .saturating_mul(safe_h as u64)
        .saturating_mul(safe_w as u64)
        .saturating_mul(cfg.out_channels.max(3) as u64)
        .saturating_mul(6);

    hidden_buf_bytes
        .saturating_add(block_scratch_bytes)
        .saturating_add(clip_buf_bytes)
        .saturating_mul(2)
        .saturating_add(512 * MIB)
}

/// Select the canonical spatial decode plan for `(pix_h, pix_w)` on [`H3ViTDecoder`].
///
/// All three [`H3DecoderMode`] variants ([`H3DecoderMode::Video3d`], [`H3DecoderMode::Image2d`],
/// and [`H3DecoderMode::PH3Image3d`]) are ViT VAE decoders trained strictly on canonical
/// `cfg.tile_size × cfg.tile_size` (`256 × 256`, `64` px min overlap) spatial tiles. Untiled or
/// larger-tile (`512 × 512`) decoding on any frame exceeding `cfg.tile_size` triggers severe
/// uniform `16 × 16` pixel checkerboard grid artifacts across the decoded frame.
///
/// - Returns [`H3SpatialDecodePlan::Untiled`] ONLY when `pix_h <= cfg.tile_size && pix_w <= cfg.tile_size`.
/// - Returns canonical `H3SpatialDecodePlan::Tiled { tile_size: cfg.tile_size, min_overlap: cfg.min_overlap }`
///   for every larger frame regardless of `free_vram_bytes` or decoder mode.
pub fn select_h3_video_decode_tiling(
    cfg: &H3ViTDecoderConfig,
    pix_h: usize,
    pix_w: usize,
    _free_vram_bytes: u64,
) -> H3SpatialDecodePlan {
    if pix_h <= cfg.tile_size && pix_w <= cfg.tile_size {
        return H3SpatialDecodePlan::Untiled;
    }
    H3SpatialDecodePlan::Tiled {
        tile_size: cfg.tile_size,
        min_overlap: cfg.min_overlap,
    }
}

/// Per-window timing accumulator populated during [`H3ViTDecoder`] streaming decode (`ev-025`).
#[derive(Debug, Default, Clone, Copy)]
struct H3TileDecodeTimings {
    t_load_ms: f64,
    t_blocks_ms: f64,
    t_graph_ms: f64,
    t_unpatch_ms: f64,
    t_stitch_ms: f64,
    graph_mode: &'static str,
}

/// D2H + mux push timing filled by the streaming RGB8 chunk consumer.
#[derive(Debug, Default, Clone, Copy)]
struct H3ChunkIoTimings {
    t_d2h_ms: f64,
    t_mux_push_ms: f64,
}

/// Fixed-VA persistent buffers and captured [`StepGraph`] cached across equal-geometry temporal
/// windows AND across consecutive warm decode requests inside [`H3ViTDecoder`].
///
/// Field declaration order is safety-critical: `graph` MUST drop before `hidden_buf`,
/// `suffix_tiled`, and `rope` so `cuGraphExecDestroy` always runs before freeing baked device VAs.
#[derive(Debug)]
struct H3VaeDecoderGraphState {
    graph: StepGraph,
    engine: Weak<Engine>,
    arena_id: u64,
    cursor_start: usize,
    tiles: usize,
    frames: usize,
    height: usize,
    width: usize,
    tile_batch_size: usize,
    act_dtype: DType,
    quant_policy: QuantPolicy,
    attn_policy: AttentionPolicy,
    mode: H3DecoderMode,
    geometry_hash: u64,
    hidden_buf: Tensor,
    /// Pre-tiled `[tiles, num_suffix * dim]` register + zero-CLS suffix cached across equal-geometry
    /// temporal windows (eliminates per-window host zero-alloc, H2D upload, 28-way `cat`, and
    /// 206 MiB `full_hidden` temporary allocation).
    suffix_tiled: Tensor,
    /// Single fixed-VA persistent temporal overlap buffer reused across streaming windows via
    /// `copy_into` (eliminating per-window `persist_tensor` `cuMemAlloc`/`cuMemFree` spikes).
    /// Cleared on streaming exit while preserving `graph`, `hidden_buf`, `suffix_tiled`, and `rope`.
    overlap_buf: Option<Tensor>,
    overlap_alloc_count: usize,
    rope: RopeTable,
}

impl Drop for H3VaeDecoderGraphState {
    fn drop(&mut self) {
        if let Some(eng) = self.engine.upgrade()
            && eng.is_cuda()
        {
            let _ = eng.sync_compute();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn h3_vae_decoder_geometry_hash(
    arena_id: u64,
    cursor_start: usize,
    tiles: usize,
    frames: usize,
    height: usize,
    width: usize,
    tile_batch_size: usize,
    seq_len: usize,
    mode: H3DecoderMode,
    act_dtype: DType,
    quant_policy: &QuantPolicy,
    attn_policy: &AttentionPolicy,
) -> u64 {
    let mode_tag = match mode {
        H3DecoderMode::Video3d => 1usize,
        H3DecoderMode::Image2d => 2,
        H3DecoderMode::PH3Image3d => 3,
    };
    let dtype_tag = match act_dtype {
        DType::Bf16 => 1usize,
        DType::F32 => 2,
        DType::Fp16 => 3,
        _ => 9,
    };
    let quant_tag = match quant_policy.preference {
        QuantPreference::Auto => 1usize,
        QuantPreference::ForceBf16 => 2,
        QuantPreference::ForceFp16 => 3,
        QuantPreference::ForceInt8 => 4,
        _ => 99,
    };
    geometry_hash(&[
        arena_id as usize,
        cursor_start,
        tiles,
        frames,
        height,
        width,
        tile_batch_size,
        seq_len,
        mode_tag,
        dtype_tag,
        quant_tag,
        quant_policy.layer_overrides.len(),
        attn_policy.profile as usize,
        attn_policy.backend as usize,
    ])
}

/// RAII cleanup releasing ONLY the transient per-video temporal `overlap_buf` (and recording
/// `last_overlap_alloc_count`) when a streaming decode returns (`Ok` or `Err`), while persisting
/// the 36 captured [`StepGraph`]s and their fixed-VA `hidden_buf`/`suffix_tiled`/`rope` across
/// warm decode requests (call [`H3ViTDecoder::clear_graph_state`] explicitly on OOM retry,
/// `release_scratch()`, or low-VRAM teardown).
struct DecoderStreamingOverlapCleanup<'a> {
    decoder: &'a mut H3ViTDecoder,
}

impl Drop for DecoderStreamingOverlapCleanup<'_> {
    fn drop(&mut self) {
        self.decoder.clear_transient_overlap();
    }
}

/// Parameterized 4-for-1 MiniMax-H3 ViT Decoder (`post_quant_conv` + `decoder.*`).
///
/// Field declaration order is safety-critical: `graph_state` drops BEFORE `pinned` and `blocks`
/// so captured `CUgraphExec` handles always destroy before their weight regions release.
#[derive(Debug)]
pub struct H3ViTDecoder {
    graph_state: Option<H3VaeDecoderGraphState>,
    pub config: H3ViTDecoderConfig,
    pub pinned: PinnedModule<H3ViTDecoderPinned>,
    pub blocks: StreamedBlocks<H3ViTDecoderBlock>,
    preserve_slab_capacity: bool,
    window_tile_timings: H3TileDecodeTimings,
    last_overlap_alloc_count: usize,
}

impl H3ViTDecoder {
    /// Execution weight dtype of this decoder (`proj_in` / `post_quant_conv`, typically `DType::Bf16`).
    #[inline]
    pub fn weight_dtype(&self) -> DType {
        self.pinned.proj_in.weight.dtype
    }

    /// Whether the loaded transformer block weights reside in `QuantLane::Int8ConvRot` (`DType::I8`).
    #[inline]
    pub fn has_int8_block_weights(&self) -> bool {
        self.blocks.get(0).is_some_and(|b| {
            b.to_q.weight.lane == QuantLane::Int8ConvRot || b.to_q.weight.dtype == DType::I8
        })
    }

    /// Release any cached `StepGraph` and fixed-VA `hidden_buf`/`rope` state cleanly (syncing CUDA
    /// compute first if active).
    pub fn clear_graph_state(&mut self) {
        if let Some(st) = self.graph_state.take() {
            self.last_overlap_alloc_count = st.overlap_alloc_count;
            drop(st);
        }
    }

    /// Release ONLY transient per-video temporal `overlap_buf` while preserving captured
    /// `StepGraph`s and fixed-VA buffers (`hidden_buf`, `suffix_tiled`, `rope`) for warm reuse.
    fn clear_transient_overlap(&mut self) {
        if let Some(ref mut st) = self.graph_state {
            self.last_overlap_alloc_count = st.overlap_alloc_count;
            if st.overlap_buf.is_some() {
                if let Some(eng) = st.engine.upgrade()
                    && eng.is_cuda()
                {
                    let _ = eng.sync_compute();
                }
                st.overlap_buf = None;
            }
        }
    }

    fn reset_streaming_overlap_counters(&mut self) {
        self.last_overlap_alloc_count = 0;
        if let Some(ref mut st) = self.graph_state {
            st.overlap_buf = None;
            st.overlap_alloc_count = 0;
        }
    }

    fn overlap_buf_ref(&self) -> Option<&Tensor> {
        self.graph_state.as_ref().and_then(|st| st.overlap_buf.as_ref())
    }

    fn take_overlap_buf(&mut self) -> Option<Tensor> {
        self.graph_state.as_mut().and_then(|st| st.overlap_buf.take())
    }

    fn store_overlap_buf(&mut self, ctx: &StepCtx, src: &Tensor) -> Result<()> {
        let src_c = src.contiguous(ctx)?;
        let st = self.graph_state.as_mut().ok_or_else(|| {
            MinimaxH3Error::Runtime("H3ViTDecoder missing graph_state while storing overlap".into())
        })?;
        if let Some(ref mut buf) = st.overlap_buf
            && buf.shape() == src_c.shape()
            && buf.dtype() == src_c.dtype()
            && buf.is_contiguous()
        {
            return Ok(copy_into(ctx, &src_c, buf)?);
        }
        st.overlap_buf = Some(persist_tensor(ctx, &src_c)?);
        st.overlap_alloc_count = st.overlap_alloc_count.saturating_add(1);
        Ok(())
    }

    /// Snapshot of cached `StepGraph` statistics, if graph state is currently active.
    #[inline]
    pub fn cached_graph_stats(&self) -> Option<GraphStats> {
        self.graph_state.as_ref().map(|st| st.graph.stats())
    }

    /// Active cached `StepGraph` geometry hash, if any.
    #[inline]
    pub fn cached_graph_geometry_hash(&self) -> Option<u64> {
        self.graph_state.as_ref().map(|st| st.geometry_hash)
    }

    /// Declare and load all `post_quant_conv` + `decoder.*` weights on `loader`.
    ///
    /// Tensor keys match `crates/tensorfs-tools/families/minimax-h3.json` 100% bijectively.
    pub fn load(config: H3ViTDecoderConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let pinned = loader.pinned_group("vae_decoder_pinned", |g| {
            let post_quant_conv = if config.mode.uses_conv3d_post_quant() {
                PostQuantConv::Conv3d(g.conv3d(
                    "post_quant_conv",
                    Conv3dConfig::symmetric(
                        config.latent_channels,
                        config.latent_channels,
                        (1, 1, 1),
                        (0, 0, 0),
                    ),
                )?)
            } else {
                PostQuantConv::Conv2d(g.conv2d(
                    "post_quant_conv",
                    Conv2dConfig::new(config.latent_channels, config.latent_channels, (1, 1)),
                )?)
            };

            let dec = g.pp("decoder");
            let dim = config.dim();
            let proj_in = dec.linear_bias_no_quant("proj_in", config.latent_channels, dim)?;
            let register_tokens =
                dec.adaln_table("register_tokens", 1, config.num_register_tokens, dim)?;
            let norm_out = dec.layer_norm("norm_out", dim, config.norm_eps, true)?;
            let proj_out = dec.linear_bias_no_quant("proj_out", dim, config.proj_out_dim())?;

            Ok(H3ViTDecoderPinned {
                post_quant_conv,
                proj_in,
                register_tokens,
                norm_out,
                proj_out,
            })
        })?;

        let blocks = loader.streamed_blocks(
            config.num_layers,
            |i| format!("vae_decoder_block_{i}"),
            |i, l| {
                let blk_l = l.pp(format!("decoder.transformer_blocks.{i}"));
                H3ViTDecoderBlock::load(&blk_l, &config)
            },
        )?;

        Ok(Self {
            config,
            pinned,
            blocks,
            graph_state: None,
            preserve_slab_capacity: false,
            window_tile_timings: H3TileDecodeTimings::default(),
            last_overlap_alloc_count: 0,
        })
    }

    /// Build the exact 2D or 3D partial `SplitHalf` [`RopeTable`] for patch tokens of grid
    /// `(frames, height, width)` (excluding the trailing `num_suffix_tokens`, which remain
    /// unrotated via `RopeTable::apply_qk_with_suffix_in_place`).
    ///
    /// Matches Diffusers `MiniMaxH3VideoRotaryPosEmbed`, `minimax-h3-image` `_Rope2d`, and
    /// `p-h3-image` `FRAME_POSITION` bit-for-bit:
    /// `angles = 2 * pi * coord * (1 / theta^(2 * num_axes * k / rotary_dim))`.
    pub fn build_rope_table(
        &self,
        ctx: &StepCtx,
        frames: usize,
        height: usize,
        width: usize,
    ) -> Result<RopeTable> {
        let num_axes = self.config.mode.num_axes();
        let rotary_dim = self.config.rotary_dim();
        let freqs_per_axis = rotary_dim / (2 * num_axes);
        let half = rotary_dim / 2;
        let theta = self.config.rope_theta;

        let inv_freq: Vec<f64> = (0..freqs_per_axis)
            .map(|k| {
                let exp = ((2 * num_axes * k) as f64) / (rotary_dim as f64);
                1.0 / theta.powf(exp)
            })
            .collect();

        let h_coords: Vec<f64> = (0..height)
            .map(|i| 2.0 * ((i as f64 + 0.5) / (height as f64)) - 1.0)
            .collect();
        let w_coords: Vec<f64> = (0..width)
            .map(|i| 2.0 * ((i as f64 + 0.5) / (width as f64)) - 1.0)
            .collect();

        let two_pi = 2.0 * std::f64::consts::PI;

        let (num_patches, cos_vals, sin_vals) = match self.config.mode {
            H3DecoderMode::Image2d => {
                let num_patches = height * width;
                let mut cos_v = Vec::with_capacity(num_patches * half);
                let mut sin_v = Vec::with_capacity(num_patches * half);
                for &hc in &h_coords {
                    for &wc in &w_coords {
                        for &f in &inv_freq {
                            let a = two_pi * hc * f;
                            cos_v.push(a.cos() as f32);
                            sin_v.push(a.sin() as f32);
                        }
                        for &f in &inv_freq {
                            let a = two_pi * wc * f;
                            cos_v.push(a.cos() as f32);
                            sin_v.push(a.sin() as f32);
                        }
                    }
                }
                (num_patches, cos_v, sin_v)
            }
            H3DecoderMode::Video3d | H3DecoderMode::PH3Image3d => {
                let t_coords: Vec<f64> = match self.config.mode {
                    H3DecoderMode::Video3d => (0..frames)
                        .map(|t| 2.0 * ((t as f64 + 0.5) / (frames as f64)) - 1.0)
                        .collect(),
                    H3DecoderMode::PH3Image3d => vec![PH3_IMAGE_FRAME_POSITION; frames],
                    H3DecoderMode::Image2d => unreachable!(),
                };
                let num_patches = frames * height * width;
                let mut cos_v = Vec::with_capacity(num_patches * half);
                let mut sin_v = Vec::with_capacity(num_patches * half);
                for &tc in &t_coords {
                    for &hc in &h_coords {
                        for &wc in &w_coords {
                            for &f in &inv_freq {
                                let a = two_pi * tc * f;
                                cos_v.push(a.cos() as f32);
                                sin_v.push(a.sin() as f32);
                            }
                            for &f in &inv_freq {
                                let a = two_pi * hc * f;
                                cos_v.push(a.cos() as f32);
                                sin_v.push(a.sin() as f32);
                            }
                            for &f in &inv_freq {
                                let a = two_pi * wc * f;
                                cos_v.push(a.cos() as f32);
                                sin_v.push(a.sin() as f32);
                            }
                        }
                    }
                }
                (num_patches, cos_v, sin_v)
            }
        };

        let cos_t = ctx.from_host_f32(&cos_vals, [num_patches, half])?;
        let sin_t = ctx.from_host_f32(&sin_vals, [num_patches, half])?;
        Ok(RopeTable::from_cos_sin(
            cos_t,
            sin_t,
            rotary_dim,
            RopeLayout::SplitHalf,
        )?)
    }

    /// Decode a batch of equal-shaped latent tiles block-by-block, slicing the tile batch in
    /// windows of `config.tile_batch_size` inside each transformer block to bound peak VRAM.
    ///
    /// - For `Video3d` / `PH3Image3d`: input `[tiles, C, T, H, W]` -> output
    ///   `[tiles, out_c, T * patch_size_t, H * patch_size_s, W * patch_size_s]`.
    /// - For `Image2d`: input `[tiles, C, H, W]` -> output
    ///   `[tiles, out_c, H * patch_size_s, W * patch_size_s]`.
    pub fn decode_tiles_batch(&mut self, ctx: &mut StepCtx, batch: &Tensor) -> Result<Tensor> {
        let act_dtype = batch.dtype();
        let (tiles, channels, frames, height, width) = match self.config.mode {
            H3DecoderMode::Image2d => {
                if batch.ndim() != 4 {
                    return Err(MinimaxH3Error::Geometry(format!(
                        "H3ViTDecoder(Image2d) expects 4D [tiles, C, H, W], got {:?}",
                        batch.shape()
                    )));
                }
                (batch.dim(0)?, batch.dim(1)?, 1usize, batch.dim(2)?, batch.dim(3)?)
            }
            H3DecoderMode::Video3d | H3DecoderMode::PH3Image3d => {
                if batch.ndim() != 5 {
                    return Err(MinimaxH3Error::Geometry(format!(
                        "H3ViTDecoder({:?}) expects 5D [tiles, C, T, H, W], got {:?}",
                        self.config.mode,
                        batch.shape()
                    )));
                }
                (
                    batch.dim(0)?,
                    batch.dim(1)?,
                    batch.dim(2)?,
                    batch.dim(3)?,
                    batch.dim(4)?,
                )
            }
        };
        if channels != self.config.latent_channels {
            return Err(MinimaxH3Error::Geometry(format!(
                "H3ViTDecoder input channels {channels} != configured {}",
                self.config.latent_channels
            )));
        }

        let dim = self.config.dim();
        let num_patches = frames * height * width;
        let num_suffix = self.config.num_suffix_tokens();
        let seq_len = num_patches + num_suffix;

        // Determine tile batching and policies before acquiring fixed-VA persistent graph state
        // so any dimension, arena, scratch cursor, or policy shift invalidates cleanly up front.
        let budget = ctx.engine().vram_budget_bytes();
        let free_vram = ctx
            .engine()
            .mem_info()
            .map(|(used, total)| {
                let live_free = total.saturating_sub(used);
                if budget > 0 {
                    live_free.min(budget)
                } else {
                    live_free
                }
            })
            .unwrap_or(budget);
        let scratch_avail = ctx
            .scratch()
            .capacity_bytes()
            .saturating_sub(ctx.scratch().cursor()) as u64;
        let eff_tile_batch_size = resolve_h3_vae_tile_batch_size_with_slab(
            &self.config,
            seq_len,
            tiles,
            free_vram,
            scratch_avail,
            self.preserve_slab_capacity,
        );
        let block_quant_policy = resolve_h3_vae_block_quant_policy(
            self.config.mode,
            seq_len,
            ctx.attn_policy().profile,
            ctx.engine().arch(),
            self.has_int8_block_weights(),
        );
        let cur_attn_policy = ctx.attn_policy().clone();
        let arena_id = ctx.scratch().arena_id();
        let cursor_before = ctx.scratch().cursor();
        let graph_enabled = ctx.engine().is_cuda();
        let geom_hash = h3_vae_decoder_geometry_hash(
            arena_id,
            cursor_before,
            tiles,
            frames,
            height,
            width,
            eff_tile_batch_size,
            seq_len,
            self.config.mode,
            act_dtype,
            &block_quant_policy,
            &cur_attn_policy,
        );

        let t_load_start = Instant::now();
        let existing_matches = self.graph_state.as_ref().is_some_and(|st| {
            st.arena_id == arena_id
                && st.cursor_start == cursor_before
                && st.tiles == tiles
                && st.frames == frames
                && st.height == height
                && st.width == width
                && st.tile_batch_size == eff_tile_batch_size
                && st.act_dtype == act_dtype
                && st.quant_policy == block_quant_policy
                && st.attn_policy == cur_attn_policy
                && st.mode == self.config.mode
                && st.geometry_hash == geom_hash
                && st.graph.is_enabled() == graph_enabled
        });
        let mut state = if existing_matches {
            self.graph_state.take().expect("checked is_some above")
        } else {
            // Carry any live temporal `overlap_buf` across geometry resets so short tail windows
            // can still crossfade with the preceding window without reallocating.
            let (prev_overlap, prev_alloc_count) = match self.graph_state.as_mut() {
                Some(st) => (st.overlap_buf.take(), st.overlap_alloc_count),
                None => (None, 0),
            };
            self.clear_graph_state();
            let hidden_buf = ctx.alloc_persistent([tiles, seq_len, dim], act_dtype)?;
            let suffix_tiled = self.pinned.with_pinned(ctx, |p| {
                let mut dst = ctx.alloc_persistent([tiles, num_suffix * dim], act_dtype)?;
                ctx.scope(|s| {
                    let reg_list = p.register_tokens.lookup(s, 0)?;
                    let mut suffix_parts: Vec<Tensor> = Vec::with_capacity(num_suffix);
                    for r in reg_list {
                        let r_cast = to_dtype(s, &r, act_dtype)?;
                        suffix_parts.push(r_cast.view([1, 1, dim])?);
                    }
                    let cls_zeros = upload_tensor_matching_dtype(
                        s,
                        &vec![0.0f32; dim],
                        &[1, 1, dim],
                        act_dtype,
                    )
                    .map_err(|e| strassen::Error::Config(e.to_string()))?;
                    suffix_parts.push(cls_zeros);
                    let suffix_refs: Vec<&Tensor> = suffix_parts.iter().collect();
                    let suffix_single = cat(s, &suffix_refs, 1)?;
                    let suffix_rep = if tiles == 1 {
                        suffix_single
                    } else {
                        let rep: Vec<&Tensor> = vec![&suffix_single; tiles];
                        cat(s, &rep, 0)?
                    };
                    let suffix_2d = suffix_rep.view([tiles, num_suffix * dim])?;
                    copy_into(s, &suffix_2d, &mut dst)
                })?;
                Ok(dst)
            })?;
            let rope = self.build_rope_table(ctx, frames, height, width)?;
            H3VaeDecoderGraphState {
                engine: Arc::downgrade(ctx.engine()),
                arena_id,
                cursor_start: cursor_before,
                tiles,
                frames,
                height,
                width,
                tile_batch_size: eff_tile_batch_size,
                act_dtype,
                quant_policy: block_quant_policy.clone(),
                attn_policy: cur_attn_policy,
                mode: self.config.mode,
                geometry_hash: geom_hash,
                hidden_buf,
                suffix_tiled,
                overlap_buf: prev_overlap,
                overlap_alloc_count: prev_alloc_count,
                rope,
                graph: StepGraph::with_slot_namespace(
                    graph_enabled,
                    H3_VAE_DECODER_GRAPH_SLOT_NAMESPACE,
                ),
            }
        };

        // 1. `post_quant_conv` -> patchify `[tiles, num_patches, C]` -> `proj_in` -> copy
        //    patch tokens and cached `[tiles, num_suffix * dim]` register+CLS suffix directly into
        //    fixed-VA `hidden_buf` via 2D row-strided `copy_into` (`cuMemcpy2DAsync` on CUDA),
        //    avoiding a 206 MiB temporary `full_hidden` allocation on every temporal window.
        self.pinned.with_pinned(ctx, |p| {
            ctx.scope(|s| {
                let x = p
                    .post_quant_conv
                    .forward(s, batch)
                    .map_err(|e| strassen::Error::Config(e.to_string()))?;
                // Reuse fused 4D NCHW -> NHWC layout op for both 4D and 5D (`T*H` folded)!
                let x4 = x.contiguous(s)?.view([tiles, channels, frames * height, width])?;
                let nhwc = to_layout(s, &x4, Layout::Nhwc)?;
                let tokens = nhwc.view([tiles, num_patches, channels])?;
                let patch_hidden = p.proj_in.forward(s, &tokens)?;

                let hidden_2d = state.hidden_buf.view([tiles, seq_len * dim])?;
                let mut patch_dst = hidden_2d.narrow(1, 0, num_patches * dim)?;
                let mut suffix_dst = hidden_2d.narrow(1, num_patches * dim, num_suffix * dim)?;
                let patch_src = patch_hidden.contiguous(s)?.view([tiles, num_patches * dim])?;
                copy_into(s, &patch_src, &mut patch_dst)?;
                copy_into(s, &state.suffix_tiled, &mut suffix_dst)
            })
        })?;
        let t_load_ms = t_load_start.elapsed().as_secs_f64() * 1000.0;

        // 2 & 3. Execute all transformer blocks with `StepGraph` capture/replay across constant-shape
        //        temporal windows (Window 0 warmup -> Window 1 capture -> Windows 2+ replay).
        let prev_quant_policy = ctx.replace_quant_policy(block_quant_policy);
        let _plan_guard = ctx.engine().denoise_plan_guard();
        let stats_before = state.graph.stats();
        let t_blocks_start = Instant::now();
        let hidden_ref = &mut state.hidden_buf;
        let rope_ref = &state.rope;
        let blocks_res = self.blocks.for_each_with_geometry(
            ctx,
            state.geometry_hash,
            Some(&mut state.graph),
            |c, layer_idx, block| {
                let mut start = 0usize;
                while start < tiles {
                    let len = (tiles - start).min(eff_tile_batch_size);
                    c.scope(|s| {
                        let mut dst_sub = hidden_ref.narrow(0, start, len)?;
                        block
                            .forward_in_place(s, &mut dst_sub, rope_ref, num_suffix, layer_idx)
                            .map_err(|e| strassen::Error::Config(e.to_string()))
                    })?;
                    start += len;
                }
                Ok(())
            },
        );
        let blocks_wall_ms = t_blocks_start.elapsed().as_secs_f64() * 1000.0;
        let stats_after = state.graph.stats();
        drop(_plan_guard);
        ctx.replace_quant_policy(prev_quant_policy);
        blocks_res?;

        let (graph_mode, t_blocks_ms, t_graph_ms) = if stats_after.captures > stats_before.captures {
            ("capture", 0.0, blocks_wall_ms)
        } else if stats_after.replays > stats_before.replays {
            ("replay", 0.0, blocks_wall_ms)
        } else if stats_after.capture_fallbacks > stats_before.capture_fallbacks {
            ("fallback", blocks_wall_ms, 0.0)
        } else if stats_after.warmups > stats_before.warmups {
            ("warmup", blocks_wall_ms, 0.0)
        } else {
            ("eager", blocks_wall_ms, 0.0)
        };

        // 4. Drop trailing `num_suffix` tokens BEFORE `norm_out` -> `proj_out` -> `unpatchify`
        //    (strictly row-independent ops, bit-identical) inside `scoped_out` so ~1 GiB of
        //    intermediate `normed`/`projected`/`stage1` scratch is reclaimed before `stitch_tiles`.
        let t_unpatch_start = Instant::now();
        let out_c = self.config.out_channels;
        let pt = self.config.patch_size_t;
        let ps = self.config.patch_size_s;
        let output_2d = self.config.mode == H3DecoderMode::Image2d;
        let out_shape: Vec<usize> = if output_2d {
            vec![tiles, out_c, height * ps, width * ps]
        } else {
            vec![tiles, out_c, frames * pt, height * ps, width * ps]
        };
        let out = ctx.scoped_out(out_shape.as_slice(), act_dtype, |s, out_dst| {
            let patch_tokens = self.pinned.with_pinned(s, |p| {
                let patch_h = state.hidden_buf.narrow(1, 0, num_patches)?.contiguous(s)?;
                let normed = layer_norm_fp32_preserve_dtype(s, &p.norm_out, &patch_h, act_dtype)?;
                p.proj_out.forward(s, &normed)
            })?;
            let unpatched = unpatchify(
                s,
                &patch_tokens,
                tiles,
                frames,
                height,
                width,
                out_c,
                pt,
                ps,
                output_2d,
            )
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
            let unpatched_cast = if unpatched.dtype() == act_dtype {
                unpatched
            } else {
                to_dtype(s, &unpatched, act_dtype)?
            };
            copy_into(s, &unpatched_cast, out_dst)
        })?;
        let t_unpatch_ms = t_unpatch_start.elapsed().as_secs_f64() * 1000.0;
        self.window_tile_timings.t_load_ms += t_load_ms;
        self.window_tile_timings.t_blocks_ms += t_blocks_ms;
        self.window_tile_timings.t_graph_ms += t_graph_ms;
        self.window_tile_timings.t_unpatch_ms += t_unpatch_ms;
        self.window_tile_timings.graph_mode = graph_mode;
        self.graph_state = Some(state);
        Ok(out)
    }

    /// Decode one clip (`[B, C, T, H, W]` for 3D modes, `[B, C, H, W]` for `Image2d`) according
    /// to an explicit [`H3SpatialDecodePlan`], retaining fixed-VA `StepGraph` state across warm
    /// calls of identical geometry.
    pub fn decode_clip_with_plan(
        &mut self,
        ctx: &mut StepCtx,
        z: &Tensor,
        plan: H3SpatialDecodePlan,
    ) -> Result<Tensor> {
        self.decode_clip_with_plan_inner(ctx, z, plan)
    }

    fn decode_clip_with_plan_inner(
        &mut self,
        ctx: &mut StepCtx,
        z: &Tensor,
        plan: H3SpatialDecodePlan,
    ) -> Result<Tensor> {
        let (tile_size, min_overlap) = match plan {
            H3SpatialDecodePlan::Untiled => return self.decode_tiles_batch(ctx, z),
            H3SpatialDecodePlan::Tiled {
                tile_size,
                min_overlap,
            } => (tile_size, min_overlap),
        };
        let batch = z.dim(0)?;
        let lat_h = z.dim(-2)?;
        let lat_w = z.dim(-1)?;
        let ratio = self.config.patch_size_s;
        let pix_h = lat_h * ratio;
        let pix_w = lat_w * ratio;

        let grid = TileGridPlan::build(pix_h, pix_w, tile_size, min_overlap, ratio)?;
        if grid.num_tiles() == 1 {
            return self.decode_tiles_batch(ctx, z);
        }

        let mut flat_tiles = Vec::with_capacity(grid.num_tiles());
        for (&ys, &yl) in grid.y.starts.iter().zip(grid.y.lengths.iter()) {
            let ly = ys / ratio;
            let lh = yl / ratio;
            for (&xs, &xl) in grid.x.starts.iter().zip(grid.x.lengths.iter()) {
                let lx = xs / ratio;
                let lw = xl / ratio;
                let tile = z.narrow(-2, ly, lh)?.narrow(-1, lx, lw)?.contiguous(ctx)?;
                flat_tiles.push(tile);
            }
        }

        let decoded_tiles = if grid.all_tiles_same_size() {
            let tile_batch = if flat_tiles.len() == 1 {
                flat_tiles[0].clone()
            } else {
                let refs: Vec<&Tensor> = flat_tiles.iter().collect();
                cat(ctx, &refs, 0)?
            };
            let decoded_batch = self.decode_tiles_batch(ctx, &tile_batch)?;
            let mut out = Vec::with_capacity(flat_tiles.len());
            for i in 0..flat_tiles.len() {
                out.push(decoded_batch.narrow(0, i * batch, batch)?.contiguous(ctx)?);
            }
            out
        } else {
            let mut out = Vec::with_capacity(flat_tiles.len());
            for tile in &flat_tiles {
                out.push(self.decode_tiles_batch(ctx, tile)?);
            }
            out
        };

        let t_stitch_start = Instant::now();
        let num_cols = grid.num_cols();
        let mut rows = Vec::with_capacity(grid.num_rows());
        for r in 0..grid.num_rows() {
            rows.push(decoded_tiles[r * num_cols..(r + 1) * num_cols].to_vec());
        }
        let stitched = stitch_tiles(ctx, &rows, &grid.y.overlaps, &grid.x.overlaps)?;
        self.window_tile_timings.t_stitch_ms += t_stitch_start.elapsed().as_secs_f64() * 1000.0;
        Ok(stitched)
    }

    /// Decode one clip (`[B, C, T, H, W]` for 3D modes, `[B, C, H, W]` for `Image2d`) with
    /// optional canonical spatial tiling (`256×256` tiles, `64` px min overlap, linear ramp stitch).
    pub fn decode_clip(
        &mut self,
        ctx: &mut StepCtx,
        z: &Tensor,
        use_tiling: bool,
    ) -> Result<Tensor> {
        let plan = if use_tiling {
            H3SpatialDecodePlan::Tiled {
                tile_size: self.config.tile_size,
                min_overlap: self.config.min_overlap,
            }
        } else {
            H3SpatialDecodePlan::Untiled
        };
        self.decode_clip_with_plan(ctx, z, plan)
    }

    /// Streaming temporal video decode (`Video3d` mode) using an explicit [`H3SpatialDecodePlan`].
    ///
    /// Caches fixed-VA `StepGraph` capture/replay across constant-shape temporal windows and
    /// clears persistent graph state on return (both `Ok` and `Err`).
    pub fn decode_video_streaming_with_plan(
        &mut self,
        ctx: &mut StepCtx,
        z: &Tensor,
        spatial_plan: H3SpatialDecodePlan,
        mut on_chunk: impl FnMut(&StepCtx, Tensor) -> Result<()>,
    ) -> Result<usize> {
        self.decode_video_streaming_with_plan_inner(ctx, z, spatial_plan, true, false, |c, ch, _| {
            on_chunk(c, ch)
        })
    }

    fn decode_video_streaming_with_plan_inner(
        &mut self,
        ctx: &mut StepCtx,
        z: &Tensor,
        spatial_plan: H3SpatialDecodePlan,
        persist_ready_chunks: bool,
        log_window_timings: bool,
        mut on_chunk: impl FnMut(&StepCtx, Tensor, Option<&mut H3ChunkIoTimings>) -> Result<()>,
    ) -> Result<usize> {
        if self.config.mode != H3DecoderMode::Video3d {
            return Err(MinimaxH3Error::Config(format!(
                "decode_video_streaming requires H3DecoderMode::Video3d (got {:?})",
                self.config.mode
            )));
        }
        if z.ndim() != 5 {
            return Err(MinimaxH3Error::Geometry(format!(
                "decode_video_streaming expects 5D [B, C, T, H, W] latents, got {:?}",
                z.shape()
            )));
        }
        self.reset_streaming_overlap_counters();
        let guard = DecoderStreamingOverlapCleanup { decoder: self };
        let num_latents = z.dim(2)?;
        let plan = TemporalDecodePlan::with_params(
            num_latents,
            guard.decoder.config.clip_length,
            guard.decoder.config.patch_size_t,
            guard.decoder.config.token_drop,
        )?;

        let z_padded = if plan.pad_tokens > 0 {
            let last = z.narrow(2, num_latents - 1, 1)?;
            let mut parts: Vec<&Tensor> = Vec::with_capacity(1 + plan.pad_tokens);
            parts.push(z);
            for _ in 0..plan.pad_tokens {
                parts.push(&last);
            }
            cat(ctx, &parts, 2)?
        } else {
            z.clone()
        };

        let mut emitted_frames = 0usize;
        let mut has_overlap = false;
        let num_sub = usize::from(plan.token_drop > 0) + 1;
        let total_windows = plan.windows.len();

        for (win_idx, win) in plan.windows.iter().enumerate() {
            let t_win_start = Instant::now();
            guard.decoder.window_tile_timings = H3TileDecodeTimings::default();
            let mut io_timings = H3ChunkIoTimings::default();
            let mut t_temporal_ms = 0.0_f64;
            let mut emitted_this_win = 0usize;
            let mut ready_chunks: Vec<Tensor> = Vec::new();
            {
                let _win_scope = ctx.scratch().enter_scope();
                let t_slice_start = Instant::now();
                let z_win = z_padded
                    .narrow(2, win.latent_start, win.latent_len())?
                    .contiguous(ctx)?;
                guard.decoder.window_tile_timings.t_load_ms +=
                    t_slice_start.elapsed().as_secs_f64() * 1000.0;
                let clip = guard
                    .decoder
                    .decode_clip_with_plan_inner(ctx, &z_win, spatial_plan)?;
                let clip_t = clip.dim(2)?;
                for j in 0..num_sub {
                    let t_sub_start = Instant::now();
                    let frame_start = j * plan.chunk_num_frames;
                    let frame_end = (frame_start + plan.chunk_num_frames).min(clip_t);
                    let raw_len = frame_end.saturating_sub(frame_start);
                    if raw_len <= plan.frame_pre_padding {
                        continue;
                    }
                    let trimmed = clip
                        .narrow(
                            2,
                            frame_start + plan.frame_pre_padding,
                            raw_len - plan.frame_pre_padding,
                        )?
                        .contiguous(ctx)?;
                    if j == 0 {
                        let piece = if has_overlap {
                            has_overlap = false;
                            match guard.decoder.overlap_buf_ref() {
                                Some(prev) => {
                                    blend_tensors(ctx, prev, &trimmed, plan.frame_overlap, -3)?
                                }
                                None => trimmed,
                            }
                        } else {
                            trimmed
                        };
                        let remaining = plan.output_frames.saturating_sub(emitted_frames);
                        if remaining > 0 {
                            let piece_t = piece.dim(2)?;
                            let take = piece_t.min(remaining);
                            let ready_piece = if take == piece_t {
                                piece
                            } else {
                                piece.narrow(2, 0, take)?.contiguous(ctx)?
                            };
                            emitted_frames += take;
                            emitted_this_win += take;
                            // Fast streaming path: trim directly against `plan.output_frames`
                            // so `decode_video_streaming_rgb8` NEVER allocates per-window 102 MiB
                            // persistent `cuMemAlloc` buffers even when `plan.pad_frames > 0`.
                            if !persist_ready_chunks {
                                t_temporal_ms += t_sub_start.elapsed().as_secs_f64() * 1000.0;
                                on_chunk(ctx, ready_piece, Some(&mut io_timings))?;
                            } else {
                                ready_chunks.push(persist_tensor(ctx, &ready_piece)?);
                                t_temporal_ms += t_sub_start.elapsed().as_secs_f64() * 1000.0;
                            }
                        } else {
                            t_temporal_ms += t_sub_start.elapsed().as_secs_f64() * 1000.0;
                        }
                    } else {
                        // Reuse a single fixed-VA `overlap_buf` inside `H3VaeDecoderGraphState`
                        // across temporal windows via `copy_into` (zero per-window `cuMemAlloc`).
                        guard.decoder.store_overlap_buf(ctx, &trimmed)?;
                        has_overlap = true;
                        t_temporal_ms += t_sub_start.elapsed().as_secs_f64() * 1000.0;
                    }
                }
            }
            for ready in ready_chunks {
                on_chunk(ctx, ready, Some(&mut io_timings))?;
            }
            if log_window_timings {
                let tt = guard.decoder.window_tile_timings;
                let t_stitch_d2h_ms =
                    tt.t_unpatch_ms + tt.t_stitch_ms + t_temporal_ms + io_timings.t_d2h_ms;
                let t_total_ms = t_win_start.elapsed().as_secs_f64() * 1000.0;
                tracing::info!(
                    win = win_idx,
                    total_windows,
                    graph_mode = tt.graph_mode,
                    frames = emitted_this_win,
                    t_load_ms = format_args!("{:.2}", tt.t_load_ms),
                    t_blocks_ms = format_args!("{:.2}", tt.t_blocks_ms),
                    t_graph_ms = format_args!("{:.2}", tt.t_graph_ms),
                    t_stitch_d2h_ms = format_args!("{:.2}", t_stitch_d2h_ms),
                    t_d2h_ms = format_args!("{:.2}", io_timings.t_d2h_ms),
                    t_mux_push_ms = format_args!("{:.2}", io_timings.t_mux_push_ms),
                    t_total_ms = format_args!("{:.2}", t_total_ms),
                    "H3ViTDecoder streaming window timing"
                );
            }
        }

        if has_overlap && let Some(final_ov) = guard.decoder.take_overlap_buf() {
            let remaining = plan.output_frames.saturating_sub(emitted_frames);
            if remaining > 0 {
                let final_t = final_ov.dim(2)?;
                let take = final_t.min(remaining);
                let mut final_io = H3ChunkIoTimings::default();
                if take == final_t {
                    emitted_frames += take;
                    on_chunk(ctx, final_ov, Some(&mut final_io))?;
                } else if !persist_ready_chunks {
                    let _tail_scope = ctx.scratch().enter_scope();
                    let trimmed = final_ov.narrow(2, 0, take)?.contiguous(ctx)?;
                    emitted_frames += take;
                    on_chunk(ctx, trimmed, Some(&mut final_io))?;
                } else {
                    let trimmed = persist_tensor(ctx, &final_ov.narrow(2, 0, take)?)?;
                    emitted_frames += take;
                    on_chunk(ctx, trimmed, Some(&mut final_io))?;
                }
                if log_window_timings {
                    tracing::info!(
                        frames = take,
                        t_d2h_ms = format_args!("{:.2}", final_io.t_d2h_ms),
                        t_mux_push_ms = format_args!("{:.2}", final_io.t_mux_push_ms),
                        "H3ViTDecoder streaming final overlap tail timing"
                    );
                }
            }
        }

        Ok(emitted_frames)
    }

    /// Streaming temporal video decode (`Video3d` mode): decodes denormalized latents
    /// `[B, C, T_lat, H, W]` in `7`-latent windows stepping by `5`, cross-fading `5`-frame
    /// overlaps between `17`-frame chunks and holding trailing `pad_frames` so every chunk
    /// passed to `on_chunk` is final and ready for downstream encoding.
    ///
    /// Returns the total number of pixel frames emitted.
    pub fn decode_video_streaming(
        &mut self,
        ctx: &mut StepCtx,
        z: &Tensor,
        use_tiling: bool,
        on_chunk: impl FnMut(&StepCtx, Tensor) -> Result<()>,
    ) -> Result<usize> {
        let plan = if use_tiling {
            H3SpatialDecodePlan::Tiled {
                tile_size: self.config.tile_size,
                min_overlap: self.config.min_overlap,
            }
        } else {
            H3SpatialDecodePlan::Untiled
        };
        self.decode_video_streaming_with_plan(ctx, z, plan, on_chunk)
    }

    /// Decode denormalized video latents `[B, C, T_lat, H, W]` into a single concatenated
    /// ImageNet-normalized pixel tensor `[B, 3, T_out, H * 16, W * 16]`.
    pub fn decode_video(
        &mut self,
        ctx: &mut StepCtx,
        z: &Tensor,
        use_tiling: bool,
    ) -> Result<Tensor> {
        let mut chunks = Vec::new();
        self.decode_video_streaming(ctx, z, use_tiling, |_c, chunk| {
            chunks.push(chunk);
            Ok(())
        })?;
        if chunks.is_empty() {
            return Err(MinimaxH3Error::Runtime(
                "decode_video produced zero output chunks".into(),
            ));
        }
        if chunks.len() == 1 {
            return Ok(chunks.into_iter().next().unwrap());
        }
        let refs: Vec<&Tensor> = chunks.iter().collect();
        Ok(cat(ctx, &refs, 2)?)
    }

    /// End-to-end streaming video decode from **normalized** `[1, 24, T_lat, H, W]` latents
    /// directly to interleaved `RGB8` [`Rgb8FrameChunk`] buffers using an explicit
    /// [`H3SpatialDecodePlan`].
    pub fn decode_video_streaming_rgb8_with_plan(
        &mut self,
        ctx: &mut StepCtx,
        z_normalized: &Tensor,
        spatial_plan: H3SpatialDecodePlan,
        on_frames: impl FnMut(Rgb8FrameChunk) -> Result<()>,
    ) -> Result<usize> {
        self.decode_video_streaming_rgb8_with_plan_options(
            ctx,
            z_normalized,
            spatial_plan,
            false,
            on_frames,
        )
    }

    /// Variant of [`Self::decode_video_streaming_rgb8_with_plan`] that also accepts
    /// `preserve_slab_capacity` so borrowing a warm DiT `StepCtx` (`MinimaxH3Pipeline::with_cached_ctx_mut`)
    /// keeps VAE block scratch inside the existing mapped `VmmScratchSlab` without triggering slab
    /// growth (preserving warm DiT `StepGraph` handles across requests).
    pub fn decode_video_streaming_rgb8_with_plan_options(
        &mut self,
        ctx: &mut StepCtx,
        z_normalized: &Tensor,
        spatial_plan: H3SpatialDecodePlan,
        preserve_slab_capacity: bool,
        mut on_frames: impl FnMut(Rgb8FrameChunk) -> Result<()>,
    ) -> Result<usize> {
        if z_normalized.dim(0)? != 1 {
            return Err(MinimaxH3Error::Geometry(format!(
                "decode_video_streaming_rgb8 expects batch == 1 (got {})",
                z_normalized.dim(0)?
            )));
        }
        let prev_preserve = self.preserve_slab_capacity;
        self.preserve_slab_capacity = preserve_slab_capacity;
        let t_stream_start = Instant::now();
        let res = (|| {
            let t_denorm_start = Instant::now();
            let stats = self.config.latent_stats()?;
            let z_denorm = stats.denormalize_tensor(ctx, z_normalized)?;
            let z_cast = to_dtype(ctx, &z_denorm, self.weight_dtype())?;
            let t_denorm_ms = t_denorm_start.elapsed().as_secs_f64() * 1000.0;
            let emitted = self.decode_video_streaming_with_plan_inner(
                ctx,
                &z_cast,
                spatial_plan,
                false,
                true,
                |c, chunk, io_timings| {
                    let t = chunk.dim(2)?;
                    let h = chunk.dim(3)?;
                    let w = chunk.dim(4)?;
                    let t_d2h_start = Instant::now();
                    let rgb8 = download_ncthw_chunk_to_rgb8(c, &chunk, t, h, w)?;
                    let d2h_ms = t_d2h_start.elapsed().as_secs_f64() * 1000.0;
                    let t_mux_start = Instant::now();
                    on_frames(Rgb8FrameChunk {
                        num_frames: t,
                        height: h,
                        width: w,
                        data: rgb8,
                    })?;
                    let mux_ms = t_mux_start.elapsed().as_secs_f64() * 1000.0;
                    if let Some(io) = io_timings {
                        io.t_d2h_ms += d2h_ms;
                        io.t_mux_push_ms += mux_ms;
                    }
                    Ok(())
                },
            )?;
            tracing::info!(
                total_frames = emitted,
                t_denorm_ms = format_args!("{:.2}", t_denorm_ms),
                total_ms = format_args!("{:.2}", t_stream_start.elapsed().as_secs_f64() * 1000.0),
                "H3ViTDecoder streaming RGB8 decode complete"
            );
            Ok(emitted)
        })();
        self.preserve_slab_capacity = prev_preserve;
        res
    }

    /// End-to-end streaming video decode from **normalized** `[1, 24, T_lat, H, W]` latents
    /// directly to interleaved `RGB8` [`Rgb8FrameChunk`] buffers ready for H.264/MP4 encoding.
    ///
    /// Converts and emits each temporal chunk immediately as it finishes decoding (`O(chunk)` RAM).
    pub fn decode_video_streaming_rgb8(
        &mut self,
        ctx: &mut StepCtx,
        z_normalized: &Tensor,
        use_tiling: bool,
        on_frames: impl FnMut(Rgb8FrameChunk) -> Result<()>,
    ) -> Result<usize> {
        let plan = if use_tiling {
            H3SpatialDecodePlan::Tiled {
                tile_size: self.config.tile_size,
                min_overlap: self.config.min_overlap,
            }
        } else {
            H3SpatialDecodePlan::Untiled
        };
        self.decode_video_streaming_rgb8_with_plan(ctx, z_normalized, plan, on_frames)
    }

    /// End-to-end image decode from **normalized** latents (`[1, 24, H, W]` for `Image2d` or
    /// `[1, 24, 1, H, W]` for `PH3Image3d`) to an interleaved `RGB8` [`Rgb8FrameChunk`].
    pub fn decode_image_rgb8(
        &mut self,
        ctx: &mut StepCtx,
        z_normalized: &Tensor,
        use_tiling: bool,
    ) -> Result<Rgb8FrameChunk> {
        if z_normalized.dim(0)? != 1 {
            return Err(MinimaxH3Error::Geometry(format!(
                "decode_image_rgb8 expects batch == 1 (got {})",
                z_normalized.dim(0)?
            )));
        }
        let stats = self.config.latent_stats()?;
        let z_denorm = stats.denormalize_tensor(ctx, z_normalized)?;
        let z_cast = to_dtype(ctx, &z_denorm, self.weight_dtype())?;
        let decoded = self.decode_clip(ctx, &z_cast, use_tiling)?;
        let (h, w) = (decoded.dim(-2)?, decoded.dim(-1)?);
        let rgb8 = download_ncthw_chunk_to_rgb8(ctx, &decoded, 1, h, w)?;
        Ok(Rgb8FrameChunk {
            num_frames: 1,
            height: h,
            width: w,
            data: rgb8,
        })
    }
}

/// Precomputed 3 × 65,536 ImageNet BF16 -> RGB8 lookup table (`192 KiB`, L2-resident), bit-identical
/// to `((bf16_to_f32(bits) * PIXEL_STD[c] + PIXEL_MEAN[c]).clamp(0, 1) * 255).round().clamp(0, 255) as u8`.
fn bf16_imagenet_to_rgb8_lut() -> &'static [u8] {
    static LUT: OnceLock<Vec<u8>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = vec![0u8; 3 * 65_536];
        for c in 0..3 {
            let std_c = PIXEL_STD[c];
            let mean_c = PIXEL_MEAN[c];
            let row = &mut table[c * 65_536..(c + 1) * 65_536];
            for (bits, slot) in row.iter_mut().enumerate() {
                let v = f32::from_bits((bits as u32) << 16);
                let norm = (v * std_c + mean_c).clamp(0.0, 1.0);
                *slot = (norm * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        table
    })
}

fn denormalize_bf16_ncthw_bytes_to_rgb8_frames(
    raw_bf16: &[u8],
    frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>> {
    let thw = frames
        .checked_mul(height)
        .and_then(|n| n.checked_mul(width))
        .ok_or_else(|| MinimaxH3Error::Geometry("pixel frame dimensions overflow".into()))?;
    let expected_elems = thw
        .checked_mul(3)
        .ok_or_else(|| MinimaxH3Error::Geometry("pixel buffer size overflow".into()))?;
    let expected_bytes = expected_elems
        .checked_mul(2)
        .ok_or_else(|| MinimaxH3Error::Geometry("BF16 pixel buffer byte size overflow".into()))?;
    if raw_bf16.len() != expected_bytes {
        return Err(MinimaxH3Error::Geometry(format!(
            "BF16 NCTHW pixel buffer len {} != expected {expected_bytes}",
            raw_bf16.len()
        )));
    }
    let mut out = vec![0u8; expected_elems];
    if expected_elems == 0 {
        return Ok(out);
    }
    let lut = bf16_imagenet_to_rgb8_lut();
    let (r_lut, g_lut, b_lut) = (&lut[0..65_536], &lut[65_536..131_072], &lut[131_072..196_608]);
    let (plane_bytes, hw) = (thw * 2, height * width);
    let (r_p, g_p, b_p) = (&raw_bf16[0..plane_bytes], &raw_bf16[plane_bytes..2 * plane_bytes], &raw_bf16[2 * plane_bytes..]);
    out.par_chunks_mut(hw * 3).enumerate().for_each(|(t, frame_out)| {
        let t_off = t * hw * 2;
        let (rf, gf, bf) = (&r_p[t_off..t_off + hw * 2], &g_p[t_off..t_off + hw * 2], &b_p[t_off..t_off + hw * 2]);
        for p in 0..hw {
            let (boff, dst) = (p * 2, p * 3);
            frame_out[dst] = r_lut[u16::from_le_bytes([rf[boff], rf[boff + 1]]) as usize];
            frame_out[dst + 1] = g_lut[u16::from_le_bytes([gf[boff], gf[boff + 1]]) as usize];
            frame_out[dst + 2] = b_lut[u16::from_le_bytes([bf[boff], bf[boff + 1]]) as usize];
        }
    });
    Ok(out)
}

/// Download a contiguous `[1, 3, T, H, W]` (or `[1, 3, H, W]`) decoded chunk to interleaved `RGB8`.
/// On `DType::Bf16` (all live CUDA runs), streams compact 2 B/elem `to_host_bytes` directly
/// through the Rayon 3×65536 LUT — halving host working-set bandwidth and eliminating the
/// single-threaded `201 MiB` `Vec<f32>` decode while staying bit-identical across all 65,536 patterns.
fn download_ncthw_chunk_to_rgb8(
    ctx: &StepCtx,
    chunk: &Tensor,
    frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<u8>> {
    let chunk_c = chunk.contiguous(ctx)?;
    if chunk_c.dtype() == DType::Bf16 {
        let raw = ctx.to_host_bytes(&chunk_c)?;
        denormalize_bf16_ncthw_bytes_to_rgb8_frames(&raw, frames, height, width)
    } else {
        let vals = ctx.to_host_f32(&chunk_c)?;
        denormalize_ncthw_to_rgb8_frames(&vals, frames, height, width)
    }
}

/// Materialize `src` into a persistent tensor so it safely outlives a window scratch scope.
fn persist_tensor(ctx: &StepCtx, src: &Tensor) -> Result<Tensor> {
    let src_c = src.contiguous(ctx)?;
    let mut dst = ctx.alloc_persistent(src_c.dim_vec(), src_c.dtype())?;
    copy_into(ctx, &src_c, &mut dst)?;
    Ok(dst)
}

/// Apply `RMSNorm` cleanly with FP32 internal accumulation and `act_dtype` preservation:
/// - On CUDA, executes in the weight's dtype (`Bf16` for `norm1`/`norm2`, or `act_dtype` for
///   affine-less QK-RMSNorm) since both CUDA RMSNorm kernels accumulate in FP32 — avoiding casts on
///   the BF16 fast path while casting `F32` activations through `Bf16` when weights are `Bf16` so
///   `strassen_rms_norm_f32` is never handed `Bf16` weights.
/// - On CPU/Metal, promotes non-F32 activations through `DType::F32`.
fn rms_norm_fp32_preserve_dtype(
    ctx: &StepCtx,
    norm: &RMSNorm,
    x: &Tensor,
    act_dtype: DType,
) -> strassen::Result<Tensor> {
    let target = if ctx.engine().is_cuda() {
        norm.weight.as_ref().map_or(act_dtype, |w| w.dtype)
    } else {
        DType::F32
    };
    if x.dtype() == target && act_dtype == target {
        return norm.forward(ctx, x);
    }
    let x_cast = if x.dtype() == target {
        x.clone()
    } else {
        to_dtype(ctx, x, target)?
    };
    let y = norm.forward(ctx, &x_cast)?;
    if act_dtype == target {
        Ok(y)
    } else {
        to_dtype(ctx, &y, act_dtype)
    }
}

/// Apply `LayerNorm` cleanly with FP32 precision preservation.
fn layer_norm_fp32_preserve_dtype(
    ctx: &StepCtx,
    norm: &LayerNorm,
    x: &Tensor,
    act_dtype: DType,
) -> strassen::Result<Tensor> {
    if act_dtype == DType::F32 || ctx.engine().is_cuda() {
        return norm.forward(ctx, x);
    }
    let x_f32 = to_dtype(ctx, x, DType::F32)?;
    let y_f32 = norm.forward(ctx, &x_f32)?;
    to_dtype(ctx, &y_f32, act_dtype)
}

/// Unpatchify `[tiles, frames * height * width, out_c * pt * ps * ps]` into
/// `[tiles, out_c, frames * pt, height * ps, width * ps]` (or 4D `[tiles, out_c, height * ps, width * ps]`
/// when `output_2d == true`), staying within `strassen::v1::tensor::MAX_NDIM = 6` so both CPU and
/// CUDA execute via native `permute + copy_strided` with zero host round-trips.
#[allow(clippy::too_many_arguments)]
fn unpatchify(
    ctx: &StepCtx,
    tokens: &Tensor,
    tiles: usize,
    frames: usize,
    height: usize,
    width: usize,
    out_c: usize,
    pt: usize,
    ps: usize,
    output_2d: bool,
) -> Result<Tensor> {
    // Two-stage rank-<=6 tensor permute (native `copy_strided` on CUDA and CPU):
    // 1) [B, F, H*W, C, pt, ps*ps] -> permute [0, 3, 1, 4, 2, 5] -> [B, C, F, pt, H*W, ps*ps]
    // 2) [B*C*F*pt, H, W, ps, ps] -> permute [0, 1, 3, 2, 4] -> [B*C*F*pt, H, ps, W, ps]
    let stage1 = tokens
        .contiguous(ctx)?
        .view([tiles, frames, height * width, out_c, pt, ps * ps])?
        .permute(&[0, 3, 1, 4, 2, 5])?
        .contiguous(ctx)?;
    let stage2 = stage1
        .view([tiles * out_c * frames * pt, height, width, ps, ps])?
        .permute(&[0, 1, 3, 2, 4])?
        .contiguous(ctx)?;
    if output_2d {
        Ok(stage2.view([tiles, out_c, height * ps, width * ps])?)
    } else {
        Ok(stage2.view([tiles, out_c, frames * pt, height * ps, width * ps])?)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfsTensor};

    use super::*;

    fn mk_tensor(key: &str, shape: &[u64]) -> TfsTensor {
        TfsTensor {
            key: key.to_owned(),
            dtype: Dtype::BF16,
            shape: shape.to_vec(),
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: shape.iter().product::<u64>() * 2,
            }),
        }
    }

    #[test]
    fn from_component_reads_spatial_downsample_factors_and_validates_proj_out_shape() {
        // 1. spatial_downsample_factors = [2, 2, 2] -> patch_size_s = 8, expected proj_out = 3 * 1 * 8 * 8 = 192.
        let mut cfg_s8 = Config::new();
        cfg_s8.insert("spatial_downsample_factors".into(), json!([2, 2, 2]));
        let comp_s8 = Component {
            name: "vae_decoder".into(),
            class: ClassRef::new("diffusers", "0.36.0", "AutoencoderKLMiniMaxH3Image"),
            config: cfg_s8,
            tensors: vec![
                mk_tensor("decoder.proj_in.weight", &[2048, 24]),
                mk_tensor("decoder.proj_out.weight", &[192, 2048]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let parsed = H3ViTDecoderConfig::from_component(&comp_s8, H3DecoderMode::Image2d).unwrap();
        assert_eq!(parsed.patch_size_s, 8);
        assert_eq!(parsed.proj_out_dim(), 192);

        // 2. 3D video_vae (`[3072, 2048]`, patch_size_t = 4, patch_size_s = 16) passed to Image2d
        //    MUST fail loudly with an explicit diagnostic flagging 3D video_vae / patch_size_t = 4.
        let mut cfg_3d = Config::new();
        cfg_3d.insert("spatial_downsample_factors".into(), json!([2, 2, 2, 2]));
        let comp_3d = Component {
            name: "video_vae".into(),
            class: ClassRef::new("diffusers", "0.36.0", "AutoencoderKLMiniMaxH3"),
            config: cfg_3d,
            tensors: vec![
                mk_tensor("decoder.proj_in.weight", &[2048, 24]),
                mk_tensor("decoder.proj_out.weight", &[3072, 2048]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let err = H3ViTDecoderConfig::from_component(&comp_3d, H3DecoderMode::Image2d)
            .expect_err("3D video_vae proj_out [3072, 2048] must be rejected in Image2d mode");
        let msg = err.to_string();
        assert!(
            msg.contains("3072") && msg.contains("768") && msg.contains("patch_size_t = 4") && msg.contains("Image2d"),
            "expected diagnostic flagging 3D patch_size_t=4 video_vae mismatch, got: {msg}"
        );

        // 3. Same 3D component succeeds in Video3d mode (3 * 4 * 16 * 16 = 3072).
        let parsed_3d =
            H3ViTDecoderConfig::from_component(&comp_3d, H3DecoderMode::Video3d).unwrap();
        assert_eq!(parsed_3d.patch_size_s, 16);
        assert_eq!(parsed_3d.patch_size_t, 4);
        assert_eq!(parsed_3d.proj_out_dim(), 3072);

        // 4. Valid 2D `vae_decoder` (`[768, 2048]`) succeeds in Image2d mode.
        let mut cfg_2d = Config::new();
        cfg_2d.insert("spatial_downsample_factors".into(), json!([2, 2, 2, 2]));
        let comp_2d = Component {
            name: "vae_decoder".into(),
            class: ClassRef::new("diffusers", "0.36.0", "AutoencoderKLMiniMaxH3Image"),
            config: cfg_2d,
            tensors: vec![
                mk_tensor("decoder.proj_in.weight", &[2048, 24]),
                mk_tensor("decoder.proj_out.weight", &[768, 2048]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let parsed_2d =
            H3ViTDecoderConfig::from_component(&comp_2d, H3DecoderMode::Image2d).unwrap();
        assert_eq!(parsed_2d.patch_size_s, 16);
        assert_eq!(parsed_2d.patch_size_t, 1);
        assert_eq!(parsed_2d.proj_out_dim(), 768);
    }

    #[test]
    fn tile_batch_sizing_preserves_borrowed_slab_capacity() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let cfg = H3ViTDecoderConfig::video_3d();
        let seq_len = 1797usize;
        let tiles = 28usize;

        // 6 GiB borrowed DiT slab (15s clip): fits all 28 tiles in a single launch without growing.
        let batch_6g = resolve_h3_vae_tile_batch_size_with_slab(
            &cfg,
            seq_len,
            tiles,
            2 * GIB,
            6 * GIB,
            true,
        );
        assert_eq!(batch_6g, 28);

        // 2.5 GiB borrowed DiT slab (5s clip): caps tile batch so block scratch stays inside the
        // borrowed slab even when live free VRAM is 16 GiB.
        let batch_2_5g = resolve_h3_vae_tile_batch_size_with_slab(
            &cfg,
            seq_len,
            tiles,
            16 * GIB,
            2560 * 1024 * 1024,
            true,
        );
        assert!((cfg.tile_batch_size..28).contains(&batch_2_5g));

        // Without slab preservation (VMM stable-VA growth / multi-GPU Rank 0 where Rank 0 holds
        // a small 1.8 GiB sharded DiT slab alongside 16 GiB free VRAM), batches all 28 tiles in
        // a single launch instead of clamping to 4-tile sub-batches!
        let batch_rank0_unclamped = resolve_h3_vae_tile_batch_size_with_slab(
            &cfg,
            seq_len,
            tiles,
            16 * GIB,
            1800 * 1024 * 1024,
            false,
        );
        assert_eq!(batch_rank0_unclamped, 28);

        let batch_free = resolve_h3_vae_tile_batch_size_with_slab(
            &cfg,
            seq_len,
            tiles,
            16 * GIB,
            0,
            false,
        );
        assert_eq!(batch_free, 28);
    }

    #[test]
    fn h3_vit_decoder_qkv_shares_quant_act_cache_and_persists_graph_state_across_warm_runs() {
        let cfg = H3ViTDecoderConfig {
            mode: H3DecoderMode::Video3d,
            latent_channels: 4,
            out_channels: 3,
            num_layers: 2,
            num_attention_heads: 4,
            attention_head_dim: 64,
            ffn_mult: 2,
            num_register_tokens: 2,
            rope_theta: 100.0,
            rope_dim_ratio: 0.75,
            norm_eps: 1e-5,
            patch_size_t: 2,
            patch_size_s: 2,
            clip_length: 5,
            token_drop: 1,
            tile_size: 16,
            min_overlap: 4,
            tile_batch_size: 2,
            latents_mean: vec![0.0; 4],
            latents_std: vec![1.0; 4],
        };
        let engine = Engine::cpu(SmArch::Sm120);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Int8ConvRot, 77);
        let mut dec = H3ViTDecoder::load(cfg.clone(), &loader).unwrap();
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024)
            .unwrap()
            .with_quant_policy(QuantPolicy::auto());

        // 1. Verify `to_q`/`to_k`/`to_v` inside `H3ViTDecoderBlock::forward_in_place` hit
        //    `QuantActCache` (1 miss + 2 hits for QKV on the shared `n1` input, plus 1 miss each
        //    for `to_out`, `ff_proj`, `ff_down` -> exactly 2 cache hits per block!).
        ctx.begin_step();
        let rope = dec.build_rope_table(&ctx, 3, 2, 2).unwrap();
        let seq_len = 3 * 2 * 2 + cfg.num_suffix_tokens();
        let dim = cfg.dim();
        let mut h = ctx
            .from_host_f32_as_bf16(&vec![0.25f32; seq_len * dim], [1, seq_len, dim])
            .unwrap();
        let before = ctx.quant_act_cache().stats();
        dec.blocks
            .get(0)
            .unwrap()
            .forward_in_place(&ctx, &mut h, &rope, cfg.num_suffix_tokens(), 0)
            .unwrap();
        let after = ctx.quant_act_cache().stats();
        assert_eq!(
            after.hits - before.hits,
            2,
            "to_q/to_k/to_v must share one quantized activation via QuantActCache (2 hits)"
        );
        assert!(
            ctx.quant_act_cache().is_empty(),
            "qkv_s scope exit must release cached quantized activation"
        );

        // 2. Verify streaming video decode persists `graph_state` (fixed-VA buffers + StepGraph)
        //    across consecutive warm runs while clearing transient `overlap_buf` on exit.
        let t_lat = 7usize;
        let vals: Vec<f32> = (0..(4 * t_lat * 4))
            .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
            .collect();
        ctx.begin_step();
        let z1 = ctx.from_host_f32_as_bf16(&vals, [1, 4, t_lat, 2, 2]).unwrap();
        let mut out1 = Vec::new();
        let f1 = dec
            .decode_video_streaming_rgb8_with_plan_options(
                &mut ctx,
                &z1,
                H3SpatialDecodePlan::Untiled,
                false,
                |chunk| {
                    out1.extend_from_slice(&chunk.data);
                    Ok(())
                },
            )
            .unwrap();
        let hash1 = dec
            .cached_graph_geometry_hash()
            .expect("graph_state must persist across warm runs after streaming decode");
        assert!(
            dec.overlap_buf_ref().is_none(),
            "transient overlap_buf must be released on streaming exit"
        );

        // Run #2 on the exact same StepCtx (same arena_id, cursor reset via begin_step) reuses
        // the exact same `graph_state` and geometry hash with bit-identical output!
        ctx.begin_step();
        let z2 = ctx.from_host_f32_as_bf16(&vals, [1, 4, t_lat, 2, 2]).unwrap();
        let mut out2 = Vec::new();
        let f2 = dec
            .decode_video_streaming_rgb8_with_plan_options(
                &mut ctx,
                &z2,
                H3SpatialDecodePlan::Untiled,
                false,
                |chunk| {
                    out2.extend_from_slice(&chunk.data);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(f1, f2);
        assert_eq!(out1, out2);
        assert_eq!(
            dec.cached_graph_geometry_hash(),
            Some(hash1),
            "warm Run #2 must reuse persisted H3ViTDecoder graph_state without rebuilding"
        );
        assert!(dec.overlap_buf_ref().is_none());

        // Explicit `clear_graph_state()` tears down persisted state cleanly (OOM / release_scratch).
        dec.clear_graph_state();
        assert!(dec.cached_graph_geometry_hash().is_none());
    }

    #[test]
    fn bf16_ncthw_lut_matches_f32_denormalize_bit_for_bit_across_all_65536_patterns() {
        let (frames, height, width) = (256usize, 16usize, 16usize);
        let thw = frames * height * width;
        let (mut raw_bf16, mut ref_f32) = (Vec::with_capacity(3 * thw * 2), Vec::with_capacity(3 * thw));
        for c in 0..3usize {
            for p in 0..thw {
                let bits = ((p + c * 17) & 0xFFFF) as u16;
                raw_bf16.extend_from_slice(&bits.to_le_bytes());
                ref_f32.push(f32::from_bits(u32::from(bits) << 16));
            }
        }
        assert_eq!(
            denormalize_bf16_ncthw_bytes_to_rgb8_frames(&raw_bf16, frames, height, width).unwrap(),
            denormalize_ncthw_to_rgb8_frames(&ref_f32, frames, height, width).unwrap()
        );
    }

    #[test]
    fn streaming_rgb8_reuses_single_overlap_buf_and_matches_decode_video_with_pad_frames() {
        let cfg = H3ViTDecoderConfig {
            mode: H3DecoderMode::Video3d, latent_channels: 4, out_channels: 3, num_layers: 1,
            num_attention_heads: 2, attention_head_dim: 16, ffn_mult: 2, num_register_tokens: 2,
            rope_theta: 100.0, rope_dim_ratio: 0.75, norm_eps: 1e-5, patch_size_t: 2,
            patch_size_s: 2, clip_length: 5, token_drop: 1, tile_size: 16, min_overlap: 4,
            tile_batch_size: 2, latents_mean: vec![0.0; 4], latents_std: vec![1.0; 4],
        };
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
        let mut dec = H3ViTDecoder::load(cfg.clone(), &loader).unwrap();
        let mut ctx = StepCtx::with_engine(engine, 16 * 1024 * 1024).unwrap();

        for t_lat in [7usize, 8, 9] {
            let plan = TemporalDecodePlan::with_params(t_lat, cfg.clip_length, cfg.patch_size_t, cfg.token_drop).unwrap();
            assert!(plan.windows.len() >= 2);
            let vals: Vec<f32> = (0..(4 * t_lat * 4)).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
            let z = ctx.from_host_f32_as_bf16(&vals, [1, 4, t_lat, 2, 2]).unwrap();
            let (mut streamed, mut total_frames) = (Vec::new(), 0usize);
            let emitted = dec.decode_video_streaming_rgb8_with_plan_options(
                &mut ctx, &z, H3SpatialDecodePlan::Untiled, false, |chunk| {
                    total_frames += chunk.num_frames;
                    streamed.extend_from_slice(&chunk.data);
                    Ok(())
                },
            ).unwrap();
            assert_eq!((emitted, total_frames, dec.last_overlap_alloc_count), (plan.output_frames, plan.output_frames, 1));
            let full = dec.decode_video(&mut ctx, &z, false).unwrap();
            let full_vals = ctx.to_host_f32(&full.contiguous(&ctx).unwrap()).unwrap();
            let ref_rgb8 = denormalize_ncthw_to_rgb8_frames(&full_vals, full.dim(2).unwrap(), full.dim(3).unwrap(), full.dim(4).unwrap()).unwrap();
            assert_eq!(streamed, ref_rgb8, "t_lat={t_lat} pad_frames={}", plan.pad_frames);
        }
    }
}
