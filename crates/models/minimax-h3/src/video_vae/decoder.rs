//! Parameterized 4-for-1 MiniMax-H3 ViT Decoder (`Video3d` 36L, `Image2d` 24L, `PH3Image3d` 36L)
//! on the unified Strassen Developer API (`Ops<'g>` + `Request<'r>`).

use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen::adapter::{InferenceProfile, QuantPolicy};
use strassen::author::BiasMode;
use strassen::prelude::*;
use strassen::SmArch;
use tensorfs::format::Component;

use strassen_media::tiling::{
    LatentStats, TileGridPlan, blend_f32, concat_axis_f32, slice_axis_f32,
    stitch_batched_tiles_16bit_to_ncthw_f32, stitch_tiles_f32,
};

use crate::video_vae::tiling::{
    CLIP_LENGTH, DEFAULT_LATENT_CHANNELS, H3_VIDEO_LATENTS_MEAN, H3_VIDEO_LATENTS_STD,
    H3SpatialDecodePlan, MIN_OVERLAP, SPATIAL_RATIO, TEMPORAL_RATIO, TILE_SIZE, TOKEN_DROP,
    TemporalDecodePlan, denormalize_bf16_ncthw_bytes_to_rgb8_frames,
    denormalize_ncthw_to_rgb8_frames,
};
use crate::{MinimaxH3Error, Result};

/// Fixed rotary temporal coordinate used by `p-h3-image`: `2.0 * (0.5 / 7.0) - 1.0 = -6.0 / 7.0`.
pub const PH3_IMAGE_FRAME_POSITION: f64 = 2.0 * (0.5 / 7.0) - 1.0;

/// Minimum tile token count required to engage consumer INT8 H3 Video VAE (`h3a-096`).
pub const H3_VAE_INT8_MIN_TILE_TOKENS: usize = 1024;

#[inline]
pub const fn is_consumer_int8_vae_arch(arch: SmArch) -> bool {
    matches!(
        arch,
        SmArch::Sm80 | SmArch::Sm86 | SmArch::Sm89 | SmArch::Sm120 | SmArch::Sm121
    )
}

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

/// Operating mode of the 4-for-1 parameterized H3 ViT Decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum H3DecoderMode {
    Video3d,
    Image2d,
    PH3Image3d,
}

impl H3DecoderMode {
    #[inline]
    pub const fn num_axes(self) -> usize {
        match self {
            Self::Video3d | Self::PH3Image3d => 3,
            Self::Image2d => 2,
        }
    }

    #[inline]
    pub const fn uses_conv3d_post_quant(self) -> bool {
        matches!(self, Self::Video3d | Self::PH3Image3d)
    }
}

/// Unified configuration covering all 4 MiniMax-H3 family decoders.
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
    pub tile_batch_size: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl H3ViTDecoderConfig {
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

    pub fn from_component(comp: &Component, mode: H3DecoderMode) -> Result<Self> {
        let mut cfg = match mode {
            H3DecoderMode::Video3d => Self::video_3d(),
            H3DecoderMode::Image2d => Self::image_2d(),
            H3DecoderMode::PH3Image3d => Self::ph3_image_3d(),
        };
        let json: serde_json::Value = comp
            .config_as()
            .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let get_u = |ks: &[&str]| {
            ks.iter().find_map(|k| json.get(*k).and_then(serde_json::Value::as_u64)).map(|v| v as usize)
        };
        let get_f = |ks: &[&str]| ks.iter().find_map(|k| json.get(*k).and_then(serde_json::Value::as_f64));
        let get_f32_vec = |k: &str| {
            json.get(k).and_then(serde_json::Value::as_array).and_then(|arr| {
                arr.iter().map(|v| v.as_f64().map(|x| x as f32)).collect::<Option<Vec<f32>>>()
            })
        };

        if let Some(v) = get_u(&["latent_channels"]) { cfg.latent_channels = v; }
        if let Some(v) = get_u(&["out_channels"]) { cfg.out_channels = v; }
        if let Some(v) = get_u(&["decoder_num_layers", "num_layers"]) { cfg.num_layers = v; }
        if let Some(v) = get_u(&["decoder_num_attention_heads", "num_attention_heads"]) { cfg.num_attention_heads = v; }
        if let Some(v) = get_u(&["decoder_attention_head_dim", "attention_head_dim"]) { cfg.attention_head_dim = v; }
        if let Some(v) = get_u(&["decoder_ffn_mult", "ffn_mult"]) { cfg.ffn_mult = v; }
        if let Some(v) = get_u(&["decoder_num_register_tokens", "num_register_tokens"]) { cfg.num_register_tokens = v; }
        if let Some(v) = get_f(&["decoder_rope_theta", "rope_theta"]) { cfg.rope_theta = v; }
        if let Some(v) = get_f(&["decoder_rope_dim_ratio", "rope_dim_ratio"]) { cfg.rope_dim_ratio = v as f32; }
        if let Some(v) = get_f(&["decoder_norm_eps", "norm_eps"]) { cfg.norm_eps = v as f32; }
        if let Some(v) = get_u(&["spatial_compression_ratio", "patch_size_s"]) {
            cfg.patch_size_s = v;
        } else if let Some(factors) = json.get("spatial_downsample_factors").and_then(serde_json::Value::as_array)
            && !factors.is_empty()
            && let Some(prod) = factors.iter().try_fold(1usize, |acc, v| {
                acc.checked_mul(usize::try_from(v.as_u64()?).ok()?)
            })
            && prod > 0
        {
            cfg.patch_size_s = prod;
        }
        if let Some(v) = get_u(&["patch_size_t"]) { cfg.patch_size_t = v; }
        if let Some(v) = get_u(&["clip_length"]) { cfg.clip_length = v; }
        if let Some(v) = get_u(&["token_drop"]) { cfg.token_drop = v; }
        if let Some(v) = get_f32_vec("latents_mean") { cfg.latents_mean = v; }
        if let Some(v) = get_f32_vec("latents_std") { cfg.latents_std = v; }

        let (mut max_blk, mut proj_in_dim, mut proj_out_dims, mut ff_down_dims) = (None, None, None, None);
        for t in &comp.tensors {
            if t.key == "decoder.proj_in.weight" && t.shape.len() == 2 {
                proj_in_dim = Some(t.shape[0] as usize);
                cfg.latent_channels = t.shape[1] as usize;
            } else if t.key == "decoder.proj_out.weight" && t.shape.len() == 2 {
                proj_out_dims = Some((t.shape[0] as usize, t.shape[1] as usize));
            } else if t.key == "decoder.register_tokens" {
                if t.shape.len() == 3 { cfg.num_register_tokens = t.shape[1] as usize; }
                else if t.shape.len() == 2 { cfg.num_register_tokens = t.shape[0] as usize; }
            } else if let Some(rest) = t.key.strip_prefix("decoder.transformer_blocks.")
                && let Some((idx_str, suffix)) = rest.split_once('.')
                && let Ok(idx) = idx_str.parse::<usize>()
            {
                max_blk = Some(max_blk.map_or(idx, |m: usize| m.max(idx)));
                if idx == 0 && suffix == "ff.net.2.weight" && t.shape.len() == 2 {
                    ff_down_dims = Some((t.shape[0] as usize, t.shape[1] as usize));
                }
            }
        }
        if let Some(m) = max_blk { cfg.num_layers = m + 1; }
        if let Some(dim) = proj_in_dim {
            if cfg.attention_head_dim == 0 || !dim.is_multiple_of(cfg.attention_head_dim) {
                return Err(MinimaxH3Error::Config(format!(
                    "decoder.proj_in.weight dim ({dim}) not divisible by head_dim ({})",
                    cfg.attention_head_dim
                )));
            }
            cfg.num_attention_heads = dim / cfg.attention_head_dim;
        }
        if let Some((dim, ffn_dim)) = ff_down_dims && dim > 0 && ffn_dim.is_multiple_of(dim) {
            cfg.ffn_mult = ffn_dim / dim;
        }
        cfg.validate()?;

        if let Some((out_dim, in_dim)) = proj_out_dims {
            if in_dim != cfg.dim() {
                return Err(MinimaxH3Error::Config(format!(
                    "H3ViTDecoderConfig ({:?}): component `{}` decoder.proj_out.weight in_dim {in_dim} != expected {}",
                    cfg.mode, comp.name, cfg.dim()
                )));
            }
            let expected_out = cfg.proj_out_dim();
            if out_dim != expected_out {
                let per_frame = cfg.out_channels * cfg.patch_size_s * cfg.patch_size_s;
                let inferred_pt = (per_frame > 0 && out_dim.is_multiple_of(per_frame)).then_some(out_dim / per_frame);
                let hint = if cfg.mode == H3DecoderMode::Image2d && inferred_pt == Some(TEMPORAL_RATIO) {
                    format!("; looks like a 3D `video_vae` checkpoint (patch_size_t = {TEMPORAL_RATIO}) was passed to H3DecoderMode::Image2d")
                } else {
                    String::new()
                };
                return Err(MinimaxH3Error::Config(format!(
                    "H3ViTDecoderConfig ({:?}): component `{}` decoder.proj_out.weight out_dim {out_dim} != expected {expected_out}{hint}",
                    cfg.mode, comp.name
                )));
            }
        }
        Ok(cfg)
    }

    #[inline] pub fn dim(&self) -> usize { self.num_attention_heads * self.attention_head_dim }
    #[inline] pub fn ffn_dim(&self) -> usize { self.dim() * self.ffn_mult }
    #[inline] pub fn rotary_dim(&self) -> usize {
        (f64::from(self.attention_head_dim as u32) * f64::from(self.rope_dim_ratio)).round() as usize
    }
    #[inline] pub fn num_suffix_tokens(&self) -> usize { self.num_register_tokens + 1 }
    #[inline] pub fn proj_out_dim(&self) -> usize {
        self.out_channels * self.patch_size_t * self.patch_size_s * self.patch_size_s
    }
    #[inline]
    pub const fn temporal_window_latents(&self) -> usize {
        if self.patch_size_t == 0 { return 1; }
        let chunk = self.clip_length.div_ceil(self.patch_size_t);
        if chunk == 0 { return 1; }
        let overlap = (chunk - (self.token_drop % chunk)) % chunk;
        chunk + overlap
    }

    pub fn validate(&self) -> Result<()> {
        if self.latent_channels == 0 || self.out_channels == 0 || self.num_layers == 0
            || self.num_attention_heads == 0 || self.attention_head_dim == 0 || self.ffn_mult == 0
            || self.patch_size_t == 0 || self.patch_size_s == 0
            || self.tile_size == 0 || self.tile_batch_size == 0
        {
            return Err(MinimaxH3Error::Config(
                "H3ViTDecoderConfig dimensions, layers, patch sizes, and tile_batch_size must be positive".into(),
            ));
        }
        if self.mode == H3DecoderMode::Image2d && self.patch_size_t != 1 {
            return Err(MinimaxH3Error::Config("Image2d mode requires patch_size_t == 1".into()));
        }
        let num_axes = self.mode.num_axes();
        let rdim = self.rotary_dim();
        if rdim == 0 || rdim > self.attention_head_dim || !rdim.is_multiple_of(2 * num_axes) {
            return Err(MinimaxH3Error::Config(format!(
                "H3ViTDecoderConfig rotary_dim ({rdim}) invalid for head_dim {} and {num_axes} axes",
                self.attention_head_dim
            )));
        }
        if self.latents_mean.len() != self.latent_channels || self.latents_std.len() != self.latent_channels {
            return Err(MinimaxH3Error::Config(
                "H3ViTDecoderConfig latents_mean/std lengths must match latent_channels".into(),
            ));
        }
        Ok(())
    }

    pub fn latent_stats(&self) -> Result<LatentStats> {
        LatentStats::new(self.latents_mean.clone(), self.latents_std.clone()).map_err(Into::into)
    }
}

/// One emitted chunk of interleaved `RGB8` frames (`[num_frames, height, width, 3]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgb8FrameChunk {
    pub num_frames: usize,
    pub height: usize,
    pub width: usize,
    pub data: Vec<u8>,
}

/// Maximum tile batch size permitted on high-VRAM datacenter GPUs (allows 1080p 60-tile grids
/// to execute in a single CUDA Graph capture/launch on 80 GB H100 instead of splitting `[32, 28]`).
pub const H3_VAE_MAX_TILE_BATCH_SIZE: usize = 64;

pub fn resolve_h3_vae_tile_batch_size(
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
        ((scratch_budget / per_tile_bytes) as usize).clamp(min_batch, H3_VAE_MAX_TILE_BATCH_SIZE)
    } else {
        min_batch
    };
    let tiles = tiles.max(1);
    let max_batch = raw_batch.max(1).min(tiles);
    // Balance multi-chunk splits evenly (e.g. `28` tiles with `max_batch = 16` -> `[14, 14]`
    // instead of `[16, 12]`) so every chunk shares ONE graph shape, ONE `CompiledPlan`, and ONE
    // captured CUDA Graph without increasing launch count or exceeding `max_batch`.
    let chunks = tiles.div_ceil(max_batch);
    tiles.div_ceil(chunks).min(max_batch).max(1)
}

pub fn estimate_h3_video_decode_working_set_bytes(
    cfg: &H3ViTDecoderConfig,
    pix_h: usize,
    pix_w: usize,
    plan: H3SpatialDecodePlan,
    free_vram_bytes: u64,
) -> u64 {
    const MIB: u64 = 1024 * 1024;
    let ratio = cfg.patch_size_s.max(1);
    let (safe_h, safe_w) = (pix_h.max(ratio), pix_w.max(ratio));
    let (num_tiles, max_th, max_tw) = match plan {
        H3SpatialDecodePlan::Untiled => (1, safe_h, safe_w),
        H3SpatialDecodePlan::Tiled { tile_size, min_overlap } => {
            match TileGridPlan::build(safe_h, safe_w, tile_size, min_overlap, ratio) {
                Ok(g) => (
                    g.num_tiles().max(1),
                    g.y.lengths.iter().copied().max().unwrap_or(safe_h),
                    g.x.lengths.iter().copied().max().unwrap_or(safe_w),
                ),
                Err(_) => (1, safe_h, safe_w),
            }
        }
    };
    let seq_len = (cfg.temporal_window_latents().max(1) as u64)
        * (max_th.div_ceil(ratio).max(1) as u64)
        * (max_tw.div_ceil(ratio).max(1) as u64)
        + cfg.num_suffix_tokens() as u64;
    let (dim, ffn_dim) = (cfg.dim() as u64, cfg.ffn_dim() as u64);
    let eff_batch = resolve_h3_vae_tile_batch_size(cfg, seq_len as usize, num_tiles, free_vram_bytes) as u64;
    let hidden_bytes = (num_tiles as u64) * seq_len * dim * 2;
    let scratch_bytes = eff_batch * seq_len * (dim * 4 + ffn_dim * 3) * 2;
    let clip_bytes = (cfg.clip_length.max(cfg.patch_size_t).max(1) as u64)
        * (safe_h as u64)
        * (safe_w as u64)
        * (cfg.out_channels.max(3) as u64)
        * 6;
    hidden_bytes.saturating_add(scratch_bytes).saturating_add(clip_bytes).saturating_mul(2).saturating_add(512 * MIB)
}

pub fn select_h3_video_decode_tiling(
    cfg: &H3ViTDecoderConfig,
    pix_h: usize,
    pix_w: usize,
    _free_vram_bytes: u64,
) -> H3SpatialDecodePlan {
    if pix_h <= cfg.tile_size && pix_w <= cfg.tile_size {
        H3SpatialDecodePlan::Untiled
    } else {
        H3SpatialDecodePlan::Tiled {
            tile_size: cfg.tile_size,
            min_overlap: cfg.min_overlap,
        }
    }
}

/// Build exact partial SplitHalf RoPE `(cos, sin)` tables of shape `[seq_len, rotary_dim / 2]`
/// where `seq_len = frames * height * width + cfg.num_suffix_tokens()`. Trailing suffix rows carry
/// `(cos = 1.0, sin = 0.0)` so register + zero-CLS tokens pass through `ops.rope` unrotated.
pub fn build_h3_vit_decoder_rope_tables(
    cfg: &H3ViTDecoderConfig,
    frames: usize,
    height: usize,
    width: usize,
) -> (Vec<f32>, Vec<f32>, usize) {
    let num_axes = cfg.mode.num_axes();
    let rotary_dim = cfg.rotary_dim();
    let freqs_per_axis = rotary_dim / (2 * num_axes);
    let half = rotary_dim / 2;
    let two_pi = 2.0 * std::f64::consts::PI;

    let inv_freq: Vec<f64> = (0..freqs_per_axis)
        .map(|k| 1.0 / cfg.rope_theta.powf(((2 * num_axes * k) as f64) / (rotary_dim as f64)))
        .collect();
    let h_coords: Vec<f64> = (0..height).map(|i| 2.0 * ((i as f64 + 0.5) / height as f64) - 1.0).collect();
    let w_coords: Vec<f64> = (0..width).map(|i| 2.0 * ((i as f64 + 0.5) / width as f64) - 1.0).collect();

    let num_patches = match cfg.mode {
        H3DecoderMode::Image2d => height * width,
        H3DecoderMode::Video3d | H3DecoderMode::PH3Image3d => frames * height * width,
    };
    let seq_len = num_patches + cfg.num_suffix_tokens();
    let mut cos_v = Vec::with_capacity(seq_len * half);
    let mut sin_v = Vec::with_capacity(seq_len * half);

    match cfg.mode {
        H3DecoderMode::Image2d => {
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
        }
        H3DecoderMode::Video3d | H3DecoderMode::PH3Image3d => {
            let t_coords: Vec<f64> = match cfg.mode {
                H3DecoderMode::Video3d => (0..frames).map(|t| 2.0 * ((t as f64 + 0.5) / frames as f64) - 1.0).collect(),
                H3DecoderMode::PH3Image3d => vec![PH3_IMAGE_FRAME_POSITION; frames],
                H3DecoderMode::Image2d => unreachable!(),
            };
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
        }
    }
    // Identity rotation (cos=1, sin=0) on trailing suffix tokens.
    cos_v.resize(seq_len * half, 1.0);
    sin_v.resize(seq_len * half, 0.0);
    (cos_v, sin_v, half)
}

/// Pure stateless `Ops<'g>` forward pass for one MiniMax-H3 ViT Decoder tile batch.
///
/// - `Video3d` / `PH3Image3d`: `[tiles, C, T, H, W]` -> `[tiles, out_c, T*pt, H*ps, W*ps]`
/// - `Image2d`: `[tiles, C, H, W]` -> `[tiles, out_c, H*ps, W*ps]`
pub fn forward_h3_vit_decoder_tiles<'g>(
    ops: &Ops<'g>,
    cfg: &H3ViTDecoderConfig,
    tiles_latent: Value<'g>,
    rope_cos: Value<'g>,
    rope_sin: Value<'g>,
    zero_cls: Value<'g>,
) -> AuthorResult<Value<'g>> {
    let sh = ops.shape(tiles_latent)?;
    let act_dtype = ops.dtype(tiles_latent)?;
    let (tiles, channels, frames, height, width) = match cfg.mode {
        H3DecoderMode::Image2d => (sh[0], sh[1], 1usize, sh[2], sh[3]),
        H3DecoderMode::Video3d | H3DecoderMode::PH3Image3d => (sh[0], sh[1], sh[2], sh[3], sh[4]),
    };
    let dim = cfg.dim();
    let heads = cfg.num_attention_heads;
    let head_dim = cfg.attention_head_dim;
    let ffn_dim = cfg.ffn_dim();
    let num_patches = frames * height * width;
    let seq_len = num_patches + cfg.num_suffix_tokens();
    let rope_theta = cfg.rope_theta as f32;

    let x = if cfg.mode.uses_conv3d_post_quant() {
        ops.conv3d_grouped(
            "post_quant_conv",
            tiles_latent,
            channels,
            [1, 1, 1],
            [1, 1, 1],
            [0, 0, 0],
            1,
            BiasMode::Required,
        )?
    } else {
        ops.conv2d_grouped(
            "post_quant_conv",
            tiles_latent,
            channels,
            [1, 1],
            [1, 1],
            [0, 0],
            1,
            BiasMode::Required,
        )?
    };
    let x_4d = ops.reshape(x, [tiles, channels, frames * height, width])?;
    let tokens = ops.reshape(ops.permute(x_4d, &[0, 2, 3, 1])?, [tiles, num_patches, channels])?;

    let dec = ops.sub("decoder");
    let patch_hidden = crate::runner::linear_auto_cast(&dec, "proj_in", tokens, dim, BiasMode::Required)?;
    let patch_hidden = if ops.dtype(patch_hidden)? != act_dtype {
        ops.cast(patch_hidden, act_dtype)?
    } else {
        patch_hidden
    };
    let reg = dec.weight_tensor_cast("register_tokens", &[1, cfg.num_register_tokens, dim], act_dtype)?;
    let suffix_1 = dec.concat(&[reg, zero_cls], 1)?;
    let suffix_tiled = if tiles == 1 {
        suffix_1
    } else {
        dec.expand(suffix_1, &[tiles, cfg.num_suffix_tokens(), dim])?
    };
    let mut h = dec.concat(&[patch_hidden, suffix_tiled], 1)?;

    for i in 0..cfg.num_layers {
        h = dec.block(i, "transformer_blocks", |blk| {
            let n1 = blk.rms_norm_weighted("norm1", h, cfg.norm_eps)?;
            let attn = blk.sub("attn");
            let q = blk.reshape(attn.linear_bias("to_q", n1, dim)?, [tiles, seq_len, heads, head_dim])?;
            let k = blk.reshape(attn.linear_bias("to_k", n1, dim)?, [tiles, seq_len, heads, head_dim])?;
            let v = blk.reshape(attn.linear_bias("to_v", n1, dim)?, [tiles, seq_len, heads, head_dim])?;
            let q = blk.rope(attn.rms_norm("norm_q", q, cfg.norm_eps)?, rope_cos, rope_sin, false, rope_theta)?;
            let k = blk.rope(attn.rms_norm("norm_k", k, cfg.norm_eps)?, rope_cos, rope_sin, false, rope_theta)?;
            let sdpa = blk.reshape(
                attn.attention(q, &[(k, v)], &Attn::new(heads, heads, head_dim))?,
                [tiles, seq_len, dim],
            )?;
            let attn_out = attn.sub("to_out").linear_bias("0", sdpa, dim)?;
            let scale1 = blk.weight_tensor_cast("scale1", &[dim], act_dtype)?;
            let scale1 = if tiles > 1 {
                blk.expand(blk.reshape(scale1, [1, dim])?, &[tiles, dim])?
            } else {
                scale1
            };
            let h1 = blk.gate_residual(h, attn_out, scale1, Rows::PerBatch, GateMode::Linear)?;

            let n2 = blk.rms_norm_weighted("norm2", h1, cfg.norm_eps)?;
            let proj = blk.sub("ff.net.0").linear_bias("proj", n2, 2 * ffn_dim)?;
            // Value-first SwiGLU: fuse directly into `CozyInt8Prologue::ACT_SWIGLU` on BF16/INT8!
            let ff_out = if act_dtype == DType::Bf16 {
                blk.sub("ff.net")
                    .swiglu_linear("2", proj, false, dim, BiasMode::Required)?
            } else {
                let up = blk.slice(proj, 2, 0, ffn_dim)?;
                let gate = blk.slice(proj, 2, ffn_dim, ffn_dim)?;
                blk.sub("ff.net").linear_bias("2", blk.silu_mul(gate, up)?, dim)?
            };
            let scale2 = blk.weight_tensor_cast("scale2", &[dim], act_dtype)?;
            let scale2 = if tiles > 1 {
                blk.expand(blk.reshape(scale2, [1, dim])?, &[tiles, dim])?
            } else {
                scale2
            };
            blk.gate_residual(h1, ff_out, scale2, Rows::PerBatch, GateMode::Linear)
        })?;
    }

    let patch_h = dec.slice(h, 1, 0, num_patches)?;
    let normed = dec.layer_norm("norm_out", patch_h, cfg.norm_eps, true)?;
    let projected = crate::runner::linear_auto_cast(
        &dec,
        "proj_out",
        normed,
        cfg.proj_out_dim(),
        BiasMode::Required,
    )?;

    let (out_c, pt, ps) = (cfg.out_channels, cfg.patch_size_t, cfg.patch_size_s);
    let s1 = ops.permute(
        ops.reshape(projected, [tiles, frames, height * width, out_c, pt, ps * ps])?,
        &[0, 3, 1, 4, 2, 5],
    )?;
    let s2 = ops.permute(
        ops.reshape(s1, [tiles * out_c * frames * pt, height, width, ps, ps])?,
        &[0, 1, 3, 2, 4],
    )?;
    if cfg.mode == H3DecoderMode::Image2d {
        ops.reshape(s2, [tiles, out_c, height * ps, width * ps])
    } else {
        ops.reshape(s2, [tiles, out_c, frames * pt, height * ps, width * ps])
    }
}

/// Reusable per-window constant device inputs (3D RoPE `cos`/`sin` tables + `zero_cls` token)
/// cached across all temporal windows of identical `(frames, height, width, act_dtype)` so
/// 5s–15s streaming video decode builds & uploads them once instead of 7–21× (`cr-469` Phase 2).
struct CachedVaeWindowConst<'r> {
    key: (usize, usize, usize, DType),
    cos_dev: Tensor<'r>,
    sin_dev: Tensor<'r>,
    zero_cls_dev: Tensor<'r>,
}

#[derive(Default)]
struct H3DecodePhaseAcc {
    /// CPU graph-record / cache-lookup / async GPU kernel enqueue time (`req.compute`).
    gpu_submit_ms: f64,
    /// Blocking GPU stream completion + D2H readback wait (`req.readback`, dominated on CUDA by
    /// the asynchronous 36-layer ViT GPU compute kernels enqueued by `req.compute`).
    gpu_exec_and_readback_ms: f64,
    stitch_ms: f64,
    rgb8_ms: f64,
    windows: usize,
    eff_batch: usize,
    const_cache_hits: usize,
}

#[allow(clippy::too_many_arguments)]
async fn run_decoder_tiles_batch_host<'r>(
    req: &mut Request<'r>,
    slot: &str,
    cfg: &H3ViTDecoderConfig,
    tiles_f32: &[f32],
    tile_shape: &[usize],
    act_dtype: DType,
    free_vram_bytes: u64,
    const_cache: &mut Option<CachedVaeWindowConst<'r>>,
    acc: &mut H3DecodePhaseAcc,
) -> Result<HostTensor> {
    let (tiles, frames, height, width) = match cfg.mode {
        H3DecoderMode::Image2d => (tile_shape[0], 1usize, tile_shape[2], tile_shape[3]),
        H3DecoderMode::Video3d | H3DecoderMode::PH3Image3d => {
            (tile_shape[0], tile_shape[2], tile_shape[3], tile_shape[4])
        }
    };
    let seq_len = frames * height * width + cfg.num_suffix_tokens();
    let eff_batch = resolve_h3_vae_tile_batch_size(cfg, seq_len, tiles, free_vram_bytes);
    acc.eff_batch = eff_batch;

    let const_key = (frames, height, width, act_dtype);
    let hit = const_cache.as_ref().is_some_and(|c| c.key == const_key);
    if hit {
        acc.const_cache_hits += 1;
    } else {
        let (cos_f32, sin_f32, half) = build_h3_vit_decoder_rope_tables(cfg, frames, height, width);
        let cos_dev = req
            .import(HostTensor::from_f32(&cos_f32, vec![seq_len, half])?)
            .await?;
        let sin_dev = req
            .import(HostTensor::from_f32(&sin_f32, vec![seq_len, half])?)
            .await?;
        let zero_cls_dev = req
            .import(HostTensor::from_f32_as(
                &vec![0.0f32; cfg.dim()],
                vec![1, 1, cfg.dim()],
                act_dtype,
            )?)
            .await?;
        *const_cache = Some(CachedVaeWindowConst {
            key: const_key,
            cos_dev,
            sin_dev,
            zero_cls_dev,
        });
    }
    let cached = const_cache.as_ref().expect("populated above");
    let cos_dev = &cached.cos_dev;
    let sin_dev = &cached.sin_dev;
    let zero_cls_dev = &cached.zero_cls_dev;

    let slot_owned = slot.to_owned();
    if tiles <= eff_batch {
        let in_dev = req
            .import(HostTensor::from_f32_as(tiles_f32, tile_shape.to_vec(), act_dtype)?)
            .await?;
        let t_submit = Instant::now();
        let out_dev = req
            .compute(&(&in_dev, cos_dev, sin_dev, zero_cls_dev), |ops, (x, c, s, cls)| {
                let scoped = ops.slot(&slot_owned)?;
                forward_h3_vit_decoder_tiles(&scoped, cfg, x, c, s, cls)
            })
            .await?;
        acc.gpu_submit_ms += t_submit.elapsed().as_secs_f64() * 1000.0;
        let t_rb = Instant::now();
        let host = req.readback(&out_dev).await?;
        acc.gpu_exec_and_readback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
        return Ok(host);
    }

    let mut raw16_concat: Vec<u8> = Vec::new();
    let mut raw16_shape: Option<Vec<usize>> = None;
    let mut raw16_dtype: Option<DType> = None;
    let mut chunks: Vec<(Vec<f32>, Vec<usize>)> = Vec::new();
    let mut all_16bit = true;
    let mut start = 0usize;
    while start < tiles {
        let len = (tiles - start).min(eff_batch);
        let (sub_buf, sub_sh) = slice_axis_f32(tiles_f32, tile_shape, 0, start, len)?;
        let in_dev = req
            .import(HostTensor::from_f32_as(&sub_buf, sub_sh, act_dtype)?)
            .await?;
        let t_submit = Instant::now();
        let out_dev = req
            .compute(&(&in_dev, cos_dev, sin_dev, zero_cls_dev), |ops, (x, c, s, cls)| {
                let scoped = ops.slot(&slot_owned)?;
                forward_h3_vit_decoder_tiles(&scoped, cfg, x, c, s, cls)
            })
            .await?;
        acc.gpu_submit_ms += t_submit.elapsed().as_secs_f64() * 1000.0;
        let t_rb = Instant::now();
        let host = req.readback(&out_dev).await?;
        acc.gpu_exec_and_readback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
        let hdt = host.dtype();
        let matches_16bit = matches!(hdt, DType::Bf16 | DType::Fp16)
            && raw16_dtype.is_none_or(|prev| prev == hdt);
        if all_16bit && matches_16bit {
            raw16_dtype = Some(hdt);
            raw16_concat.extend_from_slice(host.bytes());
            match &mut raw16_shape {
                Some(sh) => sh[0] += host.shape()[0],
                None => raw16_shape = Some(host.shape().to_vec()),
            }
        } else {
            all_16bit = false;
            let f32s = host.to_f32()?;
            chunks.push((f32s, host.shape().to_vec()));
        }
        start += len;
    }
    if all_16bit
        && let (Some(sh), Some(dt)) = (raw16_shape, raw16_dtype)
    {
        return Ok(HostTensor::from_raw(TensorDesc::contiguous(sh, dt), raw16_concat)?);
    }
    let refs: Vec<(&[f32], &[usize])> = chunks.iter().map(|(d, s)| (d.as_slice(), s.as_slice())).collect();
    let (cat_f32, cat_sh) = concat_axis_f32(&refs, 0)?;
    HostTensor::from_f32(&cat_f32, cat_sh).map_err(|e| MinimaxH3Error::Runtime(e.to_string()))
}

#[allow(clippy::too_many_arguments)]
async fn decode_clip_f32<'r>(
    req: &mut Request<'r>,
    slot: &str,
    cfg: &H3ViTDecoderConfig,
    z_denorm: &[f32],
    shape: &[usize],
    act_dtype: DType,
    plan: H3SpatialDecodePlan,
    free_vram_bytes: u64,
    const_cache: &mut Option<CachedVaeWindowConst<'r>>,
    acc: &mut H3DecodePhaseAcc,
) -> Result<(Vec<f32>, Vec<usize>)> {
    let (tile_size, min_overlap) = match plan {
        H3SpatialDecodePlan::Untiled => {
            let h = run_decoder_tiles_batch_host(
                req,
                slot,
                cfg,
                z_denorm,
                shape,
                act_dtype,
                free_vram_bytes,
                const_cache,
                acc,
            )
            .await?;
            return Ok((h.to_f32().map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?, h.shape().to_vec()));
        }
        H3SpatialDecodePlan::Tiled { tile_size, min_overlap } => (tile_size, min_overlap),
    };
    let batch = shape[0];
    let ratio = cfg.patch_size_s;
    let pix_h = shape[shape.len() - 2] * ratio;
    let pix_w = shape[shape.len() - 1] * ratio;
    let grid = TileGridPlan::build(pix_h, pix_w, tile_size, min_overlap, ratio)?;
    if grid.num_tiles() == 1 {
        let h = run_decoder_tiles_batch_host(
            req,
            slot,
            cfg,
            z_denorm,
            shape,
            act_dtype,
            free_vram_bytes,
            const_cache,
            acc,
        )
        .await?;
        return Ok((h.to_f32().map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?, h.shape().to_vec()));
    }

    let mut flat_tiles = Vec::with_capacity(grid.num_tiles());
    for (&ys, &yl) in grid.y.starts.iter().zip(grid.y.lengths.iter()) {
        for (&xs, &xl) in grid.x.starts.iter().zip(grid.x.lengths.iter()) {
            let (yt, ysh) = slice_axis_f32(z_denorm, shape, -2, ys / ratio, yl / ratio)?;
            flat_tiles.push(slice_axis_f32(&yt, &ysh, -1, xs / ratio, xl / ratio)?);
        }
    }

    if grid.all_tiles_same_size() {
        let refs: Vec<(&[f32], &[usize])> = flat_tiles.iter().map(|(d, s)| (d.as_slice(), s.as_slice())).collect();
        let (batched, bsh) = concat_axis_f32(&refs, 0)?;
        let out_h = run_decoder_tiles_batch_host(
            req,
            slot,
            cfg,
            &batched,
            &bsh,
            act_dtype,
            free_vram_bytes,
            const_cache,
            acc,
        )
        .await?;
        let t_stitch = Instant::now();
        let stitched = if batch == 1 && matches!(out_h.dtype(), DType::Bf16 | DType::Fp16) {
            stitch_batched_tiles_16bit_to_ncthw_f32(
                out_h.bytes(),
                out_h.dtype() == DType::Fp16,
                out_h.shape(),
                grid.num_rows(),
                grid.num_cols(),
                &grid.y.overlaps,
                &grid.x.overlaps,
            )?
        } else {
            let out_f32 = out_h.to_f32().map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?;
            let out_sh = out_h.shape().to_vec();
            let mut split = Vec::with_capacity(flat_tiles.len());
            for i in 0..flat_tiles.len() {
                split.push(slice_axis_f32(&out_f32, &out_sh, 0, i * batch, batch)?);
            }
            let num_cols = grid.num_cols();
            let mut rows = Vec::with_capacity(grid.num_rows());
            for r in 0..grid.num_rows() {
                rows.push(split[r * num_cols..(r + 1) * num_cols].to_vec());
            }
            stitch_tiles_f32(&rows, &grid.y.overlaps, &grid.x.overlaps)?
        };
        acc.stitch_ms += t_stitch.elapsed().as_secs_f64() * 1000.0;
        return Ok(stitched);
    }

    let mut decoded_tiles = Vec::with_capacity(flat_tiles.len());
    for (td, ts) in &flat_tiles {
        let h = run_decoder_tiles_batch_host(
            req,
            slot,
            cfg,
            td,
            ts,
            act_dtype,
            free_vram_bytes,
            const_cache,
            acc,
        )
        .await?;
        decoded_tiles.push((h.to_f32().map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?, h.shape().to_vec()));
    }
    let t_stitch = Instant::now();
    let num_cols = grid.num_cols();
    let mut rows = Vec::with_capacity(grid.num_rows());
    for r in 0..grid.num_rows() {
        rows.push(decoded_tiles[r * num_cols..(r + 1) * num_cols].to_vec());
    }
    let stitched = stitch_tiles_f32(&rows, &grid.y.overlaps, &grid.x.overlaps)?;
    acc.stitch_ms += t_stitch.elapsed().as_secs_f64() * 1000.0;
    Ok(stitched)
}

/// End-to-end streaming video decode from **normalized** `[1, 24, T_lat, H, W]` latents directly to
/// interleaved `RGB8` [`Rgb8FrameChunk`] buffers.
#[allow(clippy::too_many_arguments)]
pub async fn decode_h3_vit_video_streaming_rgb8(
    req: &mut Request<'_>,
    slot: &str,
    cfg: &H3ViTDecoderConfig,
    z_normalized: &[f32],
    shape: [usize; 5],
    act_dtype: DType,
    spatial_plan: H3SpatialDecodePlan,
    free_vram_bytes: u64,
    mut on_frames: impl FnMut(Rgb8FrameChunk) -> Result<()>,
) -> Result<usize> {
    if cfg.mode != H3DecoderMode::Video3d || shape[0] != 1 {
        return Err(MinimaxH3Error::Config(
            "decode_h3_vit_video_streaming_rgb8 requires Video3d mode and batch == 1".into(),
        ));
    }
    let t_start = Instant::now();
    let mut z_denorm = z_normalized.to_vec();
    cfg.latent_stats()?.denormalize_slice_in_place(&mut z_denorm, 1)?;

    let num_latents = shape[2];
    let plan = TemporalDecodePlan::with_params(num_latents, cfg.clip_length, cfg.patch_size_t, cfg.token_drop)?;
    let (z_padded, z_pad_sh) = if plan.pad_tokens > 0 {
        let (last, last_sh) = slice_axis_f32(&z_denorm, &shape, 2, num_latents - 1, 1)?;
        let mut parts: Vec<(&[f32], &[usize])> = Vec::with_capacity(1 + plan.pad_tokens);
        parts.push((&z_denorm, &shape));
        for _ in 0..plan.pad_tokens {
            parts.push((&last, &last_sh));
        }
        concat_axis_f32(&parts, 2)?
    } else {
        (z_denorm, shape.to_vec())
    };

    let mut emitted_frames = 0usize;
    let num_sub = usize::from(plan.token_drop > 0) + 1;
    let mut acc = H3DecodePhaseAcc::default();
    let mut window_const_cache = None;

    // Fast pipelined path for uniform canonical tiled 3D decode: run GPU decode + D2H readback on
    // the main thread while a dedicated background CPU worker runs Rayon 16-bit spatial stitch +
    // temporal overlap cross-fade + ImageNet RGB8 conversion concurrently with the NEXT window's
    // GPU compute (`~8s` hidden on 15s, `~2.3s` hidden on 5s)!
    let pipelined_grid = match spatial_plan {
        H3SpatialDecodePlan::Tiled {
            tile_size,
            min_overlap,
        } => {
            let ratio = cfg.patch_size_s;
            let pix_h = z_pad_sh[3] * ratio;
            let pix_w = z_pad_sh[4] * ratio;
            TileGridPlan::build(pix_h, pix_w, tile_size, min_overlap, ratio)
                .ok()
                .filter(|g| g.num_tiles() > 1 && g.all_tiles_same_size())
        }
        H3SpatialDecodePlan::Untiled => None,
    };

    if let Some(grid) = pipelined_grid {
        let ratio = cfg.patch_size_s;
        let num_rows = grid.num_rows();
        let num_cols = grid.num_cols();
        let y_overlaps = grid.y.overlaps.clone();
        let x_overlaps = grid.x.overlaps.clone();
        let plan_worker = plan.clone();

        let (tx_in, rx_in) = std::sync::mpsc::sync_channel::<HostTensor>(1);
        let (tx_out, rx_out) =
            std::sync::mpsc::sync_channel::<Result<(Vec<Rgb8FrameChunk>, f64, f64)>>(2);

        let worker = std::thread::spawn(move || {
            let mut prev_overlap: Option<(Vec<f32>, Vec<usize>)> = None;
            let mut worker_emitted = 0usize;
            while let Ok(out_h) = rx_in.recv() {
                let res = (|| -> Result<(Vec<Rgb8FrameChunk>, f64, f64)> {
                    let t_st = Instant::now();
                    let (clip, clip_sh) = if matches!(out_h.dtype(), DType::Bf16 | DType::Fp16) {
                        stitch_batched_tiles_16bit_to_ncthw_f32(
                            out_h.bytes(),
                            out_h.dtype() == DType::Fp16,
                            out_h.shape(),
                            num_rows,
                            num_cols,
                            &y_overlaps,
                            &x_overlaps,
                        )?
                    } else {
                        let out_f32 = out_h
                            .to_f32()
                            .map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?;
                        let out_sh = out_h.shape().to_vec();
                        let mut rows = Vec::with_capacity(num_rows);
                        for r in 0..num_rows {
                            let mut row = Vec::with_capacity(num_cols);
                            for c in 0..num_cols {
                                row.push(slice_axis_f32(&out_f32, &out_sh, 0, r * num_cols + c, 1)?);
                            }
                            rows.push(row);
                        }
                        stitch_tiles_f32(&rows, &y_overlaps, &x_overlaps)?
                    };
                    let st_ms = t_st.elapsed().as_secs_f64() * 1000.0;

                    let t_rgb = Instant::now();
                    let mut chunks = Vec::new();
                    let clip_t = clip_sh[2];
                    for j in 0..num_sub {
                        let f_start = j * plan_worker.chunk_num_frames;
                        let f_end = (f_start + plan_worker.chunk_num_frames).min(clip_t);
                        let raw_len = f_end.saturating_sub(f_start);
                        if raw_len <= plan_worker.frame_pre_padding {
                            continue;
                        }
                        let trimmed = slice_axis_f32(
                            &clip,
                            &clip_sh,
                            2,
                            f_start + plan_worker.frame_pre_padding,
                            raw_len - plan_worker.frame_pre_padding,
                        )?;
                        if j == 0 {
                            let piece = match prev_overlap.take() {
                                Some((ov_buf, ov_sh)) => blend_f32(
                                    &ov_buf,
                                    &ov_sh,
                                    &trimmed.0,
                                    &trimmed.1,
                                    plan_worker.frame_overlap,
                                    -3,
                                )?,
                                None => trimmed,
                            };
                            let rem = plan_worker.output_frames.saturating_sub(worker_emitted);
                            if rem > 0 {
                                let pt = piece.1[2];
                                let take = pt.min(rem);
                                let ready = if take == pt {
                                    piece
                                } else {
                                    slice_axis_f32(&piece.0, &piece.1, 2, 0, take)?
                                };
                                let (t, h, w) = (ready.1[2], ready.1[3], ready.1[4]);
                                let rgb8 = denormalize_ncthw_to_rgb8_frames(&ready.0, t, h, w)?;
                                worker_emitted += t;
                                chunks.push(Rgb8FrameChunk {
                                    num_frames: t,
                                    height: h,
                                    width: w,
                                    data: rgb8,
                                });
                            }
                        } else {
                            prev_overlap = Some(trimmed);
                        }
                    }
                    let rgb_ms = t_rgb.elapsed().as_secs_f64() * 1000.0;
                    Ok((chunks, st_ms, rgb_ms))
                })();
                if tx_out.send(res).is_err() {
                    return;
                }
            }
            if let Some((ov_buf, ov_sh)) = prev_overlap.take() {
                let rem = plan_worker.output_frames.saturating_sub(worker_emitted);
                if rem > 0 {
                    let res = (|| -> Result<(Vec<Rgb8FrameChunk>, f64, f64)> {
                        let t_rgb = Instant::now();
                        let take = ov_sh[2].min(rem);
                        let ready = if take == ov_sh[2] {
                            (ov_buf, ov_sh)
                        } else {
                            slice_axis_f32(&ov_buf, &ov_sh, 2, 0, take)?
                        };
                        let (t, h, w) = (ready.1[2], ready.1[3], ready.1[4]);
                        let rgb8 = denormalize_ncthw_to_rgb8_frames(&ready.0, t, h, w)?;
                        let rgb_ms = t_rgb.elapsed().as_secs_f64() * 1000.0;
                        Ok((
                            vec![Rgb8FrameChunk {
                                num_frames: t,
                                height: h,
                                width: w,
                                data: rgb8,
                            }],
                            0.0,
                            rgb_ms,
                        ))
                    })();
                    let _ = tx_out.send(res);
                }
            }
        });

        let mut first_err: Option<MinimaxH3Error> = None;
        for win in &plan.windows {
            while let Ok(item) = rx_out.try_recv() {
                match item {
                    Ok((chunks, st_ms, rgb_ms)) => {
                        acc.stitch_ms += st_ms;
                        acc.rgb8_ms += rgb_ms;
                        for ch in chunks {
                            emitted_frames += ch.num_frames;
                            if let Err(e) = on_frames(ch) {
                                first_err = Some(e);
                                break;
                            }
                        }
                    }
                    Err(e) => {
                        first_err = Some(e);
                    }
                }
                if first_err.is_some() {
                    break;
                }
            }
            if first_err.is_some() {
                break;
            }
            acc.windows += 1;
            let (z_win, z_win_sh) =
                slice_axis_f32(&z_padded, &z_pad_sh, 2, win.latent_start, win.latent_len())?;
            let mut flat_tiles = Vec::with_capacity(grid.num_tiles());
            for (&ys, &yl) in grid.y.starts.iter().zip(grid.y.lengths.iter()) {
                for (&xs, &xl) in grid.x.starts.iter().zip(grid.x.lengths.iter()) {
                    let (yt, ysh) = slice_axis_f32(&z_win, &z_win_sh, -2, ys / ratio, yl / ratio)?;
                    flat_tiles.push(slice_axis_f32(&yt, &ysh, -1, xs / ratio, xl / ratio)?);
                }
            }
            let refs: Vec<(&[f32], &[usize])> =
                flat_tiles.iter().map(|(d, s)| (d.as_slice(), s.as_slice())).collect();
            let (batched, bsh) = concat_axis_f32(&refs, 0)?;
            let out_h = match run_decoder_tiles_batch_host(
                req,
                slot,
                cfg,
                &batched,
                &bsh,
                act_dtype,
                free_vram_bytes,
                &mut window_const_cache,
                &mut acc,
            )
            .await
            {
                Ok(h) => h,
                Err(e) => {
                    first_err = Some(e);
                    break;
                }
            };
            if tx_in.send(out_h).is_err() {
                break;
            }
        }
        drop(tx_in);
        if first_err.is_some() {
            // Unblock the stitcher thread immediately before joining so a tile OOM/cancel never
            // stalls on a full `sync_channel` or races with caller reset/retry.
            drop(rx_out);
            let _ = worker.join();
            return Err(first_err.expect("checked Some"));
        }
        for item in rx_out {
            if first_err.is_some() {
                continue;
            }
            match item {
                Ok((chunks, st_ms, rgb_ms)) => {
                    acc.stitch_ms += st_ms;
                    acc.rgb8_ms += rgb_ms;
                    for ch in chunks {
                        emitted_frames += ch.num_frames;
                        if let Err(e) = on_frames(ch) {
                            first_err = Some(e);
                            break;
                        }
                    }
                }
                Err(e) => {
                    first_err = Some(e);
                }
            }
        }
        let _ = worker.join();
        if let Some(err) = first_err {
            return Err(err);
        }
        tracing::info!(
            total_frames = emitted_frames,
            windows = acc.windows,
            eff_batch = acc.eff_batch,
            const_cache_hits = acc.const_cache_hits,
            gpu_submit_ms = format_args!("{:.2}", acc.gpu_submit_ms),
            gpu_exec_and_readback_ms = format_args!("{:.2}", acc.gpu_exec_and_readback_ms),
            stitch_ms = format_args!("{:.2}", acc.stitch_ms),
            rgb8_ms = format_args!("{:.2}", acc.rgb8_ms),
            total_ms = format_args!("{:.2}", t_start.elapsed().as_secs_f64() * 1000.0),
            "H3ViTDecoder streaming RGB8 decode complete (pipelined)"
        );
        return Ok(emitted_frames);
    }

    let mut prev_overlap: Option<(Vec<f32>, Vec<usize>)> = None;

    for win in &plan.windows {
        acc.windows += 1;
        let (z_win, z_win_sh) = slice_axis_f32(&z_padded, &z_pad_sh, 2, win.latent_start, win.latent_len())?;
        let (clip, clip_sh) = decode_clip_f32(
            req,
            slot,
            cfg,
            &z_win,
            &z_win_sh,
            act_dtype,
            spatial_plan,
            free_vram_bytes,
            &mut window_const_cache,
            &mut acc,
        )
        .await?;
        let clip_t = clip_sh[2];
        for j in 0..num_sub {
            let f_start = j * plan.chunk_num_frames;
            let f_end = (f_start + plan.chunk_num_frames).min(clip_t);
            let raw_len = f_end.saturating_sub(f_start);
            if raw_len <= plan.frame_pre_padding {
                continue;
            }
            let t_rgb = Instant::now();
            let trimmed = slice_axis_f32(&clip, &clip_sh, 2, f_start + plan.frame_pre_padding, raw_len - plan.frame_pre_padding)?;
            if j == 0 {
                let piece = match prev_overlap.take() {
                    Some((ov_buf, ov_sh)) => blend_f32(&ov_buf, &ov_sh, &trimmed.0, &trimmed.1, plan.frame_overlap, -3)?,
                    None => trimmed,
                };
                let rem = plan.output_frames.saturating_sub(emitted_frames);
                if rem > 0 {
                    let pt = piece.1[2];
                    let take = pt.min(rem);
                    let ready = if take == pt { piece } else { slice_axis_f32(&piece.0, &piece.1, 2, 0, take)? };
                    let (t, h, w) = (ready.1[2], ready.1[3], ready.1[4]);
                    let rgb8 = denormalize_ncthw_to_rgb8_frames(&ready.0, t, h, w)?;
                    acc.rgb8_ms += t_rgb.elapsed().as_secs_f64() * 1000.0;
                    emitted_frames += t;
                    on_frames(Rgb8FrameChunk { num_frames: t, height: h, width: w, data: rgb8 })?;
                }
            } else {
                prev_overlap = Some(trimmed);
                acc.rgb8_ms += t_rgb.elapsed().as_secs_f64() * 1000.0;
            }
        }
    }
    if let Some((ov_buf, ov_sh)) = prev_overlap.take() {
        let rem = plan.output_frames.saturating_sub(emitted_frames);
        if rem > 0 {
            let t_rgb = Instant::now();
            let take = ov_sh[2].min(rem);
            let ready = if take == ov_sh[2] { (ov_buf, ov_sh) } else { slice_axis_f32(&ov_buf, &ov_sh, 2, 0, take)? };
            let (t, h, w) = (ready.1[2], ready.1[3], ready.1[4]);
            let rgb8 = denormalize_ncthw_to_rgb8_frames(&ready.0, t, h, w)?;
            acc.rgb8_ms += t_rgb.elapsed().as_secs_f64() * 1000.0;
            emitted_frames += t;
            on_frames(Rgb8FrameChunk { num_frames: t, height: h, width: w, data: rgb8 })?;
        }
    }
    tracing::info!(
        total_frames = emitted_frames,
        windows = acc.windows,
        eff_batch = acc.eff_batch,
        const_cache_hits = acc.const_cache_hits,
        gpu_submit_ms = format_args!("{:.2}", acc.gpu_submit_ms),
        gpu_exec_and_readback_ms = format_args!("{:.2}", acc.gpu_exec_and_readback_ms),
        stitch_ms = format_args!("{:.2}", acc.stitch_ms),
        rgb8_ms = format_args!("{:.2}", acc.rgb8_ms),
        total_ms = format_args!("{:.2}", t_start.elapsed().as_secs_f64() * 1000.0),
        "H3ViTDecoder streaming RGB8 decode complete"
    );
    Ok(emitted_frames)
}

/// End-to-end image decode from **normalized** `[1, 24, H, W]` (`Image2d`) or `[1, 24, 1, H, W]`
/// (`PH3Image3d`) latents to interleaved `RGB8`.
#[allow(clippy::too_many_arguments)]
pub async fn decode_h3_vit_image_rgb8(
    req: &mut Request<'_>,
    slot: &str,
    cfg: &H3ViTDecoderConfig,
    z_normalized: &[f32],
    shape: &[usize],
    act_dtype: DType,
    use_tiling: bool,
    free_vram_bytes: u64,
) -> Result<Rgb8FrameChunk> {
    if shape.is_empty() || shape[0] != 1 {
        return Err(MinimaxH3Error::Geometry("decode_h3_vit_image_rgb8 expects batch == 1".into()));
    }
    let mut z_denorm = z_normalized.to_vec();
    cfg.latent_stats()?.denormalize_slice_in_place(&mut z_denorm, 1)?;
    let plan = if use_tiling {
        H3SpatialDecodePlan::Tiled { tile_size: cfg.tile_size, min_overlap: cfg.min_overlap }
    } else {
        H3SpatialDecodePlan::Untiled
    };
    let mut acc = H3DecodePhaseAcc::default();
    let mut const_cache = None;
    if matches!(plan, H3SpatialDecodePlan::Untiled) {
        let host = run_decoder_tiles_batch_host(
            req,
            slot,
            cfg,
            &z_denorm,
            shape,
            act_dtype,
            free_vram_bytes,
            &mut const_cache,
            &mut acc,
        )
        .await?;
        let sh = host.shape();
        let (h, w) = (sh[sh.len() - 2], sh[sh.len() - 1]);
        let rgb8 = if host.dtype() == DType::Bf16 {
            denormalize_bf16_ncthw_bytes_to_rgb8_frames(host.bytes(), 1, h, w)?
        } else {
            let vals = host.to_f32().map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?;
            denormalize_ncthw_to_rgb8_frames(&vals, 1, h, w)?
        };
        return Ok(Rgb8FrameChunk { num_frames: 1, height: h, width: w, data: rgb8 });
    }
    let (pix, pix_sh) = decode_clip_f32(
        req,
        slot,
        cfg,
        &z_denorm,
        shape,
        act_dtype,
        plan,
        free_vram_bytes,
        &mut const_cache,
        &mut acc,
    )
    .await?;
    let (h, w) = (pix_sh[pix_sh.len() - 2], pix_sh[pix_sh.len() - 1]);
    let rgb8 = denormalize_ncthw_to_rgb8_frames(&pix, 1, h, w)?;
    Ok(Rgb8FrameChunk { num_frames: 1, height: h, width: w, data: rgb8 })
}

#[cfg(test)]
mod tests {
    use strassen::author::ProbeWeightResolver;
    use strassen::exec::OpKind;

    use super::*;

    #[test]
    fn tile_batch_size_balances_splits_and_saturates_80g_datacenter_grids() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let cfg = H3ViTDecoderConfig::video_3d();
        let seq_len = 7 * 16 * 16 + cfg.num_suffix_tokens(); // 1797

        // 80 GB H100 (~55 GiB free with DiT resident): 720p (28 tiles) and 1080p (60 tiles) both
        // execute in ONE single batch / ONE CUDA Graph per window.
        assert_eq!(resolve_h3_vae_tile_batch_size(&cfg, seq_len, 28, 55 * GIB), 28);
        assert_eq!(resolve_h3_vae_tile_batch_size(&cfg, seq_len, 60, 55 * GIB), 60);

        // Mid-VRAM GPUs (24-32 GB): multi-chunk grids split into equal chunk sizes so ONE
        // `CompiledPlan` and ONE CUDA Graph handle every chunk (`[14, 14]` instead of `[15, 13]`,
        // `[30, 30]` instead of `[32, 28]`).
        assert_eq!(resolve_h3_vae_tile_batch_size(&cfg, seq_len, 28, 5 * GIB), 14);
        assert_eq!(resolve_h3_vae_tile_batch_size(&cfg, seq_len, 60, 10 * GIB), 30);

        // 6 GiB VRAM cap / tight-memory fallback stays strictly at `min_batch = 4`.
        assert_eq!(resolve_h3_vae_tile_batch_size(&cfg, seq_len, 28, 2 * GIB), 4);
        assert_eq!(resolve_h3_vae_tile_batch_size(&cfg, seq_len, 28, 0), 4);
    }

    #[test]
    fn forward_h3_vit_decoder_tiles_uses_expand_for_multi_tile_suffix() {
        let mut cfg = H3ViTDecoderConfig::video_3d();
        cfg.num_layers = 1;
        let tiles = 4usize;
        let frames = 2usize;
        let h = 2usize;
        let w = 2usize;
        let seq = frames * h * w + cfg.num_suffix_tokens();
        let half = cfg.rotary_dim() / 2;

        let probe = ProbeWeightResolver;
        let graph = Ops::record(
            &[
                (
                    "z",
                    TensorDesc::contiguous(
                        vec![tiles, cfg.latent_channels, frames, h, w],
                        DType::Bf16,
                    ),
                ),
                ("cos", TensorDesc::contiguous(vec![seq, half], DType::F32)),
                ("sin", TensorDesc::contiguous(vec![seq, half], DType::F32)),
                (
                    "cls",
                    TensorDesc::contiguous(vec![1, 1, cfg.dim()], DType::Bf16),
                ),
            ],
            &probe,
            |ops, xs| forward_h3_vit_decoder_tiles(ops, &cfg, xs[0], xs[1], xs[2], xs[3]),
        )
        .unwrap();

        let expected_expand = vec![tiles, cfg.num_suffix_tokens(), cfg.dim()];
        assert!(
            graph.nodes.iter().any(|n| matches!(
                &n.op,
                OpKind::Expand { target_shape } if target_shape == &expected_expand
            )),
            "multi-tile suffix must broadcast via single OpKind::Expand instead of N-way concat"
        );
        let out_desc = graph.value_desc(graph.outputs[0]).unwrap();
        assert_eq!(
            out_desc.shape,
            vec![
                tiles,
                cfg.out_channels,
                frames * cfg.patch_size_t,
                h * cfg.patch_size_s,
                w * cfg.patch_size_s,
            ]
        );
    }
}
