//! Parameterized 4-for-1 MiniMax-H3 ViT Decoder (`Video3d` 36L, `Image2d` 24L, `PH3Image3d` 36L)
//! on the unified Strassen Developer API (`Ops<'g>` + `Request<'r>`).

use serde::{Deserialize, Serialize};
use strassen::author::BiasMode;
use strassen::diffusion::in_fp16_or_bf16;
use strassen::exec::WeightEncoding;
use strassen::prelude::*;
use tensorfs::format::Component;

use strassen_media::edit_preserve::{
    KeepUnchangedConfig, SourceImage, check_source_eligible_for_snapback,
    prepare_snapback_source_nchw_f32,
};
use strassen_media::tiling::{
    LatentRoiConfig, LatentStats, RoiTileSelection, TileGridPlan,
    select_active_tiles_from_latent_diff,
};
pub use strassen_media::tiling::Rgb8FrameChunk;
use strassen_model::tiled_vae::{
    DEFAULT_GATHER_EPHEMERA_HEADROOM_BYTES, DEFAULT_RETAIN_EPHEMERA_HEADROOM_BYTES,
    SpatialBlendMode, SpatialRoiFallback, TiledVaeOomPolicy, TiledVaePlan,
    decode_spatial_tiled_with_oom_retry_roi, probe_and_prepare_vram,
};

use crate::video_vae::tiling::{
    CLIP_LENGTH, DEFAULT_LATENT_CHANNELS, H3_VIDEO_LATENTS_MEAN, H3_VIDEO_LATENTS_STD, MIN_OVERLAP,
    PIXEL_MEAN, PIXEL_STD, SPATIAL_RATIO, TEMPORAL_RATIO, TILE_SIZE, TOKEN_DROP,
    TemporalDecodePlan, denormalize_ncthw_to_rgb8_frames,
};
use crate::{MinimaxH3Error, Result};

/// Fixed rotary temporal coordinate used by `p-h3-image`: `2.0 * (0.5 / 7.0) - 1.0 = -6.0 / 7.0`.
pub const PH3_IMAGE_FRAME_POSITION: f64 = 2.0 * (0.5 / 7.0) - 1.0;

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

    /// Parse [`H3ViTDecoderConfig`] strictly from a `cozytensors/2` component's typed `config`
    /// JSON overlaid onto `mode`'s baseline tiling/normalization defaults (zero tensor-shape
    /// heuristics, `tfs-324` Phase 3).
    pub fn from_config(comp: &Component, mode: H3DecoderMode) -> Result<Self> {
        let mut cfg = match mode {
            H3DecoderMode::Video3d => Self::video_3d(),
            H3DecoderMode::Image2d => Self::image_2d(),
            H3DecoderMode::PH3Image3d => Self::ph3_image_3d(),
        };
        let json: serde_json::Value = comp.config_as().map_err(|e| {
            MinimaxH3Error::Config(format!(
                "invalid H3ViTDecoderConfig JSON in cozytensors/2 component {:?}: {e}",
                comp.name
            ))
        })?;
        let get_u = |ks: &[&str]| {
            ks.iter()
                .find_map(|k| json.get(*k).and_then(serde_json::Value::as_u64))
                .map(|v| v as usize)
        };
        let get_f = |ks: &[&str]| {
            ks.iter()
                .find_map(|k| json.get(*k).and_then(serde_json::Value::as_f64))
        };
        let get_f32_vec = |k: &str| {
            json.get(k)
                .and_then(serde_json::Value::as_array)
                .and_then(|arr| {
                    arr.iter()
                        .map(|v| v.as_f64().map(|x| x as f32))
                        .collect::<Option<Vec<f32>>>()
                })
        };

        if let Some(v) = get_u(&["latent_channels"]) { cfg.latent_channels = v; }
        if let Some(v) = get_u(&["out_channels"]) { cfg.out_channels = v; }
        if let Some(v) = get_u(&["num_layers", "decoder_num_layers"]) { cfg.num_layers = v; }
        if let Some(v) = get_u(&["num_attention_heads", "decoder_num_attention_heads"]) { cfg.num_attention_heads = v; }
        if let Some(v) = get_u(&["attention_head_dim", "decoder_attention_head_dim"]) { cfg.attention_head_dim = v; }
        if let Some(v) = get_u(&["ffn_mult", "decoder_ffn_mult"]) { cfg.ffn_mult = v; }
        if let Some(v) = get_u(&["num_register_tokens", "decoder_num_register_tokens"]) { cfg.num_register_tokens = v; }
        if let Some(v) = get_f(&["rope_theta", "decoder_rope_theta"]) { cfg.rope_theta = v; }
        if let Some(v) = get_f(&["rope_dim_ratio", "decoder_rope_dim_ratio"]) { cfg.rope_dim_ratio = v as f32; }
        if let Some(v) = get_f(&["norm_eps", "decoder_norm_eps"]) { cfg.norm_eps = v as f32; }
        if let Some(v) = get_u(&["patch_size_s", "spatial_compression_ratio"]) {
            cfg.patch_size_s = v;
        }
        if let Some(v) = get_u(&["patch_size_t"]) { cfg.patch_size_t = v; }
        if let Some(v) = get_u(&["clip_length"]) { cfg.clip_length = v; }
        if let Some(v) = get_u(&["token_drop"]) { cfg.token_drop = v; }
        if let Some(v) = get_u(&["tile_size"]) { cfg.tile_size = v; }
        if let Some(v) = get_u(&["min_overlap"]) { cfg.min_overlap = v; }
        if let Some(v) = get_f32_vec("latents_mean") { cfg.latents_mean = v; }
        if let Some(v) = get_f32_vec("latents_std") { cfg.latents_std = v; }
        cfg.validate()?;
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
    TiledVaePlan::balanced_tile_batch(tiles, raw_batch)
}

pub fn estimate_h3_video_decode_working_set_bytes(
    cfg: &H3ViTDecoderConfig,
    pix_h: usize,
    pix_w: usize,
    free_vram_bytes: u64,
) -> u64 {
    const MIB: u64 = 1024 * 1024;
    let ratio = cfg.patch_size_s.max(1);
    let (safe_h, safe_w) = (pix_h.max(ratio), pix_w.max(ratio));
    let (num_tiles, max_th, max_tw) = if safe_h <= cfg.tile_size && safe_w <= cfg.tile_size {
        (1, safe_h, safe_w)
    } else {
        match TileGridPlan::build(safe_h, safe_w, cfg.tile_size, cfg.min_overlap, ratio) {
            Ok(g) => (
                g.num_tiles().max(1),
                g.y.lengths.iter().copied().max().unwrap_or(safe_h),
                g.x.lengths.iter().copied().max().unwrap_or(safe_w),
            ),
            Err(_) => (1, safe_h, safe_w),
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
/// Matches HF Diffusers `AutoencoderKLMiniMaxH3Image` & SGLang precision (`cr-666`):
/// - Residual stream `h`, RMSNorm (`norm1`/`norm2`), LayerScale (`scale1`/`scale2`) residual
///   accumulation, final LayerNorm (`norm_out`), and `proj_out` run in `DType::F32` (preventing
///   BF16 ULP crushing of tiny `~0.003` LayerScale updates and 7-bit RGB output banding). Where the
///   blocks' norms are mounted in 16 bits, as for videos, the residual stream is in `act_dtype` up to `norm_out`.
/// - The pixels leave the card in `DType::Fp16`: at most a sixteenth of an 8-bit level off, and half the bytes to turn, read
///   back and join.
/// - Attention projections/SDPA and SwiGLU FFN execute in native `act_dtype` (`Bf16`/`Fp16`) for
///   full Tensor Core & cuDNN SDPA throughput.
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
    let act_dtype = match ops.weight_encoding("decoder.transformer_blocks.0.attn.to_q.weight") {
        Ok(WeightEncoding::F16) => DType::Fp16,
        Ok(WeightEncoding::Bf16) => DType::Bf16,
        Ok(WeightEncoding::F32) => DType::F32,
        Ok(_) => DType::Bf16,
        Err(_) => ops.dtype(tiles_latent)?,
    };
    let stream_dtype = match ops.weight_encoding("decoder.transformer_blocks.0.norm1.weight") {
        Ok(WeightEncoding::F32) => DType::F32,
        _ => act_dtype,
    };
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

    let pq_dt = match ops.weight_encoding("post_quant_conv.weight") {
        Ok(WeightEncoding::F32) => DType::F32,
        Ok(WeightEncoding::Bf16) => DType::Bf16,
        Ok(WeightEncoding::F16) => DType::Fp16,
        _ => ops.dtype(tiles_latent)?,
    };
    let pq_in = ops.cast_if_needed(tiles_latent, pq_dt)?;
    let x = if cfg.mode.uses_conv3d_post_quant() {
        ops.conv3d_grouped(
            "post_quant_conv",
            pq_in,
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
            pq_in,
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
    let patch_hidden = dec.linear_bias_auto_cast("proj_in", tokens, dim)?;
    let patch_hidden = dec.cast_if_needed(patch_hidden, stream_dtype)?;
    let reg = dec.weight_tensor_cast("register_tokens", &[1, cfg.num_register_tokens, dim], stream_dtype)?;
    let zero_cls = dec.cast_if_needed(zero_cls, stream_dtype)?;
    let suffix_1 = dec.concat(&[reg, zero_cls], 1)?;
    let suffix_tiled = if tiles == 1 {
        suffix_1
    } else {
        dec.expand(suffix_1, &[tiles, cfg.num_suffix_tokens(), dim])?
    };
    let mut h = dec.concat(&[patch_hidden, suffix_tiled], 1)?;

    for i in 0..cfg.num_layers {
        h = dec.block(i, "transformer_blocks", |blk| {
            let n1 = blk.cast_if_needed(blk.rms_norm_weighted("norm1", h, cfg.norm_eps)?, act_dtype)?;
            let attn = blk.sub("attn");
            let q = blk.reshape(attn.linear_bias("to_q", n1, dim)?, [tiles, seq_len, heads, head_dim])?;
            let k = blk.reshape(attn.linear_bias("to_k", n1, dim)?, [tiles, seq_len, heads, head_dim])?;
            let v = blk.reshape(attn.linear_bias("to_v", n1, dim)?, [tiles, seq_len, heads, head_dim])?;
            let q_norm = attn.rms_norm("norm_q", q, cfg.norm_eps)?;
            let k_norm = attn.rms_norm("norm_k", k, cfg.norm_eps)?;
            // `cuda_backend::rope` is BF16-only; MiniMax-H3 FP8 checkpoints ship F16 Video VAE
            // weights, so cast Q/K across RoPE only when `act_dtype == Fp16` (BF16 stays untouched).
            let (q, k) = if act_dtype == DType::Fp16 {
                let q_bf16 = blk.cast(q_norm, DType::Bf16)?;
                let k_bf16 = blk.cast(k_norm, DType::Bf16)?;
                let q_rot = blk.rope(q_bf16, rope_cos, rope_sin, false, rope_theta)?;
                let k_rot = blk.rope(k_bf16, rope_cos, rope_sin, false, rope_theta)?;
                (blk.cast(q_rot, DType::Fp16)?, blk.cast(k_rot, DType::Fp16)?)
            } else {
                (
                    blk.rope(q_norm, rope_cos, rope_sin, false, rope_theta)?,
                    blk.rope(k_norm, rope_cos, rope_sin, false, rope_theta)?,
                )
            };
            let sdpa = blk.reshape(
                attn.attention(q, &[(k, v)], &Attn::new(heads, heads, head_dim))?,
                [tiles, seq_len, dim],
            )?;
            let attn_out = attn.sub("to_out").linear_bias("0", sdpa, dim)?;
            let attn_out = blk.cast_if_needed(attn_out, stream_dtype)?;
            let scale1 = blk.weight_tensor_cast("scale1", &[dim], stream_dtype)?;
            let scale1 = if tiles > 1 {
                blk.expand(blk.reshape(scale1, [1, dim])?, &[tiles, dim])?
            } else {
                scale1
            };
            let h1 = blk.gate_residual(h, attn_out, scale1, Rows::PerBatch, GateMode::Linear)?;

            let n2 = blk.cast_if_needed(blk.rms_norm_weighted("norm2", h1, cfg.norm_eps)?, act_dtype)?;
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
            let ff_out = blk.cast_if_needed(ff_out, stream_dtype)?;
            let scale2 = blk.weight_tensor_cast("scale2", &[dim], stream_dtype)?;
            let scale2 = if tiles > 1 {
                blk.expand(blk.reshape(scale2, [1, dim])?, &[tiles, dim])?
            } else {
                scale2
            };
            blk.gate_residual(h1, ff_out, scale2, Rows::PerBatch, GateMode::Linear)
        })?;
    }

    let patch_h = dec.cast_if_needed(dec.slice(h, 1, 0, num_patches)?, DType::F32)?;
    let normed = dec.layer_norm("norm_out", patch_h, cfg.norm_eps, true)?;
    let projected = dec.linear_bias_auto_cast("proj_out", normed, cfg.proj_out_dim())?;
    let projected = dec.cast_if_needed(projected, DType::Fp16)?;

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

/// Per-decode device constant cache for [`forward_h3_vit_decoder_tiles`] tile chunks.
#[derive(Default)]
pub struct H3VaeTileContext<'r> {
    const_cache: Option<CachedVaeWindowConst<'r>>,
}

impl<'r> H3VaeTileContext<'r> {
    pub fn new() -> Self {
        Self { const_cache: None }
    }

    pub fn clear(&mut self) {
        self.const_cache = None;
    }

    /// Execute one already-sized tile batch chunk (`[chunk_tiles, C, ...]`) on `req`.
    pub async fn decode_tile_chunk(
        &mut self,
        req: &mut Request<'r>,
        slot: &str,
        cfg: &H3ViTDecoderConfig,
        tiles_f32: &[f32],
        tile_shape: &[usize],
        act_dtype: DType,
    ) -> AuthorResult<HostTensor> {
        let (frames, height, width) = match cfg.mode {
            H3DecoderMode::Image2d => (1usize, tile_shape[2], tile_shape[3]),
            H3DecoderMode::Video3d | H3DecoderMode::PH3Image3d => {
                (tile_shape[2], tile_shape[3], tile_shape[4])
            }
        };
        let seq_len = frames * height * width + cfg.num_suffix_tokens();
        let const_key = (frames, height, width, act_dtype);
        if self.const_cache.as_ref().is_none_or(|c| c.key != const_key) {
            let (cos_f32, sin_f32, half) =
                build_h3_vit_decoder_rope_tables(cfg, frames, height, width);
            let cos_dev = req
                .import(HostTensor::from_f32(&cos_f32, vec![seq_len, half])?)
                .await?;
            let sin_dev = req
                .import(HostTensor::from_f32(&sin_f32, vec![seq_len, half])?)
                .await?;
            let zero_cls_dev = req
                .import(HostTensor::from_f32(
                    &vec![0.0f32; cfg.dim()],
                    vec![1, 1, cfg.dim()],
                )?)
                .await?;
            self.const_cache = Some(CachedVaeWindowConst {
                key: const_key,
                cos_dev,
                sin_dev,
                zero_cls_dev,
            });
        }
        let cached = self.const_cache.as_ref().expect("populated above");
        let in_dev = req
            .import(HostTensor::from_f32(tiles_f32, tile_shape.to_vec())?)
            .await?;
        let slot_owned = slot.to_owned();
        let out_dev = req
            .compute(
                &(&in_dev, &cached.cos_dev, &cached.sin_dev, &cached.zero_cls_dev),
                |ops, (x, c, s, cls)| {
                    let scoped = ops.slot(&slot_owned)?;
                    forward_h3_vit_decoder_tiles(&scoped, cfg, x, c, s, cls)
                },
            )
            .await?;
        req.readback(&out_dev).await
    }
}

/// Build the canonical [`TemporalDecodePlan`] for `cfg` and `num_latents`.
pub fn decode_h3_video_temporal_plan(
    cfg: &H3ViTDecoderConfig,
    num_latents: usize,
) -> Result<TemporalDecodePlan> {
    TemporalDecodePlan::with_params(num_latents, cfg.clip_length, cfg.patch_size_t, cfg.token_drop)
}

/// Denormalize a normalized `[1, C, T, H, W]` MiniMax-H3 video latent slice once in `f32`.
pub fn denormalize_h3_video_latents_f32(
    cfg: &H3ViTDecoderConfig,
    z_normalized: &[f32],
) -> Result<Vec<f32>> {
    let mut z_denorm = z_normalized.to_vec();
    cfg.latent_stats()?.denormalize_slice_in_place(&mut z_denorm, 1)?;
    Ok(z_denorm)
}

/// Size the OOM retry budget to cover the entire tile-batch halving ladder down to `1`
/// (e.g., `60 -> 30 -> 15 -> 7 -> 3 -> 1` requires 5 halvings -> `max_retries = 6`).
#[inline]
fn h3_oom_max_retries(tile_batch_size: usize) -> usize {
    (tile_batch_size.max(1).next_power_of_two().trailing_zeros() as usize).max(2)
}

/// Build a canonical MiniMax-H3 video [`TiledVaePlan`] and [`TiledVaeOomPolicy`], probing VRAM
/// with `#5663` warm-graphlet retention to size `tile_batch_size` for the active GPU.
pub fn prepare_h3_video_tiled_plan(
    req: &mut Request<'_>,
    cfg: &H3ViTDecoderConfig,
    latent_shape: [usize; 5],
) -> AuthorResult<(TiledVaePlan, TiledVaeOomPolicy)> {
    let ratio = cfg.patch_size_s.max(1);
    let pix_h = latent_shape[3].saturating_mul(ratio);
    let pix_w = latent_shape[4].saturating_mul(ratio);
    let temporal = decode_h3_video_temporal_plan(cfg, latent_shape[2])
        .map_err(|e| e.into_author_error("h3_vit_video_temporal_plan"))?;
    let full_batch_needed_bytes =
        estimate_h3_video_decode_working_set_bytes(cfg, pix_h, pix_w, u64::MAX);
    let min_tiled_bytes = estimate_h3_video_decode_working_set_bytes(cfg, pix_h, pix_w, 0);
    let mut oom = TiledVaeOomPolicy {
        full_batch_working_set_bytes: full_batch_needed_bytes,
        min_free_vram_bytes: min_tiled_bytes,
        retain_ephemera_headroom_bytes: DEFAULT_RETAIN_EPHEMERA_HEADROOM_BYTES,
        gather_ephemera_headroom_bytes: DEFAULT_GATHER_EPHEMERA_HEADROOM_BYTES,
        min_tile_batch: 1,
        allow_tile_halving: false,
        min_tile_px: cfg.tile_size,
        max_retries: 2,
        vram_already_prepared: false,
    };
    let free_vram = probe_and_prepare_vram(req, &oom);
    let tile_size_px = (pix_h > cfg.tile_size || pix_w > cfg.tile_size).then_some(cfg.tile_size);
    let (num_tiles, max_th, max_tw) = match tile_size_px {
        Some(ts) => {
            let g = TileGridPlan::build(pix_h, pix_w, ts, cfg.min_overlap, ratio)
                .map_err(|e| MinimaxH3Error::from(e).into_author_error("h3_video_tile_grid"))?;
            (
                g.num_tiles().max(1),
                g.y.lengths.iter().copied().max().unwrap_or(pix_h),
                g.x.lengths.iter().copied().max().unwrap_or(pix_w),
            )
        }
        None => (1, pix_h, pix_w),
    };
    let seq_len = cfg.temporal_window_latents().max(1)
        * max_th.div_ceil(ratio).max(1)
        * max_tw.div_ceil(ratio).max(1)
        + cfg.num_suffix_tokens();
    let tile_batch_size = resolve_h3_vae_tile_batch_size(cfg, seq_len, num_tiles, free_vram);
    oom.max_retries = h3_oom_max_retries(tile_batch_size);
    oom.vram_already_prepared = true;
    let needed_bytes = estimate_h3_video_decode_working_set_bytes(cfg, pix_h, pix_w, free_vram);
    tracing::info!(
        pix_h,
        pix_w,
        free_mib = free_vram >> 20,
        needed_mib = needed_bytes >> 20,
        min_tiled_mib = min_tiled_bytes >> 20,
        tile_size_px = ?tile_size_px,
        tile_batch_size,
        "H3ViTDecoder selected spatial video decode plan"
    );
    let plan = TiledVaePlan {
        pix_h,
        pix_w,
        out_channels: cfg.out_channels,
        spatial_ratio: ratio,
        tile_size_px,
        min_overlap_px: cfg.min_overlap,
        blend_mode: SpatialBlendMode::EndpointRamp,
        tile_batch_size,
        temporal: Some(temporal.0),
        pixel_mean: PIXEL_MEAN,
        pixel_std: PIXEL_STD,
    };
    Ok((plan, oom))
}

/// Optional latent-diff ROI-only tiled decode inputs (`cr-744` Level 1) for in-place image edits
/// where `z_src_normalized` matches the decoded latent grid and post-VAE Snapback (`cr-667`) runs.
#[derive(Debug, Clone, Copy)]
pub struct H3ImageRoiSpec<'a> {
    pub z_src_normalized: &'a [f32],
    pub source_image: &'a SourceImage,
    pub config: LatentRoiConfig,
    pub model_label: &'a str,
}

/// End-to-end image decode from **normalized** `[1, 24, H, W]` (`Image2d`) or `[1, 24, 1, H, W]`
/// (`PH3Image3d`) latents to interleaved `RGB8`. A decoder in FP16 whose values outgrow it decodes the picture again in BF16.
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
    min_free_vram_bytes: u64,
) -> Result<Rgb8FrameChunk> {
    decode_h3_vit_image_rgb8_with_roi(
        req,
        slot,
        cfg,
        z_normalized,
        shape,
        act_dtype,
        use_tiling,
        free_vram_bytes,
        min_free_vram_bytes,
        None,
    )
    .await
}

/// End-to-end image decode with optional latent-diff ROI-only tile skipping (`cr-744` Level 1).
/// A decoder in FP16 whose values outgrow it decodes the picture again in BF16.
#[allow(clippy::too_many_arguments)]
pub async fn decode_h3_vit_image_rgb8_with_roi(
    req: &mut Request<'_>,
    slot: &str,
    cfg: &H3ViTDecoderConfig,
    z_normalized: &[f32],
    shape: &[usize],
    act_dtype: DType,
    use_tiling: bool,
    free_vram_bytes: u64,
    min_free_vram_bytes: u64,
    roi: Option<H3ImageRoiSpec<'_>>,
) -> Result<Rgb8FrameChunk> {
    if shape.len() < 4 || shape[0] != 1 {
        return Err(MinimaxH3Error::Geometry(
            "decode_h3_vit_image_rgb8 expects 4D/5D batch == 1".into(),
        ));
    }
    let mut z_denorm = z_normalized.to_vec();
    cfg.latent_stats()?.denormalize_slice_in_place(&mut z_denorm, 1)?;
    let tiled = use_tiling
        .then(|| {
            prepare_h3_image_tiled_decode(
                cfg,
                z_normalized,
                shape,
                free_vram_bytes,
                min_free_vram_bytes,
                roi,
            )
        })
        .transpose()?;
    const WHAT: &str = "H3's picture decoder";
    let (pix, h, w) = in_fp16_or_bf16(
        req,
        slot,
        "decoder.transformer_blocks.0.attn.to_q.weight",
        WHAT,
        async |req, slot| {
            decode_picture(req, slot, cfg, &z_denorm, shape, act_dtype, tiled.as_ref())
                .await
                .map_err(|e| e.into_author_error(WHAT))
        },
    )
    .await?;
    let rgb8 = denormalize_ncthw_to_rgb8_frames(&pix, 1, h, w)?;
    Ok(Rgb8FrameChunk {
        num_frames: 1,
        height: h,
        width: w,
        data: rgb8,
    })
}

struct H3ImageTiledDecode {
    plan: TiledVaePlan,
    oom: TiledVaeOomPolicy,
    roi_owned: Option<(Vec<bool>, Vec<f32>)>,
}

fn prepare_h3_image_tiled_decode(
    cfg: &H3ViTDecoderConfig,
    z_normalized: &[f32],
    shape: &[usize],
    free_vram_bytes: u64,
    min_free_vram_bytes: u64,
    roi: Option<H3ImageRoiSpec<'_>>,
) -> Result<H3ImageTiledDecode> {
    let ratio = cfg.patch_size_s.max(1);
    let h_lat = shape[shape.len() - 2];
    let w_lat = shape[shape.len() - 1];
    let frames = if shape.len() == 5 { shape[2] } else { 1 };
    let (pix_h, pix_w) = (h_lat * ratio, w_lat * ratio);
    let tile_size_px = (pix_h > cfg.tile_size || pix_w > cfg.tile_size).then_some(cfg.tile_size);
    let grid_opt = match tile_size_px {
        Some(ts) => Some(TileGridPlan::build(pix_h, pix_w, ts, cfg.min_overlap, ratio)?),
        None => None,
    };
    let (num_tiles, max_th, max_tw) = match &grid_opt {
        Some(g) => (
            g.num_tiles().max(1),
            g.y.lengths.iter().copied().max().unwrap_or(pix_h),
            g.x.lengths.iter().copied().max().unwrap_or(pix_w),
        ),
        None => (1, pix_h, pix_w),
    };

    // Level 1 ROI-only tiled VAE decode (`cr-744`): select active tiles from normalized latent
    // diff when `z_src_normalized` matches `shape` and `source_image` passes `cr-667` guards.
    let mut roi_owned: Option<(Vec<bool>, Vec<f32>)> = None;
    let mut effective_tile_count = num_tiles;
    if let (Some(grid), Some(roi_spec)) = (&grid_opt, roi)
        && frames == 1
        && cfg.out_channels == 3
        && roi_spec.z_src_normalized.len() == z_normalized.len()
    {
        match check_source_eligible_for_snapback(
            roi_spec.source_image,
            pix_w,
            pix_h,
            &KeepUnchangedConfig::snapback(),
        ) {
            Err(reason) => {
                tracing::info!(
                    model = roi_spec.model_label,
                    total_tiles = num_tiles,
                    bypass_reason = reason,
                    "ROI tiled VAE decode bypassed (source ineligible for snapback)"
                );
            }
            Ok(()) => match select_active_tiles_from_latent_diff(
                z_normalized,
                roi_spec.z_src_normalized,
                shape,
                grid,
                ratio,
                &roi_spec.config,
            ) {
                Ok(RoiTileSelection::Subset { active_tiles, stats }) => {
                    let src_norm = prepare_snapback_source_nchw_f32(
                        roi_spec.source_image,
                        pix_w,
                        pix_h,
                        PIXEL_MEAN,
                        PIXEL_STD,
                    )?;
                    tracing::info!(
                        model = roi_spec.model_label,
                        active_tiles = stats.active_tiles,
                        total_tiles = stats.total_tiles,
                        skipped_tiles = stats.total_tiles.saturating_sub(stats.active_tiles),
                        raw_active_cells = stats.raw_active_cells,
                        dilated_active_cells = stats.dilated_active_cells,
                        total_cells = stats.total_cells,
                        pad_px = stats.total_pad_px,
                        global_mean_shift = format_args!("{:.4}", stats.global_mean_shift),
                        max_channel_mean_shift = format_args!("{:.4}", stats.max_channel_mean_shift),
                        inactive_mean_energy = format_args!("{:.4}", stats.inactive_mean_energy),
                        p25_energy = format_args!("{:.4}", stats.p25_energy),
                        p50_energy = format_args!("{:.4}", stats.p50_energy),
                        p90_energy = format_args!("{:.4}", stats.p90_energy),
                        max_cell_energy = format_args!("{:.4}", stats.max_cell_energy),
                        "ROI-only tiled VAE decode active (skipping untouched tiles)"
                    );
                    effective_tile_count = stats.active_tiles.max(1);
                    roi_owned = Some((active_tiles, src_norm));
                }
                Ok(RoiTileSelection::AllTiles { reason, stats }) => {
                    tracing::info!(
                        model = roi_spec.model_label,
                        total_tiles = stats.total_tiles,
                        active_tiles = stats.active_tiles,
                        raw_active_cells = stats.raw_active_cells,
                        dilated_active_cells = stats.dilated_active_cells,
                        total_cells = stats.total_cells,
                        bypass_reason = reason.as_str(),
                        global_mean_shift = format_args!("{:.4}", stats.global_mean_shift),
                        max_channel_mean_shift = format_args!("{:.4}", stats.max_channel_mean_shift),
                        inactive_mean_energy = format_args!("{:.4}", stats.inactive_mean_energy),
                        p25_energy = format_args!("{:.4}", stats.p25_energy),
                        p50_energy = format_args!("{:.4}", stats.p50_energy),
                        p90_energy = format_args!("{:.4}", stats.p90_energy),
                        max_cell_energy = format_args!("{:.4}", stats.max_cell_energy),
                        "ROI tiled VAE decode bypassed to full-frame"
                    );
                }
                Err(err) => {
                    tracing::warn!(
                        model = roi_spec.model_label,
                        error = %err,
                        "ROI tiled VAE selection error; falling back to all tiles"
                    );
                }
            },
        }
    }

    let seq_len =
        frames * max_th.div_ceil(ratio).max(1) * max_tw.div_ceil(ratio).max(1) + cfg.num_suffix_tokens();
    let tile_batch_size =
        resolve_h3_vae_tile_batch_size(cfg, seq_len, effective_tile_count, free_vram_bytes);
    let plan = TiledVaePlan {
        pix_h,
        pix_w,
        out_channels: cfg.out_channels,
        spatial_ratio: ratio,
        tile_size_px,
        min_overlap_px: cfg.min_overlap,
        blend_mode: SpatialBlendMode::EndpointRamp,
        tile_batch_size,
        temporal: None,
        pixel_mean: PIXEL_MEAN,
        pixel_std: PIXEL_STD,
    };
    let oom = TiledVaeOomPolicy {
        min_free_vram_bytes,
        min_tile_batch: 1,
        allow_tile_halving: false,
        min_tile_px: cfg.tile_size,
        max_retries: h3_oom_max_retries(tile_batch_size),
        vram_already_prepared: true,
        ..Default::default()
    };
    Ok(H3ImageTiledDecode { plan, oom, roi_owned })
}

/// A picture's values with their height and width, and whether all of them are finite.
async fn decode_picture(
    req: &mut Request<'_>,
    slot: &str,
    cfg: &H3ViTDecoderConfig,
    z_denorm: &[f32],
    shape: &[usize],
    act_dtype: DType,
    tiled: Option<&H3ImageTiledDecode>,
) -> Result<((Vec<f32>, usize, usize), bool)> {
    let mut tile_ctx = H3VaeTileContext::new();
    let Some(tiled) = tiled else {
        let host = tile_ctx.decode_tile_chunk(req, slot, cfg, z_denorm, shape, act_dtype).await?;
        let sh = host.shape();
        return Ok(((host.to_f32()?, sh[sh.len() - 2], sh[sh.len() - 1]), host.is_finite()));
    };
    let roi_fallback = tiled.roi_owned.as_ref().map(|(mask, src)| SpatialRoiFallback {
        active_tiles: mask.as_slice(),
        source_pixels: src.as_slice(),
    });
    let mut finite = true;
    let (pix, pix_sh) = decode_spatial_tiled_with_oom_retry_roi(
        req,
        &tiled.plan,
        &tiled.oom,
        z_denorm,
        shape,
        roi_fallback,
        &mut tile_ctx,
        |ctx, _| {
            ctx.clear();
            Ok(())
        },
        async |req, ctx, tiles, sh| {
            let decoded = ctx.decode_tile_chunk(req, slot, cfg, tiles, sh, act_dtype).await?;
            finite &= decoded.is_finite();
            Ok(decoded)
        },
    )
    .await?;
    Ok(((pix, pix_sh[pix_sh.len() - 2], pix_sh[pix_sh.len() - 1]), finite))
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

    #[test]
    fn forward_h3_vit_decoder_tiles_preserves_f32_layerscale_residual_and_binds_cuda_plan() {
        use std::sync::Arc;

        use strassen::SmArch;
        use strassen::author::CheckpointWeightStore;
        use strassen::engine::Engine;
        use strassen::exec::bind_cuda_plan;
        use strassen::diffusion::vae_bf16_fallback_slot;
        use strassen::exec::kernels::ExecTarget;
        use strassen::exec::planner::{HardwareBudget, compile_plan_ladder_prepared};
        use strassen_model::{HostAuthorSession, LocalRunHarness};

        let dim = 8usize;
        let ffn_dim = dim * 2;
        let latent_ch = 2usize;
        let out_ch = 3usize;
        let ps = 2usize;
        let proj_out_dim = out_ch * ps * ps; // 12
        let cfg = H3ViTDecoderConfig {
            mode: H3DecoderMode::Image2d,
            latent_channels: latent_ch,
            out_channels: out_ch,
            num_layers: 2,
            num_attention_heads: 2,
            attention_head_dim: 4,
            ffn_mult: 2,
            num_register_tokens: 1,
            rope_theta: 100.0,
            rope_dim_ratio: 1.0,
            norm_eps: 1e-5,
            patch_size_t: 1,
            patch_size_s: ps,
            clip_length: 1,
            token_drop: 0,
            tile_size: 256,
            min_overlap: 64,
            tile_batch_size: 1,
            latents_mean: vec![0.0; latent_ch],
            latents_std: vec![1.0; latent_ch],
        };
        cfg.validate().unwrap();

        let store = Arc::new(CheckpointWeightStore::new());
        let slot = "vae_decoder";
        // Identity 1x1 post_quant_conv in F32.
        store
            .insert_f32(slot, "post_quant_conv.weight", [latent_ch, latent_ch, 1, 1], &[1.0, 0.0, 0.0, 1.0])
            .unwrap();
        store.insert_f32(slot, "post_quant_conv.bias", [latent_ch], &[0.0; 2]).unwrap();
        // `proj_in` initializes `h = [2, -2, 2, -2, 2, -2, 2, -2]` in F32 (BF16 ULP at 2.0 is
        // 0.015625, so a +0.003 LayerScale update rounds to 0.0 in BF16!).
        let h0 = [2.0_f32, -2.0, 2.0, -2.0, 2.0, -2.0, 2.0, -2.0];
        store.insert_f32(slot, "decoder.proj_in.weight", [dim, latent_ch], &vec![0.0; dim * latent_ch]).unwrap();
        store.insert_f32(slot, "decoder.proj_in.bias", [dim], &h0).unwrap();
        store.insert_f32(slot, "decoder.register_tokens", [1, 1, dim], &vec![0.0; dim]).unwrap();

        let tiny_scale = [0.003_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        for i in 0..cfg.num_layers {
            let p = format!("decoder.transformer_blocks.{i}");
            store.insert_f32(slot, &format!("{p}.norm1.weight"), [dim], &vec![1.0; dim]).unwrap();
            store.insert_f32(slot, &format!("{p}.norm2.weight"), [dim], &vec![1.0; dim]).unwrap();
            store.insert_f32(slot, &format!("{p}.scale1"), [dim], &tiny_scale).unwrap();
            store.insert_f32(slot, &format!("{p}.scale2"), [dim], &tiny_scale).unwrap();
            for proj in ["attn.to_q", "attn.to_k", "attn.to_v"] {
                store.insert_bf16(slot, &format!("{p}.{proj}.weight"), [dim, dim], &vec![0.0; dim * dim]).unwrap();
                store.insert_bf16(slot, &format!("{p}.{proj}.bias"), [dim], &vec![0.0; dim]).unwrap();
            }
            // Constant +1.0 attention & FFN branch outputs in BF16 so each LayerScale step adds
            // `scale[c] * 1.0 = +0.003` onto `h[0] = 2.0`.
            store.insert_bf16(slot, &format!("{p}.attn.to_out.0.weight"), [dim, dim], &vec![0.0; dim * dim]).unwrap();
            store.insert_bf16(slot, &format!("{p}.attn.to_out.0.bias"), [dim], &vec![1.0; dim]).unwrap();
            store.insert_bf16(slot, &format!("{p}.ff.net.0.proj.weight"), [2 * ffn_dim, dim], &vec![0.0; 2 * ffn_dim * dim]).unwrap();
            store.insert_bf16(slot, &format!("{p}.ff.net.0.proj.bias"), [2 * ffn_dim], &vec![0.0; 2 * ffn_dim]).unwrap();
            store.insert_bf16(slot, &format!("{p}.ff.net.2.weight"), [dim, ffn_dim], &vec![0.0; dim * ffn_dim]).unwrap();
            store.insert_bf16(slot, &format!("{p}.ff.net.2.bias"), [dim], &vec![1.0; dim]).unwrap();
        }
        store.insert_f32(slot, "decoder.norm_out.weight", [dim], &vec![1.0; dim]).unwrap();
        store.insert_f32(slot, "decoder.norm_out.bias", [dim], &vec![0.0; dim]).unwrap();
        // Row 0 of `proj_out` measures `norm_out(h)[0] - norm_out(h)[2]` directly.
        let mut proj_out_w = vec![0.0_f32; proj_out_dim * dim];
        proj_out_w[0] = 1.0;
        proj_out_w[2] = -1.0;
        store.insert_f32(slot, "decoder.proj_out.weight", [proj_out_dim, dim], &proj_out_w).unwrap();
        store.insert_f32(slot, "decoder.proj_out.bias", [proj_out_dim], &vec![0.0; proj_out_dim]).unwrap();

        // 1. Inspect recorded graph dtypes AND verify CUDA kernel binding on `Sm120` (and `Sm89`)!
        let (tiles, h_lat, w_lat) = (2usize, 2usize, 2usize);
        let seq = h_lat * w_lat + cfg.num_suffix_tokens();
        let half = cfg.rotary_dim() / 2;
        let graph = Ops::record(
            &[
                ("z", TensorDesc::contiguous(vec![tiles, latent_ch, h_lat, w_lat], DType::F32)),
                ("cos", TensorDesc::contiguous(vec![seq, half], DType::F32)),
                ("sin", TensorDesc::contiguous(vec![seq, half], DType::F32)),
                ("cls", TensorDesc::contiguous(vec![1, 1, dim], DType::F32)),
            ],
            store.as_ref(),
            |ops, xs| {
                let scoped = ops.slot(slot)?;
                forward_h3_vit_decoder_tiles(&scoped, &cfg, xs[0], xs[1], xs[2], xs[3])
            },
        )
        .unwrap();

        assert_eq!(graph.value_desc(graph.outputs[0]).unwrap().dtype, DType::Fp16);
        let mut saw_rms = 0usize;
        let mut saw_gate = 0usize;
        let mut saw_ln = 0usize;
        let mut saw_attn = 0usize;
        for n in &graph.nodes {
            match &n.op {
                OpKind::RmsNorm { weight: Some(_), .. } => {
                    saw_rms += 1;
                    assert_eq!(graph.value_desc(n.inputs[0]).unwrap().dtype, DType::F32);
                    assert_eq!(graph.value_desc(n.outputs[0]).unwrap().dtype, DType::F32);
                }
                OpKind::GateResidual { .. } => {
                    saw_gate += 1;
                    assert_eq!(graph.value_desc(n.inputs[0]).unwrap().dtype, DType::F32);
                    assert_eq!(graph.value_desc(n.inputs[1]).unwrap().dtype, DType::F32);
                    assert_eq!(graph.value_desc(n.inputs[2]).unwrap().dtype, DType::F32);
                    assert_eq!(graph.value_desc(n.outputs[0]).unwrap().dtype, DType::F32);
                }
                OpKind::LayerNorm { .. } => {
                    saw_ln += 1;
                    assert_eq!(graph.value_desc(n.inputs[0]).unwrap().dtype, DType::F32);
                    assert_eq!(graph.value_desc(n.outputs[0]).unwrap().dtype, DType::F32);
                }
                OpKind::Attention(_) => {
                    saw_attn += 1;
                    assert_eq!(graph.value_desc(n.inputs[0]).unwrap().dtype, DType::Bf16);
                    assert_eq!(graph.value_desc(n.outputs[0]).unwrap().dtype, DType::Bf16);
                }
                _ => {}
            }
        }
        assert_eq!((saw_rms, saw_gate, saw_ln, saw_attn), (4, 4, 1, 2));

        let budget = HardwareBudget {
            usable_vram_bytes: 24 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        for target in [ExecTarget::Sm89, ExecTarget::Sm120] {
            let plan = compile_plan_ladder_prepared(&graph, target, &budget, |_, _| Ok(1 << 20))
                .unwrap_or_else(|e| panic!("plan on {target}: {e}"))
                .primary()
                .expect("tier 0")
                .clone();
            bind_cuda_plan(&graph, &plan)
                .unwrap_or_else(|e| panic!("bind_cuda_plan on {target}: {e}"));
            assert!(
                plan.arena.kernel_choices.iter().all(|c| c.capture_safe),
                "H3 ViT decoder F32-residual graph must remain 100% CUDA-Graph capture_safe on {target}"
            );
        }

        // 2. Execute end-to-end on CPU backend and verify the +0.003 LayerScale accumulation
        //    survives, up to the pixel's FP16 (vs snapping to 0.0 in BF16!).
        let mut host = HostAuthorSession::open_cpu(Engine::cpu(SmArch::Sm120), Arc::clone(&store)).unwrap();
        let mut harness = LocalRunHarness::new();
        let tiles_in = vec![0.0_f32; tiles * latent_ch * h_lat * w_lat];
        let tile_shape = [tiles, latent_ch, h_lat, w_lat];
        let out_host = {
            let mut env = harness.env();
            let arg = (&cfg, &tiles_in, tile_shape);
            host.run_request_with(&mut env, 1, &arg, |req, (c, data, sh)| {
                Box::pin(async move {
                    let mut ctx = H3VaeTileContext::new();
                    ctx.decode_tile_chunk(req, slot, c, data, sh, DType::Bf16).await
                })
            })
            .unwrap()
        };
        assert_eq!(out_host.dtype(), DType::Fp16);
        let vals = out_host.to_f32().unwrap();
        // Exact F32 expectation: h_final = [2.012, -2, 2, -2, 2, -2, 2, -2].
        let mut h_exp = h0;
        h_exp[0] += 4.0 * 0.003;
        let mean: f32 = h_exp.iter().sum::<f32>() / (dim as f32);
        let var: f32 = h_exp.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / (dim as f32);
        let expected_pixel0 = (h_exp[0] - h_exp[2]) / (var + cfg.norm_eps).sqrt();
        assert!(
            (vals[0] - expected_pixel0).abs() <= f32::powi(2.0, -10),
            "F32 LayerScale residual accumulation failed: got {}, expected {} (BF16 would crush to 0.0!)",
            vals[0],
            expected_pixel0
        );

        // A picture whose values outgrow FP16 is decoded again in BF16, in tiles and whole. Without that way, or if it fails too, the run ends,
        // and so it does at once for a decoder that is in BF16 itself.
        let picture = |tiled: bool| {
            let mut host = HostAuthorSession::open_cpu(Engine::cpu(SmArch::Sm120), Arc::clone(&store)).unwrap();
            let mut harness = LocalRunHarness::new();
            let mut env = harness.env();
            host.run_request_with(&mut env, 1, &(&cfg, tiled), |req, (c, tiled)| {
                Box::pin(async move {
                    let (z, shape) = (vec![0.0; latent_ch * h_lat * w_lat], [1, latent_ch, h_lat, w_lat]);
                    let made = decode_h3_vit_image_rgb8(req, slot, c, &z, &shape, DType::Bf16, *tiled, 1 << 30, 0).await;
                    made.map(|made| made.data).map_err(|e| e.into_author_error("picture"))
                })
            })
        };
        let in_blocks = |key: &str| key.contains(".attn.") || key.contains(".ff.");
        let large = || {
            for i in 0..cfg.num_layers {
                store.insert_f32(slot, &format!("decoder.transformer_blocks.{i}.attn.to_out.0.bias"), [dim], &vec![1e5; dim]).unwrap();
            }
        };
        let too_large = |slot: String, value: f32| {
            store.insert_f32(slot, "decoder.proj_out.bias", [proj_out_dim], &vec![value; proj_out_dim]).unwrap();
        };
        let fails = |why: &str| {
            for tiled in [true, false] {
                let said = picture(tiled).unwrap_err().to_string();
                assert!(said.contains("H3's picture decoder") && said.ends_with(why), "{said}");
            }
        };
        large();
        store.convert_slot(slot, WeightEncoding::Bf16, in_blocks).unwrap();
        let want = [true, false].map(|tiled| picture(tiled).unwrap());
        assert!(want[0] == want[1] && want[0].iter().any(|&v| v > 0));
        too_large(slot.to_owned(), 1e6);
        fails("it produced values that aren't finite");
        too_large(slot.to_owned(), 0.0);
        large();
        store.convert_slot(slot, WeightEncoding::F16, in_blocks).unwrap();
        fails("it produced values that aren't finite");
        large();
        store.mount_cast_slot(vae_bf16_fallback_slot(slot), slot, WeightEncoding::Bf16, in_blocks).unwrap();
        store.convert_slot(slot, WeightEncoding::F16, in_blocks).unwrap();
        assert_eq!([true, false].map(|tiled| picture(tiled).unwrap()), want);
        too_large(slot.to_owned(), 1e6);
        too_large(vae_bf16_fallback_slot(slot), 1e6);
        fails("it produced values that aren't finite, in FP16 and again in BF16");

        // 3. A video's decoder: ViT blocks and residual stream in F16, Conv3d, LayerNorm and proj_out in F32. It also binds
        //    cleanly on CUDA (`cudnn_conv3d_f32_ex`, `rms_norm_f16`, `cudnn_sdpa_f16`, `layer_norm_f32`).
        let mut cfg_3d = cfg.clone();
        cfg_3d.mode = H3DecoderMode::Video3d;
        cfg_3d.attention_head_dim = 6;
        cfg_3d.num_attention_heads = 2; // dim = 12, rotary_dim = 12 * 1.0 (or head_dim 6 * 1.0 = 6, divisible by 2*3)
        cfg_3d.rope_dim_ratio = 1.0;
        cfg_3d.num_layers = 1;
        cfg_3d.validate().unwrap();
        let d3 = cfg_3d.dim();
        let ff3 = cfg_3d.ffn_dim();
        let po3 = cfg_3d.proj_out_dim();
        let store3 = CheckpointWeightStore::new();
        store3.insert_f32(slot, "post_quant_conv.weight", [latent_ch, latent_ch, 1, 1, 1], &vec![0.1; latent_ch * latent_ch]).unwrap();
        store3.insert_f32(slot, "post_quant_conv.bias", [latent_ch], &vec![0.0; latent_ch]).unwrap();
        store3.insert_f32(slot, "decoder.proj_in.weight", [d3, latent_ch], &vec![0.1; d3 * latent_ch]).unwrap();
        store3.insert_f32(slot, "decoder.proj_in.bias", [d3], &vec![0.0; d3]).unwrap();
        store3.insert_f32(slot, "decoder.register_tokens", [1, 1, d3], &vec![0.0; d3]).unwrap();
        let p0 = "decoder.transformer_blocks.0";
        store3.insert_f16(slot, &format!("{p0}.norm1.weight"), [d3], &vec![1.0; d3]).unwrap();
        store3.insert_f16(slot, &format!("{p0}.norm2.weight"), [d3], &vec![1.0; d3]).unwrap();
        store3.insert_f16(slot, &format!("{p0}.scale1"), [d3], &vec![0.003; d3]).unwrap();
        store3.insert_f16(slot, &format!("{p0}.scale2"), [d3], &vec![0.003; d3]).unwrap();
        for proj in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"] {
            store3.insert_f16(slot, &format!("{p0}.{proj}.weight"), [d3, d3], &vec![0.0; d3 * d3]).unwrap();
            store3.insert_f16(slot, &format!("{p0}.{proj}.bias"), [d3], &vec![0.0; d3]).unwrap();
        }
        store3.insert_f16(slot, &format!("{p0}.ff.net.0.proj.weight"), [2 * ff3, d3], &vec![0.0; 2 * ff3 * d3]).unwrap();
        store3.insert_f16(slot, &format!("{p0}.ff.net.0.proj.bias"), [2 * ff3], &vec![0.0; 2 * ff3]).unwrap();
        store3.insert_f16(slot, &format!("{p0}.ff.net.2.weight"), [d3, ff3], &vec![0.0; d3 * ff3]).unwrap();
        store3.insert_f16(slot, &format!("{p0}.ff.net.2.bias"), [d3], &vec![0.0; d3]).unwrap();
        store3.insert_f32(slot, "decoder.norm_out.weight", [d3], &vec![1.0; d3]).unwrap();
        store3.insert_f32(slot, "decoder.norm_out.bias", [d3], &vec![0.0; d3]).unwrap();
        store3.insert_f32(slot, "decoder.proj_out.weight", [po3, d3], &vec![0.1; po3 * d3]).unwrap();
        store3.insert_f32(slot, "decoder.proj_out.bias", [po3], &vec![0.0; po3]).unwrap();

        let seq3 = 2 * h_lat * w_lat + cfg_3d.num_suffix_tokens();
        let half3 = cfg_3d.rotary_dim() / 2;
        let g3 = Ops::record(
            &[
                ("z", TensorDesc::contiguous(vec![tiles, latent_ch, 2, h_lat, w_lat], DType::F32)),
                ("cos", TensorDesc::contiguous(vec![seq3, half3], DType::F32)),
                ("sin", TensorDesc::contiguous(vec![seq3, half3], DType::F32)),
                ("cls", TensorDesc::contiguous(vec![1, 1, d3], DType::F32)),
            ],
            &store3,
            |ops, xs| {
                let scoped = ops.slot(slot)?;
                forward_h3_vit_decoder_tiles(&scoped, &cfg_3d, xs[0], xs[1], xs[2], xs[3])
            },
        )
        .unwrap();
        for n in &g3.nodes {
            let expected = match &n.op {
                OpKind::RmsNorm { .. } | OpKind::GateResidual { .. } => DType::Fp16,
                OpKind::LayerNorm { .. } => DType::F32,
                _ => continue,
            };
            assert_eq!(g3.value_desc(n.outputs[0]).unwrap().dtype, expected, "{}", n.name);
        }
        let plan3 = compile_plan_ladder_prepared(&g3, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20))
            .expect("Video3d F16+F32 plan on sm_120")
            .primary()
            .expect("tier 0")
            .clone();
        bind_cuda_plan(&g3, &plan3).expect("Video3d F16+F32 binds cleanly on sm_120");
    }
}
