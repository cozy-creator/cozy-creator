//! `minimax-h3-image` — 4-for-1 MiniMax-H3 Image Model (`MiniMaxH3ImageTransformer2DModel` +
//! shared `H3VaeEncoder` + shared `H3ViTDecoder(Image2d)`).
//!
//! Exact Rust port of `packages/minimax-h3-image/minimax_h3_image/{__init__,model,transformer}.py`
//! and Diffusers `modular_pipelines/minimax_h3_image`:
//! - Canvas rules: `GRID = 32`, side `[512..=8192]`, megapixels `[4.0..=20.0]` (default `16.0`),
//!   aspect ratio `[9/21..=21/9]`, up to `MAX_PICTURES = 16` reference images.
//! - Fixed 6-step PDD sigma schedule (no CFG):
//!   `[1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0]`.
//! - 99% shared H3 DiT topology: removes `audio_proj_in`, `audio_proj_out`, and `proj_out`;
//!   adds 6 strict-FP32 output heads `pdd_proj_out.{0..5}.{weight,bias}` (`[96, 5376]` + `[96]`).
//! - Exact FP64 `[text | ref_pic_0..k | target_image]` packed sequence (NO audio rows; references
//!   noised to `NOISE_AUG = 0.999` and held fixed across all 6 steps).
//! - Exact Diffusers single-stream RNG draw order:
//!   1. `posterior_noise[0..k]` (`[1, 24, raw_h_i, raw_w_i]`),
//!   2. `target_noise` (`[1, 24, 1, target_h, target_w]`),
//!   3. `reference_noise[0..k]` (`[1, 24, (raw_h_i / 2) * 2, (raw_w_i / 2) * 2]`).
//! - Wired directly to the shared 4-for-1 [`H3VaeEncoder`] and [`H3ViTDecoder`] in
//!   [`H3DecoderMode::Image2d`] mode (24L, dim 1024, 2D RoPE, `Conv2d post_quant_conv`, `patch_size_t = 1`).

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use strassen::adapter::{AttentionPolicy, QuantPolicy};
use strassen::engine::Engine;
use strassen::graph::BlockGraphSpec;
use strassen::kernels::QuantLane;
use strassen::model::RunCallbacks;
use strassen::models::{BlockGroupSpec, DenoiseGeometry, DitArchitecture, ExpectedTensor, ModelFamily};
use strassen::nn::{
    AdalnTable, AttnSpec, Attention, Linear, RMSNorm, RopeLayout, RopeTable, add_in_place, cat,
    copy_into, gate_residual_in_place, swiglu, to_dtype,
};
use strassen::v1::ctx::StepCtx;
use strassen::v1::tensor::{DType, Tensor};
use strassen::v1::weights::{PinnedModule, StreamedBlocks, WeightLoader, WeightManifest, WeightTensor};
use tensorfs::format::Component;

use crate::pdd::{AdalnTableLayout, H3_PDD8_HEAD_ROW_CHUNK, PddOutputHeadBank};
use crate::ref2va::{GaussianRng, StepTimestepPlan, frame_position_grid};
use crate::video_vae::decoder::{H3DecoderMode, H3ViTDecoder, H3ViTDecoderConfig, Rgb8FrameChunk};
use crate::video_vae::encoder::{H3VaeEncoder, H3VaeEncoderConfig};
use crate::video_vae::tiling::{
    denormalize_ncthw_to_rgb8_frames, normalize_rgb8_frames_to_ncthw, round_trip_f16_tensor,
    upload_tensor_matching_dtype,
};
use crate::{
    H3_CANVAS_MULTIPLE, H3_KEYFRAME_NOISE_AUG, H3_MODALITY_NUM, H3_PATCH_SIZE, H3_TEXT_TAG,
    H3_VAE_SPATIAL_COMPRESSION, H3_VIDEO_TAG, MinimaxH3Config, MinimaxH3Error, MinimaxH3Model,
    MinimaxH3Modulation, Result, build_h3_rope_tables, patchify_video_latents,
    timestep_sinusoidal_f32,
};

/// Default Hub reference for `minimax-h3-image`.
pub const H3_IMAGE_DEFAULT_REF: &str = "minimaxai/minimax-h3-image@0.1.1";
/// Shared MiniMax-H3 Qwen3-VL-32B text encoder ref (unchanged from `minimax-h3`).
pub const H3_IMAGE_TEXT_ENCODER_REF: &str = "minimaxai/minimax-h3@1.0.0-rc.8";
/// Default Hub reference for the Qwen3.8-27B prompt expander.
pub const H3_IMAGE_EXPANDER_REF: &str = "minimaxai/minimax-h3-image-pe@0.1.0";

/// Maximum reference images accepted by `minimax-h3-image` (`16`).
pub const H3_IMAGE_MAX_PICTURES: usize = 16;
/// Canvas pixel grid multiple (`16` VAE cell × `2` patch = `32`).
pub const H3_IMAGE_GRID: u32 = H3_CANVAS_MULTIPLE;
/// Supported per-side canvas bounds (`[512..=8192]` px).
pub const H3_IMAGE_MIN_SIDE: u32 = 512;
pub const H3_IMAGE_MAX_SIDE: u32 = 8192;
/// Supported canvas area bounds in binary megapixels (`[4.0..=20.0]` MP, default `16.0` MP).
pub const H3_IMAGE_MIN_MEGAPIXELS: f64 = 4.0;
pub const H3_IMAGE_MAX_MEGAPIXELS: f64 = 20.0;
pub const H3_IMAGE_DEFAULT_MEGAPIXELS: f64 = 16.0;
/// Supported canvas aspect ratio bounds (`[9/21..=21/9]`).
pub const H3_IMAGE_MIN_ASPECT: f64 = 9.0 / 21.0;
pub const H3_IMAGE_MAX_ASPECT: f64 = 21.0 / 9.0;
/// Binary megapixel (`1 << 20 = 1_048_576` pixels).
pub const H3_IMAGE_MEGAPIXEL: f64 = (1u32 << 20) as f64;

/// VAE latent channel width (`24`) and `(t, h, w)` patch size (`[1, 2, 2]`).
pub const H3_IMAGE_LATENT_CHANNELS: usize = 24;
pub const H3_IMAGE_PATCH_SIZE: [u32; 3] = H3_PATCH_SIZE;
/// Reference picture conditioning noise level (`t = 0.999`), held fixed across all 6 steps.
pub const H3_IMAGE_NOISE_AUG: f32 = H3_KEYFRAME_NOISE_AUG;
/// Qwen3-VL-32B hidden-state layer read by `minimax-h3-image` (layer 50 of 64, pre-norm).
pub const H3_IMAGE_TEXT_LAYER: usize = 50;
/// Maximum prompt / label token budget.
pub const H3_IMAGE_MAX_TOKENS: usize = 4096;
/// Reference short-edge clamping bounds for the VAE encoder (`[1024, 2048]`) and Qwen vision tower (`[1024, 1024]`).
pub const H3_IMAGE_VAE_SHORT_EDGES: (u32, u32) = (1024, 2048);
pub const H3_IMAGE_VISION_SHORT_EDGES: (u32, u32) = (1024, 1024);

/// Packed-row modality tags (`IMAGE_TAG = 0`, `TEXT_TAG = 1`; no audio rows).
pub const H3_IMAGE_TAG: u8 = H3_VIDEO_TAG;
pub const H3_IMAGE_TEXT_TAG: u8 = H3_TEXT_TAG;

/// Fixed 6-step PDD sampling grid (`pdd_config.json`), one FP32 output head per step, no CFG.
pub const H3_IMAGE_STEPS: usize = 6;
pub const H3_IMAGE_SIGMAS: [f64; 7] = [
    1.0,
    0.967_523_694_038_391_1,
    0.887_548_506_259_918_2,
    0.75,
    0.532_773_911_952_972_4,
    0.232_008_874_416_351_32,
    0.0,
];

// ============================================================================
// Configuration, Canvas Snapping & Reference Sizing
// ============================================================================

/// Complete configuration for `minimax-h3-image` (4-for-1 H3 DiT + shared VAE encoder/2D decoder).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinimaxH3ImageConfig {
    pub dit: MinimaxH3Config,
    pub num_pdd_heads: usize,
    pub max_pictures: usize,
    pub grid: u32,
    pub min_side: u32,
    pub max_side: u32,
    pub min_megapixels: f64,
    pub max_megapixels: f64,
    pub default_megapixels: f64,
    pub min_aspect: f64,
    pub max_aspect: f64,
    pub noise_aug: f32,
    pub vae_short_edges: (u32, u32),
    pub vision_short_edges: (u32, u32),
    pub vae_encoder: H3VaeEncoderConfig,
    pub vae_decoder: H3ViTDecoderConfig,
    /// Optional explicit AdaLN modulation table layout for [`MinimaxH3Modulation::AdalnPruned`]
    /// checkpoints (`config.adaln_tables`). Defaults to [`h3_image_adaln_table_layout`] when `None`.
    #[serde(default)]
    pub adaln_table_layout: Option<AdalnTableLayout>,
}

impl Default for MinimaxH3ImageConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl MinimaxH3ImageConfig {
    /// Canonical `minimax-h3-image` configuration matching `minimaxai/minimax-h3-image@0.1.1`.
    pub fn canonical() -> Self {
        let mut dit = MinimaxH3Config::fl2va();
        dit.audio_in_channels = 0;
        Self {
            dit,
            num_pdd_heads: H3_IMAGE_STEPS,
            max_pictures: H3_IMAGE_MAX_PICTURES,
            grid: H3_IMAGE_GRID,
            min_side: H3_IMAGE_MIN_SIDE,
            max_side: H3_IMAGE_MAX_SIDE,
            min_megapixels: H3_IMAGE_MIN_MEGAPIXELS,
            max_megapixels: H3_IMAGE_MAX_MEGAPIXELS,
            default_megapixels: H3_IMAGE_DEFAULT_MEGAPIXELS,
            min_aspect: H3_IMAGE_MIN_ASPECT,
            max_aspect: H3_IMAGE_MAX_ASPECT,
            noise_aug: H3_IMAGE_NOISE_AUG,
            vae_short_edges: H3_IMAGE_VAE_SHORT_EDGES,
            vision_short_edges: H3_IMAGE_VISION_SHORT_EDGES,
            vae_encoder: H3VaeEncoderConfig::canonical(),
            vae_decoder: H3ViTDecoderConfig::image_2d(),
            adaln_table_layout: None,
        }
    }

    /// Return the active [`AdalnTableLayout`] for `AdalnPruned` checkpoints, falling back to the
    /// canonical 6-step `minimax-h3-image` table layout when `adaln_table_layout` is `None`.
    pub fn effective_adaln_table_layout(&self) -> Result<AdalnTableLayout> {
        match self.adaln_table_layout {
            Some(ref layout) => Ok(layout.clone()),
            None => h3_image_adaln_table_layout(),
        }
    }

    /// Validate structural invariants of `MinimaxH3ImageConfig`.
    pub fn validate(&self) -> Result<()> {
        if self.num_pdd_heads != H3_IMAGE_STEPS {
            return Err(MinimaxH3Error::Config(format!(
                "minimax-h3-image requires num_pdd_heads == {H3_IMAGE_STEPS} (got {})",
                self.num_pdd_heads
            )));
        }
        if self.max_pictures == 0 || self.grid == 0 || !self.grid.is_multiple_of(H3_VAE_SPATIAL_COMPRESSION) {
            return Err(MinimaxH3Error::Config(format!(
                "invalid minimax-h3-image grid={} or max_pictures={}",
                self.grid, self.max_pictures
            )));
        }
        if self.min_side == 0 || self.min_side > self.max_side {
            return Err(MinimaxH3Error::Config(format!(
                "invalid minimax-h3-image side bounds [{}..={}]",
                self.min_side, self.max_side
            )));
        }
        if !self.min_megapixels.is_finite()
            || !self.max_megapixels.is_finite()
            || self.min_megapixels <= 0.0
            || self.min_megapixels > self.max_megapixels
        {
            return Err(MinimaxH3Error::Config(format!(
                "invalid minimax-h3-image megapixel bounds [{}..={}]",
                self.min_megapixels, self.max_megapixels
            )));
        }
        if !self.min_aspect.is_finite()
            || !self.max_aspect.is_finite()
            || self.min_aspect <= 0.0
            || self.min_aspect > self.max_aspect
        {
            return Err(MinimaxH3Error::Config(format!(
                "invalid minimax-h3-image aspect bounds [{}..={}]",
                self.min_aspect, self.max_aspect
            )));
        }
        if self.vae_decoder.mode != H3DecoderMode::Image2d {
            return Err(MinimaxH3Error::Config(format!(
                "minimax-h3-image requires H3DecoderMode::Image2d (got {:?})",
                self.vae_decoder.mode
            )));
        }
        self.vae_encoder.validate()?;
        self.vae_decoder.validate()?;
        Ok(())
    }

    fn aspect_grid_spec(&self) -> strassen_media::aspect::AspectGridSpec {
        strassen_media::aspect::AspectGridSpec {
            grid: self.grid,
            min_side: self.min_side,
            max_side: self.max_side,
            min_megapixels: self.min_megapixels,
            max_megapixels: self.max_megapixels,
            min_aspect: self.min_aspect,
            max_aspect: self.max_aspect,
        }
    }

    /// Snap an aspect ratio `(aspect_w, aspect_h)` at `megapixels` onto the 32-px grid, validating
    /// that `megapixels ∈ [min_megapixels, max_megapixels]`, `aspect ∈ [min_aspect, max_aspect]`,
    /// and resulting sides lie in `[min_side, max_side]`.
    pub fn snap_canvas(&self, aspect_w: f64, aspect_h: f64, megapixels: f64) -> Result<(u32, u32)> {
        self.aspect_grid_spec()
            .snap_canvas(aspect_w, aspect_h, megapixels)
            .map_err(|e| MinimaxH3Error::InvalidRequest(format!("minimax-h3-image {e}")))
    }

    /// Fit an arbitrary `(aspect_w, aspect_h)` and `megapixels` into the allowed bounds (clamping
    /// aspect into `[9/21..=21/9]` and megapixels into `[4.0..=20.0]`, matching `Sizes.fit`).
    pub fn fit_canvas(&self, aspect_w: f64, aspect_h: f64, megapixels: f64) -> Result<(u32, u32)> {
        self.aspect_grid_spec()
            .fit_canvas(aspect_w, aspect_h, megapixels)
            .map_err(|e| MinimaxH3Error::InvalidRequest(format!("minimax-h3-image {e}")))
    }
}

/// Diffusers `bound_short_edge` (`minimax_h3_image/model.py::bounded`):
/// if `min(width, height) ∈ [edges.0, edges.1]`, keeps `(width, height)` unchanged; otherwise
/// scales to the nearer bound with both sides snapped to `H3_IMAGE_GRID = 32`.
pub fn bound_short_edge(width: u32, height: u32, edges: (u32, u32)) -> Result<(u32, u32)> {
    Ok(strassen_media::aspect::bound_short_edge(
        width,
        height,
        edges,
        H3_IMAGE_GRID,
    )?)
}

/// Compute a reference picture's raw VAE latent `(latent_height, latent_width)` after bounding its
/// short edge to `H3_IMAGE_VAE_SHORT_EDGES` (`1024..=2048`) and cropping to whole 16-px VAE cells.
pub fn reference_latent_grid(width: u32, height: u32) -> Result<(u32, u32)> {
    let (bw, bh) = bound_short_edge(width, height, H3_IMAGE_VAE_SHORT_EDGES)?;
    let lat_h = bh / H3_VAE_SPATIAL_COMPRESSION;
    let lat_w = bw / H3_VAE_SPATIAL_COMPRESSION;
    if lat_h < 2 || lat_w < 2 {
        return Err(MinimaxH3Error::Geometry(format!(
            "reference image ({width}x{height} -> {bw}x{bh}) produces latent grid ({lat_h}x{lat_w}) smaller than 2x2 patch"
        )));
    }
    Ok((lat_h, lat_w))
}

// ============================================================================
// Fixed 6-Step Schedule (No CFG), AdaLN Tables & Euler Update
// ============================================================================

/// Each of the 6 fixed sampling timesteps `t_i = f32(1.0 - sigma_i)`.
pub fn h3_image_timesteps() -> [f32; H3_IMAGE_STEPS] {
    let mut out = [0.0f32; H3_IMAGE_STEPS];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (1.0f64 - H3_IMAGE_SIGMAS[i]) as f32;
    }
    out
}

/// Exact float32 sigma grid walked by the 6 Euler steps (`[f32(1 - t_0), ..., f32(1 - t_5), 0.0]`),
/// matching `minimax_h3_image/model.py::sigmas()`.
pub fn h3_image_sigmas_f32() -> [f32; H3_IMAGE_STEPS + 1] {
    let ts = h3_image_timesteps();
    let mut out = [0.0f32; H3_IMAGE_STEPS + 1];
    for i in 0..H3_IMAGE_STEPS {
        out[i] = 1.0f32 - ts[i];
    }
    out[H3_IMAGE_STEPS] = 0.0f32;
    out
}

/// Exact first-use [`AdalnTableLayout`] for `minimax-h3-image`'s 6 steps (`table_keys()` in
/// `minimax_h3_image/model.py`): each step's `(t, IMAGE_TAG=0)` and `(t, TEXT_TAG=1)` rows plus
/// the reference pictures' `(0.999, IMAGE_TAG=0)` row.
pub fn h3_image_adaln_table_layout() -> Result<AdalnTableLayout> {
    let mut timesteps: Vec<f32> = Vec::new();
    let mut block_keys: Vec<(usize, u8)> = Vec::new();
    let mut seen_blocks: Vec<(u32, u8)> = Vec::new();

    let canonical_bits = |v: f32| if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() };

    for t in h3_image_timesteps() {
        for (ts, tag) in [
            (t, H3_IMAGE_TAG),
            (t, H3_IMAGE_TEXT_TAG),
            (H3_IMAGE_NOISE_AUG, H3_IMAGE_TAG),
        ] {
            let bits = canonical_bits(ts);
            let t_row = match timesteps.iter().position(|&x| canonical_bits(x) == bits) {
                Some(idx) => idx,
                None => {
                    timesteps.push(ts);
                    timesteps.len() - 1
                }
            };
            if !seen_blocks.contains(&(bits, tag)) {
                seen_blocks.push((bits, tag));
                block_keys.push((t_row, tag));
            }
        }
    }
    AdalnTableLayout::new(timesteps, block_keys)
}

/// One step's deduplicated FP32 Euler update on target image patch tokens:
/// `x_target += (sigma_i - sigma_{i+1}) * v` (no CFG, exact match to `model.py` line 240).
pub fn h3_image_euler_step_f32(
    target_latents: &mut [f32],
    velocity: &[f32],
    step_idx: usize,
) -> Result<()> {
    if step_idx >= H3_IMAGE_STEPS {
        return Err(MinimaxH3Error::Schedule(format!(
            "minimax-h3-image step_idx {step_idx} out of bounds (expected 0..{H3_IMAGE_STEPS})"
        )));
    }
    if target_latents.len() != velocity.len() {
        return Err(MinimaxH3Error::Geometry(format!(
            "h3_image_euler_step_f32 len mismatch: latents={} vs velocity={}",
            target_latents.len(),
            velocity.len()
        )));
    }
    let sigmas = h3_image_sigmas_f32();
    let dt = sigmas[step_idx] - sigmas[step_idx + 1];
    for (x, &v) in target_latents.iter_mut().zip(velocity.iter()) {
        *x += dt * v;
    }
    Ok(())
}

// ============================================================================
// 6 FP32 `pdd_proj_out.{0..5}` Output Heads & DiT Manifest
// ============================================================================

/// Six strict-FP32 per-step output heads (`pdd_proj_out.{0..5}.{weight,bias}`) for
/// `MiniMaxH3ImageTransformer2DModel`.
#[derive(Debug, Clone, PartialEq)]
pub struct H3ImagePddHeads {
    bank: PddOutputHeadBank,
}

impl H3ImagePddHeads {
    /// Declare all 6 FP32 `pdd_proj_out.{0..5}.{weight,bias}` tensors on `loader`.
    pub fn declare_weights(
        config: &MinimaxH3ImageConfig,
        loader: &WeightLoader,
    ) -> Result<Vec<(WeightTensor, WeightTensor)>> {
        config.validate()?;
        let hidden = config.dit.hidden_size as usize;
        let patch_dim = config.dit.video_patch_dim() as usize;
        let mut out = Vec::with_capacity(config.num_pdd_heads);
        for i in 0..config.num_pdd_heads {
            let p = loader.pp(format!("pdd_proj_out.{i}"));
            let w = p.tensor_dtype("weight", [patch_dim, hidden], DType::F32)?;
            let b = p.tensor_dtype("bias", [patch_dim], DType::F32)?;
            out.push((w, b));
        }
        Ok(out)
    }

    /// Build from 6 separate `(weight, bias)` FP32 parameter pairs (`pdd_proj_out.{0..5}`).
    pub fn from_per_step_weights(
        out_features: usize,
        in_features: usize,
        heads: Vec<(Vec<f32>, Vec<f32>)>,
    ) -> Result<Self> {
        if heads.len() != H3_IMAGE_STEPS {
            return Err(MinimaxH3Error::Config(format!(
                "H3ImagePddHeads requires exactly {H3_IMAGE_STEPS} heads, got {}",
                heads.len()
            )));
        }
        let mut weights = Vec::with_capacity(H3_IMAGE_STEPS * out_features * in_features);
        let mut biases = Vec::with_capacity(H3_IMAGE_STEPS * out_features);
        for (i, (w, b)) in heads.into_iter().enumerate() {
            if w.len() != out_features * in_features {
                return Err(MinimaxH3Error::Config(format!(
                    "pdd_proj_out.{i}.weight len {} != [{out_features}, {in_features}]",
                    w.len()
                )));
            }
            if b.len() != out_features {
                return Err(MinimaxH3Error::Config(format!(
                    "pdd_proj_out.{i}.bias len {} != [{out_features}]",
                    b.len()
                )));
            }
            weights.extend_from_slice(&w);
            biases.extend_from_slice(&b);
        }
        let bank = PddOutputHeadBank::new(
            "pdd_proj_out",
            H3_IMAGE_STEPS,
            out_features,
            in_features,
            weights,
            biases,
        )?;
        Ok(Self { bank })
    }

    /// Load from a checkpoint map keyed by `pdd_proj_out.{0..5}.{weight,bias}`.
    pub fn from_f32_map(
        out_features: usize,
        in_features: usize,
        map: &BTreeMap<String, Vec<f32>>,
    ) -> Result<Self> {
        let mut heads = Vec::with_capacity(H3_IMAGE_STEPS);
        for i in 0..H3_IMAGE_STEPS {
            let w_key = format!("pdd_proj_out.{i}.weight");
            let b_key = format!("pdd_proj_out.{i}.bias");
            let w = map
                .get(&w_key)
                .ok_or_else(|| MinimaxH3Error::Config(format!("missing {w_key:?}")))?
                .clone();
            let b = map
                .get(&b_key)
                .ok_or_else(|| MinimaxH3Error::Config(format!("missing {b_key:?}")))?
                .clone();
            heads.push((w, b));
        }
        Self::from_per_step_weights(out_features, in_features, heads)
    }

    /// Number of step heads (`6`).
    #[inline]
    pub fn num_heads(&self) -> usize {
        self.bank.evaluations
    }

    /// Project normalized target-image rows `[rows, hidden]` through head `step_idx` (`0..6`) in strict FP32.
    pub fn project_step_f32(
        &self,
        step_idx: usize,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>> {
        self.bank
            .forward_f32_chunked(step_idx, input, rows, H3_PDD8_HEAD_ROW_CHUNK)
    }

    /// Project a `strassen::v1::tensor::Tensor` through head `step_idx` (`0..6`), returning `DType::F32`.
    pub fn project_step_tensor(
        &self,
        ctx: &StepCtx,
        step_idx: usize,
        normed: &Tensor,
    ) -> Result<Tensor> {
        self.bank.forward_tensor(ctx, step_idx, normed)
    }
}

/// Build the single-source-of-truth [`WeightManifest`] for `MiniMaxH3ImageTransformer2DModel`:
/// 99% shared H3 DiT, with `audio_proj_in`, `audio_proj_out`, and `proj_out` removed and
/// 6 FP32 `pdd_proj_out.{0..5}.{weight,bias}` heads added. Supports both `Full` (`bf16-full`)
/// and `AdalnPruned` (`bf16` / `int8` / `w4a8` / `nvfp4` tabled checkpoints).
pub fn h3_image_dit_weight_manifest(config: &MinimaxH3ImageConfig) -> Result<WeightManifest> {
    config.validate()?;
    let loader = WeightLoader::manifest();
    let _ = MinimaxH3ImageWeights::load(config, &loader)?;
    Ok(loader.finish_manifest())
}

// ============================================================================
// Exact FP64 `[text | ref_pic_0..k | target_image]` Packing & RNG Draw Order
// ============================================================================

/// Complete packed sequence layout for `minimax-h3-image`: `[text | ref_pic_0..k | target_image]`
/// with ZERO audio rows and exact FP64 rotary position IDs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct H3ImagePackedLayout {
    /// Exact FP64 `(t, h, w)` rotary coordinates `[total_tokens, 3]`.
    pub position_ids: Vec<[f64; 3]>,
    /// Per-token modality tag (`0 = image`, `1 = text`).
    pub token_tags: Vec<u8>,
    /// Slice of text tokens (`0..text_tokens`).
    pub text_indices: Range<usize>,
    /// Slice of all image tokens (`text_tokens..total_tokens`, refs followed by target).
    pub image_indices: Range<usize>,
    /// Slice of target-image tokens projected by `pdd_proj_out.{step}` (`text_tokens + reference_rows..total_tokens`).
    pub output_indices: Range<usize>,
    /// Number of reference-picture patch rows (noised at `t = 0.999`).
    pub reference_rows: usize,
    /// Number of target-image patch rows.
    pub target_rows: usize,
    /// Total packed sequence length (`text_tokens + reference_rows + target_rows`).
    pub total_tokens: usize,
}

/// Build the exact `minimax-h3-image` packed sequence (`Diffusers::build_image_packed_sequence`):
/// - `[text | ref_pic_0 | ... | ref_pic_{k-1} | target_image]` (zero audio rows).
/// - `ref_latent_grids`: `(even_h, even_w)` latent grids for each reference (`<= 16`).
/// - `target_latent_h`, `target_latent_w`: even latent dimensions of the target canvas (`height/16`, `width/16`).
pub fn build_h3_image_packed_layout(
    text_tags: &[u8],
    ref_latent_grids: &[(u32, u32)],
    target_latent_h: u32,
    target_latent_w: u32,
) -> Result<H3ImagePackedLayout> {
    if text_tags.is_empty() {
        return Err(MinimaxH3Error::Geometry(
            "minimax-h3-image requires at least 1 text token".into(),
        ));
    }
    if text_tags.iter().any(|&t| t > H3_IMAGE_TEXT_TAG) {
        return Err(MinimaxH3Error::InvalidRequest(
            "minimax-h3-image text_tags must only contain IMAGE_TAG (0) or TEXT_TAG (1)".into(),
        ));
    }
    if ref_latent_grids.len() > H3_IMAGE_MAX_PICTURES {
        return Err(MinimaxH3Error::InvalidRequest(format!(
            "minimax-h3-image supports at most {H3_IMAGE_MAX_PICTURES} reference pictures, got {}",
            ref_latent_grids.len()
        )));
    }
    let patch_h = H3_IMAGE_PATCH_SIZE[1];
    let patch_w = H3_IMAGE_PATCH_SIZE[2];
    if target_latent_h == 0
        || target_latent_w == 0
        || !target_latent_h.is_multiple_of(patch_h)
        || !target_latent_w.is_multiple_of(patch_w)
    {
        return Err(MinimaxH3Error::Geometry(format!(
            "target latent grid ({target_latent_h}x{target_latent_w}) must be positive multiples of ({patch_h}x{patch_w})"
        )));
    }
    let mut reference_rows = 0usize;
    for (idx, &(rh, rw)) in ref_latent_grids.iter().enumerate() {
        if rh == 0 || rw == 0 || !rh.is_multiple_of(patch_h) || !rw.is_multiple_of(patch_w) {
            return Err(MinimaxH3Error::Geometry(format!(
                "reference {idx} latent grid ({rh}x{rw}) must be positive multiples of ({patch_h}x{patch_w})"
            )));
        }
        reference_rows += ((rh / patch_h) * (rw / patch_w)) as usize;
    }
    let texts = text_tags.len();
    let target_rows = ((target_latent_h / patch_h) * (target_latent_w / patch_w)) as usize;
    let total_tokens = texts + reference_rows + target_rows;

    let mut position_ids = vec![[0.0f64; 3]; total_tokens];
    for (i, slot) in position_ids.iter_mut().enumerate().take(texts) {
        slot[0] = i as f64;
    }

    let mut cursor = texts;
    let mut time = texts as f64;
    for &(rh, rw) in ref_latent_grids {
        let (grid, _) = frame_position_grid(rh, rw, patch_h, patch_w);
        for &(hv, wv) in &grid {
            position_ids[cursor] = [time, hv, wv];
            cursor += 1;
        }
        time += 1.0;
    }
    let (target_grid, _) = frame_position_grid(target_latent_h, target_latent_w, patch_h, patch_w);
    for &(hv, wv) in &target_grid {
        position_ids[cursor] = [time, hv, wv];
        cursor += 1;
    }
    debug_assert_eq!(cursor, total_tokens);

    let mut token_tags = Vec::with_capacity(total_tokens);
    token_tags.extend_from_slice(text_tags);
    token_tags.resize(total_tokens, H3_IMAGE_TAG);

    Ok(H3ImagePackedLayout {
        position_ids,
        token_tags,
        text_indices: 0..texts,
        image_indices: texts..total_tokens,
        output_indices: (texts + reference_rows)..total_tokens,
        reference_rows,
        target_rows,
        total_tokens,
    })
}

/// Build the deduplicated FP32 per-row timestep plan for `minimax-h3-image` step `step_idx` (`0..6`):
/// text & target-image rows receive `t = f32(1 - sigma_i)`; reference-picture rows receive
/// `H3_IMAGE_NOISE_AUG = 0.999`.
pub fn h3_image_step_timesteps(
    layout: &H3ImagePackedLayout,
    step_idx: usize,
) -> Result<StepTimestepPlan> {
    if step_idx >= H3_IMAGE_STEPS {
        return Err(MinimaxH3Error::Schedule(format!(
            "minimax-h3-image step_idx {step_idx} out of bounds (expected 0..{H3_IMAGE_STEPS})"
        )));
    }
    let t = h3_image_timesteps()[step_idx];
    let mut row_ts = vec![t; layout.total_tokens];
    let ref_start = layout.image_indices.start;
    let ref_end = ref_start + layout.reference_rows;
    for slot in &mut row_ts[ref_start..ref_end] {
        *slot = H3_IMAGE_NOISE_AUG;
    }
    let mut unique: Vec<f32> = Vec::new();
    for &v in &row_ts {
        if !unique.iter().any(|&u| u.to_bits() == v.to_bits()) {
            unique.push(v);
        }
    }
    unique.sort_by(|a, b| a.total_cmp(b));
    let timestep_indices: Vec<usize> = row_ts
        .iter()
        .map(|&v| {
            unique
                .iter()
                .position(|&u| u.to_bits() == v.to_bits())
                .expect("unique timestep present")
        })
        .collect();
    Ok(StepTimestepPlan {
        unique_timesteps: unique,
        timestep_indices,
    })
}

/// Exact single-stream RNG draw outputs for `minimax-h3-image`, preserving Diffusers' exact draw order:
/// 1. Each reference picture's VAE posterior sample noise (`[1, 24, raw_h_i, raw_w_i]`),
/// 2. Target image initial noise (`[1, 24, 1, target_h, target_w]`),
/// 3. Each reference picture's conditioning noise (`[1, 24, (raw_h_i / 2) * 2, (raw_w_i / 2) * 2]`).
#[derive(Debug, Clone, PartialEq)]
pub struct H3ImageRngDraws {
    pub posterior_noise: Vec<(u32, u32, Vec<f32>)>,
    pub target_noise: Vec<f32>,
    pub reference_noise: Vec<(u32, u32, Vec<f32>)>,
}

/// Draw all Gaussian tensors from one [`GaussianRng`] in `minimax-h3-image`'s exact Diffusers order.
pub fn draw_h3_image_rng<R: GaussianRng>(
    rng: &mut R,
    ref_raw_latent_grids: &[(u32, u32)],
    target_latent_h: u32,
    target_latent_w: u32,
) -> Result<H3ImageRngDraws> {
    if ref_raw_latent_grids.len() > H3_IMAGE_MAX_PICTURES {
        return Err(MinimaxH3Error::InvalidRequest(format!(
            "minimax-h3-image supports at most {H3_IMAGE_MAX_PICTURES} reference pictures, got {}",
            ref_raw_latent_grids.len()
        )));
    }
    // 1. Posterior sample noise for each reference picture at its raw 16-px latent grid.
    let mut posterior_noise = Vec::with_capacity(ref_raw_latent_grids.len());
    for (idx, &(rh, rw)) in ref_raw_latent_grids.iter().enumerate() {
        let label = format!("ref_{idx}_posterior");
        let vals = rng.draw_normal(&label, &[1, H3_IMAGE_LATENT_CHANNELS, rh as usize, rw as usize]);
        posterior_noise.push((rh, rw, vals));
    }
    // 2. Target image initial noise `[1, 24, 1, target_h, target_w]`.
    let target_noise = rng.draw_normal(
        "target_image",
        &[
            1,
            H3_IMAGE_LATENT_CHANNELS,
            1,
            target_latent_h as usize,
            target_latent_w as usize,
        ],
    );
    // 3. Conditioning noise for each reference picture cropped to even patch multiples.
    let mut reference_noise = Vec::with_capacity(ref_raw_latent_grids.len());
    for (idx, &(rh, rw)) in ref_raw_latent_grids.iter().enumerate() {
        let eh = (rh / 2) * 2;
        let ew = (rw / 2) * 2;
        let label = format!("ref_{idx}_noise");
        let vals = rng.draw_normal(&label, &[1, H3_IMAGE_LATENT_CHANNELS, eh as usize, ew as usize]);
        reference_noise.push((eh, ew, vals));
    }
    Ok(H3ImageRngDraws {
        posterior_noise,
        target_noise,
        reference_noise,
    })
}

/// Mix each normalized reference latent with its conditioning noise at `NOISE_AUG = 0.999`
/// (`0.999 * ref + 0.001 * noise`), patchify `(1, 2, 2)`, and concatenate `[refs | target_noise]`
/// into flat `[reference_rows + target_rows, 96]` FP32 patch rows.
pub fn pack_h3_image_latents(
    references: &[(u32, u32, &[f32])],
    reference_noise: &[(u32, u32, &[f32])],
    target_noise: &[f32],
    target_latent_h: u32,
    target_latent_w: u32,
) -> Result<(Vec<f32>, usize)> {
    if references.len() != reference_noise.len() {
        return Err(MinimaxH3Error::Geometry(format!(
            "references len ({}) != reference_noise len ({})",
            references.len(),
            reference_noise.len()
        )));
    }
    let level = H3_IMAGE_NOISE_AUG;
    let inv_level = 1.0f32 - level;
    let mut rows = Vec::new();
    let mut ref_row_count = 0usize;

    for (idx, (&(rh, rw, r_vals), &(nh, nw, n_vals))) in
        references.iter().zip(reference_noise.iter()).enumerate()
    {
        if rh != nh || rw != nw || r_vals.len() != n_vals.len() {
            return Err(MinimaxH3Error::Geometry(format!(
                "reference {idx} latent/noise shape mismatch: ({rh}x{rw}, {}) vs ({nh}x{nw}, {})",
                r_vals.len(),
                n_vals.len()
            )));
        }
        let mixed: Vec<f32> = r_vals
            .iter()
            .zip(n_vals.iter())
            .map(|(&lat, &eps)| level * lat + inv_level * eps)
            .collect();
        let patched = patchify_video_latents(
            &mixed,
            H3_IMAGE_LATENT_CHANNELS,
            1,
            rh as usize,
            rw as usize,
        )?;
        ref_row_count += ((rh / 2) * (rw / 2)) as usize;
        rows.extend_from_slice(&patched);
    }

    let target_patched = patchify_video_latents(
        target_noise,
        H3_IMAGE_LATENT_CHANNELS,
        1,
        target_latent_h as usize,
        target_latent_w as usize,
    )?;
    rows.extend_from_slice(&target_patched);
    Ok((rows, ref_row_count))
}

/// Invert `(1, 2, 2)` patchification on target image rows `[target_rows, 96]` back to
/// `[1, 24, latent_h, latent_w]` (matching `minimax_h3_image/model.py::_unpatchify`).
pub fn unpatchify_h3_image_rows(
    rows: &[f32],
    latent_h: u32,
    latent_w: u32,
) -> Result<Vec<f32>> {
    let (lh, lw) = (latent_h as usize, latent_w as usize);
    if lh == 0 || lw == 0 || !lh.is_multiple_of(2) || !lw.is_multiple_of(2) {
        return Err(MinimaxH3Error::Geometry(format!(
            "unpatchify_h3_image_rows expects positive even latent dims, got ({lh}x{lw})"
        )));
    }
    let gh = lh / 2;
    let gw = lw / 2;
    let patch_dim = H3_IMAGE_LATENT_CHANNELS * 4;
    let expected = gh * gw * patch_dim;
    if rows.len() != expected {
        return Err(MinimaxH3Error::Geometry(format!(
            "unpatchify_h3_image_rows input len {} != expected {expected} ([{}, {patch_dim}])",
            rows.len(),
            gh * gw
        )));
    }
    let mut out = vec![0.0f32; H3_IMAGE_LATENT_CHANNELS * lh * lw];
    for py in 0..gh {
        for px in 0..gw {
            let tok = &rows[(py * gw + px) * patch_dim..(py * gw + px + 1) * patch_dim];
            for c in 0..H3_IMAGE_LATENT_CHANNELS {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let dst = (c * lh + py * 2 + dy) * lw + px * 2 + dx;
                        out[dst] = tok[c * 4 + dy * 2 + dx];
                    }
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Shared 4-for-1 VAE Wiring (`H3VaeEncoder` + `H3ViTDecoder(Image2d)`)
// ============================================================================

/// Shared 4-for-1 VAE bridge for `minimax-h3-image`:
/// - Encodes reference RGB8 images through [`H3VaeEncoder`] with caller-supplied posterior noise,
///   FP16 round-trip, even-patch cropping, and per-channel `(z - mean) / std` normalization.
/// - Decodes normalized `[1, 24, H_lat, W_lat]` image latents through [`H3ViTDecoder`] in
///   [`H3DecoderMode::Image2d`] mode into interleaved `RGB8` [`Rgb8FrameChunk`].
#[derive(Debug)]
pub struct H3ImageVaeBridge {
    pub encoder: H3VaeEncoder,
    pub decoder: H3ViTDecoder,
}

impl H3ImageVaeBridge {
    /// Wrap a loaded [`H3VaeEncoder`] and [`H3ViTDecoder`], enforcing `H3DecoderMode::Image2d`.
    pub fn new(encoder: H3VaeEncoder, decoder: H3ViTDecoder) -> Result<Self> {
        if decoder.config.mode != H3DecoderMode::Image2d {
            return Err(MinimaxH3Error::Config(format!(
                "H3ImageVaeBridge requires H3DecoderMode::Image2d (got {:?})",
                decoder.config.mode
            )));
        }
        Ok(Self { encoder, decoder })
    }

    /// Encode one reference RGB8 image (`[height, width, 3]`, already bounded to `VAE_EDGES`)
    /// using the exact Diffusers `MiniMaxH3ImageEditVaeEncoderStep`:
    /// crop to 16-px cells -> ImageNet normalize -> `H3VaeEncoder` -> posterior sample with
    /// `posterior_noise` -> FP16 round-trip -> crop to even `(2×2)` patches -> `(z - mean) / std`.
    pub fn encode_reference_rgb8(
        &self,
        ctx: &StepCtx,
        rgb8: &[u8],
        width: usize,
        height: usize,
        posterior_noise: &[f32],
        use_tiling: bool,
    ) -> Result<Tensor> {
        let expected_rgb = width
            .checked_mul(height)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| {
                MinimaxH3Error::Geometry(format!(
                    "encode_reference_rgb8 image dimensions ({width}x{height}) overflow byte size"
                ))
            })?;
        if rgb8.len() != expected_rgb {
            return Err(MinimaxH3Error::Geometry(format!(
                "encode_reference_rgb8 RGB8 buffer len {} != expected {expected_rgb} ({width}x{height}x3)",
                rgb8.len()
            )));
        }
        let ratio = self.encoder.config.spatial_compression_ratio();
        let crop_h = (height / ratio) * ratio;
        let crop_w = (width / ratio) * ratio;
        if crop_h < 2 * ratio || crop_w < 2 * ratio {
            return Err(MinimaxH3Error::Geometry(format!(
                "reference image ({width}x{height}) crops to ({crop_w}x{crop_h}) < {}x{}",
                2 * ratio,
                2 * ratio
            )));
        }
        // Crop to whole 16-px cells before ImageNet normalization.
        let mut cropped = Vec::with_capacity(crop_h * crop_w * 3);
        for y in 0..crop_h {
            let row_start = y * width * 3;
            cropped.extend_from_slice(&rgb8[row_start..row_start + crop_w * 3]);
        }
        let norm_vals = normalize_rgb8_frames_to_ncthw(&cropped, 1, crop_h, crop_w)?;
        let act_dtype = self.encoder.weights.conv_in.conv.weight.dtype;
        let pixels =
            upload_tensor_matching_dtype(ctx, &norm_vals, &[1, 3, 1, crop_h, crop_w], act_dtype)?;
        let moments = self.encoder.encode_clip(ctx, &pixels, use_tiling)?;
        let (lat_h, lat_w) = (moments.dim(3)?, moments.dim(4)?);
        let lc = self.encoder.config.latent_channels;
        let expected_noise = lc * lat_h * lat_w;
        if posterior_noise.len() != expected_noise {
            return Err(MinimaxH3Error::Geometry(format!(
                "encode_reference_rgb8 posterior_noise len {} != expected {expected_noise} ([1, {lc}, 1, {lat_h}, {lat_w}])",
                posterior_noise.len(),
            )));
        }
        // Sample `mu + exp(0.5 * clamp(logvar, -30, 20)) * posterior_noise` in strict FP32.
        let m_vals = ctx.to_host_f32(&moments.contiguous(ctx)?)?;
        let (mu, logvar) = m_vals.split_at(expected_noise);
        let sampled_vals: Vec<f32> = (0..expected_noise)
            .map(|i| mu[i] + (0.5 * logvar[i].clamp(-30.0, 20.0)).exp() * posterior_noise[i])
            .collect();
        let sampled = ctx.from_host_f32(&sampled_vals, [1, lc, 1, lat_h, lat_w])?;
        let f16_rt = round_trip_f16_tensor(ctx, &sampled)?;
        let even_h = (lat_h / 2) * 2;
        let even_w = (lat_w / 2) * 2;
        let cropped_lat = f16_rt
            .narrow(3, 0, even_h)?
            .narrow(4, 0, even_w)?
            .contiguous(ctx)?;
        let stats = self.encoder.config.latent_stats()?;
        let norm_5d = stats.normalize_tensor(ctx, &cropped_lat)?;
        Ok(norm_5d
            .contiguous(ctx)?
            .view([1, self.encoder.config.latent_channels, even_h, even_w])?)
    }

    /// Decode normalized `[1, 24, H_lat, W_lat]` image latents through shared `H3ViTDecoder(Image2d)`
    /// into interleaved `RGB8` bytes (`[1, H_lat * 16, W_lat * 16, 3]`).
    pub fn decode_image_rgb8(
        &mut self,
        ctx: &mut StepCtx,
        z_normalized_4d: &Tensor,
        use_tiling: bool,
    ) -> Result<Rgb8FrameChunk> {
        if z_normalized_4d.ndim() != 4 {
            return Err(MinimaxH3Error::Geometry(format!(
                "H3ImageVaeBridge::decode_image_rgb8 expects 4D [1, 24, H, W], got {:?}",
                z_normalized_4d.shape()
            )));
        }
        let stats = self.decoder.config.latent_stats()?;
        let z_denorm = stats.denormalize_tensor(ctx, z_normalized_4d)?;
        let z_cast = strassen::v1::nn::to_dtype(ctx, &z_denorm, self.decoder.weight_dtype())?;
        let decoded = self.decoder.decode_clip(ctx, &z_cast, use_tiling)?;
        let (h, w) = (decoded.dim(2)?, decoded.dim(3)?);
        let vals = ctx.to_host_f32(&decoded.contiguous(ctx)?)?;
        let data = denormalize_ncthw_to_rgb8_frames(&vals, 1, h, w)?;
        Ok(Rgb8FrameChunk {
            num_frames: 1,
            height: h,
            width: w,
            data,
        })
    }
}

// ============================================================================
// Checkpoint Detection, DitArchitecture, & 6-Step PDD Image DiT Pipeline
// ============================================================================

/// Structural heuristic identifying a `MiniMaxH3ImageTransformer2DModel` component
/// (disjoint from `minimax-h3` video: has `pdd_proj_out.0.weight`, no `audio_proj_in.weight`).
pub fn looks_like_minimax_h3_image_component(component: &Component) -> bool {
    let has_audio_in = component
        .tensors
        .iter()
        .any(|t| t.key == "audio_proj_in.weight");
    let has_pdd_head0 = component
        .tensors
        .iter()
        .any(|t| t.key == "pdd_proj_out.0.weight");
    let has_refiner = component
        .tensors
        .iter()
        .any(|t| t.key == "token_refiner.final_norm.weight");
    let has_adaln = component.tensors.iter().any(|t| {
        t.key == "transformer_blocks.0.adaln_proj.linear.weight"
            || t.key == "transformer_blocks.0.adaln_proj.table"
    });
    !has_audio_in && has_pdd_head0 && has_refiner && has_adaln
}

impl MinimaxH3ImageConfig {
    /// Parse a `MiniMaxH3ImageTransformer2DModel` configuration from a `cozytensors/1` component
    /// (supporting both `Full` and PDD-tabled `AdalnPruned` checkpoints).
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::canonical();
        let mut dit = MinimaxH3Config::from_component(component)?;
        dit.audio_in_channels = 0;

        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));

        if let Some(n) = json.get("num_pdd_heads").and_then(serde_json::Value::as_u64) {
            cfg.num_pdd_heads = n as usize;
        }
        let has_norm_out_table = component.tensors.iter().any(|t| t.key == "norm_out.table");
        if has_norm_out_table {
            dit.modulation = MinimaxH3Modulation::AdalnPruned;
        }
        if dit.modulation == MinimaxH3Modulation::AdalnPruned {
            let layout = AdalnTableLayout::from_config_json(&json)
                .or_else(|_| h3_image_adaln_table_layout())?;
            cfg.adaln_table_layout = Some(layout);
        } else {
            cfg.adaln_table_layout = None;
        }

        cfg.dit = dit;
        cfg.validate()?;
        Ok(cfg)
    }
}

/// `MiniMaxH3ImageTransformer2DModel` topology descriptor implementing [`DitArchitecture`]
/// (`ModelFamily::MinimaxH3Image`).
#[derive(Debug, Clone)]
pub struct MinimaxH3ImageModel {
    pub config: MinimaxH3ImageConfig,
}

impl MinimaxH3ImageModel {
    pub fn new(config: MinimaxH3ImageConfig) -> Self {
        Self { config }
    }

    pub fn canonical() -> Self {
        Self::new(MinimaxH3ImageConfig::canonical())
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        Ok(Self::new(MinimaxH3ImageConfig::from_component(component)?))
    }

    pub fn manifest(&self) -> Result<WeightManifest> {
        h3_image_dit_weight_manifest(&self.config)
    }

    fn inner_video_model(&self) -> MinimaxH3Model {
        MinimaxH3Model::new(self.config.dit.clone())
    }
}

impl DitArchitecture for MinimaxH3ImageModel {
    fn family(&self) -> ModelFamily {
        ModelFamily::MinimaxH3Image
    }

    fn variant_name(&self) -> String {
        let canon = MinimaxH3ImageConfig::canonical().dit;
        if self.config.dit.hidden_size == canon.hidden_size
            && self.config.dit.num_layers == canon.num_layers
            && self.config.dit.num_attention_heads == canon.num_attention_heads
        {
            "minimax-h3-image".into()
        } else {
            format!(
                "minimax-h3-image-custom-{}L-d{}",
                self.config.dit.num_layers, self.config.dit.hidden_size
            )
        }
    }

    fn component_name(&self) -> &'static str {
        "transformer"
    }

    fn class_names(&self) -> &'static [&'static str] {
        &["MiniMaxH3ImageTransformer2DModel"]
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.manifest()
            .map(|m| m.to_expected_tensors())
            .unwrap_or_default()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.manifest()
            .map(|m| m.to_block_group_specs())
            .unwrap_or_default()
    }

    fn estimate_activation_bytes(&self, geom: &DenoiseGeometry) -> u64 {
        let tokens = geom.total_sequence_tokens(H3_IMAGE_GRID);
        self.inner_video_model()
            .estimate_activation_bytes_for_tokens(geom.batch, tokens)
    }

    fn default_schedule(&self, _geom: &DenoiseGeometry, _steps: usize, _turbo: bool) -> Vec<f64> {
        H3_IMAGE_SIGMAS.to_vec()
    }

    fn block_graph_spec(
        &self,
        block_index: usize,
        geom: &DenoiseGeometry,
        lane: QuantLane,
    ) -> BlockGraphSpec {
        let seq_len = geom.total_sequence_tokens(H3_IMAGE_GRID);
        let plan = self.inner_video_model().block_plan(block_index, seq_len, lane);
        BlockGraphSpec {
            block_index: plan.block_index,
            name: plan.name,
            region_bytes: plan.weight_bytes,
            estimated_ms: 12.0,
            ops: plan.ops,
        }
    }
}

/// Refiner block inside `MiniMaxH3ImageTransformer2DModel`.
#[derive(Debug)]
struct H3ImageRefinerBlock {
    norm1: RMSNorm,
    norm2: RMSNorm,
    norm_q: RMSNorm,
    norm_k: RMSNorm,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    ff_in: Linear,
    ff_out: Linear,
    attn: Attention,
}

impl H3ImageRefinerBlock {
    fn forward_in_place(&self, ctx: &StepCtx, x: &mut Tensor) -> strassen::Result<()> {
        let seq = x.dim(0)?;
        let (heads, hd) = (self.attn.heads, self.attn.head_dim);
        ctx.scope(|s| {
            let h1 = self.norm1.forward(s, x)?;
            let q = self.to_q.forward(s, &h1)?;
            let k = self.to_k.forward(s, &h1)?;
            let v = self.to_v.forward(s, &h1)?;
            let q = self.norm_q.forward(s, &q.view([1, seq, heads, hd])?)?;
            let k = self.norm_k.forward(s, &k.view([1, seq, heads, hd])?)?;
            let v = v.view([1, seq, heads, hd])?;
            let attn_out = self.attn.forward(s, &q, &k, &v, AttnSpec::new())?;
            let proj = self
                .to_out
                .forward(s, &attn_out.view([seq, heads * hd])?)?;
            add_in_place(s, x, &proj)
        })?;
        ctx.scope(|s| {
            let h2 = self.norm2.forward(s, x)?;
            let ffn = self
                .ff_out
                .forward(s, &swiglu(s, &self.ff_in.forward(s, &h2)?, false)?)?;
            add_in_place(s, x, &ffn)
        })
    }
}

/// Full-checkpoint modulation weights (`time_embedder` + `norm_out.linear`).
#[derive(Debug)]
struct H3ImageFullModulation {
    time_linear_1_w: WeightTensor,
    time_linear_1_b: WeightTensor,
    time_linear_2_w: WeightTensor,
    time_linear_2_b: WeightTensor,
    norm_out_linear: Linear,
}

/// Pinned modulation weights for `MiniMaxH3ImageTransformer2DModel`: either live `time_embedder`
/// + `norm_out.linear` (`Full`) or exact precomputed `norm_out.table` (`AdalnPruned`).
#[derive(Debug)]
enum H3ImagePinnedModulation {
    Full(Box<H3ImageFullModulation>),
    AdalnPruned {
        layout: AdalnTableLayout,
        norm_out_table: Box<AdalnTable>,
    },
}

/// Per-block AdaLN modulation weights: either live `adaln_proj.linear` (`Full`) or precomputed
/// `adaln_proj.table` (`AdalnPruned`).
#[derive(Debug)]
enum H3ImageBlockAdaln {
    Linear(Box<Linear>),
    Table(Box<AdalnTable>),
}

/// Pinned non-block weights for `MiniMaxH3ImageTransformer2DModel`.
#[derive(Debug)]
pub struct MinimaxH3ImagePinned {
    proj_in_w: WeightTensor,
    proj_in_b: WeightTensor,
    context_embedder: Linear,
    norm_out_norm: RMSNorm,
    modulation: H3ImagePinnedModulation,
    refiner_blocks: Vec<H3ImageRefinerBlock>,
    refiner_final_norm: RMSNorm,
    pdd_heads: Vec<(WeightTensor, WeightTensor)>,
}

/// Single streamed transformer block for `MiniMaxH3ImageTransformer2DModel`.
#[derive(Debug)]
pub struct MinimaxH3ImageBlock {
    adaln: H3ImageBlockAdaln,
    norm1: RMSNorm,
    norm2: RMSNorm,
    norm_q: RMSNorm,
    norm_k: RMSNorm,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    ff_in: Linear,
    ff_out: Linear,
    attn: Attention,
}

/// Loaded weights for `MiniMaxH3ImageTransformer2DModel`.
#[derive(Debug)]
pub struct MinimaxH3ImageWeights {
    pub config: MinimaxH3ImageConfig,
    pub pinned: PinnedModule<MinimaxH3ImagePinned>,
    pub blocks: StreamedBlocks<MinimaxH3ImageBlock>,
}

impl MinimaxH3ImageWeights {
    /// Load `MiniMaxH3ImageTransformer2DModel` weights from `loader`, matching
    /// [`h3_image_dit_weight_manifest`] 1-to-1 for both `Full` and `AdalnPruned` checkpoints.
    pub fn load(config: &MinimaxH3ImageConfig, loader: &WeightLoader) -> strassen::Result<Self> {
        config
            .validate()
            .map_err(|e| strassen::Error::Config(e.to_string()))?;
        let dit = &config.dit;
        let hidden = dit.hidden_size as usize;
        let inner = dit.attn_inner_dim() as usize;
        let heads = dit.num_attention_heads as usize;
        let hd = dit.attention_head_dim as usize;
        let ffn = dit.ffn_dim as usize;
        let patch_dim = dit.video_patch_dim() as usize;
        let text_dim = dit.text_dim as usize;
        let freq_dim = dit.freq_dim as usize;
        let t_hid = dit.time_embed_hidden_dim as usize;
        let t_dim = dit.time_embed_dim as usize;
        let adaln_out = (6 * dit.hidden_size * H3_MODALITY_NUM) as usize;
        let is_pruned = dit.modulation == MinimaxH3Modulation::AdalnPruned;
        let table_layout = if is_pruned {
            Some(
                config
                    .effective_adaln_table_layout()
                    .map_err(|e| strassen::Error::Config(e.to_string()))?,
            )
        } else {
            None
        };

        let pinned = loader.pinned_group("h3_image_dit_pinned", |g| {
            let proj_in_w = g.tensor_dtype("proj_in.weight", [hidden, patch_dim], DType::F32)?;
            let proj_in_b = g.tensor_dtype("proj_in.bias", [hidden], DType::F32)?;
            let context_embedder = g.linear_bias("context_embedder", text_dim, hidden)?;
            let norm_out_norm = g
                .pp("norm_out")
                .rms_norm("norm", hidden, dit.final_norm_eps)?;
            let mut refiner_blocks = Vec::with_capacity(dit.num_refiner_layers);
            for i in 0..dit.num_refiner_layers {
                let rb = g.pp(format!("token_refiner.refiner_blocks.{i}"));
                let ra = rb.pp("attn");
                let rf = rb.pp("ff.net");
                refiner_blocks.push(H3ImageRefinerBlock {
                    norm1: rb.rms_norm("norm1", hidden, dit.norm_eps)?,
                    norm2: rb.rms_norm("norm2", hidden, dit.norm_eps)?,
                    norm_q: ra.rms_norm("norm_q", hd, dit.qk_norm_eps)?,
                    norm_k: ra.rms_norm("norm_k", hd, dit.qk_norm_eps)?,
                    to_q: ra.linear("to_q", hidden, inner)?,
                    to_k: ra.linear("to_k", hidden, inner)?,
                    to_v: ra.linear("to_v", hidden, inner)?,
                    to_out: ra.linear("to_out.0", inner, hidden)?,
                    ff_in: rf.linear("0.proj", hidden, 2 * ffn)?,
                    ff_out: rf.linear("2", ffn, hidden)?,
                    attn: Attention::new(heads, hd),
                });
            }
            let refiner_final_norm = g
                .pp("token_refiner")
                .rms_norm("final_norm", hidden, dit.norm_eps)?;
            let modulation = match table_layout.clone() {
                None => {
                    let time_linear_1_w = g.tensor_dtype(
                        "time_embedder.linear_1.weight",
                        [t_hid, freq_dim],
                        DType::F32,
                    )?;
                    let time_linear_1_b =
                        g.tensor_dtype("time_embedder.linear_1.bias", [t_hid], DType::F32)?;
                    let time_linear_2_w = g.tensor_dtype(
                        "time_embedder.linear_2.weight",
                        [t_dim, t_hid],
                        DType::F32,
                    )?;
                    let time_linear_2_b =
                        g.tensor_dtype("time_embedder.linear_2.bias", [t_dim], DType::F32)?;
                    let norm_out_linear = g.linear_bias("norm_out.linear", t_dim, 2 * hidden)?;
                    H3ImagePinnedModulation::Full(Box::new(H3ImageFullModulation {
                        time_linear_1_w,
                        time_linear_1_b,
                        time_linear_2_w,
                        time_linear_2_b,
                        norm_out_linear,
                    }))
                }
                Some(layout) => {
                    let norm_out_table =
                        g.adaln_table("norm_out.table", layout.num_timesteps(), 2, hidden)?;
                    H3ImagePinnedModulation::AdalnPruned {
                        layout,
                        norm_out_table: Box::new(norm_out_table),
                    }
                }
            };
            let mut pdd_heads = Vec::with_capacity(config.num_pdd_heads);
            for i in 0..config.num_pdd_heads {
                let p = g.pp(format!("pdd_proj_out.{i}"));
                let w = p.tensor_dtype("weight", [patch_dim, hidden], DType::F32)?;
                let b = p.tensor_dtype("bias", [patch_dim], DType::F32)?;
                pdd_heads.push((w, b));
            }
            Ok(MinimaxH3ImagePinned {
                proj_in_w,
                proj_in_b,
                context_embedder,
                norm_out_norm,
                modulation,
                refiner_blocks,
                refiner_final_norm,
                pdd_heads,
            })
        })?;

        let block_table_rows = table_layout.as_ref().map(AdalnTableLayout::num_block_rows);
        let blocks = loader.streamed_blocks(
            dit.num_layers,
            |i| format!("h3_image_block_{i}"),
            |i, g| {
                let b = g.pp(format!("transformer_blocks.{i}"));
                let ba = b.pp("attn");
                let bf = b.pp("ff.net");
                let adaln = match block_table_rows {
                    None => H3ImageBlockAdaln::Linear(Box::new(
                        b.pp("adaln_proj").linear_bias("linear", t_dim, adaln_out)?,
                    )),
                    Some(rows) => H3ImageBlockAdaln::Table(Box::new(
                        b.pp("adaln_proj").adaln_table("table", rows, 6, hidden)?,
                    )),
                };
                Ok(MinimaxH3ImageBlock {
                    adaln,
                    norm1: b.rms_norm("norm1", hidden, dit.norm_eps)?,
                    norm2: b.rms_norm("norm2", hidden, dit.norm_eps)?,
                    norm_q: ba.rms_norm("norm_q", hd, dit.qk_norm_eps)?,
                    norm_k: ba.rms_norm("norm_k", hd, dit.qk_norm_eps)?,
                    to_q: ba.linear("to_q", hidden, inner)?,
                    to_k: ba.linear("to_k", hidden, inner)?,
                    to_v: ba.linear("to_v", hidden, inner)?,
                    to_out: ba.linear("to_out.0", inner, hidden)?,
                    ff_in: bf.linear("0.proj", hidden, 2 * ffn)?,
                    ff_out: bf.linear("2", ffn, hidden)?,
                    attn: Attention::new(heads, hd),
                })
            },
        )?;

        Ok(Self {
            config: config.clone(),
            pinned,
            blocks,
        })
    }
}

fn fp32_linear_host(
    ctx: &StepCtx,
    input: &Tensor,
    w: &Tensor,
    b: &Tensor,
) -> strassen::Result<Vec<f32>> {
    let rows = input.dim(0)?;
    let in_dim = input.dim(1)?;
    let out_dim = w.dim(0)?;
    let x = ctx.to_host_f32(&input.contiguous(ctx)?)?;
    let wv = ctx.to_host_f32(&w.contiguous(ctx)?)?;
    let bv = ctx.to_host_f32(&b.contiguous(ctx)?)?;
    let mut out = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        for o in 0..out_dim {
            let wr = &wv[o * in_dim..(o + 1) * in_dim];
            let mut acc = f64::from(bv[o]);
            for k in 0..in_dim {
                acc += f64::from(xr[k]) * f64::from(wr[k]);
            }
            out[r * out_dim + o] = acc as f32;
        }
    }
    Ok(out)
}

/// Apply per-segment learned affine RMSNorm + AdaLN modulation over `range` of `packed_hidden`,
/// matching `minimax-h3`'s GPU-native `RMSNorm::forward_adaln` path.
fn h3_image_norm_adaln_range(
    ctx: &StepCtx,
    packed_hidden: &Tensor,
    norm: &RMSNorm,
    segments: &[(Range<usize>, &[Tensor; 6])],
    range: Range<usize>,
    shift_slot: usize,
    scale_slot: usize,
) -> strassen::Result<Tensor> {
    let mut parts = Vec::with_capacity(segments.len());
    for (seg_range, mods) in segments {
        let lo = seg_range.start.max(range.start);
        let hi = seg_range.end.min(range.end);
        if lo >= hi {
            continue;
        }
        let h_sub = packed_hidden.narrow(0, lo, hi - lo)?;
        parts.push(norm.forward_adaln(ctx, &h_sub, &mods[shift_slot], &mods[scale_slot])?);
    }
    if parts.len() == 1 {
        Ok(parts.pop().expect("single segment"))
    } else {
        let refs: Vec<&Tensor> = parts.iter().collect();
        cat(ctx, &refs, 0)
    }
}

/// Apply per-segment gated residual `packed_hidden[lo..hi] += gate * delta[lo-start..hi-start]`.
fn h3_image_gate_residual_range(
    ctx: &StepCtx,
    packed_hidden: &mut Tensor,
    delta_chunk: &Tensor,
    segments: &[(Range<usize>, &[Tensor; 6])],
    range: Range<usize>,
    gate_slot: usize,
) -> strassen::Result<()> {
    for (seg_range, mods) in segments {
        let lo = seg_range.start.max(range.start);
        let hi = seg_range.end.min(range.end);
        if lo >= hi {
            continue;
        }
        let mut h_sub = packed_hidden.narrow(0, lo, hi - lo)?;
        let d_sub = delta_chunk.narrow(0, lo - range.start, hi - lo)?;
        gate_residual_in_place(ctx, &mut h_sub, &d_sub, Some(&mods[gate_slot]))?;
    }
    Ok(())
}

/// End-to-end 6-step PDD image DiT pipeline for `minimax-h3-image` (`MiniMaxH3ImageTransformer2DModel`).
#[derive(Debug)]
pub struct MinimaxH3ImagePipeline {
    engine: Arc<Engine>,
    weights: MinimaxH3ImageWeights,
    scratch_bytes: usize,
    last_step_high_waters: Vec<usize>,
}

impl MinimaxH3ImagePipeline {
    pub fn new(engine: Arc<Engine>, weights: MinimaxH3ImageWeights) -> Self {
        Self {
            engine,
            weights,
            scratch_bytes: 64 * 1024 * 1024,
            last_step_high_waters: Vec::new(),
        }
    }

    pub fn synthetic(
        engine: Arc<Engine>,
        config: MinimaxH3ImageConfig,
        lane: QuantLane,
        seed: u64,
    ) -> strassen::Result<Self> {
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), lane, seed);
        let weights = MinimaxH3ImageWeights::load(&config, &loader)?;
        Ok(Self::new(engine, weights))
    }

    pub fn with_scratch_bytes(mut self, bytes: usize) -> Self {
        self.scratch_bytes = bytes;
        self
    }

    pub fn config(&self) -> &MinimaxH3ImageConfig {
        &self.weights.config
    }

    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// Scratch arena high-water marks (bytes) recorded after each step of the most recent
    /// [`Self::denoise_6step`] call (used to verify strictly bounded constant memory across steps).
    pub fn last_step_scratch_high_waters(&self) -> &[usize] {
        &self.last_step_high_waters
    }

    /// Execute the exact 6-step PDD denoising loop for `minimax-h3-image`:
    /// - `text_hidden_bf16`: `[text_tokens, text_dim]` BF16 Qwen3-VL layer-50 embeddings.
    /// - `reference_rows_f32`: `[ref_rows, patch_dim]` FP32 noised reference rows (empty for T2I).
    /// - `target_rows_f32`: `[target_rows, patch_dim]` FP32 initial unit Gaussian target rows.
    ///
    /// Returns `(denoised_target_rows_f32, step_ms_vec)`.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_6step(
        &mut self,
        layout: &H3ImagePackedLayout,
        text_hidden_bf16: &[u8],
        reference_rows_f32: &[f32],
        target_rows_f32: &[f32],
        quant_policy: QuantPolicy,
        attn_policy: AttentionPolicy,
        cb: &mut dyn RunCallbacks,
    ) -> strassen::Result<(Vec<f32>, Vec<f64>)> {
        let dit = &self.weights.config.dit;
        let hidden = dit.hidden_size as usize;
        let patch_dim = dit.video_patch_dim() as usize;
        let text_dim = dit.text_dim as usize;
        let freq_dim = dit.freq_dim as usize;
        let heads = dit.num_attention_heads as usize;
        let hd = dit.attention_head_dim as usize;
        let text_tokens = layout.text_indices.len();
        let ref_rows = layout.image_indices.len().saturating_sub(layout.output_indices.len());
        let target_rows = layout.output_indices.len();

        if text_hidden_bf16.len() != text_tokens * text_dim * 2 {
            return Err(strassen::Error::Config(format!(
                "minimax-h3-image text_hidden_bf16 bytes ({}) != [{text_tokens}, {text_dim}] BF16",
                text_hidden_bf16.len()
            )));
        }
        if reference_rows_f32.len() != ref_rows * patch_dim {
            return Err(strassen::Error::Config(format!(
                "minimax-h3-image reference_rows_f32 len ({}) != [{ref_rows}, {patch_dim}]",
                reference_rows_f32.len()
            )));
        }
        if target_rows_f32.len() != target_rows * patch_dim {
            return Err(strassen::Error::Config(format!(
                "minimax-h3-image target_rows_f32 len ({}) != [{target_rows}, {patch_dim}]",
                target_rows_f32.len()
            )));
        }

        let mut ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.scratch_bytes)?
            .with_quant_policy(quant_policy)
            .with_attn_policy(attn_policy)
            .with_cancel(cb.cancel_token());

        // 1. Precompute exact FP64 rotary cos/sin tables over `[text | ref | target]`.
        let (cos_f32, sin_f32) =
            build_h3_rope_tables(&layout.position_ids, dit.rope_freq_dim, dit.rope_theta);
        let half_rot = dit.rotary_dim() / 2;
        let rope = RopeTable::from_cos_sin(
            ctx.from_host_f32(&cos_f32, [layout.total_tokens, half_rot])?,
            ctx.from_host_f32(&sin_f32, [layout.total_tokens, half_rot])?,
            dit.rotary_dim(),
            RopeLayout::SplitHalf,
        )?;

        // 2. Embed text once (`context_embedder -> token_refiner -> final_norm`), optional
        //    noised reference rows once (`proj_in` FP32 -> BF16), and load FP32 PDD head bank
        //    onto host under an explicit `with_pinned` guard, rewinding all temporary tensors
        //    before entering the 6-step denoising loop.
        let (text_emb, ref_emb, pdd_bank) = self.weights.pinned.with_pinned(&ctx, |pinned| {
            let text_emb = ctx.scoped_out([text_tokens, hidden], DType::Bf16, |s, out| {
                let text_raw = s.from_host_bf16(text_hidden_bf16, [text_tokens, text_dim])?;
                let mut h = pinned.context_embedder.forward(s, &text_raw)?;
                for rb in &pinned.refiner_blocks {
                    rb.forward_in_place(s, &mut h)?;
                }
                let normed = pinned.refiner_final_norm.forward(s, &h)?;
                copy_into(s, &normed, out)
            })?;

            let ref_emb = if ref_rows > 0 {
                let r_emb = ctx.scoped_out([ref_rows, hidden], DType::Bf16, |s, out| {
                    let ref_t = s.from_host_f32(reference_rows_f32, [ref_rows, patch_dim])?;
                    let ref_h_f32 = fp32_linear_host(
                        s,
                        &ref_t,
                        pinned.proj_in_w.as_tensor(),
                        pinned.proj_in_b.as_tensor(),
                    )?;
                    let uploaded = s.from_host_f32_as_bf16(&ref_h_f32, [ref_rows, hidden])?;
                    copy_into(s, &uploaded, out)
                })?;
                Some(r_emb)
            } else {
                None
            };

            // Load FP32 PDD head bank once onto host inside a scratch scope so contiguous views rewind.
            let pdd_bank = ctx.scope(|s| {
                let mut head_pairs = Vec::with_capacity(pinned.pdd_heads.len());
                for (w, b) in &pinned.pdd_heads {
                    head_pairs.push((
                        s.to_host_f32(&w.as_tensor().contiguous(s)?)?,
                        s.to_host_f32(&b.as_tensor().contiguous(s)?)?,
                    ));
                }
                H3ImagePddHeads::from_per_step_weights(patch_dim, hidden, head_pairs)
                    .map_err(|e| strassen::Error::Config(e.to_string()))
            })?;
            Ok((text_emb, ref_emb, pdd_bank))
        })?;

        let pre_loop_cursor = ctx.scratch().cursor();
        ctx.scratch().reset_high_water();
        self.last_step_high_waters.clear();

        let mut target_x = target_rows_f32.to_vec();
        let mut step_ms = Vec::with_capacity(H3_IMAGE_STEPS);
        let step_timesteps = h3_image_timesteps();
        let ffn_row_bytes = (dit.ffn_dim as usize)
            .saturating_mul(8)
            .max(hidden.saturating_mul(8));

        // 3. Exact 6-step PDD flow-matching denoising loop.
        //    Every step runs inside `ctx.scope_mut` and every block's attention + chunked FFN runs
        //    inside nested lexical scopes so the scratch cursor returns to `pre_loop_cursor` after
        //    every step (constant bounded VRAM across all 6 steps and all 50 blocks).
        for (step_idx, &sigma) in H3_IMAGE_SIGMAS.iter().enumerate().take(H3_IMAGE_STEPS) {
            if cb.cancel_token().load(Ordering::Acquire) {
                return Ok((target_x, step_ms));
            }
            let step_t0 = Instant::now();
            let step_plan = h3_image_step_timesteps(layout, step_idx)
                .map_err(|e| strassen::Error::Schedule(e.to_string()))?;
            let text_len = text_tokens;
            let ref_start = text_len;
            let target_start = text_len + ref_rows;
            let seq = layout.total_tokens;
            let target_t_slot = step_plan.timestep_indices[target_start];
            let text_t_slot = step_plan.timestep_indices[0];
            let t_step = step_timesteps[step_idx];
            let t_ref = if ref_rows > 0 {
                Some(step_plan.unique_timesteps[step_plan.timestep_indices[ref_start]])
            } else {
                None
            };
            let num_ts = step_plan.unique_timesteps.len();

            let pred_f32_opt: Option<Vec<f32>> = ctx.scope_mut(|step_ctx| {
                // Compute timestep embedding (`Full`) or pre-resolve exact AdaLN table row indices
                // (`AdalnPruned`), and embed current target image latents through FP32 `proj_in`.
                let (temb_silu, table_rows, target_emb) =
                    self.weights.pinned.with_pinned(step_ctx, |pinned| {
                        let (temb_silu, table_rows) = match &pinned.modulation {
                            H3ImagePinnedModulation::Full(full) => {
                                let temb = step_ctx.scoped_out(
                                    [num_ts, dit.time_embed_dim as usize],
                                    DType::Bf16,
                                    |s, out| {
                                        let mut sin_all = Vec::with_capacity(num_ts * freq_dim);
                                        for &tv in &step_plan.unique_timesteps {
                                            sin_all.extend_from_slice(&timestep_sinusoidal_f32(
                                                tv, freq_dim,
                                            ));
                                        }
                                        let t_sin = s.from_host_f32(&sin_all, [num_ts, freq_dim])?;
                                        let t1_f32 = fp32_linear_host(
                                            s,
                                            &t_sin,
                                            full.time_linear_1_w.as_tensor(),
                                            full.time_linear_1_b.as_tensor(),
                                        )?;
                                        let t1_silu: Vec<f32> = t1_f32
                                            .into_iter()
                                            .map(|v| v / (1.0 + (-v).exp()))
                                            .collect();
                                        let t1_t = s.from_host_f32(
                                            &t1_silu,
                                            [num_ts, dit.time_embed_hidden_dim as usize],
                                        )?;
                                        let t2_f32 = fp32_linear_host(
                                            s,
                                            &t1_t,
                                            full.time_linear_2_w.as_tensor(),
                                            full.time_linear_2_b.as_tensor(),
                                        )?;
                                        let t2_silu_f32: Vec<f32> = t2_f32
                                            .iter()
                                            .map(|&v| v / (1.0 + (-v).exp()))
                                            .collect();
                                        let uploaded = s.from_host_f32_as_bf16(
                                            &t2_silu_f32,
                                            [num_ts, dit.time_embed_dim as usize],
                                        )?;
                                        copy_into(s, &uploaded, out)
                                    },
                                )?;
                                (Some(temb), None)
                            }
                            H3ImagePinnedModulation::AdalnPruned { layout: tbl, .. } => {
                                let txt_row = tbl
                                    .lookup_block_row(t_step, H3_IMAGE_TEXT_TAG)
                                    .map_err(|e| strassen::Error::Schedule(e.to_string()))?;
                                let tgt_row = tbl
                                    .lookup_block_row(t_step, H3_IMAGE_TAG)
                                    .map_err(|e| strassen::Error::Schedule(e.to_string()))?;
                                let ref_row = match t_ref {
                                    Some(tr) => Some(
                                        tbl.lookup_block_row(tr, H3_IMAGE_TAG)
                                            .map_err(|e| strassen::Error::Schedule(e.to_string()))?,
                                    ),
                                    None => None,
                                };
                                let out_row = tbl
                                    .lookup_timestep_row(t_step)
                                    .map_err(|e| strassen::Error::Schedule(e.to_string()))?;
                                (None, Some((txt_row, ref_row, tgt_row, out_row)))
                            }
                        };

                        let target_emb = step_ctx.scoped_out(
                            [target_rows, hidden],
                            DType::Bf16,
                            |s, out| {
                                let target_t = s.from_host_f32(&target_x, [target_rows, patch_dim])?;
                                let target_h_f32 = fp32_linear_host(
                                    s,
                                    &target_t,
                                    pinned.proj_in_w.as_tensor(),
                                    pinned.proj_in_b.as_tensor(),
                                )?;
                                let uploaded =
                                    s.from_host_f32_as_bf16(&target_h_f32, [target_rows, hidden])?;
                                copy_into(s, &uploaded, out)
                            },
                        )?;
                        Ok((temb_silu, table_rows, target_emb))
                    })?;

                let mut packed_hidden = if let Some(ref re) = ref_emb {
                    cat(step_ctx, &[&text_emb, re, &target_emb], 0)?
                } else {
                    cat(step_ctx, &[&text_emb, &target_emb], 0)?
                };
                let ffn_chunk = step_ctx
                    .recommended_chunk_rows(ffn_row_bytes)
                    .clamp(64, 1024)
                    .min(seq.max(1));

                // Stream through all DiT blocks via `StreamedBlocks::for_each`, scoping every
                // block and separating attention and chunked-FFN scratch lifetimes!
                self.weights.blocks.for_each(step_ctx, None, |s, _blk_idx, blk| {
                    if cb.cancel_token().load(Ordering::Acquire) {
                        return Ok(());
                    }
                    s.scope(|bs| {
                        let (txt_mod, ref_mod, tgt_mod): (
                            [Tensor; 6],
                            Option<[Tensor; 6]>,
                            [Tensor; 6],
                        ) = match (&blk.adaln, temb_silu.as_ref(), table_rows) {
                            (H3ImageBlockAdaln::Linear(lin), Some(temb), _) => {
                                let mod_all = lin.forward(bs, temb)?;
                                let mod_4d =
                                    mod_all.view([num_ts, H3_MODALITY_NUM as usize, 6, hidden])?;
                                let extract6 =
                                    |t_slot: usize, tag: u8| -> strassen::Result<[Tensor; 6]> {
                                        let base = mod_4d
                                            .narrow(0, t_slot, 1)?
                                            .squeeze(0)?
                                            .narrow(0, usize::from(tag), 1)?
                                            .squeeze(0)?;
                                        let mut v = Vec::with_capacity(6);
                                        for slot in 0..6 {
                                            v.push(base.narrow(0, slot, 1)?.squeeze(0)?);
                                        }
                                        v.try_into().map_err(|_| {
                                            strassen::Error::Config(
                                                "expected 6 AdaLN modulation slots".into(),
                                            )
                                        })
                                    };
                                let tm = extract6(text_t_slot, H3_IMAGE_TEXT_TAG)?;
                                let rm = if ref_rows > 0 {
                                    Some(extract6(
                                        step_plan.timestep_indices[ref_start],
                                        H3_IMAGE_TAG,
                                    )?)
                                } else {
                                    None
                                };
                                let gm = extract6(target_t_slot, H3_IMAGE_TAG)?;
                                (tm, rm, gm)
                            }
                            (
                                H3ImageBlockAdaln::Table(tbl),
                                _,
                                Some((txt_row, ref_row, tgt_row, _out_row)),
                            ) => {
                                let lookup6 = |row_idx: usize| -> strassen::Result<[Tensor; 6]> {
                                    tbl.lookup(bs, row_idx)?.try_into().map_err(|_| {
                                        strassen::Error::Config(
                                            "AdalnPruned block table expected 6 chunks".into(),
                                        )
                                    })
                                };
                                let tm = lookup6(txt_row)?;
                                let rm = match ref_row {
                                    Some(rr) => Some(lookup6(rr)?),
                                    None => None,
                                };
                                let gm = lookup6(tgt_row)?;
                                (tm, rm, gm)
                            }
                            _ => {
                                return Err(strassen::Error::Config(
                                    "MinimaxH3ImageWeights modulation mismatch between pinned and block layers"
                                        .into(),
                                ));
                            }
                        };

                        let mut segs: Vec<(Range<usize>, &[Tensor; 6])> = Vec::with_capacity(3);
                        segs.push((0..text_len, &txt_mod));
                        if let Some(ref rm) = ref_mod {
                            segs.push((ref_start..target_start, rm));
                        }
                        segs.push((target_start..seq, &tgt_mod));

                        // Sublayer 1: Pre-attention GPU RMSNorm+AdaLN -> QKV -> RoPE -> SDPA -> to_out -> residual.
                        // Scoped so Q/K/V/attn_out rewind BEFORE FFN starts!
                        bs.scope(|as_ctx| {
                            let h_attn_in = h3_image_norm_adaln_range(
                                as_ctx,
                                &packed_hidden,
                                &blk.norm1,
                                &segs,
                                0..seq,
                                0,
                                1,
                            )?;
                            let q = blk.to_q.forward(as_ctx, &h_attn_in)?;
                            let k = blk.to_k.forward(as_ctx, &h_attn_in)?;
                            let v = blk.to_v.forward(as_ctx, &h_attn_in)?;
                            let mut q4 = q.view([1, seq, heads, hd])?;
                            let mut k4 = k.view([1, seq, heads, hd])?;
                            rope.apply_qk_in_place(
                                as_ctx,
                                &mut q4,
                                &mut k4,
                                Some(&blk.norm_q),
                                Some(&blk.norm_k),
                            )?;
                            let v4 = v.view([1, seq, heads, hd])?;
                            let attn_out =
                                blk.attn.forward(as_ctx, &q4, &k4, &v4, AttnSpec::new())?;
                            let attn_proj = blk
                                .to_out
                                .forward(as_ctx, &attn_out.view([seq, heads * hd])?)?;
                            h3_image_gate_residual_range(
                                as_ctx,
                                &mut packed_hidden,
                                &attn_proj,
                                &segs,
                                0..seq,
                                2,
                            )
                        })?;

                        // Sublayer 2: Chunked Pre-FFN GPU RMSNorm+AdaLN -> SwiGLU FFN -> residual.
                        // Chunking keeps peak `[chunk, 2 * ffn_dim]` scratch O(chunk) even at 16 MP!
                        bs.chunked(seq, ffn_chunk, |cs, range| {
                            let h_ffn_in = h3_image_norm_adaln_range(
                                cs,
                                &packed_hidden,
                                &blk.norm2,
                                &segs,
                                range.clone(),
                                3,
                                4,
                            )?;
                            let ffn_out = blk.ff_out.forward(
                                cs,
                                &swiglu(cs, &blk.ff_in.forward(cs, &h_ffn_in)?, false)?,
                            )?;
                            h3_image_gate_residual_range(
                                cs,
                                &mut packed_hidden,
                                &ffn_out,
                                &segs,
                                range,
                                5,
                            )
                        })
                    })
                })?;

                if cb.cancel_token().load(Ordering::Acquire) {
                    return Ok(None);
                }

                // 4. Final `norm_out` (GPU-native RMSNorm+AdaLN) + strict-FP32 `pdd_proj_out.{step_idx}`.
                let tgt_hidden = packed_hidden.narrow(0, target_start, target_rows)?;
                let tgt_normed = self.weights.pinned.with_pinned(step_ctx, |pinned| {
                    let (out_shift, out_scale) =
                        match (&pinned.modulation, temb_silu.as_ref(), table_rows) {
                            (H3ImagePinnedModulation::Full(full), Some(temb), _) => {
                                let norm_out_mod = full
                                    .norm_out_linear
                                    .forward(step_ctx, &temb.narrow(0, target_t_slot, 1)?)?
                                    .squeeze(0)?;
                                (
                                    norm_out_mod.narrow(0, 0, hidden)?,
                                    norm_out_mod.narrow(0, hidden, hidden)?,
                                )
                            }
                            (
                                H3ImagePinnedModulation::AdalnPruned { norm_out_table, .. },
                                _,
                                Some((_, _, _, out_row)),
                            ) => {
                                let mut chunks = norm_out_table.lookup(step_ctx, out_row)?;
                                if chunks.len() != 2 {
                                    return Err(strassen::Error::Config(format!(
                                        "AdalnPruned norm_out.table expected 2 chunks, got {}",
                                        chunks.len()
                                    )));
                                }
                                let scale = chunks.pop().expect("scale chunk");
                                let shift = chunks.pop().expect("shift chunk");
                                (shift, scale)
                            }
                            _ => {
                                return Err(strassen::Error::Config(
                                    "MinimaxH3ImageWeights norm_out modulation mismatch".into(),
                                ));
                            }
                        };
                    pinned
                        .norm_out_norm
                        .forward_adaln(step_ctx, &tgt_hidden, &out_shift, &out_scale)
                })?;
                let tgt_normed_f32 = to_dtype(step_ctx, &tgt_normed, DType::F32)?;
                let pred_t = pdd_bank
                    .project_step_tensor(step_ctx, step_idx, &tgt_normed_f32)
                    .map_err(|e| strassen::Error::Kernel(e.to_string()))?;
                let pred_f32 = step_ctx.to_host_f32(&pred_t.contiguous(step_ctx)?)?;
                Ok(Some(pred_f32))
            })?;

            // Every per-step and per-block allocation MUST have rewound back to `pre_loop_cursor`!
            debug_assert_eq!(ctx.scratch().cursor(), pre_loop_cursor);
            self.last_step_high_waters.push(ctx.scratch().high_water_bytes());

            let Some(pred_f32) = pred_f32_opt else {
                return Ok((target_x, step_ms));
            };
            h3_image_euler_step_f32(&mut target_x, &pred_f32, step_idx)
                .map_err(|e| strassen::Error::Schedule(e.to_string()))?;

            let ms = step_t0.elapsed().as_secs_f64() * 1000.0;
            step_ms.push(ms);
            cb.on_progress(step_idx + 1, H3_IMAGE_STEPS, sigma);
        }

        Ok((target_x, step_ms))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ref2va::DeterministicNormalRng;

    #[test]
    fn h3_image_canvas_snapping_bounds_and_short_edge_clamping() {
        let cfg = MinimaxH3ImageConfig::canonical();
        cfg.validate().unwrap();
        assert_eq!(cfg.max_pictures, 16);
        assert_eq!(cfg.grid, 32);

        // Official 16 MP presets from `minimax_h3_image/__init__.py`:
        // 1:1 -> 4096x4096, 16:9 -> 5472x3072, 21:9 -> 6272x2688.
        assert_eq!(cfg.snap_canvas(1.0, 1.0, 16.0).unwrap(), (4096, 4096));
        assert_eq!(cfg.snap_canvas(16.0, 9.0, 16.0).unwrap(), (5472, 3072));
        assert_eq!(cfg.snap_canvas(21.0, 9.0, 16.0).unwrap(), (6272, 2688));
        assert_eq!(cfg.snap_canvas(9.0, 21.0, 16.0).unwrap(), (2688, 6272));

        // Reject out-of-range megapixels (< 4 or > 20) and aspect (> 21:9 or < 9:21).
        assert!(cfg.snap_canvas(1.0, 1.0, 3.9).is_err());
        assert!(cfg.snap_canvas(1.0, 1.0, 20.1).is_err());
        assert!(cfg.snap_canvas(25.0, 9.0, 16.0).is_err());
        assert!(cfg.snap_canvas(9.0, 25.0, 16.0).is_err());

        // `fit_canvas` clamps cleanly into `[4..=20]` MP and `[9/21..=21/9]`.
        let (fw, fh) = cfg.fit_canvas(30.0, 9.0, 16.0).unwrap();
        assert_eq!((fw, fh), (6272, 2688));

        // `bound_short_edge`: preserves size within [1024..=2048], scales smaller/larger onto 32-grid.
        assert_eq!(bound_short_edge(1536, 1024, H3_IMAGE_VAE_SHORT_EDGES).unwrap(), (1536, 1024));
        assert_eq!(bound_short_edge(512, 512, H3_IMAGE_VAE_SHORT_EDGES).unwrap(), (1024, 1024));
        assert_eq!(bound_short_edge(4096, 4096, H3_IMAGE_VAE_SHORT_EDGES).unwrap(), (2048, 2048));
        assert_eq!(reference_latent_grid(1024, 1024).unwrap(), (64, 64));
    }

    #[test]
    fn h3_image_6_step_schedule_adaln_tables_and_euler_step() {
        let ts = h3_image_timesteps();
        let sigmas = h3_image_sigmas_f32();
        assert_eq!(ts.len(), 6);
        assert_eq!(sigmas.len(), 7);
        assert_eq!(ts[0], 0.0f32);
        assert_eq!(sigmas[0], 1.0f32);
        assert_eq!(sigmas[6], 0.0f32);
        for i in 0..6 {
            assert!(sigmas[i] > sigmas[i + 1], "sigmas must strictly decrease");
            assert!((ts[i] - (1.0f32 - sigmas[i])).abs() < 1e-6);
        }

        // AdaLN table covers all 6 steps for IMAGE_TAG & TEXT_TAG plus NOISE_AUG=0.999 for IMAGE_TAG.
        let layout = h3_image_adaln_table_layout().unwrap();
        assert_eq!(layout.num_timesteps(), 7); // 6 step timesteps + 0.999
        assert_eq!(layout.num_block_rows(), 13); // 6*2 + 1 (0.999, IMAGE_TAG)

        // Euler step updates target rows in FP32 without CFG.
        let mut x = vec![1.0f32, -0.5, 0.25, 0.0];
        let v = vec![0.5f32, 1.0, -2.0, 4.0];
        let dt0 = sigmas[0] - sigmas[1];
        h3_image_euler_step_f32(&mut x, &v, 0).unwrap();
        assert!((x[0] - (1.0 + dt0 * 0.5)).abs() < 1e-6);
        assert!((x[3] - (dt0 * 4.0)).abs() < 1e-6);
    }

    #[test]
    fn h3_image_16_ref_packing_rng_order_and_6_head_fp32_output() {
        // Pack 16 references (max allowed) + target image with ZERO audio rows.
        let ref_grids: Vec<(u32, u32)> = (0..16).map(|_| (4u32, 4u32)).collect();
        let text_tags = vec![H3_IMAGE_TEXT_TAG, H3_IMAGE_TEXT_TAG, H3_IMAGE_IMAGE_TAG_CHECK];
        let packed = build_h3_image_packed_layout(&text_tags, &ref_grids, 4, 4).unwrap();
        assert_eq!(packed.reference_rows, 16 * 4);
        assert_eq!(packed.target_rows, 4);
        assert_eq!(packed.total_tokens, 3 + 64 + 4);
        assert_eq!(packed.text_indices, 0..3);
        assert_eq!(packed.image_indices, 3..71);
        assert_eq!(packed.output_indices, 67..71);
        // Check FP64 rotary times: text 0,1,2 -> ref 0 at 3.0 -> ... -> ref 15 at 18.0 -> target at 19.0.
        assert_eq!(packed.position_ids[0][0], 0.0);
        assert_eq!(packed.position_ids[2][0], 2.0);
        assert_eq!(packed.position_ids[3][0], 3.0);
        assert_eq!(packed.position_ids[66][0], 18.0);
        assert_eq!(packed.position_ids[67][0], 19.0);
        assert!(packed.token_tags[3..].iter().all(|&t| t == H3_IMAGE_TAG));

        // 17 references must be refused loudly.
        let too_many: Vec<(u32, u32)> = (0..17).map(|_| (4u32, 4u32)).collect();
        assert!(build_h3_image_packed_layout(&text_tags, &too_many, 4, 4).is_err());

        // Step timesteps assign NOISE_AUG = 0.999 to reference rows and `t_step` to text/target rows.
        let step0 = h3_image_step_timesteps(&packed, 0).unwrap();
        assert_eq!(step0.unique_timesteps, vec![0.0f32, H3_IMAGE_NOISE_AUG]);
        assert_eq!(step0.timestep_indices[0], 0); // text
        assert_eq!(step0.timestep_indices[3], 1); // ref_0 -> 0.999
        assert_eq!(step0.timestep_indices[67], 0); // target -> 0.0

        // Verify exact single-stream RNG draw order: posterior[0..k], target, ref_noise[0..k].
        let raw_grids = [(5u32, 4u32), (4u32, 5u32)];
        let mut rng_a = DeterministicNormalRng::new(999);
        let draws = draw_h3_image_rng(&mut rng_a, &raw_grids, 4, 4).unwrap();
        let mut rng_b = DeterministicNormalRng::new(999);
        assert_eq!(draws.posterior_noise[0].2, rng_b.draw_normal("p0", &[1, 24, 5, 4]));
        assert_eq!(draws.posterior_noise[1].2, rng_b.draw_normal("p1", &[1, 24, 4, 5]));
        assert_eq!(draws.target_noise, rng_b.draw_normal("t", &[1, 24, 1, 4, 4]));
        assert_eq!(draws.reference_noise[0].2, rng_b.draw_normal("r0", &[1, 24, 4, 4]));
        assert_eq!(draws.reference_noise[1].2, rng_b.draw_normal("r1", &[1, 24, 4, 4]));
        assert_eq!(
            rng_a.trace.iter().map(|(l, _)| l.as_str()).collect::<Vec<_>>(),
            vec!["ref_0_posterior", "ref_1_posterior", "target_image", "ref_0_noise", "ref_1_noise"]
        );

        // Verify pack + unpatchify round-trip on target image rows.
        let ref0 = vec![1.0f32; 24 * 4 * 4];
        let (packed_lat, ref_rows) = pack_h3_image_latents(
            &[(4, 4, &ref0)],
            &[(4, 4, &draws.reference_noise[0].2)],
            &draws.target_noise,
            4,
            4,
        )
        .unwrap();
        assert_eq!(ref_rows, 4);
        let unpatched = unpatchify_h3_image_rows(&packed_lat[ref_rows * 96..], 4, 4).unwrap();
        assert_eq!(unpatched, draws.target_noise);

        // Verify 6-head FP32 output selection (`pdd_proj_out.{0..5}`) + DiT manifest excludes audio heads.
        let mut heads = Vec::new();
        for s in 0..6 {
            let mut w = vec![0.0f32; 4 * 8];
            for o in 0..4 {
                w[o * 8 + o] = (s + 1) as f32;
            }
            let b = vec![(s as f32) * 10.0; 4];
            heads.push((w, b));
        }
        let bank = H3ImagePddHeads::from_per_step_weights(4, 8, heads).unwrap();
        assert_eq!(bank.num_heads(), 6);
        let x = [1.0f32, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0];
        let y0 = bank.project_step_f32(0, &x, 1).unwrap();
        let y5 = bank.project_step_f32(5, &x, 1).unwrap();
        assert_eq!(y0, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(y5, vec![56.0, 62.0, 68.0, 74.0]);
        assert!(bank.project_step_f32(6, &x, 1).is_err());

        let manifest = h3_image_dit_weight_manifest(&MinimaxH3ImageConfig::canonical()).unwrap();
        assert!(!manifest.weights.iter().any(|w| w.key.contains("audio_proj")));
        assert!(!manifest.weights.iter().any(|w| w.key == "proj_out.weight"));
        let norm_out_w = manifest
            .weights
            .iter()
            .find(|w| w.key == "norm_out.norm.weight")
            .expect("missing norm_out.norm.weight");
        assert_eq!(norm_out_w.shape.as_slice(), &[5376]);
        for blk_idx in 0..50 {
            let n1 = manifest
                .weights
                .iter()
                .find(|w| w.key == format!("transformer_blocks.{blk_idx}.norm1.weight"))
                .expect("missing block norm1.weight");
            let n2 = manifest
                .weights
                .iter()
                .find(|w| w.key == format!("transformer_blocks.{blk_idx}.norm2.weight"))
                .expect("missing block norm2.weight");
            assert_eq!(n1.shape.as_slice(), &[5376]);
            assert_eq!(n2.shape.as_slice(), &[5376]);
        }
        for i in 0..6 {
            let wk = format!("pdd_proj_out.{i}.weight");
            let bk = format!("pdd_proj_out.{i}.bias");
            let w_entry = manifest.weights.iter().find(|w| w.key == wk).unwrap();
            let b_entry = manifest.weights.iter().find(|w| w.key == bk).unwrap();
            assert_eq!(w_entry.dtype, DType::F32);
            assert_eq!(b_entry.dtype, DType::F32);
            assert_eq!(w_entry.shape.as_slice(), &[96, 5376]);
            assert_eq!(b_entry.shape.as_slice(), &[96]);
        }
    }

    const H3_IMAGE_IMAGE_TAG_CHECK: u8 = H3_IMAGE_TAG;

    #[test]
    fn h3_image_vae_bridge_roundtrips_shared_encoder_and_image2d_decoder() {
        use strassen::kernels::QuantLane;

        let enc_cfg = H3VaeEncoderConfig {
            in_channels: 3,
            latent_channels: 4,
            block_out_channels: vec![4, 8],
            layers_per_block: 1,
            spatial_downsample_factors: vec![2, 2],
            temporal_downsample_factors: vec![2, 2],
            norm_num_groups: 2,
            norm_eps: 1e-6,
            clip_length: 5,
            token_drop: 1,
            tile_size: 16,
            min_overlap: 8,
            tile_batch_size: 2,
            latents_mean: vec![0.0; 4],
            latents_std: vec![1.0; 4],
        };
        let dec_cfg = H3ViTDecoderConfig {
            mode: H3DecoderMode::Image2d,
            latent_channels: 4,
            out_channels: 3,
            num_layers: 1,
            num_attention_heads: 2,
            attention_head_dim: 8,
            ffn_mult: 2,
            num_register_tokens: 2,
            rope_theta: 100.0,
            rope_dim_ratio: 0.5,
            norm_eps: 1e-5,
            patch_size_t: 1,
            patch_size_s: 4,
            clip_length: 1,
            token_drop: 0,
            tile_size: 16,
            min_overlap: 8,
            tile_batch_size: 2,
            latents_mean: vec![0.0; 4],
            latents_std: vec![1.0; 4],
        };
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 4242);
        let encoder = H3VaeEncoder::load(enc_cfg, &loader).unwrap();
        let decoder = H3ViTDecoder::load(dec_cfg, &loader).unwrap();
        let mut bridge = H3ImageVaeBridge::new(encoder, decoder).unwrap();

        let mut ctx = StepCtx::new(32 * 1024 * 1024);
        ctx.begin_step();
        let rgb8: Vec<u8> = (0..16 * 16 * 3).map(|i| ((i * 13) % 256) as u8).collect();
        let noise = vec![0.0f32; 4 * 4 * 4];
        let lat = bridge
            .encode_reference_rgb8(&ctx, &rgb8, 16, 16, &noise, false)
            .unwrap();
        assert_eq!(lat.shape(), &[1, 4, 4, 4]);
        let decoded = bridge.decode_image_rgb8(&mut ctx, &lat, false).unwrap();
        assert_eq!(decoded.num_frames, 1);
        assert_eq!(decoded.width, 16);
        assert_eq!(decoded.height, 16);
        assert_eq!(decoded.data.len(), 16 * 16 * 3);

        // Explicit FP32 Euler latent decodes cleanly through a BF16-weight decoder.
        assert_eq!(bridge.decoder.weight_dtype(), DType::Bf16);
        let f32_lat = ctx
            .from_host_f32(&vec![0.25f32; 4 * 4 * 4], [1, 4, 4, 4])
            .unwrap();
        assert_eq!(f32_lat.dtype(), DType::F32);
        let decoded_f32 = bridge.decode_image_rgb8(&mut ctx, &f32_lat, false).unwrap();
        assert_eq!(decoded_f32.data.len(), 16 * 16 * 3);
        let direct_f32 = bridge
            .decoder
            .decode_image_rgb8(&mut ctx, &f32_lat, false)
            .unwrap();
        assert_eq!(direct_f32.data, decoded_f32.data);

        // Short RGB8 slice must return a clean Geometry error before cropping (never panic).
        let short_rgb8 = &rgb8[..rgb8.len() - 1];
        let err = bridge
            .encode_reference_rgb8(&ctx, short_rgb8, 16, 16, &noise, false)
            .expect_err("short RGB8 slice must be rejected");
        assert!(matches!(err, MinimaxH3Error::Geometry(_)), "got {err:?}");
    }

    #[test]
    fn h3_image_adaln_pruned_manifest_from_component_and_6step_denoise() {
        use strassen::kernels::SmArch;
        use strassen::model::NoopCallbacks;
        use tensorfs::format::{
            Body, ClassRef, Config as TfsConfig, Dtype as TfsDtype, Location, Tensor as TfsTensor,
        };

        // 1. Canonical AdalnPruned manifest has norm_out.table + adaln_proj.table and NO time_embedder.
        let mut canon_pruned = MinimaxH3ImageConfig::canonical();
        canon_pruned.dit.modulation = MinimaxH3Modulation::AdalnPruned;
        let manifest = h3_image_dit_weight_manifest(&canon_pruned).unwrap();
        assert!(
            !manifest.weights.iter().any(|w| w.key.starts_with("time_embedder.")),
            "AdalnPruned minimax-h3-image must NOT expect time_embedder.*"
        );
        assert!(
            !manifest.weights.iter().any(|w| w.key == "norm_out.linear.weight"),
            "AdalnPruned minimax-h3-image must NOT expect norm_out.linear.weight"
        );
        assert!(
            !manifest
                .weights
                .iter()
                .any(|w| w.key.ends_with("adaln_proj.linear.weight")),
            "AdalnPruned minimax-h3-image must NOT expect adaln_proj.linear.weight"
        );
        let norm_out_tbl = manifest
            .weights
            .iter()
            .find(|w| w.key == "norm_out.table")
            .expect("missing norm_out.table");
        assert_eq!(norm_out_tbl.shape.as_slice(), &[7, 2, 5376]);
        let norm_out_w = manifest
            .weights
            .iter()
            .find(|w| w.key == "norm_out.norm.weight")
            .expect("AdalnPruned manifest missing norm_out.norm.weight");
        assert_eq!(norm_out_w.shape.as_slice(), &[5376]);
        for blk_idx in 0..50 {
            assert!(
                manifest
                    .weights
                    .iter()
                    .any(|w| w.key == format!("transformer_blocks.{blk_idx}.norm1.weight")),
                "AdalnPruned manifest missing transformer_blocks.{blk_idx}.norm1.weight"
            );
            assert!(
                manifest
                    .weights
                    .iter()
                    .any(|w| w.key == format!("transformer_blocks.{blk_idx}.norm2.weight")),
                "AdalnPruned manifest missing transformer_blocks.{blk_idx}.norm2.weight"
            );
        }
        let blk0_tbl = manifest
            .weights
            .iter()
            .find(|w| w.key == "transformer_blocks.0.adaln_proj.table")
            .expect("missing transformer_blocks.0.adaln_proj.table");
        assert_eq!(blk0_tbl.shape.as_slice(), &[13, 6, 5376]);

        // 2. `MinimaxH3ImageConfig::from_component` detects AdalnPruned from real tabled tensors + config.
        let layout = h3_image_adaln_table_layout().unwrap();
        let mut cfg_map = TfsConfig::new();
        cfg_map.insert(
            "adaln_tables".into(),
            serde_json::from_value(layout.to_config_json().unwrap()).unwrap(),
        );
        let make_t = |key: &str, shape: &[u64]| TfsTensor {
            key: key.into(),
            dtype: TfsDtype::BF16,
            shape: shape.to_vec(),
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: 0,
            }),
        };
        let comp = Component {
            name: "transformer".into(),
            class: ClassRef::new("diffusers", "0.43.0", "MiniMaxH3ImageTransformer2DModel"),
            config: cfg_map,
            tensors: vec![
                make_t("proj_in.weight", &[5376, 96]),
                make_t("context_embedder.weight", &[5376, 5120]),
                make_t("token_refiner.final_norm.weight", &[5376]),
                make_t("transformer_blocks.0.adaln_proj.table", &[13, 6, 5376]),
                make_t("transformer_blocks.0.attn.norm_q.weight", &[128]),
                make_t("transformer_blocks.0.attn.to_q.weight", &[5376, 5376]),
                make_t("transformer_blocks.0.ff.net.2.weight", &[5376, 14336]),
                make_t("norm_out.table", &[7, 2, 5376]),
                make_t("pdd_proj_out.0.weight", &[96, 5376]),
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert!(looks_like_minimax_h3_image_component(&comp));
        let parsed = MinimaxH3ImageConfig::from_component(&comp).unwrap();
        assert_eq!(parsed.dit.modulation, MinimaxH3Modulation::AdalnPruned);
        assert_eq!(parsed.adaln_table_layout.as_ref().unwrap().num_timesteps(), 7);
        assert_eq!(parsed.adaln_table_layout.as_ref().unwrap().num_block_rows(), 13);

        // 3. End-to-end 6-step PDD CPU denoise on AdalnPruned (Int8ConvRot!) with a reference image!
        let engine = Engine::cpu(SmArch::Sm120);
        let mut tiny = MinimaxH3ImageConfig::canonical();
        tiny.dit.variant = crate::MinimaxH3Variant::Custom;
        tiny.dit.modulation = MinimaxH3Modulation::AdalnPruned;
        tiny.dit.hidden_size = 32;
        tiny.dit.num_attention_heads = 2;
        tiny.dit.attention_head_dim = 16;
        tiny.dit.ffn_dim = 64;
        tiny.dit.num_layers = 1;
        tiny.dit.num_refiner_layers = 1;
        tiny.dit.in_channels = 24;
        tiny.dit.audio_in_channels = 0;
        tiny.dit.text_dim = 32;
        tiny.dit.rope_freq_dim = 2;
        tiny.adaln_table_layout = Some(layout);

        let mut pipe =
            MinimaxH3ImagePipeline::synthetic(Arc::clone(&engine), tiny, QuantLane::Int8ConvRot, 77)
                .unwrap();
        let packed = build_h3_image_packed_layout(&[1, 1, 1], &[(2, 2)], 2, 2).unwrap();
        let text_bf16 = vec![0u8; 3 * 32 * 2];
        let ref_rows = vec![0.1f32; 96];
        let target_rows = vec![0.2f32; 96];
        let mut cb = NoopCallbacks::new();
        let (out_rows, step_ms) = pipe
            .denoise_6step(
                &packed,
                &text_bf16,
                &ref_rows,
                &target_rows,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb,
            )
            .unwrap();
        assert_eq!(step_ms.len(), H3_IMAGE_STEPS);
        assert_eq!(out_rows.len(), 96);
        assert!(out_rows.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn h3_image_denoise_6step_keeps_constant_bounded_scratch_across_blocks_and_steps() {
        use strassen::kernels::SmArch;
        use strassen::model::NoopCallbacks;

        let engine = Engine::cpu(SmArch::Sm120);
        let mut cfg = MinimaxH3ImageConfig::canonical();
        cfg.dit.variant = crate::MinimaxH3Variant::Custom;
        cfg.dit.modulation = MinimaxH3Modulation::AdalnPruned;
        cfg.dit.hidden_size = 32;
        cfg.dit.num_attention_heads = 2;
        cfg.dit.attention_head_dim = 16;
        cfg.dit.ffn_dim = 64;
        cfg.dit.num_layers = 4; // Multi-block to verify O(1)-block scratch reuse
        cfg.dit.num_refiner_layers = 2;
        cfg.dit.in_channels = 24;
        cfg.dit.audio_in_channels = 0;
        cfg.dit.text_dim = 32;
        cfg.dit.rope_freq_dim = 2;
        cfg.adaln_table_layout = Some(h3_image_adaln_table_layout().unwrap());

        let mut pipe_4l = MinimaxH3ImagePipeline::synthetic(
            Arc::clone(&engine),
            cfg.clone(),
            QuantLane::Bf16,
            101,
        )
        .unwrap()
        .with_scratch_bytes(4 * 1024 * 1024);

        let mut cfg_1l = cfg.clone();
        cfg_1l.dit.num_layers = 1;
        let mut pipe_1l =
            MinimaxH3ImagePipeline::synthetic(Arc::clone(&engine), cfg_1l, QuantLane::Bf16, 101)
                .unwrap()
                .with_scratch_bytes(4 * 1024 * 1024);

        let packed = build_h3_image_packed_layout(&[1, 1, 1, 1], &[(2, 2)], 4, 4).unwrap();
        let text_bf16 = vec![0u8; 4 * 32 * 2];
        let ref_rows = vec![0.1f32; packed.reference_rows * 96];
        let target_rows = vec![0.2f32; packed.target_rows * 96];

        let mut cb4 = NoopCallbacks::new();
        let (out4, ms4) = pipe_4l
            .denoise_6step(
                &packed,
                &text_bf16,
                &ref_rows,
                &target_rows,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb4,
            )
            .unwrap();
        assert_eq!(ms4.len(), H3_IMAGE_STEPS);
        assert!(out4.iter().all(|v| v.is_finite()));

        // 1. Scratch high-water mark MUST be strictly constant across all 6 denoising steps
        //    (zero per-step growth — prevents Pass 4 Step-2 `CUresult 2` OOM!).
        let hw = pipe_4l.last_step_scratch_high_waters();
        assert_eq!(hw.len(), H3_IMAGE_STEPS);
        assert!(hw[0] > 0);
        for (step, &bytes) in hw.iter().enumerate() {
            assert_eq!(
                bytes, hw[0],
                "step {step} scratch high-water ({bytes} B) grew past step 0 ({} B)",
                hw[0]
            );
        }

        // 2. Scratch high-water mark MUST also be O(1) in `num_layers` (4 blocks == 1 block!).
        let mut cb1 = NoopCallbacks::new();
        let _ = pipe_1l
            .denoise_6step(
                &packed,
                &text_bf16,
                &ref_rows,
                &target_rows,
                QuantPolicy::auto(),
                AttentionPolicy::auto(),
                &mut cb1,
            )
            .unwrap();
        assert_eq!(
            pipe_4l.last_step_scratch_high_waters()[0],
            pipe_1l.last_step_scratch_high_waters()[0],
            "4-block scratch high-water must equal 1-block scratch high-water (zero per-block leak)"
        );
    }

    #[test]
    fn h3_image_learned_rmsnorm_weights_affect_denoise_output() {
        use strassen::kernels::SmArch;
        use strassen::model::NoopCallbacks;

        let engine = Engine::cpu(SmArch::Sm120);
        let mut cfg = MinimaxH3ImageConfig::canonical();
        cfg.dit.variant = crate::MinimaxH3Variant::Custom;
        cfg.dit.modulation = MinimaxH3Modulation::AdalnPruned;
        cfg.dit.hidden_size = 32;
        cfg.dit.num_attention_heads = 2;
        cfg.dit.attention_head_dim = 16;
        cfg.dit.ffn_dim = 64;
        cfg.dit.num_layers = 1;
        cfg.dit.num_refiner_layers = 1;
        cfg.dit.in_channels = 24;
        cfg.dit.audio_in_channels = 0;
        cfg.dit.text_dim = 32;
        cfg.dit.rope_freq_dim = 2;
        cfg.adaln_table_layout = Some(h3_image_adaln_table_layout().unwrap());

        let manifest = h3_image_dit_weight_manifest(&cfg).unwrap();

        let encode_bf16 = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                let bits = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        };
        let encode_f32 = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };

        // Build deterministic host-bytes map with unit RMSNorm weights and non-zero linear weights.
        let mut base_map = BTreeMap::new();
        for (w_idx, w) in manifest.weights.iter().enumerate() {
            let numel = w.shape.numel().unwrap();
            let is_norm = w.key.ends_with(".norm1.weight")
                || w.key.ends_with(".norm2.weight")
                || w.key == "norm_out.norm.weight"
                || w.key.ends_with(".norm_q.weight")
                || w.key.ends_with(".norm_k.weight")
                || w.key == "token_refiner.final_norm.weight";
            let vals: Vec<f32> = if is_norm {
                vec![1.0f32; numel]
            } else if w.key.ends_with(".table") {
                // Non-zero AdaLN gates/shifts/scales so attention & FFN sublayers contribute visibly.
                (0..numel)
                    .map(|k| 0.25 + 0.05 * (((k + w_idx) % 7) as f32 - 3.0))
                    .collect()
            } else {
                (0..numel)
                    .map(|k| 0.08 * (((k * 13 + w_idx * 7) % 11) as f32 - 5.0))
                    .collect()
            };
            let bytes = match w.dtype {
                DType::F32 => encode_f32(&vals),
                DType::Bf16 => encode_bf16(&vals),
                other => panic!("unexpected dtype {other} for {}", w.key),
            };
            base_map.insert(w.key.clone(), (bytes, w.shape, w.dtype));
        }

        let packed = build_h3_image_packed_layout(&[1, 1, 1], &[], 2, 2).unwrap();
        let text_bf16 = encode_bf16(
            &(0..3 * 32)
                .map(|i| 0.2 * ((i % 9) as f32 - 4.0))
                .collect::<Vec<_>>(),
        );
        let target_rows: Vec<f32> = (0..96).map(|i| 0.15 * ((i % 7) as f32 - 3.0)).collect();

        let run_with_map =
            |map: BTreeMap<String, (Vec<u8>, strassen::v1::tensor::DimVec, DType)>| -> Vec<f32> {
                let loader =
                    WeightLoader::from_host_bytes_on_engine(Arc::clone(&engine), map).unwrap();
                let weights = MinimaxH3ImageWeights::load(&cfg, &loader).unwrap();
                let mut pipe = MinimaxH3ImagePipeline::new(Arc::clone(&engine), weights)
                    .with_scratch_bytes(4 * 1024 * 1024);
                let mut cb = NoopCallbacks::new();
                pipe.denoise_6step(
                    &packed,
                    &text_bf16,
                    &[],
                    &target_rows,
                    QuantPolicy::auto(),
                    AttentionPolicy::auto(),
                    &mut cb,
                )
                .unwrap()
                .0
            };

        let base_out = run_with_map(base_map.clone());

        // Perturbing EACH of `norm1`, `norm2`, and `norm_out.norm` MUST materially change output!
        for norm_key in [
            "transformer_blocks.0.norm1.weight",
            "transformer_blocks.0.norm2.weight",
            "norm_out.norm.weight",
        ] {
            let mut mod_map = base_map.clone();
            let entry = mod_map.get_mut(norm_key).expect("norm key present");
            let perturbed: Vec<f32> = (0..32)
                .map(|c| if c % 2 == 0 { 3.5 } else { 0.25 })
                .collect();
            entry.0 = encode_bf16(&perturbed);
            let mod_out = run_with_map(mod_map);
            let max_diff = base_out
                .iter()
                .zip(mod_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff > 1e-2,
                "learned RMSNorm weight {norm_key:?} must materially affect denoise_6step output (max_diff={max_diff})"
            );
        }
    }
}
