//! `p-h3-image` (Pruna AI) — 4-for-1 MiniMax-H3 Image + Upscale Model
//! (100% H3 DiT topology + FP32 `TextConnector` + shared `H3VaeEncoder` + shared
//! `H3ViTDecoder(PH3Image3d)`).
//!
//! Exact Rust port of `packages/p-h3-image/p_h3_image/{__init__,model,transformer}.py` and
//! Diffusers `modular_pipelines/p_h3_image`:
//! - Canvas rules: `GRID = 32`, side `[256..=8192]`, megapixels `[1.0..=16.0]` (default `4.0`,
//!   `upscale` default `8.0`), aspect ratio `[1/4..=4/1]`, up to `MAX_PICTURES = 8` reference images.
//! - Fixed 8-step sigma schedule (`SHIFT = 12.0`, no CFG):
//!   `[1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0]`.
//! - `upscale(denoise = 0.85)`: skips steps with `sigma > denoise`, noises Picture 1's encoded
//!   latents to `SIGMAS[first]`, and denoises the remaining tail steps.
//! - `AUDIO_LATENTS * AUDIO_CHANNELS = 4` dummy stereo audio rows (`[4, 32]`) packed alongside
//!   the single image latent frame (`[text | pictures? | audio(4) | image]`) and discarded before
//!   VAE decode.
//! - Strict-FP32 [`TextConnector`] combining Qwen3-VL-4B decoder layers `(12, 18, 24, 30, 35)`
//!   (`input_mean [12800]`, `input_std [12800]`, `proj.weight [5120, 12800]`, `output_mean [5120]`,
//!   `output_std [5120]`, and `sink_embedding [5120]` replacing token `0`).
//! - Wired directly to the shared 4-for-1 [`H3VaeEncoder`] and [`H3ViTDecoder`] in
//!   [`H3DecoderMode::PH3Image3d`] mode (36L, dim 2048, `patch_size_t = 1`, fixed
//!   `PH3_IMAGE_FRAME_POSITION = 2 * (0.5 / 7) - 1`).

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use serde::{Deserialize, Serialize};
use strassen::models::{BlockGroupSpec, DitArchitecture, ExpectedTensor};
use strassen::diffusion::{FlowMatchEuler, bf16_bits_to_f32};
use strassen::adapter::f16_bits_to_f32;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::nn::Linear;
use strassen::tensor::{DType, DimVec, Tensor};
use strassen::weights::{PinnedModule, WeightLoader, WeightManifest, WeightTensor};
use tensorfs::format::{Component, Dtype as TensorFsDtype};
use tensorfs::store::Checkpoint;

use crate::image_h3::unpatchify_h3_image_rows;
use crate::pdd::AdalnTableLayout;
use crate::ref2va::{GaussianRng, StepTimestepPlan, frame_position_grid};
use crate::video_vae::decoder::{H3DecoderMode, H3ViTDecoder, H3ViTDecoderConfig, Rgb8FrameChunk};
use crate::video_vae::encoder::{H3VaeEncoder, H3VaeEncoderConfig};
use crate::video_vae::tiling::{
    denormalize_ncthw_to_rgb8_frames, normalize_rgb8_frames_to_ncthw, round_trip_f16_tensor,
    sample_posterior_tensor, upload_tensor_matching_dtype,
};
use crate::{
    H3_AUDIO_TAG, H3_CANVAS_MULTIPLE, H3_KEYFRAME_NOISE_AUG, H3_PATCH_SIZE, H3_TEXT_TAG,
    H3_VIDEO_FLOW_SHIFT, H3_VIDEO_TAG, MinimaxH3Config, MinimaxH3Error, MinimaxH3Model, Result,
    patchify_video_latents,
};

/// Default Hub reference for `p-h3-image`.
pub const PH3_IMAGE_DEFAULT_REF: &str = "prunaai/p-h3-image@0.2.1";
/// Maximum reference pictures supported by `p-h3-image` (`8`).
pub const PH3_IMAGE_MAX_PICTURES: usize = 8;
/// Canvas pixel grid multiple (`32`).
pub const PH3_IMAGE_GRID: u32 = H3_CANVAS_MULTIPLE;
/// Supported per-side canvas bounds (`[256..=8192]` px).
pub const PH3_IMAGE_MIN_SIDE: u32 = 256;
pub const PH3_IMAGE_MAX_SIDE: u32 = 8192;
/// Supported canvas area bounds in binary megapixels (`[1.0..=16.0]` MP; default `4.0` MP for
/// generation per owner decision 2026-12-13, `8.0` MP for `upscale`).
pub const PH3_IMAGE_MIN_MEGAPIXELS: f64 = 1.0;
pub const PH3_IMAGE_MAX_MEGAPIXELS: f64 = 16.0;
pub const PH3_IMAGE_DEFAULT_MEGAPIXELS: f64 = strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
pub const PH3_IMAGE_DEFAULT_UPSCALE_MEGAPIXELS: f64 = 8.0;
/// Supported canvas aspect ratio bounds (`[1/4..=4/1]`).
pub const PH3_IMAGE_MIN_ASPECT: f64 = 0.25;
pub const PH3_IMAGE_MAX_ASPECT: f64 = 4.0;
/// Binary megapixel (`1 << 20 = 1_048_576` pixels).
pub const PH3_IMAGE_MEGAPIXEL: u64 = 1 << 20;
/// Edit picture pixel area range (`1..=8` MP) and default edit canvas floor (`4` MP).
pub const PH3_IMAGE_PICTURE_MIN_PIXELS: u64 = PH3_IMAGE_MEGAPIXEL;
pub const PH3_IMAGE_PICTURE_MAX_PIXELS: u64 = 8 * PH3_IMAGE_MEGAPIXEL;
pub const PH3_IMAGE_CANVAS_MIN_PIXELS: u64 = 4 * PH3_IMAGE_MEGAPIXEL;
/// Qwen3-VL vision tower & upsampler picture budget (`~1_000_000` pixels).
pub const PH3_IMAGE_VISION_PIXELS: u64 = 1_000_000;

/// Flow shift (`12.0`) and exact 8-step fixed sampling grid (`modular_model_index.json`).
pub const PH3_IMAGE_SHIFT: f32 = H3_VIDEO_FLOW_SHIFT;
pub const PH3_IMAGE_STEPS: usize = 8;
pub const PH3_IMAGE_SIGMAS: [f64; 9] = [
    1.0,
    0.984_753,
    0.967_905,
    0.951_688,
    0.925_372,
    0.881_923,
    0.810_083,
    0.528_718,
    0.0,
];

/// Dummy stereo audio rows packed alongside the image frame and discarded before decode:
/// `AUDIO_LATENTS (2) * AUDIO_CHANNELS (2) = 4` rows of width `32`.
pub const PH3_IMAGE_AUDIO_LATENTS: usize = 2;
pub const PH3_IMAGE_AUDIO_CHANNELS: usize = 2;
pub const PH3_IMAGE_DUMMY_AUDIO_ROWS: usize = PH3_IMAGE_AUDIO_LATENTS * PH3_IMAGE_AUDIO_CHANNELS;
pub const PH3_IMAGE_AUDIO_DIM: usize = 32;
pub const PH3_IMAGE_LATENT_CHANNELS: usize = 24;
pub const PH3_IMAGE_PATCH_SIZE: [u32; 3] = H3_PATCH_SIZE;

/// Reference conditioning noise augmentation (`0.999`) and VAE posterior encode seed (`42`).
pub const PH3_IMAGE_NOISE_AUG: f32 = H3_KEYFRAME_NOISE_AUG;
pub const PH3_IMAGE_ENCODE_SEED: u64 = 42;
/// Default `upscale` denoise strength (`0.85`).
pub const PH3_IMAGE_DEFAULT_UPSCALE_DENOISE: f64 = 0.85;

/// Qwen3-VL-4B decoder layers concatenated by [`TextConnector`] (`12, 18, 24, 30, 35`).
pub const PH3_IMAGE_TEXT_LAYERS: [usize; 5] = [12, 18, 24, 30, 35];
pub const PH3_IMAGE_TEXT_LAYER_HIDDEN: usize = 2560;
pub const PH3_IMAGE_CONNECTOR_IN_DIM: usize = PH3_IMAGE_TEXT_LAYERS.len() * PH3_IMAGE_TEXT_LAYER_HIDDEN;
pub const PH3_IMAGE_CONNECTOR_OUT_DIM: usize = 5120;

/// Exact prompt used by `p-h3-image`'s `upscale` tool.
pub const PH3_IMAGE_UPSCALE_PROMPT: &str = "Upscale <Picture 1> to a higher resolution. Keep the picture exactly as it is: the same composition, framing, colours, lighting and every detail; only make it sharper and more finely detailed.";

// ============================================================================
// Configuration, Canvas Snapping & Reference Sizing
// ============================================================================

/// Configuration for Pruna's FP32 [`TextConnector`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextConnectorConfig {
    pub text_layers: Vec<usize>,
    pub text_hidden_size: usize,
    pub out_channels: usize,
}

impl Default for TextConnectorConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl TextConnectorConfig {
    /// Canonical Qwen3-VL-4B -> H3 DiT connector (`5 * 2560 = 12800 -> 5120`, layers `12,18,24,30,35`).
    pub fn canonical() -> Self {
        Self {
            text_layers: PH3_IMAGE_TEXT_LAYERS.to_vec(),
            text_hidden_size: PH3_IMAGE_TEXT_LAYER_HIDDEN,
            out_channels: PH3_IMAGE_CONNECTOR_OUT_DIM,
        }
    }

    /// Concatenated input feature width (`text_layers.len() * text_hidden_size` = `12800`).
    #[inline]
    pub fn input_dim(&self) -> usize {
        self.text_layers.len() * self.text_hidden_size
    }

    pub fn validate(&self) -> Result<()> {
        if self.text_layers.is_empty() || self.text_hidden_size == 0 || self.out_channels == 0 {
            return Err(MinimaxH3Error::Config(
                "TextConnectorConfig requires non-empty text_layers and positive hidden/out dims"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Infer [`TextConnectorConfig`] from a `cozytensors/1` `text_connector` [`Component`].
    pub fn from_component(component: &Component) -> Result<Self> {
        let proj = component
            .tensors
            .iter()
            .find(|t| t.key == "proj.weight")
            .ok_or_else(|| {
                MinimaxH3Error::Config("p-h3-image text_connector missing `proj.weight`".into())
            })?;
        if proj.shape.len() != 2 || proj.shape[0] == 0 || proj.shape[1] == 0 {
            return Err(MinimaxH3Error::Config(format!(
                "p-h3-image text_connector `proj.weight` must be 2D [out, in], got {:?}",
                proj.shape
            )));
        }
        let out_channels = proj.shape[0] as usize;
        let in_dim = proj.shape[1] as usize;
        let n_layers = PH3_IMAGE_TEXT_LAYERS.len();
        if !in_dim.is_multiple_of(n_layers) {
            return Err(MinimaxH3Error::Config(format!(
                "p-h3-image text_connector input_dim ({in_dim}) is not divisible by {n_layers} layers"
            )));
        }
        let cfg = Self {
            text_layers: PH3_IMAGE_TEXT_LAYERS.to_vec(),
            text_hidden_size: in_dim / n_layers,
            out_channels,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Structural heuristic identifying a `p-h3-image` FP32 `text_connector` component
/// (checks all 6 required keys: `input_mean`, `input_std`, `proj.weight`, `output_mean`,
/// `output_std`, `sink_embedding`).
pub fn looks_like_ph3_text_connector_component(component: &Component) -> bool {
    let has = |key: &str| component.tensors.iter().any(|t| t.key == key);
    has("input_mean")
        && has("input_std")
        && has("proj.weight")
        && has("output_mean")
        && has("output_std")
        && has("sink_embedding")
}

/// `p-h3-image` topology descriptor implementing [`DitArchitecture`] (`ModelFamily::PH3Image`).
///
/// Wraps the shared 638-tensor [`MinimaxH3Model`] (`MiniMaxH3Transformer3DModel`, including
/// `audio_proj_in.weight` / `audio_proj_out` for the 4 dummy stereo audio rows) with
/// `ModelFamily::PH3Image` identity and the fixed 8-step `PH3_IMAGE_SIGMAS` schedule.
#[derive(Debug, Clone)]
pub struct PH3ImageModel {
    pub config: PH3ImageConfig,
}

impl PH3ImageModel {
    pub fn new(config: PH3ImageConfig) -> Self {
        Self { config }
    }

    pub fn canonical() -> Self {
        Self::new(PH3ImageConfig::canonical())
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = PH3ImageConfig::canonical();
        cfg.dit = MinimaxH3Config::from_component(component)?;
        cfg.validate()?;
        Ok(Self::new(cfg))
    }

    fn inner_video_model(&self) -> MinimaxH3Model {
        MinimaxH3Model::new(self.config.dit.clone())
    }
}

impl DitArchitecture for PH3ImageModel {
    fn family(&self) -> &'static str {
        "p-h3-image"
    }

    fn variant_name(&self) -> String {
        let canon = PH3ImageConfig::canonical().dit;
        if self.config.dit.hidden_size == canon.hidden_size
            && self.config.dit.num_layers == canon.num_layers
            && self.config.dit.num_attention_heads == canon.num_attention_heads
        {
            "p-h3-image".into()
        } else {
            format!(
                "p-h3-image-custom-{}L-d{}",
                self.config.dit.num_layers, self.config.dit.hidden_size
            )
        }
    }

    fn component_name(&self) -> &'static str {
        "transformer"
    }

    fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        self.inner_video_model().expected_tensors()
    }

    fn block_groups(&self) -> Vec<BlockGroupSpec> {
        self.inner_video_model().block_groups()
    }
}

/// Complete configuration for `p-h3-image` (100% H3 DiT + FP32 `TextConnector` + shared 4-for-1 VAE).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PH3ImageConfig {
    pub dit: MinimaxH3Config,
    pub text_connector: TextConnectorConfig,
    pub max_pictures: usize,
    pub grid: u32,
    pub min_side: u32,
    pub max_side: u32,
    pub min_megapixels: f64,
    pub max_megapixels: f64,
    pub default_megapixels: f64,
    pub min_aspect: f64,
    pub max_aspect: f64,
    pub shift: f32,
    pub audio_latents: usize,
    pub audio_channels: usize,
    pub noise_aug: f32,
    pub encode_seed: u64,
    pub default_upscale_denoise: f64,
    pub vae_encoder: H3VaeEncoderConfig,
    pub vae_decoder: H3ViTDecoderConfig,
}

impl Default for PH3ImageConfig {
    fn default() -> Self {
        Self::canonical()
    }
}

impl PH3ImageConfig {
    /// Canonical `p-h3-image` configuration matching `prunaai/p-h3-image@0.2.1`.
    pub fn canonical() -> Self {
        Self {
            dit: MinimaxH3Config::fl2va(),
            text_connector: TextConnectorConfig::canonical(),
            max_pictures: PH3_IMAGE_MAX_PICTURES,
            grid: PH3_IMAGE_GRID,
            min_side: PH3_IMAGE_MIN_SIDE,
            max_side: PH3_IMAGE_MAX_SIDE,
            min_megapixels: PH3_IMAGE_MIN_MEGAPIXELS,
            max_megapixels: PH3_IMAGE_MAX_MEGAPIXELS,
            default_megapixels: PH3_IMAGE_DEFAULT_MEGAPIXELS,
            min_aspect: PH3_IMAGE_MIN_ASPECT,
            max_aspect: PH3_IMAGE_MAX_ASPECT,
            shift: PH3_IMAGE_SHIFT,
            audio_latents: PH3_IMAGE_AUDIO_LATENTS,
            audio_channels: PH3_IMAGE_AUDIO_CHANNELS,
            noise_aug: PH3_IMAGE_NOISE_AUG,
            encode_seed: PH3_IMAGE_ENCODE_SEED,
            default_upscale_denoise: PH3_IMAGE_DEFAULT_UPSCALE_DENOISE,
            vae_encoder: H3VaeEncoderConfig::canonical(),
            vae_decoder: H3ViTDecoderConfig::ph3_image_3d(),
        }
    }

    /// Number of dummy stereo audio rows packed and discarded (`2 * 2 = 4`).
    #[inline]
    pub fn dummy_audio_rows(&self) -> usize {
        self.audio_latents * self.audio_channels
    }

    pub fn validate(&self) -> Result<()> {
        self.text_connector.validate()?;
        if self.max_pictures == 0 || self.grid == 0 || self.min_side == 0 || self.min_side > self.max_side
        {
            return Err(MinimaxH3Error::Config(
                "invalid PH3ImageConfig picture/grid/side bounds".into(),
            ));
        }
        if !self.min_megapixels.is_finite()
            || !self.max_megapixels.is_finite()
            || self.min_megapixels <= 0.0
            || self.min_megapixels > self.max_megapixels
        {
            return Err(MinimaxH3Error::Config(
                "invalid PH3ImageConfig megapixel bounds".into(),
            ));
        }
        if !self.min_aspect.is_finite()
            || !self.max_aspect.is_finite()
            || self.min_aspect <= 0.0
            || self.min_aspect > self.max_aspect
        {
            return Err(MinimaxH3Error::Config(
                "invalid PH3ImageConfig aspect bounds".into(),
            ));
        }
        if self.audio_latents == 0 || self.audio_channels == 0 {
            return Err(MinimaxH3Error::Config(
                "PH3ImageConfig dummy audio_latents and audio_channels must be positive".into(),
            ));
        }
        if self.vae_decoder.mode != H3DecoderMode::PH3Image3d {
            return Err(MinimaxH3Error::Config(format!(
                "p-h3-image requires H3DecoderMode::PH3Image3d (got {:?})",
                self.vae_decoder.mode
            )));
        }
        self.vae_encoder.validate()?;
        self.vae_decoder.validate()?;
        Ok(())
    }

    /// Snap an aspect ratio `(aspect_w, aspect_h)` at `megapixels` onto the 32-px grid, validating
    /// `megapixels ∈ [1.0..=16.0]`, `aspect ∈ [1/4..=4/1]`, and sides in `[256..=8192]`.
    pub fn snap_canvas(&self, aspect_w: f64, aspect_h: f64, megapixels: f64) -> Result<(u32, u32)> {
        let spec = strassen_media::aspect::AspectGridSpec {
            grid: self.grid,
            min_side: self.min_side,
            max_side: self.max_side,
            min_megapixels: self.min_megapixels,
            max_megapixels: self.max_megapixels,
            min_aspect: self.min_aspect,
            max_aspect: self.max_aspect,
        };
        spec.snap_canvas(aspect_w, aspect_h, megapixels)
            .map_err(|e| MinimaxH3Error::InvalidRequest(format!("p-h3-image {e}")))
    }
}

/// Scale `(width, height)` at its own ratio into `[low_pixels..=high_pixels]`, rounding both sides
/// to `PH3_IMAGE_GRID = 32` (exact port of `p_h3_image/model.py::size_in_range`).
pub fn size_in_range(width: u32, height: u32, low_pixels: u64, high_pixels: u64) -> Result<(u32, u32)> {
    Ok(strassen_media::aspect::size_in_range(
        width,
        height,
        low_pixels,
        high_pixels,
        PH3_IMAGE_GRID,
    )?)
}

/// Resize `(width, height)` to approximately `target_pixels` on the 32-px grid, keeping the size
/// unchanged if already on-grid and within ±20% of `target_pixels` (`p_h3_image/model.py::size_at_area`).
pub fn size_at_area(width: u32, height: u32, target_pixels: u64) -> Result<(u32, u32)> {
    Ok(strassen_media::aspect::size_at_area(
        width,
        height,
        target_pixels,
        PH3_IMAGE_GRID,
    )?)
}

// ============================================================================
// Strict-FP32 `TextConnector` (Qwen3-VL-4B Layers 12/18/24/30/35 + Token-0 Sink)
// ============================================================================

static NEXT_TEXT_CONNECTOR_GROUP_ID: AtomicU64 = AtomicU64::new(1);

/// GPU-bound strict-FP32 `TextConnector.proj` (`[out_channels, input_dim]` F32, bias-free)
/// executing via `cuBLASLt` `CUBLAS_COMPUTE_32F` on CUDA instead of single-core CPU FP64 loops.
#[derive(Debug)]
pub struct BoundTextConnectorProj {
    proj: PinnedModule<Linear>,
    engine: Arc<Engine>,
    group_name: String,
    release_token: u64,
}

impl Drop for BoundTextConnectorProj {
    fn drop(&mut self) {
        let _ = self
            .engine
            .release_weight_group_if_token(&self.group_name, self.release_token);
    }
}

/// Pruna AI's strict-FP32 `PH3ImageTextConnector`:
/// concatenates Qwen3-VL-4B layers `(12, 18, 24, 30, 35)` (`[seq, 12800]`), standardizes via
/// `(x - input_mean) / input_std`, projects via bias-free `proj.weight [5120, 12800]`,
/// destandardizes via `y * output_std + output_mean`, and **replaces token `0`** with the learned
/// `sink_embedding [5120]` row.
#[derive(Debug)]
pub struct TextConnector {
    pub config: TextConnectorConfig,
    pub input_mean: Vec<f32>,
    pub input_std: Vec<f32>,
    /// Row-major `[out_channels, input_dim]` (`[5120, 12800]` canonical), bias-free.
    pub proj_weight: Vec<f32>,
    pub output_mean: Vec<f32>,
    pub output_std: Vec<f32>,
    pub sink_embedding: Vec<f32>,
    /// Lazily uploaded strict-FP32 GPU projection weight keyed by owning `Engine`.
    gpu_proj: Mutex<Option<(Weak<Engine>, Arc<BoundTextConnectorProj>)>>,
}

impl Clone for TextConnector {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            input_mean: self.input_mean.clone(),
            input_std: self.input_std.clone(),
            proj_weight: self.proj_weight.clone(),
            output_mean: self.output_mean.clone(),
            output_std: self.output_std.clone(),
            sink_embedding: self.sink_embedding.clone(),
            gpu_proj: Mutex::new(None),
        }
    }
}

impl PartialEq for TextConnector {
    fn eq(&self, other: &Self) -> bool {
        self.config == other.config
            && self.input_mean == other.input_mean
            && self.input_std == other.input_std
            && self.proj_weight == other.proj_weight
            && self.output_mean == other.output_mean
            && self.output_std == other.output_std
            && self.sink_embedding == other.sink_embedding
    }
}

impl TextConnector {
    /// Declare all 6 FP32 `TextConnector` parameters onto `loader` (`DType::F32`).
    pub fn declare_weights(
        config: &TextConnectorConfig,
        loader: &WeightLoader,
    ) -> Result<Vec<WeightTensor>> {
        config.validate()?;
        let in_dim = config.input_dim();
        let out_dim = config.out_channels;
        Ok(vec![
            loader.tensor_dtype("input_mean", [in_dim], DType::F32)?,
            loader.tensor_dtype("input_std", [in_dim], DType::F32)?,
            loader.tensor_dtype("proj.weight", [out_dim, in_dim], DType::F32)?,
            loader.tensor_dtype("output_mean", [out_dim], DType::F32)?,
            loader.tensor_dtype("output_std", [out_dim], DType::F32)?,
            loader.tensor_dtype("sink_embedding", [out_dim], DType::F32)?,
        ])
    }

    /// Build the single-source-of-truth FP32 [`WeightManifest`] for `TextConnector`.
    pub fn manifest(config: &TextConnectorConfig) -> Result<WeightManifest> {
        let loader = WeightLoader::manifest();
        loader.pinned_group("text_connector", |g| {
            Self::declare_weights(config, g).map_err(|e| strassen::Error::Config(e.to_string()))
        })?;
        Ok(loader.finish_manifest())
    }

    /// Construct a validated FP32 `TextConnector` from raw parameter vectors.
    pub fn new(
        config: TextConnectorConfig,
        input_mean: Vec<f32>,
        input_std: Vec<f32>,
        proj_weight: Vec<f32>,
        output_mean: Vec<f32>,
        output_std: Vec<f32>,
        sink_embedding: Vec<f32>,
    ) -> Result<Self> {
        config.validate()?;
        let in_dim = config.input_dim();
        let out_dim = config.out_channels;
        if input_mean.len() != in_dim || input_std.len() != in_dim {
            return Err(MinimaxH3Error::Config(format!(
                "TextConnector input_mean/std len ({}, {}) != in_dim {in_dim}",
                input_mean.len(),
                input_std.len()
            )));
        }
        if input_std.iter().any(|&s| !s.is_finite() || s == 0.0) {
            return Err(MinimaxH3Error::Config(
                "TextConnector input_std must be finite and non-zero".into(),
            ));
        }
        if proj_weight.len() != out_dim * in_dim {
            return Err(MinimaxH3Error::Config(format!(
                "TextConnector proj.weight len {} != [{out_dim}, {in_dim}]",
                proj_weight.len()
            )));
        }
        if output_mean.len() != out_dim
            || output_std.len() != out_dim
            || sink_embedding.len() != out_dim
        {
            return Err(MinimaxH3Error::Config(format!(
                "TextConnector output_mean/output_std/sink_embedding lengths ({}, {}, {}) != out_dim {out_dim}",
                output_mean.len(),
                output_std.len(),
                sink_embedding.len()
            )));
        }
        Ok(Self {
            config,
            input_mean,
            input_std,
            proj_weight,
            output_mean,
            output_std,
            sink_embedding,
            gpu_proj: Mutex::new(None),
        })
    }

    /// Pre-upload strict-FP32 `proj.weight` (`[out_channels, input_dim]`, ~262 MiB) onto `engine`
    /// as a pinned `strassen::v1::nn::Linear` (`DType::F32`, `quantizable: false`) so `p-h3-image`
    /// conditioning runs on GPU `cuBLASLt` `CUBLAS_COMPUTE_32F` (`~0.08 ms`) instead of single-core
    /// CPU FP64 matmul (`~1,750 ms`).
    pub fn preupload_on_engine(&self, engine: Arc<Engine>) -> Result<Arc<BoundTextConnectorProj>> {
        {
            let guard = self.gpu_proj.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((ref weak, ref bound)) = *guard
                && weak.upgrade().is_some_and(|e| Arc::ptr_eq(&e, &engine))
            {
                return Ok(Arc::clone(bound));
            }
        }
        let in_dim = self.config.input_dim();
        let out_dim = self.config.out_channels;
        if self.proj_weight.len() != out_dim * in_dim {
            return Err(MinimaxH3Error::Config(format!(
                "TextConnector host proj_weight len ({}) != [{out_dim}, {in_dim}]; cannot re-upload onto a different engine without host weights",
                self.proj_weight.len()
            )));
        }
        let mut bytes = Vec::with_capacity(self.proj_weight.len() * 4);
        for &v in &self.proj_weight {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let w_shape = DimVec::from_slice(&[out_dim, in_dim])?;
        let mut map = BTreeMap::new();
        map.insert("proj.weight".to_owned(), (bytes, w_shape, DType::F32));

        let gid = NEXT_TEXT_CONNECTOR_GROUP_ID.fetch_add(1, Ordering::Relaxed);
        let group_name = format!("ph3_text_connector_proj_{gid}");
        let loader = WeightLoader::from_host_bytes_on_engine(Arc::clone(&engine), map)?;
        let proj = loader.pinned_group(&group_name, |g| {
            let weight = g.pp("proj").tensor_dtype("weight", [out_dim, in_dim], DType::F32)?;
            Ok(Linear {
                weight,
                bias: None,
                in_features: in_dim,
                out_features: out_dim,
                quantizable: false,
                lora_target: "__ph3_text_connector_proj".to_owned(),
            })
        })?;
        let release_token = engine.mark_weight_group(&group_name);
        let bound = Arc::new(BoundTextConnectorProj {
            proj,
            engine: Arc::clone(&engine),
            group_name,
            release_token,
        });
        let mut guard = self.gpu_proj.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some((Arc::downgrade(&engine), Arc::clone(&bound)));
        Ok(bound)
    }

    /// Forward over concatenated BF16 hidden states `[seq_len, input_dim]` (as returned directly by
    /// `cozy-llama` multi-layer extraction), executing the `[seq_len - 1, input_dim] @ proj^T`
    /// FP32 matmul on CUDA `cuBLASLt` when `ctx.engine().is_cuda()`, or falling back cleanly to the
    /// exact CPU reference on CPU engines.
    pub fn forward_concat_bf16_on_ctx(
        &self,
        ctx: &StepCtx,
        hidden_states_bf16: &[u8],
        seq_len: usize,
    ) -> Result<Vec<f32>> {
        if seq_len == 0 {
            return Err(MinimaxH3Error::Geometry(
                "TextConnector requires seq_len >= 1".into(),
            ));
        }
        let in_dim = self.config.input_dim();
        let out_dim = self.config.out_channels;
        let expected_bytes = seq_len * in_dim * 2;
        if hidden_states_bf16.len() != expected_bytes {
            return Err(MinimaxH3Error::Geometry(format!(
                "TextConnector hidden_states_bf16 len ({}) != expected ({expected_bytes})",
                hidden_states_bf16.len()
            )));
        }

        let mut out = vec![0.0f32; seq_len * out_dim];
        // Token 0 is an attention sink replaced verbatim by `sink_embedding`!
        out[..out_dim].copy_from_slice(&self.sink_embedding);
        if seq_len == 1 {
            return Ok(out);
        }

        let tail_tokens = seq_len - 1;
        let chunks = hidden_states_bf16.as_chunks::<2>().0;
        let mut std_rows = vec![0.0f32; tail_tokens * in_dim];
        for t in 0..tail_tokens {
            let src = &chunks[(t + 1) * in_dim..(t + 2) * in_dim];
            let dst = &mut std_rows[t * in_dim..(t + 1) * in_dim];
            for c in 0..in_dim {
                let val = bf16_bits_to_f32(u16::from_le_bytes(src[c]));
                dst[c] = (val - self.input_mean[c]) / self.input_std[c];
            }
        }

        if ctx.engine().is_cuda() {
            let bound = self.preupload_on_engine(Arc::clone(ctx.engine()))?;
            let raw_out = bound.proj.with_pinned(ctx, |lin| {
                ctx.scope(|s| {
                    let x_t = s.from_host_f32(&std_rows, [tail_tokens, in_dim])?;
                    let y_t = lin.forward(s, &x_t)?;
                    s.to_host_f32(&y_t)
                })
            })?;
            for t in 0..tail_tokens {
                let src = &raw_out[t * out_dim..(t + 1) * out_dim];
                let dst = &mut out[(t + 1) * out_dim..(t + 2) * out_dim];
                for o in 0..out_dim {
                    dst[o] = src[o] * self.output_std[o] + self.output_mean[o];
                }
            }
            return Ok(out);
        }

        // Exact CPU fallback.
        if self.proj_weight.len() != out_dim * in_dim {
            return Err(MinimaxH3Error::Config(format!(
                "TextConnector was loaded GPU-only without host proj_weight (len {} != [{out_dim}, {in_dim}]); run on CUDA StepCtx or load via TextConnector::from_checkpoint",
                self.proj_weight.len()
            )));
        }
        for t in 0..tail_tokens {
            let std_row = &std_rows[t * in_dim..(t + 1) * in_dim];
            let dst = &mut out[(t + 1) * out_dim..(t + 2) * out_dim];
            for (o, slot) in dst.iter_mut().enumerate() {
                let w_row = &self.proj_weight[o * in_dim..(o + 1) * in_dim];
                let mut acc = 0.0f64;
                for (&xv, &wv) in std_row.iter().zip(w_row.iter()) {
                    acc += f64::from(xv) * f64::from(wv);
                }
                *slot = (acc as f32) * self.output_std[o] + self.output_mean[o];
            }
        }
        Ok(out)
    }

    /// Load a `TextConnector` from a checkpoint FP32 map (`input_mean`, `input_std`, `proj.weight`,
    /// `output_mean`, `output_std`, `sink_embedding`).
    pub fn from_f32_map(
        config: TextConnectorConfig,
        map: &BTreeMap<String, Vec<f32>>,
    ) -> Result<Self> {
        let take = |k: &str| -> Result<Vec<f32>> {
            map.get(k)
                .cloned()
                .ok_or_else(|| MinimaxH3Error::Config(format!("TextConnector missing {k:?}")))
        };
        Self::new(
            config,
            take("input_mean")?,
            take("input_std")?,
            take("proj.weight")?,
            take("output_mean")?,
            take("output_std")?,
            take("sink_embedding")?,
        )
    }

    /// Load a strict-FP32 [`TextConnector`] directly from a `cozytensors/1` [`Checkpoint`]
    /// component (supports F32, BF16, and F16 stored weights, upcasting to FP32).
    pub fn from_checkpoint(checkpoint: &Checkpoint, component_name: &str) -> Result<Self> {
        let comp = checkpoint.component(component_name).map_err(|e| {
            MinimaxH3Error::Config(format!(
                "TextConnector missing component {component_name:?}: {e}"
            ))
        })?;
        let config = TextConnectorConfig::from_component(comp)?;
        let mut map = BTreeMap::new();
        for key in [
            "input_mean",
            "input_std",
            "proj.weight",
            "output_mean",
            "output_std",
            "sink_embedding",
        ] {
            let meta = comp
                .tensors
                .iter()
                .find(|t| t.key == key)
                .ok_or_else(|| MinimaxH3Error::Config(format!("TextConnector missing {key:?}")))?;
            let raw = checkpoint.read(component_name, key).map_err(|e| {
                MinimaxH3Error::Config(format!(
                    "TextConnector failed to read {component_name}.{key}: {e}"
                ))
            })?;
            let vals = decode_tensorfs_bytes_to_f32(&meta.dtype, &raw, key)?;
            map.insert(key.to_owned(), vals);
        }
        Self::from_f32_map(config, &map)
    }

    /// Load a strict-FP32 [`TextConnector`] directly from a `cozytensors/1` [`Checkpoint`]
    /// component onto `engine`.
    ///
    /// On CUDA engines (`engine.is_cuda()`), reads only the five small 1D stats vectors (~140 KiB)
    /// on CPU and binds the ~262 MiB `proj.weight` directly onto `engine` via
    /// [`WeightLoader::from_checkpoint_live`] (`DirectChunkPlan`), avoiding triple-copying 262 MiB
    /// through `Vec<u8> -> Vec<f32> -> Vec<u8> -> PinnedHostBuf` during cold model load.
    pub fn from_checkpoint_on_engine(
        checkpoint: Arc<Checkpoint>,
        component_name: &str,
        engine: Arc<Engine>,
    ) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if engine.is_cuda() {
            let comp = checkpoint.component(component_name).map_err(|e| {
                MinimaxH3Error::Config(format!(
                    "TextConnector missing component {component_name:?}: {e}"
                ))
            })?;
            let config = TextConnectorConfig::from_component(comp)?;
            config.validate()?;
            let in_dim = config.input_dim();
            let out_dim = config.out_channels;

            let read_vec = |key: &str, expected_len: usize| -> Result<Vec<f32>> {
                let meta = comp
                    .tensors
                    .iter()
                    .find(|t| t.key == key)
                    .ok_or_else(|| {
                        MinimaxH3Error::Config(format!("TextConnector missing {key:?}"))
                    })?;
                let raw = checkpoint.read(component_name, key).map_err(|e| {
                    MinimaxH3Error::Config(format!(
                        "TextConnector failed to read {component_name}.{key}: {e}"
                    ))
                })?;
                let vals = decode_tensorfs_bytes_to_f32(&meta.dtype, &raw, key)?;
                if vals.len() != expected_len {
                    return Err(MinimaxH3Error::Config(format!(
                        "TextConnector {key} len {} != expected {expected_len}",
                        vals.len()
                    )));
                }
                Ok(vals)
            };

            let input_mean = read_vec("input_mean", in_dim)?;
            let input_std = read_vec("input_std", in_dim)?;
            if input_std.iter().any(|&s| !s.is_finite() || s == 0.0) {
                return Err(MinimaxH3Error::Config(
                    "TextConnector input_std must be finite and non-zero".into(),
                ));
            }
            let output_mean = read_vec("output_mean", out_dim)?;
            let output_std = read_vec("output_std", out_dim)?;
            let sink_embedding = read_vec("sink_embedding", out_dim)?;

            if !comp.tensors.iter().any(|t| t.key == "proj.weight") {
                return Err(MinimaxH3Error::Config(
                    "TextConnector missing \"proj.weight\"".into(),
                ));
            }

            let gid = NEXT_TEXT_CONNECTOR_GROUP_ID.fetch_add(1, Ordering::Relaxed);
            let group_name = format!("ph3_text_connector_proj_{gid}");
            let loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                Arc::clone(&checkpoint),
                component_name,
                strassen::adapter::QuantPolicy::auto(),
            )?;
            let proj = loader.pinned_group(&group_name, |g| {
                let weight = g
                    .pp("proj")
                    .tensor_dtype("weight", [out_dim, in_dim], DType::F32)?;
                Ok(Linear {
                    weight,
                    bias: None,
                    in_features: in_dim,
                    out_features: out_dim,
                    quantizable: false,
                    lora_target: "__ph3_text_connector_proj".to_owned(),
                })
            })?;
            let release_token = engine.mark_weight_group(&group_name);
            let bound = Arc::new(BoundTextConnectorProj {
                proj,
                engine: Arc::clone(&engine),
                group_name,
                release_token,
            });
            return Ok(Self {
                config,
                input_mean,
                input_std,
                proj_weight: Vec::new(),
                output_mean,
                output_std,
                sink_embedding,
                gpu_proj: Mutex::new(Some((Arc::downgrade(&engine), bound))),
            });
        }

        let conn = Self::from_checkpoint(&checkpoint, component_name)?;
        let _ = conn.preupload_on_engine(engine)?;
        Ok(conn)
    }

    /// Forward over the pre-selected layer hidden states (`selected_layers.len() == config.text_layers.len()`,
    /// each slice shaped `[seq_len, text_hidden_size]`), returning `[seq_len, out_channels]` in FP32
    /// with **token `0` replaced by `self.sink_embedding`**.
    pub fn forward_selected_layers_f32(
        &self,
        selected_layers: &[&[f32]],
        seq_len: usize,
    ) -> Result<Vec<f32>> {
        if seq_len == 0 {
            return Err(MinimaxH3Error::Geometry(
                "TextConnector requires seq_len >= 1".into(),
            ));
        }
        let n_layers = self.config.text_layers.len();
        let h_dim = self.config.text_hidden_size;
        if selected_layers.len() != n_layers {
            return Err(MinimaxH3Error::Geometry(format!(
                "TextConnector expected {n_layers} selected layers, got {}",
                selected_layers.len()
            )));
        }
        let expected_layer_len = seq_len * h_dim;
        for (i, layer) in selected_layers.iter().enumerate() {
            if layer.len() != expected_layer_len {
                return Err(MinimaxH3Error::Geometry(format!(
                    "TextConnector layer[{i}] len {} != [{seq_len}, {h_dim}] ({expected_layer_len})",
                    layer.len()
                )));
            }
        }

        let in_dim = self.config.input_dim();
        let out_dim = self.config.out_channels;
        if self.proj_weight.len() != out_dim * in_dim {
            return Err(MinimaxH3Error::Config(format!(
                "TextConnector was loaded GPU-only without host proj_weight (len {} != [{out_dim}, {in_dim}]); run on CUDA StepCtx or load via TextConnector::from_checkpoint",
                self.proj_weight.len()
            )));
        }
        let mut out = vec![0.0f32; seq_len * out_dim];

        // Token 0 is an attention sink replaced verbatim by `sink_embedding`!
        out[..out_dim].copy_from_slice(&self.sink_embedding);

        let mut std_row = vec![0.0f32; in_dim];
        for tok in 1..seq_len {
            // Concatenate the selected layers and standardize `(x - input_mean) / input_std`.
            for (l_idx, layer) in selected_layers.iter().enumerate() {
                let src = &layer[tok * h_dim..(tok + 1) * h_dim];
                let col_off = l_idx * h_dim;
                for (c, &val) in src.iter().enumerate() {
                    let col = col_off + c;
                    std_row[col] = (val - self.input_mean[col]) / self.input_std[col];
                }
            }
            // Linear projection `proj(std_row) * output_std + output_mean` in FP32.
            let dst = &mut out[tok * out_dim..(tok + 1) * out_dim];
            for (o, slot) in dst.iter_mut().enumerate() {
                let w_row = &self.proj_weight[o * in_dim..(o + 1) * in_dim];
                let mut acc = 0.0f64;
                for (&xv, &wv) in std_row.iter().zip(w_row.iter()) {
                    acc += f64::from(xv) * f64::from(wv);
                }
                *slot = (acc as f32) * self.output_std[o] + self.output_mean[o];
            }
        }
        Ok(out)
    }

    /// Forward over the full Qwen3-VL hidden-state stack (`all_hidden_states`), selecting
    /// `self.config.text_layers` (`[12, 18, 24, 30, 35]` canonical).
    pub fn forward_hidden_states_f32(
        &self,
        all_hidden_states: &[&[f32]],
        seq_len: usize,
    ) -> Result<Vec<f32>> {
        let mut selected = Vec::with_capacity(self.config.text_layers.len());
        for &layer_idx in &self.config.text_layers {
            let slice = all_hidden_states.get(layer_idx).ok_or_else(|| {
                MinimaxH3Error::Geometry(format!(
                    "TextConnector requires hidden_states[{layer_idx}], but stack has only {} entries",
                    all_hidden_states.len()
                ))
            })?;
            selected.push(*slice);
        }
        self.forward_selected_layers_f32(&selected, seq_len)
    }

    /// Forward over `strassen::v1::tensor::Tensor` hidden-state slices (`[seq_len, text_hidden_size]`
    /// or `[1, seq_len, text_hidden_size]`), returning `[1, seq_len, out_channels]` as `DType::Bf16`
    /// ready for the H3 DiT `context_embedder`.
    pub fn forward_selected_tensors(
        &self,
        ctx: &StepCtx,
        selected_layers: &[&Tensor],
    ) -> Result<Tensor> {
        if selected_layers.is_empty() {
            return Err(MinimaxH3Error::Geometry(
                "TextConnector::forward_selected_tensors requires non-empty layer list".into(),
            ));
        }
        let first = selected_layers[0];
        let seq_len = match first.ndim() {
            2 => first.dim(0)?,
            3 if first.dim(0)? == 1 => first.dim(1)?,
            _ => {
                return Err(MinimaxH3Error::Geometry(format!(
                    "TextConnector expects [seq, H] or [1, seq, H] tensors, got {:?}",
                    first.shape()
                )));
            }
        };
        let mut host_layers = Vec::with_capacity(selected_layers.len());
        for t in selected_layers {
            host_layers.push(ctx.to_host_f32(&t.contiguous(ctx)?)?);
        }
        let refs: Vec<&[f32]> = host_layers.iter().map(Vec::as_slice).collect();
        let out_f32 = self.forward_selected_layers_f32(&refs, seq_len)?;
        Ok(ctx.from_host_f32_as_bf16(&out_f32, [1, seq_len, self.config.out_channels])?)
    }
}

// ============================================================================
// 8-Step Fixed Schedule (`SHIFT = 12.0`), `upscale(denoise)` & AdaLN Tables
// ============================================================================

/// Each of `p-h3-image`'s 8 fixed timesteps `t_i = f32(1.0 - f32(sigma_i))`.
pub fn ph3_image_timesteps() -> [f32; PH3_IMAGE_STEPS] {
    let mut out = [0.0f32; PH3_IMAGE_STEPS];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = 1.0f32 - (PH3_IMAGE_SIGMAS[i] as f32);
    }
    out
}

/// Exact float32 sigma schedule `[sigma_0, ..., sigma_7, 0.0]`.
pub fn ph3_image_sigmas_f32() -> [f32; PH3_IMAGE_STEPS + 1] {
    let mut out = [0.0f32; PH3_IMAGE_STEPS + 1];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = PH3_IMAGE_SIGMAS[i] as f32;
    }
    out
}

/// Compute the starting step index `first` for `upscale(denoise)`:
/// skips all steps whose `sigma > denoise`, clamped to `<= PH3_IMAGE_STEPS - 1`
/// (exact port of `p_h3_image/__init__.py`: `min(sum(sigma > denoise for sigma in SIGMAS[:-1]), STEPS - 1)`).
///
/// - `denoise = 1.0`: `first = 0` (runs all 8 steps from pure noise).
/// - `denoise = 0.90`: `first = 5` (skips 5 steps; runs steps 5, 6, 7).
/// - `denoise = 0.85`: `first = 6` (skips 6 steps with `sigma > 0.85`; runs steps 6, 7).
pub fn ph3_upscale_first_step(denoise: f64) -> Result<usize> {
    if !denoise.is_finite() || denoise <= 0.0 || denoise > 1.0 {
        return Err(MinimaxH3Error::InvalidRequest(format!(
            "p-h3-image upscale denoise ({denoise}) must be in (0.0, 1.0]"
        )));
    }
    let skipped = PH3_IMAGE_SIGMAS[..PH3_IMAGE_STEPS]
        .iter()
        .filter(|&&s| s > denoise)
        .count();
    Ok(skipped.min(PH3_IMAGE_STEPS - 1))
}

/// Noise the upscaled Picture 1 starting latent to `SIGMAS[first_step]` in FP32:
/// `x_start = (1.0 - sigma_first) * start + sigma_first * noise`
/// (exact port of `p_h3_image/model.py` line 328).
pub fn ph3_upscale_noise_start(
    start_latent: &[f32],
    noise: &[f32],
    first_step: usize,
) -> Result<Vec<f32>> {
    if first_step >= PH3_IMAGE_STEPS {
        return Err(MinimaxH3Error::Schedule(format!(
            "p-h3-image first_step {first_step} out of bounds (expected 0..{PH3_IMAGE_STEPS})"
        )));
    }
    if start_latent.len() != noise.len() {
        return Err(MinimaxH3Error::Geometry(format!(
            "ph3_upscale_noise_start len mismatch: start={} vs noise={}",
            start_latent.len(),
            noise.len()
        )));
    }
    if first_step == 0 {
        return Ok(noise.to_vec());
    }
    let sigma = PH3_IMAGE_SIGMAS[first_step] as f32;
    let inv = 1.0f32 - sigma;
    Ok(start_latent
        .iter()
        .zip(noise.iter())
        .map(|(&s, &n)| inv * s + sigma * n)
        .collect())
}

/// Exact first-use [`AdalnTableLayout`] for `p-h3-image`'s 8 steps (`p_h3_image/model.py::table_keys`):
/// for each `t in timesteps()`: `(t, VIDEO=0)`, `(t, TEXT=1)`, `(t, AUDIO=2)`,
/// `(max(t, 0.999), VIDEO=0)`, and `(1.0, AUDIO=2)`.
pub fn ph3_image_adaln_table_layout() -> Result<AdalnTableLayout> {
    let mut timesteps: Vec<f32> = Vec::new();
    let mut block_keys: Vec<(usize, u8)> = Vec::new();
    let mut seen_blocks: Vec<(u32, u8)> = Vec::new();
    let canonical_bits = |v: f32| if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() };

    for t in ph3_image_timesteps() {
        for (ts, tag) in [
            (t, H3_VIDEO_TAG),
            (t, H3_TEXT_TAG),
            (t, H3_AUDIO_TAG),
            (t.max(PH3_IMAGE_NOISE_AUG), H3_VIDEO_TAG),
            (1.0f32, H3_AUDIO_TAG),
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

/// One Euler integration step on both the target image rows and the 4 dummy stereo audio rows:
/// `x += (sigma_i - sigma_{i+1}) * v` in FP32.
pub fn ph3_image_euler_step_f32(
    target_video: &mut [f32],
    video_velocity: &[f32],
    dummy_audio: &mut [f32],
    audio_velocity: &[f32],
    step_idx: usize,
) -> Result<()> {
    if step_idx >= PH3_IMAGE_STEPS {
        return Err(MinimaxH3Error::Schedule(format!(
            "p-h3-image step_idx {step_idx} out of bounds (expected 0..{PH3_IMAGE_STEPS})"
        )));
    }
    if target_video.len() != video_velocity.len() || dummy_audio.len() != audio_velocity.len() {
        return Err(MinimaxH3Error::Geometry(
            "ph3_image_euler_step_f32 slice length mismatch".into(),
        ));
    }
    let sigmas = ph3_image_sigmas_f32();
    let t_now = f64::from(sigmas[step_idx + 1]);
    let t_next = f64::from(sigmas[step_idx]);
    FlowMatchEuler.step(target_video, video_velocity, t_now, t_next)?;
    FlowMatchEuler.step(dummy_audio, audio_velocity, t_now, t_next)?;
    Ok(())
}

// ============================================================================
// Exact FP64 `[text | ref_pic_0..k | audio(4) | target_image]` Packing & RNG
// ============================================================================

/// Complete packed sequence layout for `p-h3-image`:
/// `[text | ref_pic_0..k | audio (4 dummy stereo rows) | target_image]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PH3ImagePackedLayout {
    /// Exact FP64 `(t, h, w)` rotary coordinates `[total_tokens, 3]`.
    pub position_ids: Vec<[f64; 3]>,
    /// Per-token modality tag (`0 = video/image`, `1 = text`, `2 = audio`).
    pub token_tags: Vec<u8>,
    pub text_indices: Range<usize>,
    /// Condition picture rows immediately after text (`texts..audio_start`).
    pub condition_indices: Range<usize>,
    /// 4 dummy stereo audio rows (`audio_start..video_start`), denoised and discarded.
    pub audio_indices: Range<usize>,
    /// Target image rows (`video_start..total_tokens`).
    pub target_video_indices: Range<usize>,
    /// All video indices (`condition_indices` concatenated with `target_video_indices`).
    pub video_indices: Vec<usize>,
    pub condition_rows: usize,
    pub audio_rows: usize,
    pub target_rows: usize,
    pub total_tokens: usize,
}

/// Build the exact `p-h3-image` packed sequence (`p_h3_image/model.py::_layout`):
/// - Text-to-image (`ref_latent_grids.is_empty()`): `[text | audio(4) | target_image]`.
/// - Edit (`1..=8` refs): `[text | ref_pic_0..k | audio(4) | target_image]`.
pub fn build_ph3_image_packed_layout(
    text_tags: &[u8],
    ref_latent_grids: &[(u32, u32)],
    target_latent_h: u32,
    target_latent_w: u32,
) -> Result<PH3ImagePackedLayout> {
    if text_tags.is_empty() {
        return Err(MinimaxH3Error::Geometry(
            "p-h3-image requires at least 1 text token".into(),
        ));
    }
    if text_tags.iter().any(|&t| t > H3_AUDIO_TAG) {
        return Err(MinimaxH3Error::InvalidRequest(
            "p-h3-image text_tags must only contain canonical tags 0/1/2".into(),
        ));
    }
    if ref_latent_grids.len() > PH3_IMAGE_MAX_PICTURES {
        return Err(MinimaxH3Error::InvalidRequest(format!(
            "p-h3-image supports at most {PH3_IMAGE_MAX_PICTURES} reference pictures, got {}",
            ref_latent_grids.len()
        )));
    }
    let patch_h = PH3_IMAGE_PATCH_SIZE[1];
    let patch_w = PH3_IMAGE_PATCH_SIZE[2];
    if target_latent_h == 0
        || target_latent_w == 0
        || !target_latent_h.is_multiple_of(patch_h)
        || !target_latent_w.is_multiple_of(patch_w)
    {
        return Err(MinimaxH3Error::Geometry(format!(
            "p-h3-image target latent grid ({target_latent_h}x{target_latent_w}) must be positive even multiples"
        )));
    }
    let mut condition_rows = 0usize;
    for (idx, &(rh, rw)) in ref_latent_grids.iter().enumerate() {
        if rh == 0 || rw == 0 || !rh.is_multiple_of(patch_h) || !rw.is_multiple_of(patch_w) {
            return Err(MinimaxH3Error::Geometry(format!(
                "p-h3-image reference {idx} latent grid ({rh}x{rw}) must be positive even multiples"
            )));
        }
        condition_rows += ((rh / patch_h) * (rw / patch_w)) as usize;
    }

    let texts = text_tags.len();
    let audio_rows = PH3_IMAGE_DUMMY_AUDIO_ROWS;
    let target_rows = ((target_latent_h / patch_h) * (target_latent_w / patch_w)) as usize;
    let total_tokens = texts + condition_rows + audio_rows + target_rows;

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

    let audio_start = cursor;
    let video_start = audio_start + audio_rows;
    let (target_grid, width_grid) =
        frame_position_grid(target_latent_h, target_latent_w, patch_h, patch_w);

    // Channel-major stereo dummy audio positions: left uses w_left, right uses w_right.
    let w_left = width_grid.first().copied().unwrap_or(0.0);
    let w_right = width_grid.last().copied().unwrap_or(w_left);
    for ch in 0..PH3_IMAGE_AUDIO_CHANNELS {
        let w_coord = if ch == 0 { w_left } else { w_right };
        let base = audio_start + ch * PH3_IMAGE_AUDIO_LATENTS;
        for i in 0..PH3_IMAGE_AUDIO_LATENTS {
            position_ids[base + i] = [time + (i as f64), 0.0, w_coord];
        }
    }

    for (idx, &(hv, wv)) in target_grid.iter().enumerate() {
        position_ids[video_start + idx] = [time, hv, wv];
    }

    let mut token_tags = vec![H3_VIDEO_TAG; total_tokens];
    token_tags[..texts].copy_from_slice(text_tags);
    for slot in &mut token_tags[audio_start..video_start] {
        *slot = H3_AUDIO_TAG;
    }

    let mut video_indices = Vec::with_capacity(condition_rows + target_rows);
    video_indices.extend(texts..audio_start);
    video_indices.extend(video_start..total_tokens);

    Ok(PH3ImagePackedLayout {
        position_ids,
        token_tags,
        text_indices: 0..texts,
        condition_indices: texts..audio_start,
        audio_indices: audio_start..video_start,
        target_video_indices: video_start..total_tokens,
        video_indices,
        condition_rows,
        audio_rows,
        target_rows,
        total_tokens,
    })
}

/// Build deduplicated FP32 per-row timesteps for `p-h3-image` step `step_idx` (`0..8`):
/// text, target image, and dummy audio rows receive `t = f32(1 - sigma_i)`; reference pictures
/// receive `max(t, 0.999)`.
pub fn ph3_image_step_timesteps(
    layout: &PH3ImagePackedLayout,
    step_idx: usize,
) -> Result<StepTimestepPlan> {
    if step_idx >= PH3_IMAGE_STEPS {
        return Err(MinimaxH3Error::Schedule(format!(
            "p-h3-image step_idx {step_idx} out of bounds (expected 0..{PH3_IMAGE_STEPS})"
        )));
    }
    let t = ph3_image_timesteps()[step_idx];
    let ref_t = t.max(PH3_IMAGE_NOISE_AUG);
    let mut row_ts = vec![t; layout.total_tokens];
    for slot in &mut row_ts[layout.condition_indices.clone()] {
        *slot = ref_t;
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

/// Exact single-stream RNG draws for `p-h3-image` (`p_h3_image/model.py::denoise`):
/// 1. Reference pictures' conditioning noise `[1, 24, 1, h_i, w_i]`,
/// 2. Target image initial noise `[1, 24, 1, target_h, target_w]`,
/// 3. Dummy stereo audio noise `[4, 32]` (`AUDIO_LATENTS * AUDIO_CHANNELS = 4`).
#[derive(Debug, Clone, PartialEq)]
pub struct PH3ImageRngDraws {
    pub reference_noise: Vec<(u32, u32, Vec<f32>)>,
    pub target_noise: Vec<f32>,
    pub dummy_audio_noise: Vec<f32>,
}

/// Draw all Gaussian noise tensors in `p-h3-image`'s exact single-stream order.
pub fn draw_ph3_image_rng<R: GaussianRng>(
    rng: &mut R,
    ref_latent_grids: &[(u32, u32)],
    target_latent_h: u32,
    target_latent_w: u32,
) -> Result<PH3ImageRngDraws> {
    if ref_latent_grids.len() > PH3_IMAGE_MAX_PICTURES {
        return Err(MinimaxH3Error::InvalidRequest(format!(
            "p-h3-image supports at most {PH3_IMAGE_MAX_PICTURES} reference pictures, got {}",
            ref_latent_grids.len()
        )));
    }
    let mut reference_noise = Vec::with_capacity(ref_latent_grids.len());
    for (idx, &(rh, rw)) in ref_latent_grids.iter().enumerate() {
        let label = format!("ref_{idx}_condition");
        let vals = rng.draw_normal(&label, &[1, PH3_IMAGE_LATENT_CHANNELS, 1, rh as usize, rw as usize]);
        reference_noise.push((rh, rw, vals));
    }
    let target_noise = rng.draw_normal(
        "target_image",
        &[
            1,
            PH3_IMAGE_LATENT_CHANNELS,
            1,
            target_latent_h as usize,
            target_latent_w as usize,
        ],
    );
    let dummy_audio_noise = rng.draw_normal(
        "dummy_audio",
        &[PH3_IMAGE_DUMMY_AUDIO_ROWS, PH3_IMAGE_AUDIO_DIM],
    );
    Ok(PH3ImageRngDraws {
        reference_noise,
        target_noise,
        dummy_audio_noise,
    })
}

/// Pack `[ref_0..k (mixed at 0.999) | target (optionally upscale-noised from start)]` into flat
/// `[condition_rows + target_rows, 96]` FP32 patch rows alongside the `[4, 32]` dummy audio rows.
#[allow(clippy::too_many_arguments)]
pub fn pack_ph3_image_latents(
    conditions: &[(u32, u32, &[f32])],
    reference_noise: &[(u32, u32, &[f32])],
    target_noise: &[f32],
    upscale_start: Option<&[f32]>,
    first_step: usize,
    target_latent_h: u32,
    target_latent_w: u32,
) -> Result<(Vec<f32>, usize)> {
    if conditions.len() != reference_noise.len() {
        return Err(MinimaxH3Error::Geometry(format!(
            "conditions len ({}) != reference_noise len ({})",
            conditions.len(),
            reference_noise.len()
        )));
    }
    let level = PH3_IMAGE_NOISE_AUG;
    let inv_level = 1.0f32 - level;
    let mut rows = Vec::new();
    let mut cond_rows = 0usize;

    for (idx, (&(rh, rw, c_vals), &(nh, nw, n_vals))) in
        conditions.iter().zip(reference_noise.iter()).enumerate()
    {
        if rh != nh || rw != nw || c_vals.len() != n_vals.len() {
            return Err(MinimaxH3Error::Geometry(format!(
                "p-h3-image condition {idx} shape mismatch: ({rh}x{rw}, {}) vs ({nh}x{nw}, {})",
                c_vals.len(),
                n_vals.len()
            )));
        }
        let mixed: Vec<f32> = c_vals
            .iter()
            .zip(n_vals.iter())
            .map(|(&lat, &eps)| level * lat + inv_level * eps)
            .collect();
        let patched = patchify_video_latents(
            &mixed,
            PH3_IMAGE_LATENT_CHANNELS,
            1,
            rh as usize,
            rw as usize,
        )?;
        cond_rows += ((rh / 2) * (rw / 2)) as usize;
        rows.extend_from_slice(&patched);
    }

    let target_init = match upscale_start {
        Some(start) if first_step > 0 => ph3_upscale_noise_start(start, target_noise, first_step)?,
        _ => target_noise.to_vec(),
    };
    let target_patched = patchify_video_latents(
        &target_init,
        PH3_IMAGE_LATENT_CHANNELS,
        1,
        target_latent_h as usize,
        target_latent_w as usize,
    )?;
    rows.extend_from_slice(&target_patched);
    Ok((rows, cond_rows))
}

/// GPU-native `(1, 2, 2)` unpatchification of denoised `p-h3-image` target rows
/// `[gh * gw, 96]` directly into `[1, 24, 1, latent_h, latent_w]` with zero host D2H/H2D round-trip.
pub fn unpatchify_h3_image_rows_tensor(
    ctx: &StepCtx,
    rows: &Tensor,
    latent_h: u32,
    latent_w: u32,
) -> Result<Tensor> {
    let (lh, lw) = (latent_h as usize, latent_w as usize);
    if lh == 0 || lw == 0 || !lh.is_multiple_of(2) || !lw.is_multiple_of(2) {
        return Err(MinimaxH3Error::Geometry(format!(
            "unpatchify_h3_image_rows_tensor expects positive even latent dims, got ({lh}x{lw})"
        )));
    }
    let gh = lh / 2;
    let gw = lw / 2;
    let c = crate::image_h3::H3_IMAGE_LATENT_CHANNELS;
    let patch_dim = c * 4;
    if rows.ndim() != 2 || rows.dim(0)? != gh * gw || rows.dim(1)? != patch_dim {
        return Err(MinimaxH3Error::Geometry(format!(
            "unpatchify_h3_image_rows_tensor expected [{}, {patch_dim}], got {:?}",
            gh * gw,
            rows.shape()
        )));
    }
    let out = rows
        .contiguous(ctx)?
        .view([gh, gw, c, 2, 2])?
        .permute(&[2, 0, 3, 1, 4])?
        .contiguous(ctx)?
        .view([1, c, 1, lh, lw])?;
    Ok(out)
}

/// Discard the 4 dummy stereo audio rows and unpatchify only the target-image patch rows back into
/// `[1, 24, 1, latent_h, latent_w]`.
pub fn finalize_ph3_image_latents(
    video_rows: &[f32],
    condition_rows: usize,
    _discarded_dummy_audio: &[f32],
    latent_h: u32,
    latent_w: u32,
) -> Result<Vec<f32>> {
    let patch_dim = PH3_IMAGE_LATENT_CHANNELS * 4;
    let start = condition_rows * patch_dim;
    if start > video_rows.len() {
        return Err(MinimaxH3Error::Geometry(format!(
            "condition_rows ({condition_rows}) exceeds video_rows len ({})",
            video_rows.len()
        )));
    }
    unpatchify_h3_image_rows(&video_rows[start..], latent_h, latent_w)
}

// ============================================================================
// Shared 4-for-1 VAE Wiring (`H3VaeEncoder` + `H3ViTDecoder(PH3Image3d)`)
// ============================================================================

/// Shared 4-for-1 VAE bridge for `p-h3-image`:
/// - Encodes reference/upscale pictures via [`H3VaeEncoder`] with fixed posterior seed
///   `PH3_IMAGE_ENCODE_SEED = 42`, FP16 round-trip, and per-channel `(z - mean) / std`.
/// - Decodes normalized `[1, 24, 1, H_lat, W_lat]` image latents via [`H3ViTDecoder`] in
///   [`H3DecoderMode::PH3Image3d`] mode (36L, `patch_size_t = 1`, fixed `FRAME_POSITION = -6/7`).
#[derive(Debug)]
pub struct PH3ImageVaeBridge {
    pub decoder_config: H3ViTDecoderConfig,
    pub encoder: Option<H3VaeEncoder>,
    pub decoder: Option<H3ViTDecoder>,
}

impl PH3ImageVaeBridge {
    /// Wrap a loaded [`H3VaeEncoder`] and [`H3ViTDecoder`], enforcing `H3DecoderMode::PH3Image3d`.
    pub fn new(encoder: H3VaeEncoder, decoder: H3ViTDecoder) -> Result<Self> {
        let mut bridge = Self::decoder_only(decoder)?;
        bridge.encoder = Some(encoder);
        Ok(bridge)
    }

    /// Construct a fully lazy bridge from validated `H3DecoderMode::PH3Image3d` metadata without
    /// eagerly loading either the `4.83 GiB` [`H3ViTDecoder`] or [`H3VaeEncoder`] weights.
    ///
    /// Call [`Self::set_encoder`] on demand when reference/upscale encoding runs and
    /// [`Self::set_decoder`] on demand right before final image decoding (matching `minimax-h3`
    /// `#5098`).
    pub fn lazy(decoder_config: H3ViTDecoderConfig) -> Result<Self> {
        if decoder_config.mode != H3DecoderMode::PH3Image3d {
            return Err(MinimaxH3Error::Config(format!(
                "PH3ImageVaeBridge requires H3DecoderMode::PH3Image3d (got {:?})",
                decoder_config.mode
            )));
        }
        Ok(Self {
            decoder_config,
            encoder: None,
            decoder: None,
        })
    }

    /// Wrap a loaded [`H3ViTDecoder`] without eagerly loading [`H3VaeEncoder`] (for pure T2I
    /// where no reference/upscale image needs encoding). Call [`Self::set_encoder`] lazily if a
    /// subsequent request supplies reference or upscale images.
    pub fn decoder_only(decoder: H3ViTDecoder) -> Result<Self> {
        let mut bridge = Self::lazy(decoder.config.clone())?;
        bridge.decoder = Some(decoder);
        Ok(bridge)
    }

    /// Attach a lazily loaded [`H3VaeEncoder`] for reference/upscale picture encoding.
    pub fn set_encoder(&mut self, encoder: H3VaeEncoder) {
        self.encoder = Some(encoder);
    }

    /// Returns `true` when [`H3VaeEncoder`] weights are already loaded on this bridge.
    pub fn has_encoder(&self) -> bool {
        self.encoder.is_some()
    }

    /// Attach a lazily loaded [`H3ViTDecoder`] (`H3DecoderMode::PH3Image3d`) for final image decode.
    pub fn set_decoder(&mut self, decoder: H3ViTDecoder) -> Result<()> {
        if decoder.config.mode != H3DecoderMode::PH3Image3d {
            return Err(MinimaxH3Error::Config(format!(
                "PH3ImageVaeBridge requires H3DecoderMode::PH3Image3d (got {:?})",
                decoder.config.mode
            )));
        }
        self.decoder_config = decoder.config.clone();
        self.decoder = Some(decoder);
        Ok(())
    }

    /// Returns `true` when [`H3ViTDecoder`] weights are already loaded on this bridge.
    pub fn has_decoder(&self) -> bool {
        self.decoder.is_some()
    }

    /// Spatial compression factor (`16` canonically; falls back to `decoder_config.patch_size_s`
    /// before encoder weights are lazily loaded).
    pub fn spatial_compression_ratio(&self) -> usize {
        self.encoder
            .as_ref()
            .map_or(self.decoder_config.patch_size_s, |e| {
                e.config.spatial_compression_ratio()
            })
    }

    /// Encode one RGB8 picture (`[height, width, 3]`, multiples of 32) into normalized
    /// `[1, 24, 1, height/16, width/16]` conditioning latents using `ENCODE_SEED = 42`.
    pub fn encode_picture_rgb8(
        &self,
        ctx: &StepCtx,
        rgb8: &[u8],
        width: usize,
        height: usize,
        use_tiling: bool,
    ) -> Result<Tensor> {
        let encoder = self.encoder.as_ref().ok_or_else(|| {
            MinimaxH3Error::Config(
                "PH3ImageVaeBridge::encode_picture_rgb8 requires a loaded H3VaeEncoder (bridge was initialized decoder-only for pure T2I)"
                    .into(),
            )
        })?;
        let grid = encoder.config.spatial_compression_ratio() * 2;
        if width == 0
            || height == 0
            || !width.is_multiple_of(grid)
            || !height.is_multiple_of(grid)
        {
            return Err(MinimaxH3Error::Geometry(format!(
                "PH3ImageVaeBridge::encode_picture_rgb8 expects dimensions divisible by {grid}, got ({width}x{height})"
            )));
        }
        let norm_vals = normalize_rgb8_frames_to_ncthw(rgb8, 1, height, width)?;
        let act_dtype = encoder.weights.conv_in.conv.weight.dtype;
        let pixels =
            upload_tensor_matching_dtype(ctx, &norm_vals, &[1, 3, 1, height, width], act_dtype)?;
        let moments = encoder.encode_clip(ctx, &pixels, use_tiling)?;
        let sampled = sample_posterior_tensor(ctx, &moments, PH3_IMAGE_ENCODE_SEED)?;
        let f16_rt = round_trip_f16_tensor(ctx, &sampled)?;
        let stats = encoder.config.latent_stats()?;
        stats.normalize_tensor(ctx, &f16_rt)
    }

    /// Release any cached [`H3ViTDecoder`] `StepGraph` and fixed-VA buffer state cleanly.
    pub fn clear_graph_state(&mut self) {
        if let Some(ref mut dec) = self.decoder {
            dec.clear_graph_state();
        }
    }

    /// Decode normalized `[1, 24, 1, H_lat, W_lat]` image latents through shared
    /// `H3ViTDecoder(PH3Image3d)` into an interleaved `RGB8` [`Rgb8FrameChunk`].
    ///
    /// Production `H3ViTDecoder(PH3Image3d)` checkpoints were trained strictly with fixed `256×256`
    /// spatial tiling (`use_tiling = true`); untiled decoding of larger canvases produces severe
    /// `16×16` pixel checkerboard artifacts (`use_tiling = false` is only for small synthetic test
    /// grids `<= tile_size`).
    pub fn decode_image_rgb8(
        &mut self,
        ctx: &mut StepCtx,
        z_normalized_5d: &Tensor,
        use_tiling: bool,
    ) -> Result<Rgb8FrameChunk> {
        if z_normalized_5d.ndim() != 5 || z_normalized_5d.dim(2)? != 1 {
            return Err(MinimaxH3Error::Geometry(format!(
                "PH3ImageVaeBridge::decode_image_rgb8 expects 5D [1, 24, 1, H, W], got {:?}",
                z_normalized_5d.shape()
            )));
        }
        let decoder = self.decoder.as_mut().ok_or_else(|| {
            MinimaxH3Error::Config(
                "PH3ImageVaeBridge::decode_image_rgb8 requires a loaded H3ViTDecoder (call set_decoder lazily before decoding)"
                    .into(),
            )
        })?;
        let stats = decoder.config.latent_stats()?;
        let z_denorm = stats.denormalize_tensor(ctx, z_normalized_5d)?;
        let z_cast = strassen::nn::to_dtype(ctx, &z_denorm, decoder.weight_dtype())?;
        let decoded = decoder.decode_clip(ctx, &z_cast, use_tiling)?;
        let (h, w) = (decoded.dim(3)?, decoded.dim(4)?);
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
// Official P-Image-OSS Prompt Upsampler (Qwen3.5-9B, Diffusers `p_image_oss/prompt_upsampler.py`)
// ============================================================================

/// Prompt upsampler vision image area target (`~1_000_000` pixels, sides multiples of 32).
pub const PH3_UPSAMPLER_IMAGE_PIXELS: u64 = 1_000_000;
/// Prompt upsampler max generation tokens (reasoning included): `4096` for both T2I and Edit so
/// `thinking: true` never truncates P-H3-Image prompt expansion.
pub const PH3_UPSAMPLER_T2I_MAX_TOKENS: u32 = 4096;
pub const PH3_UPSAMPLER_EDIT_MAX_TOKENS: u32 = 4096;
/// Prompt upsampler greedy decoding (`do_sample=False`).
pub const PH3_UPSAMPLER_TEMPERATURE: f32 = 0.0;
pub const PH3_UPSAMPLER_TOP_P: f32 = 1.0;
pub const PH3_UPSAMPLER_STOP_TOKENS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];
/// Multimodal placeholder marker consumed by `cozy-llama` (`mtmd`).
pub const PH3_UPSAMPLER_MEDIA_MARKER: &str = "<__media__>";

const PH3_UPSAMPLER_ASPECT_RATIOS: [(&str, f64); 7] = [
    ("1:1", 1.0),
    ("4:3", 4.0 / 3.0),
    ("3:4", 3.0 / 4.0),
    ("3:2", 3.0 / 2.0),
    ("2:3", 2.0 / 3.0),
    ("16:9", 16.0 / 9.0),
    ("9:16", 9.0 / 16.0),
];

const PH3_UPSAMPLER_EDIT_SECTIONS: [&str; 6] = [
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
];

/// Closest aspect ratio label known to the P-Image-OSS prompt upsampler
/// (`diffusers/modular_pipelines/p_image_oss/prompt_upsampler.py::aspect_ratio_label`).
pub fn ph3_upsampler_aspect_ratio_label(width: u32, height: u32) -> &'static str {
    let w = f64::from(width.max(1));
    let h = f64::from(height.max(1));
    let target = w / h;
    let mut best_label = "1:1";
    let mut best_dist = f64::INFINITY;
    for &(label, ratio) in &PH3_UPSAMPLER_ASPECT_RATIOS {
        let dist = (target / ratio).ln().abs();
        if dist < best_dist {
            best_dist = dist;
            best_label = label;
        }
    }
    best_label
}

/// Format the exact Qwen3.5 (`enable_thinking=True`) chat prompt for `PrunaAI/P-Image-OSS`
/// `prompt_upsampler` (`diffusers/modular_pipelines/p_image_oss/prompt_upsampler.py::upsample_prompt`
/// + `prompt_upsampler_processor/chat_template.jinja`).
///
/// Only auto-prepends `"Edit <Picture 1>. "` when `is_edit_target` is `true` (an explicit
/// `<edit:name>` target); plain reference attachments (`<name>` without `<edit:name>`) keep the
/// prompt verbatim unless the prompt itself already starts with `"Edit <Picture 1>."`.
pub fn format_ph3_upsampler_prompt(
    request: &str,
    width: u32,
    height: u32,
    num_images: usize,
    is_edit_target: bool,
) -> String {
    let trimmed = request.trim();
    let user_content = if num_images > 0 {
        let mut out = String::new();
        for idx in 0..num_images {
            out.push_str(&format!(
                "<Picture {}>: {PH3_UPSAMPLER_MEDIA_MARKER}",
                idx + 1
            ));
        }
        if is_edit_target && !trimmed.starts_with("Edit <Picture 1>.") {
            out.push_str(&format!("Edit <Picture 1>. {trimmed}"));
        } else {
            out.push_str(trimmed);
        }
        out
    } else {
        let ar = ph3_upsampler_aspect_ratio_label(width, height);
        format!("Aspect ratio: {ar}\nRequest: {trimmed}")
    };
    format!(
        "<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )
}

fn is_valid_ph3_retention_line(line: &str) -> bool {
    let rest = if let Some(r) = line.strip_prefix("<Picture ") {
        r
    } else if let Some(r) = line.strip_prefix("<Subject ") {
        r
    } else {
        return false;
    };
    let Some((digits, after_gt)) = rest.split_once('>') else {
        return false;
    };
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    let after_opt_paren = if let Some(p) = after_gt.strip_prefix(" (") {
        let Some((_, after_close)) = p.split_once(')') else {
            return false;
        };
        after_close
    } else {
        after_gt
    };
    let Some(after_colon) = after_opt_paren.strip_prefix(':') else {
        return false;
    };
    let body = after_colon.trim_start();
    let Some(after_kind) = [
        "fully_preserved",
        "partially_preserved",
        "attribute_transfer",
        "weak_reference",
    ]
    .iter()
    .find_map(|k| body.strip_prefix(k)) else {
        return false;
    };
    let after_ws = after_kind.trim_start();
    after_ws.starts_with('-') || after_ws.starts_with('–') || after_ws.starts_with('—')
}

/// Exact port of `diffusers/modular_pipelines/p_image_oss/prompt_upsampler.py::is_edit_prompt`.
pub fn is_ph3_edit_prompt(prompt: &str) -> bool {
    let text = prompt.trim();
    let mut found_sections: Vec<&str> = Vec::new();
    let mut retention_lines: Vec<&str> = Vec::new();
    let mut in_retention = false;
    for raw_line in text.lines() {
        let trimmed_end = raw_line.trim_end_matches([' ', '\t']);
        if let Some(name) = trimmed_end.strip_suffix(':')
            && PH3_UPSAMPLER_EDIT_SECTIONS.contains(&name)
        {
            found_sections.push(name);
            in_retention = name == "retention_analysis";
            continue;
        }
        if in_retention {
            let trimmed = raw_line.trim();
            if !trimmed.is_empty() {
                retention_lines.push(trimmed);
            }
        }
    }
    if !found_sections.is_empty() {
        return found_sections.as_slice() == PH3_UPSAMPLER_EDIT_SECTIONS
            && text.matches("[keyframe completion]").count() == 1
            && !retention_lines.is_empty()
            && retention_lines
                .iter()
                .all(|line| is_valid_ph3_retention_line(line));
    }
    text.starts_with("Edit <Picture 1>.") && text.contains("Keep") && !text.contains('\n')
}

/// Parse and validate raw `PrunaAI/P-Image-OSS` `prompt_upsampler` output (prompt opens `<think>\n`,
/// so valid output contains exactly one `</think>` followed by >= 5 words, plus `is_ph3_edit_prompt`
/// validation for edits).
pub fn parse_ph3_upsampler_answer(raw_output: &str, is_edit: bool) -> Option<String> {
    if raw_output.matches("</think>").count() != 1 {
        return None;
    }
    let (_, after) = raw_output.split_once("</think>")?;
    let prompt = after.trim();
    if prompt.split_whitespace().count() < 5 {
        return None;
    }
    if is_edit && !is_ph3_edit_prompt(prompt) {
        return None;
    }
    Some(prompt.to_owned())
}

fn decode_tensorfs_bytes_to_f32(
    dtype: &TensorFsDtype,
    raw: &[u8],
    key: &str,
) -> Result<Vec<f32>> {
    match dtype {
        TensorFsDtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(MinimaxH3Error::Config(format!(
                    "TextConnector {key} F32 byte length {} not divisible by 4",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect())
        }
        TensorFsDtype::BF16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(MinimaxH3Error::Config(format!(
                    "TextConnector {key} BF16 byte length {} not divisible by 2",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_bits_to_f32(u16::from_le_bytes(c)))
                .collect())
        }
        TensorFsDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(MinimaxH3Error::Config(format!(
                    "TextConnector {key} F16 byte length {} not divisible by 2",
                    raw.len()
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16_bits_to_f32(u16::from_le_bytes(c)))
                .collect())
        }
        other => Err(MinimaxH3Error::Config(format!(
            "TextConnector {key} unsupported dtype {other:?} (expected F32/BF16/F16)"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ref2va::DeterministicNormalRng;
    use crate::video_vae::decoder::PH3_IMAGE_FRAME_POSITION;

    #[test]
    fn ph3_image_config_canvas_snapping_and_size_helpers() {
        let cfg = PH3ImageConfig::canonical();
        cfg.validate().unwrap();
        assert_eq!(cfg.max_pictures, 8);
        assert_eq!(cfg.grid, 32);
        assert_eq!(cfg.dummy_audio_rows(), 4);
        assert_eq!(cfg.vae_decoder.mode, H3DecoderMode::PH3Image3d);
        assert!((PH3_IMAGE_FRAME_POSITION - (2.0 * (0.5 / 7.0) - 1.0)).abs() < 1e-12);

        // Owner decision (2026-12-13): default P-H3-Image generation is 4 MP (upscale stays 8 MP).
        assert_eq!(cfg.default_megapixels, 4.0);
        assert_eq!(
            cfg.snap_canvas(1.0, 1.0, PH3_IMAGE_DEFAULT_MEGAPIXELS).unwrap(),
            (2048, 2048)
        );
        assert_eq!(
            cfg.snap_canvas(16.0, 9.0, PH3_IMAGE_DEFAULT_MEGAPIXELS).unwrap(),
            (2720, 1536)
        );
        // Official 8 MP presets from `p_h3_image/__init__.py`: 1:1 -> 2912x2912, 16:9 -> 3872x2176.
        assert_eq!(cfg.snap_canvas(1.0, 1.0, 8.0).unwrap(), (2912, 2912));
        assert_eq!(cfg.snap_canvas(16.0, 9.0, 8.0).unwrap(), (3872, 2176));
        assert_eq!(cfg.snap_canvas(4.0, 1.0, 4.0).unwrap(), (4096, 1024));

        // Reject out-of-range megapixels or aspect ratio.
        assert!(cfg.snap_canvas(1.0, 1.0, 0.5).is_err());
        assert!(cfg.snap_canvas(1.0, 1.0, 17.0).is_err());
        assert!(cfg.snap_canvas(5.0, 1.0, 8.0).is_err());
        assert!(cfg.snap_canvas(1.0, 5.0, 8.0).is_err());

        // `size_in_range` keeps 4 MP inside 1..=8 MP on grid, scales down 16 MP to 8 MP.
        assert_eq!(
            size_in_range(2048, 2048, PH3_IMAGE_PICTURE_MIN_PIXELS, PH3_IMAGE_PICTURE_MAX_PIXELS)
                .unwrap(),
            (2048, 2048)
        );
        assert_eq!(
            size_in_range(4096, 4096, PH3_IMAGE_PICTURE_MIN_PIXELS, PH3_IMAGE_PICTURE_MAX_PIXELS)
                .unwrap(),
            (2912, 2912)
        );
        assert_eq!(size_at_area(1024, 1024, PH3_IMAGE_VISION_PIXELS).unwrap(), (1024, 1024));
    }

    #[test]
    fn ph3_text_connector_fp32_manifest_math_and_token0_sink_replacement() {
        // 1. Canonical manifest has exact 6 FP32 tensors with shapes [12800], [5120, 12800], [5120].
        let canon = TextConnectorConfig::canonical();
        assert_eq!(canon.text_layers, vec![12, 18, 24, 30, 35]);
        assert_eq!(canon.input_dim(), 12_800);
        assert_eq!(canon.out_channels, 5120);
        let manifest = TextConnector::manifest(&canon).unwrap();
        assert_eq!(manifest.weights.len(), 6);
        assert!(manifest.weights.iter().all(|w| w.dtype == DType::F32));
        let shape_of = |key: &str| {
            manifest
                .weights
                .iter()
                .find(|w| w.key == key)
                .expect(key)
                .shape
                .as_slice()
                .to_vec()
        };
        assert_eq!(shape_of("input_mean"), vec![12_800]);
        assert_eq!(shape_of("input_std"), vec![12_800]);
        assert_eq!(shape_of("proj.weight"), vec![5120, 12_800]);
        assert_eq!(shape_of("output_mean"), vec![5120]);
        assert_eq!(shape_of("output_std"), vec![5120]);
        assert_eq!(shape_of("sink_embedding"), vec![5120]);

        // 2. Exact FP32 arithmetic + token-0 sink replacement on a small verifiable connector.
        let tiny_cfg = TextConnectorConfig {
            text_layers: vec![1, 3],
            text_hidden_size: 2,
            out_channels: 3,
        };
        // in_dim = 4, out_dim = 3
        let input_mean = vec![1.0, 2.0, 3.0, 4.0];
        let input_std = vec![2.0, 2.0, 4.0, 4.0];
        // proj_weight [3, 4]:
        // row 0: [1, 0, 0, 0]
        // row 1: [0, 1, 1, 0]
        // row 2: [0, 0, 0, 2]
        let proj_weight = vec![
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 2.0,
        ];
        let output_mean = vec![10.0, -5.0, 0.5];
        let output_std = vec![2.0, 3.0, 4.0];
        let sink_embedding = vec![42.0, -7.5, 99.25];

        let conn = TextConnector::new(
            tiny_cfg,
            input_mean,
            input_std,
            proj_weight,
            output_mean,
            output_std,
            sink_embedding.clone(),
        )
        .unwrap();

        // 4 full layers, seq_len = 2; connector picks layers 1 and 3.
        let l0 = vec![999.0; 4];
        // tok 0 gets wild values that MUST be completely ignored because token 0 is replaced by sink_embedding!
        // tok 1: layer 1 = [5.0, 6.0], layer 3 = [11.0, 12.0]
        // standardized tok 1 = [(5-1)/2=2, (6-2)/2=2, (11-3)/4=2, (12-4)/4=2]
        // proj(tok 1) = [2, 4, 4]
        // destandardized = [2*2 + 10 = 14, 4*3 - 5 = 7, 4*4 + 0.5 = 16.5]
        let l1 = vec![-1234.0, 5678.0, 5.0, 6.0];
        let l2 = vec![-999.0; 4];
        let l3 = vec![7777.0, -8888.0, 11.0, 12.0];
        let all_layers: [&[f32]; 4] = [&l0, &l1, &l2, &l3];

        let out = conn.forward_hidden_states_f32(&all_layers, 2).unwrap();
        assert_eq!(&out[0..3], sink_embedding.as_slice());
        assert_eq!(&out[3..6], &[14.0, 7.0, 16.5]);

        // Also test Tensor path through StepCtx.
        let ctx = StepCtx::new(2 * 1024 * 1024);
        ctx.begin_step();
        let t1 = ctx.from_host_f32(&l1, [1, 2, 2]).unwrap();
        let t3 = ctx.from_host_f32(&l3, [1, 2, 2]).unwrap();
        let t_out = conn.forward_selected_tensors(&ctx, &[&t1, &t3]).unwrap();
        assert_eq!(t_out.shape(), &[1, 2, 3]);
        assert_eq!(t_out.dtype(), DType::Bf16);
        let vals = ctx.to_host_f32(&t_out).unwrap();
        assert!((vals[0] - 42.0).abs() < 0.25);
        assert!((vals[3] - 14.0).abs() < 0.25);
        assert!((vals[4] - 7.0).abs() < 0.25);
        assert!((vals[5] - 16.5).abs() < 0.25);
    }

    #[test]
    fn ph3_8_step_schedule_upscale_denoise_and_4_dummy_audio_rows() {
        let ts = ph3_image_timesteps();
        let sigmas = ph3_image_sigmas_f32();
        assert_eq!(ts.len(), 8);
        assert_eq!(sigmas.len(), 9);
        assert_eq!(sigmas[0], 1.0f32);
        assert_eq!(sigmas[8], 0.0f32);
        for i in 0..8 {
            assert!(sigmas[i] > sigmas[i + 1]);
        }

        // Verify exact `upscale` start step selection (`min(sum(sigma > denoise), 7)`):
        // SIGMAS = [1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0]
        assert_eq!(ph3_upscale_first_step(1.0).unwrap(), 0);
        assert_eq!(ph3_upscale_first_step(0.90).unwrap(), 5); // skips 5 steps -> runs 3 steps
        assert_eq!(ph3_upscale_first_step(0.85).unwrap(), 6); // skips 6 steps (all > 0.85) -> runs 2 steps
        assert_eq!(ph3_upscale_first_step(0.10).unwrap(), 7); // clamped to STEPS - 1 = 7
        assert!(ph3_upscale_first_step(0.0).is_err());
        assert!(ph3_upscale_first_step(1.1).is_err());

        // Verify upscale start latent noising at SIGMAS[first].
        let start = vec![2.0f32; 8];
        let noise = vec![-1.0f32; 8];
        let first = ph3_upscale_first_step(0.85).unwrap();
        let noised = ph3_upscale_noise_start(&start, &noise, first).unwrap();
        let s = PH3_IMAGE_SIGMAS[first] as f32;
        let expected = (1.0 - s) * 2.0 - s;
        for &v in &noised {
            assert!((v - expected).abs() < 1e-6);
        }

        // Verify AdaLN table covers all 8 steps + NOISE_AUG=0.999 + clean audio t=1.0.
        let adaln = ph3_image_adaln_table_layout().unwrap();
        assert_eq!(adaln.num_timesteps(), 10); // 8 steps + 0.999 + 1.0
        assert_eq!(adaln.num_block_rows(), 26); // 8*3 + (0.999, VIDEO) + (1.0, AUDIO)

        // Verify packed layout with 2 references + 4 dummy stereo audio rows + target image.
        let text_tags = [H3_TEXT_TAG, H3_TEXT_TAG, H3_VIDEO_TAG, H3_TEXT_TAG];
        let layout = build_ph3_image_packed_layout(&text_tags, &[(4, 4), (4, 4)], 4, 4).unwrap();
        assert_eq!(layout.condition_rows, 8);
        assert_eq!(layout.audio_rows, 4);
        assert_eq!(layout.target_rows, 4);
        assert_eq!(layout.total_tokens, 4 + 8 + 4 + 4);
        assert_eq!(layout.text_indices, 0..4);
        assert_eq!(layout.condition_indices, 4..12);
        assert_eq!(layout.audio_indices, 12..16);
        assert_eq!(layout.target_video_indices, 16..20);
        assert!(layout.token_tags[12..16].iter().all(|&t| t == H3_AUDIO_TAG));
        assert!(layout.token_tags[16..20].iter().all(|&t| t == H3_VIDEO_TAG));
        // Dummy stereo audio rows occupy [time, time+1] on left channel (w_left) & right channel (w_right).
        let audio_time = (4 + 2) as f64;
        assert_eq!(layout.position_ids[12][0], audio_time);
        assert_eq!(layout.position_ids[13][0], audio_time + 1.0);
        assert_eq!(layout.position_ids[14][0], audio_time);
        assert_eq!(layout.position_ids[15][0], audio_time + 1.0);
        assert_eq!(layout.position_ids[12][2], layout.position_ids[13][2]);
        assert_eq!(layout.position_ids[14][2], layout.position_ids[15][2]);
        assert_ne!(layout.position_ids[12][2], layout.position_ids[14][2]);

        // Refuse > 8 references loudly.
        let nine_refs = vec![(4u32, 4u32); 9];
        assert!(build_ph3_image_packed_layout(&text_tags, &nine_refs, 4, 4).is_err());

        // Verify RNG draw order (refs -> target -> 4 dummy audio rows) and audio discard on finalize.
        let mut rng_a = DeterministicNormalRng::new(77);
        let draws = draw_ph3_image_rng(&mut rng_a, &[(4, 4)], 4, 4).unwrap();
        let mut rng_b = DeterministicNormalRng::new(77);
        assert_eq!(draws.reference_noise[0].2, rng_b.draw_normal("r0", &[1, 24, 1, 4, 4]));
        assert_eq!(draws.target_noise, rng_b.draw_normal("t", &[1, 24, 1, 4, 4]));
        assert_eq!(draws.dummy_audio_noise, rng_b.draw_normal("a", &[4, 32]));
        assert_eq!(
            rng_a.trace.iter().map(|(l, _)| l.as_str()).collect::<Vec<_>>(),
            vec!["ref_0_condition", "target_image", "dummy_audio"]
        );

        let ref0 = vec![0.5f32; 24 * 4 * 4];
        let (mut video_rows, cond_rows) = pack_ph3_image_latents(
            &[(4, 4, &ref0)],
            &[(4, 4, &draws.reference_noise[0].2)],
            &draws.target_noise,
            None,
            0,
            4,
            4,
        )
        .unwrap();
        let mut dummy_audio = draws.dummy_audio_noise.clone();
        let zero_v = vec![0.0f32; video_rows.len() - cond_rows * 96];
        let zero_a = vec![0.0f32; dummy_audio.len()];
        ph3_image_euler_step_f32(
            &mut video_rows[cond_rows * 96..],
            &zero_v,
            &mut dummy_audio,
            &zero_a,
            0,
        )
        .unwrap();
        let final_lat = finalize_ph3_image_latents(&video_rows, cond_rows, &dummy_audio, 4, 4).unwrap();
        assert_eq!(final_lat, draws.target_noise);
    }

    #[test]
    fn ph3_text_connector_detection_and_dit_architecture_identity() {
        use tensorfs::format::{Body, ClassRef, Config, Location, Tensor as TfTensor};

        let manifest = TextConnector::manifest(&TextConnectorConfig::canonical()).unwrap();
        let tensors: Vec<TfTensor> = manifest
            .weights
            .iter()
            .map(|w| TfTensor {
                key: w.key.clone(),
                dtype: TensorFsDtype::F32,
                shape: w.shape.as_slice().iter().map(|&d| d as u64).collect(),
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: 0,
                }),
            })
            .collect();
        let comp = Component {
            name: "text_connector".into(),
            class: ClassRef::new("cozy", "0.29.0", "PH3ImageTextConnector"),
            config: Config::new(),
            tensors: tensors.clone(),
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert!(looks_like_ph3_text_connector_component(&comp));
        let parsed = TextConnectorConfig::from_component(&comp).unwrap();
        assert_eq!(parsed, TextConnectorConfig::canonical());

        // Dropping any of the 6 required keys rejects detection.
        let mut incomplete = comp;
        incomplete.tensors.retain(|t| t.key != "sink_embedding");
        assert!(!looks_like_ph3_text_connector_component(&incomplete));

        // PH3ImageModel implements DitArchitecture with ModelFamily::PH3Image & 638 H3 tensors.
        let model = PH3ImageModel::canonical();
        assert_eq!(model.family(), "p-h3-image");
        assert_eq!(model.variant_name(), "p-h3-image");
        assert_eq!(model.component_name(), "transformer");
        assert_eq!(model.expected_tensors().len(), 638);
    }
}
