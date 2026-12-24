//! `p-h3-image` (Pruna AI) — 4-for-1 MiniMax-H3 Image + Upscale Model
//! (100% H3 DiT topology + FP32 `TextConnector` + shared `H3VaeEncoder` + shared
//! `H3ViTDecoder(PH3Image3d)`) on the unified Strassen Developer API.

use std::ops::Range;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen::author::{
    CheckpointWeightStore, MemoryWeightResolver, derive_manifest_from_graphs,
};
use strassen::diffusion::bf16_bits_to_f32;
use strassen::exec::WeightEncoding;
use strassen::models::{BlockGroupSpec, DitArchitecture, ExpectedTensor};
use strassen::prelude::*;
use strassen::manifest::WeightManifest;
use tensorfs::format::Component;
use tensorfs::store::Checkpoint;

use crate::image_h3::unpatchify_h3_image_rows;
use crate::pdd::AdalnTableLayout;
use crate::ref2va::{GaussianRng, StepTimestepPlan, frame_position_grid};
use crate::video_vae::decoder::{H3DecoderMode, H3ViTDecoderConfig};
use crate::video_vae::encoder::{H3VaeEncoderConfig, encode_h3_vae_condition_f32};
use crate::video_vae::tiling::normalize_rgb8_frames_to_ncthw;
use crate::{
    H3_AUDIO_TAG, H3_CANVAS_MULTIPLE, H3_KEYFRAME_NOISE_AUG, H3_PATCH_SIZE, H3_TEXT_TAG,
    H3_VIDEO_FLOW_SHIFT, H3_VIDEO_TAG, MinimaxH3Config, MinimaxH3Error, MinimaxH3Model, Result,
    patchify_video_latents,
};

pub const PH3_IMAGE_DEFAULT_REF: &str = "prunaai/p-h3-image@0.2.1";
pub const PH3_IMAGE_MAX_PICTURES: usize = 8;
pub const PH3_IMAGE_GRID: u32 = H3_CANVAS_MULTIPLE;
pub const PH3_IMAGE_MIN_SIDE: u32 = 256;
pub const PH3_IMAGE_MAX_SIDE: u32 = 8192;
pub const PH3_IMAGE_MIN_MEGAPIXELS: f64 = 1.0;
pub const PH3_IMAGE_MAX_MEGAPIXELS: f64 = 16.0;
pub const PH3_IMAGE_DEFAULT_MEGAPIXELS: f64 = strassen_media::aspect::DEFAULT_IMAGE_MEGAPIXELS;
pub const PH3_IMAGE_DEFAULT_UPSCALE_MEGAPIXELS: f64 = 8.0;
pub const PH3_IMAGE_MIN_ASPECT: f64 = 0.25;
pub const PH3_IMAGE_MAX_ASPECT: f64 = 4.0;
pub const PH3_IMAGE_MEGAPIXEL: u64 = 1 << 20;
pub const PH3_IMAGE_PICTURE_MIN_PIXELS: u64 = PH3_IMAGE_MEGAPIXEL;
pub const PH3_IMAGE_PICTURE_MAX_PIXELS: u64 = 8 * PH3_IMAGE_MEGAPIXEL;
pub const PH3_IMAGE_CANVAS_MIN_PIXELS: u64 = 4 * PH3_IMAGE_MEGAPIXEL;
pub const PH3_IMAGE_VISION_PIXELS: u64 = 1_000_000;

pub const PH3_IMAGE_SHIFT: f32 = H3_VIDEO_FLOW_SHIFT;
pub const PH3_IMAGE_STEPS: usize = 8;
pub const PH3_IMAGE_SIGMAS: [f64; 9] = [
    1.0, 0.984_753, 0.967_905, 0.951_688, 0.925_372, 0.881_923, 0.810_083, 0.528_718, 0.0,
];

pub const PH3_IMAGE_AUDIO_LATENTS: usize = 2;
pub const PH3_IMAGE_AUDIO_CHANNELS: usize = 2;
pub const PH3_IMAGE_DUMMY_AUDIO_ROWS: usize = PH3_IMAGE_AUDIO_LATENTS * PH3_IMAGE_AUDIO_CHANNELS;
pub const PH3_IMAGE_AUDIO_DIM: usize = 32;
pub const PH3_IMAGE_LATENT_CHANNELS: usize = 24;
pub const PH3_IMAGE_PATCH_SIZE: [u32; 3] = H3_PATCH_SIZE;

pub const PH3_IMAGE_NOISE_AUG: f32 = H3_KEYFRAME_NOISE_AUG;
pub const PH3_IMAGE_ENCODE_SEED: u64 = 42;
pub const PH3_IMAGE_DEFAULT_UPSCALE_DENOISE: f64 = 0.85;

pub const PH3_IMAGE_TEXT_LAYERS: [usize; 5] = [12, 18, 24, 30, 35];
pub const PH3_IMAGE_TEXT_LAYER_HIDDEN: usize = 2560;
pub const PH3_IMAGE_CONNECTOR_IN_DIM: usize = PH3_IMAGE_TEXT_LAYERS.len() * PH3_IMAGE_TEXT_LAYER_HIDDEN;
pub const PH3_IMAGE_CONNECTOR_OUT_DIM: usize = 5120;

/// Loaded from `assets/ph3_upscale_prompt.txt` via [`crate::assets::MINIMAX_H3_ASSETS`].
pub const PH3_IMAGE_UPSCALE_PROMPT: &str = crate::assets::PH3_UPSCALE_PROMPT;

/// Weight slot name reserved for the FP32 `p-h3-image` `TextConnector`.
pub const PH3_TEXT_CONNECTOR_SLOT: &str = "text_connector";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextConnectorConfig {
    pub text_layers: Vec<usize>,
    pub text_hidden_size: usize,
    pub out_channels: usize,
}

impl Default for TextConnectorConfig {
    fn default() -> Self { Self::canonical() }
}

impl TextConnectorConfig {
    pub fn canonical() -> Self {
        Self {
            text_layers: PH3_IMAGE_TEXT_LAYERS.to_vec(),
            text_hidden_size: PH3_IMAGE_TEXT_LAYER_HIDDEN,
            out_channels: PH3_IMAGE_CONNECTOR_OUT_DIM,
        }
    }

    #[inline]
    pub fn input_dim(&self) -> usize {
        self.text_layers.len() * self.text_hidden_size
    }

    pub fn validate(&self) -> Result<()> {
        if self.text_layers.is_empty() || self.text_hidden_size == 0 || self.out_channels == 0 {
            return Err(MinimaxH3Error::Config(
                "TextConnectorConfig requires non-empty text_layers and positive dims".into(),
            ));
        }
        Ok(())
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        let proj = component
            .tensors
            .iter()
            .find(|t| t.key == "proj.weight")
            .ok_or_else(|| MinimaxH3Error::Config("p-h3-image text_connector missing proj.weight".into()))?;
        if proj.shape.len() != 2 || proj.shape[0] == 0 || proj.shape[1] == 0 {
            return Err(MinimaxH3Error::Config(format!("invalid proj.weight shape {:?}", proj.shape)));
        }
        let (out_channels, in_dim) = (proj.shape[0] as usize, proj.shape[1] as usize);
        let n_layers = PH3_IMAGE_TEXT_LAYERS.len();
        if !in_dim.is_multiple_of(n_layers) {
            return Err(MinimaxH3Error::Config(format!("input_dim {in_dim} not divisible by {n_layers}")));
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

pub fn looks_like_ph3_text_connector_component(component: &Component) -> bool {
    let has = |key: &str| component.tensors.iter().any(|t| t.key == key);
    has("input_mean") && has("input_std") && has("proj.weight")
        && has("output_mean") && has("output_std") && has("sink_embedding")
}

#[derive(Debug, Clone)]
pub struct PH3ImageModel {
    pub config: PH3ImageConfig,
}

impl PH3ImageModel {
    pub fn new(config: PH3ImageConfig) -> Self { Self { config } }
    pub fn canonical() -> Self { Self::new(PH3ImageConfig::canonical()) }
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = PH3ImageConfig::canonical();
        cfg.dit = MinimaxH3Config::from_component(component)?;
        cfg.validate()?;
        Ok(Self::new(cfg))
    }
    fn inner_video_model(&self) -> MinimaxH3Model { MinimaxH3Model::new(self.config.dit.clone()) }
}

impl DitArchitecture for PH3ImageModel {
    fn family(&self) -> &'static str { "p-h3-image" }
    fn variant_name(&self) -> String {
        let c = PH3ImageConfig::canonical().dit;
        if self.config.dit.hidden_size == c.hidden_size
            && self.config.dit.num_layers == c.num_layers
            && self.config.dit.num_attention_heads == c.num_attention_heads
        {
            "p-h3-image".into()
        } else {
            format!("p-h3-image-custom-{}L-d{}", self.config.dit.num_layers, self.config.dit.hidden_size)
        }
    }
    fn component_name(&self) -> &'static str { "transformer" }
    fn expected_tensors(&self) -> Vec<ExpectedTensor> { self.inner_video_model().expected_tensors() }
    fn block_groups(&self) -> Vec<BlockGroupSpec> { self.inner_video_model().block_groups() }
}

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
    fn default() -> Self { Self::canonical() }
}

impl PH3ImageConfig {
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

    #[inline]
    pub fn dummy_audio_rows(&self) -> usize { self.audio_latents * self.audio_channels }

    pub fn validate(&self) -> Result<()> {
        self.text_connector.validate()?;
        if self.max_pictures == 0 || self.grid == 0 || self.min_side == 0 || self.min_side > self.max_side
            || self.audio_latents == 0 || self.audio_channels == 0
            || self.vae_decoder.mode != H3DecoderMode::PH3Image3d
        {
            return Err(MinimaxH3Error::Config("invalid PH3ImageConfig".into()));
        }
        self.vae_encoder.validate()?;
        self.vae_decoder.validate()
    }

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

pub fn size_in_range(width: u32, height: u32, low_pixels: u64, high_pixels: u64) -> Result<(u32, u32)> {
    Ok(strassen_media::aspect::size_in_range(width, height, low_pixels, high_pixels, PH3_IMAGE_GRID)?)
}

pub fn size_at_area(width: u32, height: u32, target_pixels: u64) -> Result<(u32, u32)> {
    Ok(strassen_media::aspect::size_at_area(width, height, target_pixels, PH3_IMAGE_GRID)?)
}

// ============================================================================
// Strict-FP32 `TextConnector` on `Ops<'g>` + `CheckpointWeightStore`
// ============================================================================

/// Pure stateless `Ops<'g>` forward for `TextConnector` (`[tail_tokens, in_dim] -> [tail_tokens, out_dim]` F32).
pub fn forward_ph3_text_connector_proj<'g>(
    ops: &Ops<'g>,
    cfg: &TextConnectorConfig,
    std_tail_f32: Value<'g>,
) -> AuthorResult<Value<'g>> {
    ops.linear("proj", std_tail_f32, cfg.out_channels)
}

/// Host-side 1D stats of Pruna AI's FP32 `TextConnector` (the 262 MiB `proj.weight` lives inside
/// [`CheckpointWeightStore`] under slot `PH3_TEXT_CONNECTOR_SLOT` and runs via `cuBLASLt` FP32).
#[derive(Debug, Clone, PartialEq)]
pub struct TextConnector {
    pub config: TextConnectorConfig,
    pub proj_dtype: DType,
    pub input_mean: Vec<f32>,
    pub input_std: Vec<f32>,
    pub output_mean: Vec<f32>,
    pub output_std: Vec<f32>,
    pub sink_embedding: Vec<f32>,
}

impl TextConnector {
    /// Derive the exact 6-tensor strict-FP32 [`WeightManifest`] purely from `Ops::record`
    /// (`input_mean`, `input_std`, `proj.weight`, `output_mean`, `output_std`, `sink_embedding`).
    pub fn manifest(config: &TextConnectorConfig) -> Result<WeightManifest> {
        config.validate()?;
        let (in_dim, out_dim) = (config.input_dim(), config.out_channels);
        let mut r = MemoryWeightResolver::new();
        r.insert_shaped("model", "input_mean", [in_dim], WeightEncoding::F32)
            .and_then(|r| r.insert_shaped("model", "input_std", [in_dim], WeightEncoding::F32))
            .and_then(|r| r.insert_shaped("model", "proj.weight", [out_dim, in_dim], WeightEncoding::F32))
            .and_then(|r| r.insert_shaped("model", "output_mean", [out_dim], WeightEncoding::F32))
            .and_then(|r| r.insert_shaped("model", "output_std", [out_dim], WeightEncoding::F32))
            .and_then(|r| r.insert_shaped("model", "sink_embedding", [out_dim], WeightEncoding::F32))
            .map_err(|e| MinimaxH3Error::Config(e.to_string()))?;

        let g = Ops::record_multi(
            &[("x", TensorDesc::contiguous(vec![2, in_dim], DType::F32))],
            &r,
            |ops, xs| {
                let im = ops.weight_tensor("input_mean", &[in_dim], DType::F32)?;
                let is = ops.weight_tensor("input_std", &[in_dim], DType::F32)?;
                let y = forward_ph3_text_connector_proj(ops, config, xs[0])?;
                let om = ops.weight_tensor("output_mean", &[out_dim], DType::F32)?;
                let os = ops.weight_tensor("output_std", &[out_dim], DType::F32)?;
                let sk = ops.weight_tensor("sink_embedding", &[out_dim], DType::F32)?;
                Ok(vec![im, is, y, om, os, sk])
            },
        )
        .map_err(|e| MinimaxH3Error::Config(e.to_string()))?;

        derive_manifest_from_graphs(&[&g], Some("model"), |_| false)
            .map_err(|e| MinimaxH3Error::Config(e.to_string()))
    }

    /// Mount the FP32 `text_connector` component onto `store` under `slot` and load the 5 tiny
    /// 1D FP32 vectors (`~140 KiB`) into [`Self`].
    pub fn mount_on_store(
        store: &CheckpointWeightStore,
        slot: &str,
        checkpoint: Arc<Checkpoint>,
        component_name: &str,
    ) -> Result<Self> {
        let comp = checkpoint
            .component(component_name)
            .map_err(|e| MinimaxH3Error::Config(format!("missing text_connector {component_name:?}: {e}")))?;
        let config = TextConnectorConfig::from_component(comp)?;
        let proj_dtype = match comp
            .tensors
            .iter()
            .find(|t| t.key == "proj.weight")
            .map(|t| &t.dtype)
        {
            Some(tensorfs::format::Dtype::BF16) => DType::Bf16,
            Some(tensorfs::format::Dtype::F16) => DType::Fp16,
            _ => DType::F32,
        };
        store
            .mount_checkpoint(slot, checkpoint, component_name)
            .map_err(|e| MinimaxH3Error::Config(format!("mount text_connector failed: {e}")))?;
        let read = |key: &str, expected: usize| -> Result<Vec<f32>> {
            let v = store
                .read_f32(slot, key)
                .map_err(|e| MinimaxH3Error::Config(format!("missing {slot}:{key}: {e}")))?;
            if v.len() != expected {
                return Err(MinimaxH3Error::Config(format!(
                    "TextConnector {key} len {} != {expected}",
                    v.len()
                )));
            }
            Ok(v)
        };
        let (in_dim, out_dim) = (config.input_dim(), config.out_channels);
        let input_mean = read("input_mean", in_dim)?;
        let input_std = read("input_std", in_dim)?;
        if input_std.iter().any(|&s| !s.is_finite() || s == 0.0) {
            return Err(MinimaxH3Error::Config("TextConnector input_std must be finite and non-zero".into()));
        }
        Ok(Self {
            config,
            proj_dtype,
            input_mean,
            input_std,
            output_mean: read("output_mean", out_dim)?,
            output_std: read("output_std", out_dim)?,
            sink_embedding: read("sink_embedding", out_dim)?,
        })
    }

    /// Run `TextConnector` over concatenated BF16 Qwen3-VL-4B hidden states `[seq_len, 12800]`,
    /// projecting `[seq_len - 1, 12800] -> [seq_len - 1, 5120]` in strict FP32 on GPU via
    /// [`Request::compute`] and replacing token `0` with `sink_embedding`.
    pub async fn forward_concat_bf16(
        &self,
        req: &mut Request<'_>,
        slot: &str,
        hidden_states_bf16: &[u8],
        seq_len: usize,
    ) -> Result<Vec<f32>> {
        if seq_len == 0 {
            return Err(MinimaxH3Error::Geometry("TextConnector requires seq_len >= 1".into()));
        }
        let (in_dim, out_dim) = (self.config.input_dim(), self.config.out_channels);
        if hidden_states_bf16.len() != seq_len * in_dim * 2 {
            return Err(MinimaxH3Error::Geometry(format!(
                "TextConnector hidden_states_bf16 len {} != {}",
                hidden_states_bf16.len(),
                seq_len * in_dim * 2
            )));
        }
        let mut out = vec![0.0f32; seq_len * out_dim];
        out[..out_dim].copy_from_slice(&self.sink_embedding);
        if seq_len == 1 {
            return Ok(out);
        }
        let tail = seq_len - 1;
        let chunks = hidden_states_bf16.as_chunks::<2>().0;
        let mut std_rows = vec![0.0f32; tail * in_dim];
        for t in 0..tail {
            let src = &chunks[(t + 1) * in_dim..(t + 2) * in_dim];
            let dst = &mut std_rows[t * in_dim..(t + 1) * in_dim];
            for c in 0..in_dim {
                dst[c] = (bf16_bits_to_f32(u16::from_le_bytes(src[c])) - self.input_mean[c]) / self.input_std[c];
            }
        }
        let x_dev = req
            .import(
                HostTensor::from_f32_as(&std_rows, vec![tail, in_dim], self.proj_dtype)
                    .map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?,
            )
            .await
            .map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?;
        let slot_owned = slot.to_owned();
        let cfg = self.config.clone();
        let y_dev = req
            .compute(&x_dev, move |ops, x| {
                let sc = ops.slot(&slot_owned)?;
                forward_ph3_text_connector_proj(&sc, &cfg, x)
            })
            .await
            .map_err(|e| MinimaxH3Error::Runtime(format!("TextConnector proj failed: {e}")))?;
        let raw_out = req
            .readback(&y_dev)
            .await
            .map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?
            .to_f32()
            .map_err(|e| MinimaxH3Error::Runtime(e.to_string()))?;
        for t in 0..tail {
            let src = &raw_out[t * out_dim..(t + 1) * out_dim];
            let dst = &mut out[(t + 1) * out_dim..(t + 2) * out_dim];
            for o in 0..out_dim {
                dst[o] = src[o] * self.output_std[o] + self.output_mean[o];
            }
        }
        Ok(out)
    }
}

/// Encode one RGB8 picture (`width`, `height` multiples of 32) into normalized
/// `[1, 24, 1, height/16, width/16]` conditioning latents using `PH3_IMAGE_ENCODE_SEED = 42`.
#[allow(clippy::too_many_arguments)]
pub async fn encode_ph3_picture_rgb8(
    req: &mut Request<'_>,
    vae_slot: &str,
    enc_cfg: &H3VaeEncoderConfig,
    rgb8: &[u8],
    width: usize,
    height: usize,
    act_dtype: DType,
    use_tiling: bool,
) -> Result<(Vec<f32>, [usize; 5])> {
    let grid = enc_cfg.spatial_compression_ratio() * 2;
    if width == 0 || height == 0 || !width.is_multiple_of(grid) || !height.is_multiple_of(grid) {
        return Err(MinimaxH3Error::Geometry(format!(
            "encode_ph3_picture_rgb8 dims ({width}x{height}) must be divisible by {grid}"
        )));
    }
    let norm = normalize_rgb8_frames_to_ncthw(rgb8, 1, height, width)?;
    encode_h3_vae_condition_f32(
        req,
        vae_slot,
        enc_cfg,
        &norm,
        [1, 3, 1, height, width],
        act_dtype,
        use_tiling,
        Some(PH3_IMAGE_ENCODE_SEED),
    )
    .await
}

// ============================================================================
// Schedule, Upscale Noise, Packed Layout & RNG
// ============================================================================

pub fn ph3_image_timesteps() -> [f32; PH3_IMAGE_STEPS] {
    let mut out = [0.0f32; PH3_IMAGE_STEPS];
    for (i, slot) in out.iter_mut().enumerate() { *slot = 1.0f32 - (PH3_IMAGE_SIGMAS[i] as f32); }
    out
}

pub fn ph3_image_sigmas_f32() -> [f32; PH3_IMAGE_STEPS + 1] {
    let mut out = [0.0f32; PH3_IMAGE_STEPS + 1];
    for (i, slot) in out.iter_mut().enumerate() { *slot = PH3_IMAGE_SIGMAS[i] as f32; }
    out
}

pub fn ph3_upscale_first_step(denoise: f64) -> Result<usize> {
    if !denoise.is_finite() || denoise <= 0.0 || denoise > 1.0 {
        return Err(MinimaxH3Error::InvalidRequest(format!("denoise ({denoise}) must be in (0.0, 1.0]")));
    }
    let skipped = PH3_IMAGE_SIGMAS[..PH3_IMAGE_STEPS].iter().filter(|&&s| s > denoise).count();
    Ok(skipped.min(PH3_IMAGE_STEPS - 1))
}

pub fn ph3_upscale_noise_start(start_latent: &[f32], noise: &[f32], first_step: usize) -> Result<Vec<f32>> {
    if first_step >= PH3_IMAGE_STEPS || start_latent.len() != noise.len() {
        return Err(MinimaxH3Error::Geometry("invalid ph3_upscale_noise_start args".into()));
    }
    if first_step == 0 { return Ok(noise.to_vec()); }
    let sigma = PH3_IMAGE_SIGMAS[first_step] as f32;
    let inv = 1.0f32 - sigma;
    Ok(start_latent.iter().zip(noise.iter()).map(|(&s, &n)| inv * s + sigma * n).collect())
}

pub fn ph3_image_adaln_table_layout() -> Result<AdalnTableLayout> {
    let (mut timesteps, mut block_keys, mut seen) = (Vec::new(), Vec::new(), Vec::new());
    let bits_of = |v: f32| if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() };
    for t in ph3_image_timesteps() {
        for (ts, tag) in [
            (t, H3_VIDEO_TAG),
            (t, H3_TEXT_TAG),
            (t, H3_AUDIO_TAG),
            (t.max(PH3_IMAGE_NOISE_AUG), H3_VIDEO_TAG),
            (1.0f32, H3_AUDIO_TAG),
        ] {
            let b = bits_of(ts);
            let t_row = match timesteps.iter().position(|&x| bits_of(x) == b) {
                Some(idx) => idx,
                None => { timesteps.push(ts); timesteps.len() - 1 }
            };
            if !seen.contains(&(b, tag)) {
                seen.push((b, tag));
                block_keys.push((t_row, tag));
            }
        }
    }
    Ok(AdalnTableLayout::new(timesteps, block_keys)?)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PH3ImagePackedLayout {
    pub position_ids: Vec<[f64; 3]>,
    pub token_tags: Vec<u8>,
    pub text_indices: Range<usize>,
    pub condition_indices: Range<usize>,
    pub audio_indices: Range<usize>,
    pub target_video_indices: Range<usize>,
    pub video_indices: Vec<usize>,
    pub condition_rows: usize,
    pub audio_rows: usize,
    pub target_rows: usize,
    pub total_tokens: usize,
}

pub fn build_ph3_image_packed_layout(
    text_tags: &[u8],
    ref_latent_grids: &[(u32, u32)],
    target_latent_h: u32,
    target_latent_w: u32,
) -> Result<PH3ImagePackedLayout> {
    let specs: Vec<(u32, u32, Option<(u32, u32)>)> =
        ref_latent_grids.iter().map(|&(h, w)| (h, w, None)).collect();
    build_ph3_image_packed_layout_with_offsets(text_tags, &specs, target_latent_h, target_latent_w)
}

/// Build P-H3-Image packed layout with optional per-reference `(patch_row_off, patch_col_off)`
/// sub-rectangle RoPE offsets inside the target canvas coordinate frame.
pub fn build_ph3_image_packed_layout_with_offsets(
    text_tags: &[u8],
    ref_specs: &[(u32, u32, Option<(u32, u32)>)],
    target_latent_h: u32,
    target_latent_w: u32,
) -> Result<PH3ImagePackedLayout> {
    if text_tags.is_empty() || text_tags.iter().any(|&t| t > H3_AUDIO_TAG) {
        return Err(MinimaxH3Error::InvalidRequest("invalid p-h3-image text_tags".into()));
    }
    if ref_specs.len() > PH3_IMAGE_MAX_PICTURES {
        return Err(MinimaxH3Error::InvalidRequest("too many p-h3-image references".into()));
    }
    let (ph, pw) = (PH3_IMAGE_PATCH_SIZE[1], PH3_IMAGE_PATCH_SIZE[2]);
    if target_latent_h == 0 || target_latent_w == 0
        || !target_latent_h.is_multiple_of(ph) || !target_latent_w.is_multiple_of(pw)
    {
        return Err(MinimaxH3Error::Geometry("p-h3-image target latent grid must be positive even".into()));
    }
    let mut condition_rows = 0usize;
    for &(rh, rw, _) in ref_specs {
        if rh == 0 || rw == 0 || !rh.is_multiple_of(ph) || !rw.is_multiple_of(pw) {
            return Err(MinimaxH3Error::Geometry("p-h3-image reference latent grid must be positive even".into()));
        }
        let r_rows = usize::try_from(rh / ph)
            .ok()
            .and_then(|h| usize::try_from(rw / pw).ok().and_then(|w| h.checked_mul(w)))
            .ok_or_else(|| {
                MinimaxH3Error::Geometry(format!("p-h3-image reference latent grid ({rh}x{rw}) overflows usize"))
            })?;
        condition_rows = condition_rows
            .checked_add(r_rows)
            .ok_or_else(|| MinimaxH3Error::Geometry("p-h3-image condition_rows overflow usize".into()))?;
    }
    let texts = text_tags.len();
    let audio_rows = PH3_IMAGE_DUMMY_AUDIO_ROWS;
    let target_rows = usize::try_from(target_latent_h / ph)
        .ok()
        .and_then(|h| usize::try_from(target_latent_w / pw).ok().and_then(|w| h.checked_mul(w)))
        .ok_or_else(|| {
            MinimaxH3Error::Geometry(format!(
                "p-h3-image target latent grid ({target_latent_h}x{target_latent_w}) overflows usize"
            ))
        })?;
    let total_tokens = texts
        .checked_add(condition_rows)
        .and_then(|v| v.checked_add(audio_rows))
        .and_then(|v| v.checked_add(target_rows))
        .ok_or_else(|| MinimaxH3Error::Geometry("p-h3-image total_tokens overflows usize".into()))?;
    const MAX_PH3_IMAGE_PACKED_TOKENS: usize = 4_000_000;
    if total_tokens > MAX_PH3_IMAGE_PACKED_TOKENS {
        return Err(MinimaxH3Error::Geometry(format!(
            "p-h3-image total_tokens ({total_tokens}) exceeds bound {MAX_PH3_IMAGE_PACKED_TOKENS}"
        )));
    }
    let mut position_ids = vec![[0.0f64; 3]; total_tokens];
    for (i, slot) in position_ids.iter_mut().enumerate().take(texts) { slot[0] = i as f64; }
    let (mut cursor, mut time) = (texts, texts as f64);
    for &(rh, rw, offset) in ref_specs {
        let grid = match offset {
            Some((ro, co)) => crate::ref2va::subrect_frame_position_grid(
                rh, rw, ro, co, target_latent_h, target_latent_w, ph, pw,
            ),
            None => frame_position_grid(rh, rw, ph, pw).0,
        };
        for &(hv, wv) in &grid { position_ids[cursor] = [time, hv, wv]; cursor += 1; }
        time += 1.0;
    }
    let audio_start = cursor;
    let video_start = audio_start + audio_rows;
    let (target_grid, width_grid) = frame_position_grid(target_latent_h, target_latent_w, ph, pw);
    let w_left = width_grid.first().copied().unwrap_or(0.0);
    let w_right = width_grid.last().copied().unwrap_or(w_left);
    for ch in 0..PH3_IMAGE_AUDIO_CHANNELS {
        let w_coord = if ch == 0 { w_left } else { w_right };
        let base = audio_start + ch * PH3_IMAGE_AUDIO_LATENTS;
        for i in 0..PH3_IMAGE_AUDIO_LATENTS { position_ids[base + i] = [time + i as f64, 0.0, w_coord]; }
    }
    for (idx, &(hv, wv)) in target_grid.iter().enumerate() {
        position_ids[video_start + idx] = [time, hv, wv];
    }
    let mut token_tags = vec![H3_VIDEO_TAG; total_tokens];
    token_tags[..texts].copy_from_slice(text_tags);
    for slot in &mut token_tags[audio_start..video_start] { *slot = H3_AUDIO_TAG; }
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

pub fn ph3_image_step_timesteps(
    layout: &PH3ImagePackedLayout,
    step_idx: usize,
) -> Result<StepTimestepPlan> {
    if step_idx >= PH3_IMAGE_STEPS {
        return Err(MinimaxH3Error::Schedule(format!("p-h3-image step_idx {step_idx} out of bounds")));
    }
    let t = ph3_image_timesteps()[step_idx];
    let ref_t = t.max(PH3_IMAGE_NOISE_AUG);
    let mut row_ts = vec![t; layout.total_tokens];
    for slot in &mut row_ts[layout.condition_indices.clone()] { *slot = ref_t; }
    let mut unique = Vec::new();
    for &v in &row_ts {
        if !unique.iter().any(|&u: &f32| u.to_bits() == v.to_bits()) { unique.push(v); }
    }
    unique.sort_by(|a, b| a.total_cmp(b));
    let timestep_indices = row_ts
        .iter()
        .map(|&v| unique.iter().position(|&u| u.to_bits() == v.to_bits()).unwrap())
        .collect();
    Ok(StepTimestepPlan { unique_timesteps: unique, timestep_indices })
}

#[derive(Debug, Clone, PartialEq)]
pub struct PH3ImageRngDraws {
    pub reference_noise: Vec<(u32, u32, Vec<f32>)>,
    pub target_noise: Vec<f32>,
    pub dummy_audio_noise: Vec<f32>,
}

pub fn draw_ph3_image_rng<R: GaussianRng>(
    rng: &mut R,
    ref_latent_grids: &[(u32, u32)],
    target_latent_h: u32,
    target_latent_w: u32,
) -> Result<PH3ImageRngDraws> {
    if ref_latent_grids.len() > PH3_IMAGE_MAX_PICTURES {
        return Err(MinimaxH3Error::InvalidRequest("too many p-h3-image references".into()));
    }
    let mut reference_noise = Vec::with_capacity(ref_latent_grids.len());
    for (idx, &(rh, rw)) in ref_latent_grids.iter().enumerate() {
        let vals = rng.draw_normal(&format!("ref_{idx}_condition"), &[1, PH3_IMAGE_LATENT_CHANNELS, 1, rh as usize, rw as usize]);
        reference_noise.push((rh, rw, vals));
    }
    let target_noise = rng.draw_normal(
        "target_image",
        &[1, PH3_IMAGE_LATENT_CHANNELS, 1, target_latent_h as usize, target_latent_w as usize],
    );
    let dummy_audio_noise = rng.draw_normal("dummy_audio", &[PH3_IMAGE_DUMMY_AUDIO_ROWS, PH3_IMAGE_AUDIO_DIM]);
    Ok(PH3ImageRngDraws { reference_noise, target_noise, dummy_audio_noise })
}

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
        return Err(MinimaxH3Error::Geometry("p-h3-image conditions/noise len mismatch".into()));
    }
    let (level, inv) = (PH3_IMAGE_NOISE_AUG, 1.0f32 - PH3_IMAGE_NOISE_AUG);
    let (mut rows, mut cond_rows) = (Vec::new(), 0usize);
    for (&(rh, rw, c_vals), &(nh, nw, n_vals)) in conditions.iter().zip(reference_noise.iter()) {
        if rh != nh || rw != nw || c_vals.len() != n_vals.len() {
            return Err(MinimaxH3Error::Geometry("p-h3-image condition shape mismatch".into()));
        }
        let mixed: Vec<f32> = c_vals.iter().zip(n_vals.iter()).map(|(&l, &e)| level * l + inv * e).collect();
        let patched = patchify_video_latents(&mixed, PH3_IMAGE_LATENT_CHANNELS, 1, rh as usize, rw as usize)?;
        cond_rows += ((rh / 2) * (rw / 2)) as usize;
        rows.extend_from_slice(&patched);
    }
    let target_init = match upscale_start {
        Some(start) if first_step > 0 => ph3_upscale_noise_start(start, target_noise, first_step)?,
        _ => target_noise.to_vec(),
    };
    let tgt = patchify_video_latents(&target_init, PH3_IMAGE_LATENT_CHANNELS, 1, target_latent_h as usize, target_latent_w as usize)?;
    rows.extend_from_slice(&tgt);
    Ok((rows, cond_rows))
}

pub fn finalize_ph3_image_latents(
    video_rows: &[f32],
    condition_rows: usize,
    _discarded_dummy_audio: &[f32],
    latent_h: u32,
    latent_w: u32,
) -> Result<Vec<f32>> {
    let start = condition_rows * PH3_IMAGE_LATENT_CHANNELS * 4;
    if start > video_rows.len() {
        return Err(MinimaxH3Error::Geometry("condition_rows exceeds video_rows".into()));
    }
    unpatchify_h3_image_rows(&video_rows[start..], latent_h, latent_w)
}

// ============================================================================
// Official P-Image-OSS Prompt Upsampler (Qwen3.5-9B)
// ============================================================================

pub const PH3_UPSAMPLER_IMAGE_PIXELS: u64 = 1_000_000;
pub const PH3_UPSAMPLER_T2I_MAX_TOKENS: u32 = 4096;
pub const PH3_UPSAMPLER_EDIT_MAX_TOKENS: u32 = 4096;
pub const PH3_UPSAMPLER_TEMPERATURE: f32 = 0.0;
pub const PH3_UPSAMPLER_TOP_P: f32 = 1.0;
pub const PH3_UPSAMPLER_STOP_TOKENS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];
pub const PH3_UPSAMPLER_MEDIA_MARKER: &str = "<__media__>";

const PH3_UPSAMPLER_ASPECT_RATIOS: [(&str, f64); 7] = [
    ("1:1", 1.0), ("4:3", 4.0 / 3.0), ("3:4", 3.0 / 4.0),
    ("3:2", 3.0 / 2.0), ("2:3", 2.0 / 3.0), ("16:9", 16.0 / 9.0), ("9:16", 9.0 / 16.0),
];
const PH3_UPSAMPLER_EDIT_SECTIONS: [&str; 6] = [
    "subject_definitions", "summary", "retention_analysis",
    "detailed_description", "overall_soundscape", "non_diegetic_music",
];

pub fn ph3_upsampler_aspect_ratio_label(width: u32, height: u32) -> &'static str {
    let target = f64::from(width.max(1)) / f64::from(height.max(1));
    PH3_UPSAMPLER_ASPECT_RATIOS
        .iter()
        .min_by(|a, b| (target / a.1).ln().abs().total_cmp(&(target / b.1).ln().abs()))
        .map_or("1:1", |&(label, _)| label)
}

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
            out.push_str(&format!("<Picture {}>: {PH3_UPSAMPLER_MEDIA_MARKER}", idx + 1));
        }
        if is_edit_target && !trimmed.starts_with("Edit <Picture 1>.") {
            out.push_str(&format!("Edit <Picture 1>. {trimmed}"));
        } else {
            out.push_str(trimmed);
        }
        out
    } else {
        format!("Aspect ratio: {}\nRequest: {trimmed}", ph3_upsampler_aspect_ratio_label(width, height))
    };
    format!("<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n<think>\n")
}

fn is_valid_ph3_retention_line(line: &str) -> bool {
    let Some(rest) = line.strip_prefix("<Picture ").or_else(|| line.strip_prefix("<Subject ")) else { return false; };
    let Some((digits, after_gt)) = rest.split_once('>') else { return false; };
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) { return false; }
    let after_opt = if let Some(p) = after_gt.strip_prefix(" (") {
        let Some((_, c)) = p.split_once(')') else { return false; };
        c
    } else {
        after_gt
    };
    let Some(after_colon) = after_opt.strip_prefix(':') else { return false; };
    let body = after_colon.trim_start();
    let Some(after_kind) = ["fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference"]
        .iter()
        .find_map(|k| body.strip_prefix(k)) else { return false; };
    let ws = after_kind.trim_start();
    ws.starts_with('-') || ws.starts_with('–') || ws.starts_with('—')
}

pub fn is_ph3_edit_prompt(prompt: &str) -> bool {
    let text = prompt.trim();
    let (mut sections, mut ret_lines, mut in_ret) = (Vec::new(), Vec::new(), false);
    for raw_line in text.lines() {
        let te = raw_line.trim_end_matches([' ', '\t']);
        if let Some(name) = te.strip_suffix(':') && PH3_UPSAMPLER_EDIT_SECTIONS.contains(&name) {
            sections.push(name);
            in_ret = name == "retention_analysis";
            continue;
        }
        if in_ret {
            let t = raw_line.trim();
            if !t.is_empty() { ret_lines.push(t); }
        }
    }
    if !sections.is_empty() {
        return sections.as_slice() == PH3_UPSAMPLER_EDIT_SECTIONS
            && text.matches("[keyframe completion]").count() == 1
            && !ret_lines.is_empty()
            && ret_lines.iter().all(|l| is_valid_ph3_retention_line(l));
    }
    text.starts_with("Edit <Picture 1>.") && text.contains("Keep") && !text.contains('\n')
}

pub fn parse_ph3_upsampler_answer(raw_output: &str, is_edit: bool) -> Option<String> {
    if raw_output.matches("</think>").count() != 1 { return None; }
    let (_, after) = raw_output.split_once("</think>")?;
    let prompt = after.trim();
    if prompt.split_whitespace().count() < 5 { return None; }
    if is_edit && !is_ph3_edit_prompt(prompt) { return None; }
    Some(prompt.to_owned())
}
