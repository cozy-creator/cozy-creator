//! Complete MiniMax-H3 flagship 15-second joint audio-video DiT topology
//! (`MiniMaxH3Transformer3DModel`), matching `packages/minimax-h3/` and
//! `crates/tensorfs-tools/families/minimax-h3.json` 100% accurately.
//!
//! Architecture summary (`MiniMax-H3` FL2VA / Ref2VA):
//! - Packed unified 1-D sequence: `[text | keyframe_cond | target_audio | target_video]`.
//! - Full self-attention over the packed sequence (no cross-attention, no per-modality block weights).
//! - Hidden size: `5376`, attention: `56` heads × `128` head_dim (`inner_dim = 7168 > 5376`),
//!   SwiGLU FFN inner dim `14336` (`ff.net.0.proj`: `28672 × 5376`, value-first `[up | gate]`).
//! - `2` plain pre-norm text token refiner blocks (`token_refiner.refiner_blocks.0..1`, 10 tensors each)
//!   + `token_refiner.final_norm.weight` (no AdaLN, no RoPE).
//! - `50` main DiT blocks (`transformer_blocks.0..49`, 12 tensors each = 600 tensors) with per-block
//!   3-modality AdaLN projection (`adaln_proj.linear`: `96768 × 2688` + bias `96768`, where
//!   `96768 = 3 modalities × 6 params × 5376`).
//! - `18` pinned non-block tensors (video/audio/text input projections, `time_embedder`,
//!   `token_refiner.final_norm`, `norm_out`, video/audio output heads).
//! - Total: `638` canonical transformer tensors (exact bijection with `minimax-h3.json`),
//!   of which `313` linear weights are in the reviewed quantization plan (`h3-dit-quantization-plan.json`).
//! - Partial 3-axis `(t, h, w)` RoPE: `rope_freq_dim = 16`, `rope_theta = 10000.0`,
//!   `rotary_dim = 2 * 3 * 16 = 96` (split-half `rotate_half`, trailing `32` head channels pass through).
//! - Dual rectified-flow data-ward Euler schedules (`shift = 12.0` video, `shift = 3.0` audio;
//!   `t = 1 - sigma`, `x0 = x_t + (1 - t) * v`, PDD-8 Turbo 8-step & full sampling).
//! - Video VAE (`AutoencoderKLMiniMaxH3`): `16×` spatial downsample, `17n + 5` frames -> `5n + 2`
//!   latent frames, `24` latent channels, patch `(1, 2, 2)` -> `96` patch channels, canvas multiple `32`.
//! - Audio VAE (`AutoencoderKLMiniMaxH3Audio`): `32 kHz`, hop `800` samples = `40` latents/s,
//!   `32` latent channels, `2` stereo channels packed channel-major.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod assets;
pub mod audio_vae;
pub mod checkpoints;
pub mod continuation;
pub mod image_h3;
pub mod latent_snapback;
pub mod orbit;
pub mod p_h3_image;
pub mod pdd;
pub mod plates;
pub mod plugin;
pub mod plugin_image;
mod plugin_image_shared;
pub mod plugin_p_h3;
pub mod plugin_video_exec;
pub mod plugin_video_req;
pub mod prompt_format;
pub mod ref2va;
pub mod runner;
pub mod upscale;
pub mod video_vae;

pub use image_h3::{MinimaxH3ImageConfig, register_global_llm_prompt_loaders};
pub use p_h3_image::{PH3ImageConfig, TextConnectorConfig};
pub use plugin::video_package;
pub use plugin_image::image_package;
pub use plugin_p_h3::p_h3_image_package;

use serde::{Deserialize, Serialize};
use tensorfs::format::{
    COZY_ARCH_MINIMAX_H3_DIT, COZY_ARCH_MINIMAX_H3_IMAGE_DIT, COZY_ARCH_P_H3_IMAGE_DIT, Component,
    Header, V2_REQUIRED_ERROR,
};

/// Fixed frame rate of MiniMax-H3 (24 fps).
pub const H3_FPS: u32 = 24;
/// Pixel frames encoded per video VAE chunk (`clip_length`).
pub const H3_FRAMES_PER_CHUNK: u32 = 17;
/// Latent frames kept per video VAE chunk (`tokens_chunk_size`).
pub const H3_LATENTS_PER_CHUNK: u32 = 5;
/// Video VAE spatial downsample factor (`2 * 2 * 2 * 2`).
pub const H3_VAE_SPATIAL_COMPRESSION: u32 = 16;
/// Video transformer `(t, h, w)` patch size.
pub const H3_PATCH_SIZE: [u32; 3] = [1, 2, 2];
/// Pixels per packed video latent token (`16 * 2 = 32`).
pub const H3_CANVAS_MULTIPLE: u32 = H3_VAE_SPATIAL_COMPRESSION * H3_PATCH_SIZE[2];
/// Default 16:9 canvas width / height and area budget (`1344 × 768`).
pub const H3_DEFAULT_WIDTH: u32 = 1344;
pub const H3_DEFAULT_HEIGHT: u32 = 768;
pub const H3_CANVAS_SHORT_EDGE: u32 = 768;
pub const H3_CANVAS_MAX_PIXELS: u32 = 768 * 1344;
/// Supported whole-second duration bounds (`5..=15` s -> `124..=362` aligned frames).
pub const H3_MIN_DURATION_S: u32 = 5;
pub const H3_MAX_DURATION_S: u32 = 15;
pub const H3_MIN_FRAMES: u32 = 124;
pub const H3_MAX_FRAMES: u32 = 362;

/// Audio VAE sample rate (32 kHz), hop length (800 samples), latent rate (40/s), and stereo channels.
pub const H3_AUDIO_SAMPLING_RATE: u32 = 32_000;
pub const H3_AUDIO_HOP_LENGTH: u32 = 800;
pub const H3_AUDIO_LATENTS_PER_SECOND: u32 = 40;
pub const H3_AUDIO_CHANNELS: u32 = 2;

/// Per-row modality tags indexing the 3-modality AdaLN table (`timestep_idx * 3 + tag`).
pub const H3_MODALITY_NUM: u64 = 3;
pub const H3_VIDEO_TAG: u8 = 0;
pub const H3_TEXT_TAG: u8 = 1;
pub const H3_AUDIO_TAG: u8 = 2;

/// Official exponential sigma shifts (`12.0` video, `3.0` audio).
pub const H3_VIDEO_FLOW_SHIFT: f32 = 12.0;
pub const H3_AUDIO_FLOW_SHIFT: f32 = 3.0;
/// Conditioning keyframe anchor timestep (`0.999`, slightly noised to match training).
pub const H3_KEYFRAME_NOISE_AUG: f32 = 0.999;

/// 3-axis RoPE parameters (`rope_freq_dim = 16`, `rotary_dim = 96` out of `128`, `theta = 10000`).
pub const H3_ROPE_FREQ_DIM: usize = 16;
pub const H3_ROPE_HALF_ROTARY_DIM: usize = 3 * H3_ROPE_FREQ_DIM;
pub const H3_ROPE_ROTARY_DIM: usize = 2 * H3_ROPE_HALF_ROTARY_DIM;
pub const H3_ROPE_THETA: f64 = 10_000.0;
/// Rotary-time constants mirroring the VAE's `17 -> 5` grouping and spatial area normalization.
pub const H3_ROPE_FRAME_RESCALE: f64 = 5.0 / 3.0;
pub const H3_ROPE_FRAMES_PER_LATENT: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
pub const H3_ROPE_SPATIAL_SCALE: f64 = 32.0;

/// PDD-8 Turbo distillation geometry (`32` intervals grouped by `4` = `8` evaluations).
pub const H3_PDD_NUM_STEPS: usize = 32;
pub const H3_PDD_BLOCK_SIZE: usize = 4;
pub const H3_TURBO_EVALUATIONS: usize = H3_PDD_NUM_STEPS / H3_PDD_BLOCK_SIZE;
/// Kitchen sparse-attention dense-step prefixes (`4` for turbo, `10` for full sampling).
pub const H3_SOL_DENSE_STEPS_TURBO: usize = 4;
pub const H3_SOL_DENSE_STEPS_FULL: usize = 10;

/// Total canonical tensor count in `crates/tensorfs-tools/families/minimax-h3.json`.
pub const H3_CANONICAL_TENSOR_COUNT: usize = 638;
/// Reviewed quantizable linear weight count in `h3-dit-quantization-plan.json`.
pub const H3_QUANTIZABLE_LINEAR_COUNT: usize = 313;

/// Typed error surface for `minimax-h3`.
#[derive(Debug, thiserror::Error)]
pub enum MinimaxH3Error {
    #[error("invalid MiniMax-H3 configuration: {0}")]
    Config(String),
    #[error("invalid MiniMax-H3 geometry: {0}")]
    Geometry(String),
    #[error("invalid MiniMax-H3 schedule: {0}")]
    Schedule(String),
    #[error("invalid MiniMax-H3 request: {0}")]
    InvalidRequest(String),
    #[error("MiniMax-H3 execution error: {0}")]
    Runtime(String),
    #[error("strassen author error: {0}")]
    Author(#[from] strassen::author::AuthorError),
    #[error("strassen error: {0}")]
    Strassen(#[from] strassen::Error),
    #[error("tensorfs store error: {0}")]
    Store(#[from] tensorfs::store::Error),
    #[error("tensorfs format error: {0}")]
    Format(#[from] tensorfs::format::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

impl From<strassen_media::MediaError> for MinimaxH3Error {
    fn from(err: strassen_media::MediaError) -> Self {
        match err {
            strassen_media::MediaError::Config(msg) => Self::Config(msg),
            strassen_media::MediaError::Geometry(msg) => Self::Geometry(msg),
            strassen_media::MediaError::Codec(msg) | strassen_media::MediaError::Runtime(msg) => {
                Self::Runtime(msg)
            }
            strassen_media::MediaError::Io(e) => Self::Io(e),
            strassen_media::MediaError::Json(e) => Self::Json(e),
        }
    }
}

impl MinimaxH3Error {
    /// Convert from [`strassen_model::ModelError`] while preserving typed OOM, cancellation,
    /// and Strassen backend errors (`#5415` review #2).
    pub fn from_model_error(err: strassen_model::ModelError, context: &str) -> Self {
        match err {
            strassen_model::ModelError::Cancelled => Self::Strassen(strassen::Error::Cancelled),
            strassen_model::ModelError::Strassen(s) => Self::Strassen(s),
            other => Self::Runtime(format!("{context}: {other}")),
        }
    }

    /// Convert into [`strassen::author::AuthorError`] while preserving typed OOM, cancellation,
    /// and Strassen backend errors (`#5415` review #2).
    pub fn into_author_error(self, op: &str) -> strassen::author::AuthorError {
        match self {
            Self::Author(ae) => ae,
            Self::Strassen(strassen::Error::Cancelled) => strassen::author::AuthorError::Cancelled,
            Self::Strassen(err) => strassen::author::AuthorError::Strassen(err),
            other => strassen::author::AuthorError::InvalidOp {
                op: op.to_owned(),
                detail: other.to_string(),
            },
        }
    }

    /// Convert into [`strassen_model::ModelError`] while preserving typed OOM, cancellation,
    /// and Strassen errors (`#5415` review #2).
    pub fn into_model_error(self) -> strassen_model::ModelError {
        if let Self::Author(err) = &self
            && let Some(full) = err.out_of_memory()
        {
            return strassen_model::ModelError::Strassen(strassen::Error::OutOfMemory(full));
        }
        match self {
            Self::Author(strassen::author::AuthorError::Cancelled)
            | Self::Author(strassen::author::AuthorError::Exec(
                strassen::exec::ExecError::Cancelled,
            ))
            | Self::Strassen(strassen::Error::Cancelled) => strassen_model::ModelError::Cancelled,
            Self::Author(strassen::author::AuthorError::Strassen(err)) | Self::Strassen(err) => {
                strassen_model::ModelError::Strassen(err)
            }
            other => strassen_model::ModelError::Execution(other.to_string()),
        }
    }
}

/// Crate-wide result alias for `minimax-h3`.
pub type Result<T> = std::result::Result<T, MinimaxH3Error>;

/// MiniMax-H3 checkpoint trunk variant (`transformer` vs `transformer_ref`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MinimaxH3Variant {
    /// Text / First-Last-Keyframe to Video+Audio (`transformer` component).
    Fl2va,
    /// Omni-Reference to Video+Audio (`transformer_ref` component; identical architecture).
    Ref2va,
    /// Custom geometry inferred from checkpoint config/tensors.
    Custom,
}

impl MinimaxH3Variant {
    pub fn component_name(self) -> &'static str {
        match self {
            Self::Ref2va => "transformer_ref",
            Self::Fl2va | Self::Custom => "transformer",
        }
    }
}

/// AdaLN modulation storage mode in a MiniMax-H3 checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MinimaxH3Modulation {
    /// Full checkpoint carrying `time_embedder` + per-block `adaln_proj.linear.{weight,bias}`
    /// + `norm_out.linear.{weight,bias}` (638 tensors).
    Full,
    /// AdaLN-pruned checkpoint carrying precomputed `adaln_proj.table` + `norm_out.table`.
    AdalnPruned,
}

fn default_minimax_h3_variant() -> MinimaxH3Variant {
    MinimaxH3Variant::Fl2va
}

/// Exact structural hyperparameters of `MiniMaxH3Transformer3DModel`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinimaxH3Config {
    #[serde(default = "default_minimax_h3_variant")]
    pub variant: MinimaxH3Variant,
    pub modulation: MinimaxH3Modulation,
    pub num_attention_heads: u64,
    pub attention_head_dim: u64,
    pub hidden_size: u64,
    pub num_layers: usize,
    pub num_refiner_layers: usize,
    pub ffn_dim: u64,
    pub in_channels: u64,
    pub audio_in_channels: u64,
    pub patch_size: [u64; 3],
    pub text_dim: u64,
    pub freq_dim: u64,
    pub time_embed_hidden_dim: u64,
    pub time_embed_dim: u64,
    pub rope_freq_dim: usize,
    pub rope_theta: f64,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
    pub final_norm_eps: f32,
}

impl MinimaxH3Config {
    /// Canonical MiniMax-H3 FL2VA configuration matching `crates/tensorfs-tools/families/minimax-h3.json`
    /// and `packages/minimax-h3/minimax_h3/preparation/assets/model-config.json`.
    pub fn fl2va() -> Self {
        Self {
            variant: MinimaxH3Variant::Fl2va,
            modulation: MinimaxH3Modulation::Full,
            num_attention_heads: 56,
            attention_head_dim: 128,
            hidden_size: 5376,
            num_layers: 50,
            num_refiner_layers: 2,
            ffn_dim: 14336,
            in_channels: 24,
            audio_in_channels: 32,
            patch_size: [1, 2, 2],
            text_dim: 5120,
            freq_dim: 256,
            time_embed_hidden_dim: 5376,
            time_embed_dim: 2688,
            rope_freq_dim: H3_ROPE_FREQ_DIM,
            rope_theta: H3_ROPE_THETA,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
            final_norm_eps: 1e-5,
        }
    }

    /// Canonical MiniMax-H3 Ref2VA configuration (`transformer_ref` component; identical geometry).
    pub fn ref2va() -> Self {
        Self {
            variant: MinimaxH3Variant::Ref2va,
            ..Self::fl2va()
        }
    }

    /// Attention projection inner width (`num_attention_heads * attention_head_dim` = `7168`).
    /// Note that `attn_inner_dim (7168) > hidden_size (5376)` in MiniMax-H3.
    #[inline]
    pub fn attn_inner_dim(&self) -> u64 {
        self.num_attention_heads * self.attention_head_dim
    }

    /// Patchified video token channel width (`in_channels * prod(patch_size)` = `96`).
    #[inline]
    pub fn video_patch_dim(&self) -> u64 {
        self.in_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]
    }

    /// Per-block AdaLN projection output width (`6 * hidden_size * 3` = `96768`).
    #[inline]
    pub fn adaln_out_dim(&self) -> u64 {
        6 * self.hidden_size * H3_MODALITY_NUM
    }

    /// Number of rotated channels per attention head (`2 * 3 * rope_freq_dim` = `96`).
    #[inline]
    pub fn rotary_dim(&self) -> usize {
        2 * 3 * self.rope_freq_dim
    }

    /// Total number of streamed main DiT blocks (`50`).
    #[inline]
    pub fn total_main_blocks(&self) -> usize {
        self.num_layers
    }

    fn matches_canonical_geometry(&self) -> bool {
        let canon = Self::fl2va();
        self.num_attention_heads == canon.num_attention_heads
            && self.attention_head_dim == canon.attention_head_dim
            && self.hidden_size == canon.hidden_size
            && self.num_layers == canon.num_layers
            && self.num_refiner_layers == canon.num_refiner_layers
            && self.ffn_dim == canon.ffn_dim
            && self.in_channels == canon.in_channels
            && self.audio_in_channels == canon.audio_in_channels
            && self.patch_size == canon.patch_size
            && self.text_dim == canon.text_dim
            && self.freq_dim == canon.freq_dim
            && self.time_embed_hidden_dim == canon.time_embed_hidden_dim
            && self.time_embed_dim == canon.time_embed_dim
    }

    /// Canonical variant label for this validated configuration.
    pub fn variant_name(&self) -> String {
        match self.variant {
            MinimaxH3Variant::Fl2va => "minimax-h3-fl2va".into(),
            MinimaxH3Variant::Ref2va => "minimax-h3-ref2va".into(),
            MinimaxH3Variant::Custom => format!(
                "minimax-h3-custom-{}l-h{}",
                self.num_layers, self.hidden_size
            ),
        }
    }

    /// Parse and validate [`MinimaxH3Config`] directly from a `cozytensors/2` component's
    /// canonical typed `config` JSON (zero tensor-shape heuristics, `tfs-324` Phase 3).
    pub fn from_config(component: &Component) -> Result<Self> {
        let mut cfg: Self = component.config_as().map_err(|e| {
            MinimaxH3Error::Config(format!(
                "invalid MinimaxH3Config in cozytensors/2 component {:?}: {e}",
                component.name
            ))
        })?;

        if cfg.num_layers == 0
            || cfg.hidden_size == 0
            || cfg.attn_inner_dim() == 0
            || cfg.rotary_dim() > cfg.attention_head_dim as usize
        {
            return Err(MinimaxH3Error::Config(
                "invalid MiniMaxH3Transformer3DModel dimensions in checkpoint".into(),
            ));
        }

        cfg.variant = if !cfg.matches_canonical_geometry() {
            MinimaxH3Variant::Custom
        } else if component.name == "transformer_ref" {
            MinimaxH3Variant::Ref2va
        } else {
            MinimaxH3Variant::Fl2va
        };

        Ok(cfg)
    }

    /// Resolve [`MinimaxH3Config`] from a `cozytensors/2` [`Header`], refusing legacy
    /// `cozytensors/1` headers loudly and verifying a canonical MiniMax-H3 DiT `arch` tag.
    pub fn from_v2_header(header: &Header, component_name: &str) -> Result<Self> {
        if !header.is_v2() {
            return Err(MinimaxH3Error::Config(V2_REQUIRED_ERROR.into()));
        }
        let comp = header.component(component_name).ok_or_else(|| {
            MinimaxH3Error::Config(format!(
                "minimax-h3 checkpoint missing component {component_name:?}"
            ))
        })?;
        let arch = header.component_arch(component_name);
        if !matches!(
            arch,
            Some(COZY_ARCH_MINIMAX_H3_DIT)
                | Some(COZY_ARCH_MINIMAX_H3_IMAGE_DIT)
                | Some(COZY_ARCH_P_H3_IMAGE_DIT)
        ) {
            return Err(MinimaxH3Error::Config(format!(
                "component {component_name:?} has arch {arch:?}, expected a MiniMax-H3 DiT arch"
            )));
        }
        Self::from_config(comp)
    }
}

// ============================================================================
// Video & Audio VAE Geometry Arithmetic
// ============================================================================

/// Snap a frame count up to the next `17 * n + 5` grid point the video VAE can decode
/// (matching `diffusers.modular_pipelines.minimax_h3.modular_pipeline::align_num_frames`).
pub fn align_num_frames(num_frames: u32) -> Result<u32> {
    if num_frames == 0 {
        return Err(MinimaxH3Error::Geometry(
            "num_frames must be positive".into(),
        ));
    }
    let mut f = num_frames;
    while f % H3_FRAMES_PER_CHUNK != H3_LATENTS_PER_CHUNK {
        f += 1;
    }
    Ok(f)
}

/// Aligned pixel frames for a whole-second duration (`5 s -> 124`, `15 s -> 362`).
pub fn frames_for_duration(duration_s: u32) -> Result<u32> {
    align_num_frames(duration_s.saturating_mul(H3_FPS))
}

/// Video VAE latent frame count (`5 * n + 2`) for an aligned `17 * n + 5` frame count.
/// (`124 -> 37`, `362 -> 107`).
pub fn video_latent_num_frames(aligned_frames: u32) -> Result<u32> {
    if aligned_frames < H3_LATENTS_PER_CHUNK
        || aligned_frames % H3_FRAMES_PER_CHUNK != H3_LATENTS_PER_CHUNK
    {
        return Err(MinimaxH3Error::Geometry(format!(
            "aligned_frames ({aligned_frames}) must satisfy 17*n + 5"
        )));
    }
    Ok((aligned_frames - H3_LATENTS_PER_CHUNK) / H3_FRAMES_PER_CHUNK * H3_LATENTS_PER_CHUNK + 2)
}

/// Audio VAE latent frame count per channel covering `num_frames` video frames at 24 fps
/// (`round(num_frames / 24 * 40)`: `124 -> 207`, `362 -> 603`).
pub fn audio_latent_num_frames(num_frames: u32) -> u32 {
    ((f64::from(num_frames) / f64::from(H3_FPS)) * f64::from(H3_AUDIO_LATENTS_PER_SECOND)).round()
        as u32
}

/// Resolved MiniMax-H3 canvas dimensions in pixels (`32`-pixel aligned), using named fields so
/// `width` and `height` cannot be accidentally transposed by callers (`cm-004`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CanvasSize {
    pub width: u32,
    pub height: u32,
}

/// Resolve a display aspect ratio into a MiniMax-H3 [`CanvasSize`] rounded to `32`
/// (matching `resolve_canvas_size` in `modular_pipeline.py`: `16:9 -> 1344x768`,
/// `9:16 -> 768x1344`).
pub fn resolve_canvas_size(aspect_width: f64, aspect_height: f64) -> Result<CanvasSize> {
    if !aspect_width.is_finite()
        || !aspect_height.is_finite()
        || aspect_width <= 0.0
        || aspect_height <= 0.0
    {
        return Err(MinimaxH3Error::Geometry(format!(
            "aspect ratio must be positive, got {aspect_width}:{aspect_height}"
        )));
    }
    let ratio = aspect_width / aspect_height;
    if !(0.25..=4.0).contains(&ratio) {
        return Err(MinimaxH3Error::Geometry(format!(
            "aspect ratio {ratio} outside supported [0.25, 4.0]"
        )));
    }
    let short = f64::from(H3_CANVAS_SHORT_EDGE);
    let (mut w, mut h) = if ratio >= 1.0 {
        (short * ratio, short)
    } else {
        (short, short / ratio)
    };
    let area = w * h;
    let max_px = f64::from(H3_CANVAS_MAX_PIXELS);
    if area > max_px {
        let scale = (max_px / area).sqrt();
        w *= scale;
        h *= scale;
    }
    let m = f64::from(H3_CANVAS_MULTIPLE);
    let height = ((h / m).round() as u32 * H3_CANVAS_MULTIPLE).max(H3_CANVAS_MULTIPLE);
    let width = ((w / m).round() as u32 * H3_CANVAS_MULTIPLE).max(H3_CANVAS_MULTIPLE);
    Ok(CanvasSize { width, height })
}

/// The frame of a video that a picture is pinned to. H3 takes it as the picture of that moment and moves towards and away from it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyframeAnchor {
    First,
    Last,
    /// Any frame, counted from 0. H3 was trained with pictures at the ends only; it holds to one between them too, on its Ref2VA trunk (cr-757).
    At(u32),
}

/// Complete packed sequence layout geometry:
/// `[text | keyframe_cond | target_audio | target_video]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3SequenceGeometry {
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub num_latent_frames: u32,
    pub latent_height: u32,
    pub latent_width: u32,
    pub patch_rows: u32,
    pub patch_cols: u32,
    pub rows_per_frame: usize,
    pub text_tokens: usize,
    pub condition_video_tokens: usize,
    pub num_audio_latents_per_channel: usize,
    pub audio_tokens: usize,
    pub target_video_tokens: usize,
    pub total_tokens: usize,
    pub condition_start: usize,
    pub audio_start: usize,
    pub video_start: usize,
    pub protected_prefix: usize,
    pub keyframe_anchors: Vec<KeyframeAnchor>,
}

impl H3SequenceGeometry {
    /// Build exact packed geometry from pixel `(width, height)`, pixel `num_frames` (snapped up
    /// to `17n + 5`), text token count, and optional keyframe anchors.
    pub fn build(
        width: u32,
        height: u32,
        num_frames: u32,
        text_tokens: usize,
        keyframe_anchors: Vec<KeyframeAnchor>,
    ) -> Result<Self> {
        if width == 0
            || height == 0
            || !width.is_multiple_of(H3_CANVAS_MULTIPLE)
            || !height.is_multiple_of(H3_CANVAS_MULTIPLE)
        {
            return Err(MinimaxH3Error::Geometry(format!(
                "width ({width}) and height ({height}) must be positive multiples of {H3_CANVAS_MULTIPLE}"
            )));
        }
        if text_tokens == 0 {
            return Err(MinimaxH3Error::Geometry(
                "text_tokens must be at least 1".into(),
            ));
        }
        let aligned = align_num_frames(num_frames)?;
        let num_latent_frames = video_latent_num_frames(aligned)?;
        let latent_height = height / H3_VAE_SPATIAL_COMPRESSION;
        let latent_width = width / H3_VAE_SPATIAL_COMPRESSION;
        let patch_rows = latent_height / H3_PATCH_SIZE[1];
        let patch_cols = latent_width / H3_PATCH_SIZE[2];
        let rows_per_frame = (patch_rows as usize) * (patch_cols as usize);

        let condition_video_tokens = keyframe_anchors.len() * rows_per_frame;
        let num_audio_latents_per_channel = audio_latent_num_frames(aligned) as usize;
        let audio_tokens = num_audio_latents_per_channel * (H3_AUDIO_CHANNELS as usize);
        let target_video_tokens = (num_latent_frames as usize) * rows_per_frame;

        let condition_start = text_tokens;
        let audio_start = condition_start + condition_video_tokens;
        let video_start = audio_start + audio_tokens;
        let total_tokens = video_start + target_video_tokens;
        let protected_prefix = text_tokens + condition_video_tokens + audio_tokens;

        Ok(Self {
            width,
            height,
            num_frames: aligned,
            num_latent_frames,
            latent_height,
            latent_width,
            patch_rows,
            patch_cols,
            rows_per_frame,
            text_tokens,
            condition_video_tokens,
            num_audio_latents_per_channel,
            audio_tokens,
            target_video_tokens,
            total_tokens,
            condition_start,
            audio_start,
            video_start,
            protected_prefix,
            keyframe_anchors,
        })
    }

    /// Standard 1344×768 geometry for a whole-second duration (`5` s -> 124 frames, `15` s -> 362 frames).
    pub fn for_duration(
        width: u32,
        height: u32,
        duration_s: u32,
        text_tokens: usize,
        keyframe_anchors: Vec<KeyframeAnchor>,
    ) -> Result<Self> {
        let frames = frames_for_duration(duration_s)?;
        Self::build(width, height, frames, text_tokens, keyframe_anchors)
    }

    /// Total video rows in the packed sequence (`condition_video_tokens + target_video_tokens`).
    #[inline]
    pub fn total_video_tokens(&self) -> usize {
        self.condition_video_tokens + self.target_video_tokens
    }

    /// Per-row modality tags (`1 = text`, `0 = video`, `2 = audio`) across `[0..total_tokens)`.
    pub fn token_tags(&self) -> Vec<u8> {
        let mut tags = vec![H3_VIDEO_TAG; self.total_tokens];
        for t in &mut tags[..self.text_tokens] {
            *t = H3_TEXT_TAG;
        }
        for t in &mut tags[self.audio_start..self.video_start] {
            *t = H3_AUDIO_TAG;
        }
        tags
    }
}

/// Derive per-token MiniMax-H3 modality tags (`0 = H3_VIDEO_TAG`, `1 = H3_TEXT_TAG`) from
/// Qwen3-VL encoded token kinds, matching upstream ComfyUI `token_tags_from_embeds_info`
/// (`comfy/text_encoders/minimax.py`) and Diffusers `encoders.py::_build_presentation`.
///
/// Every contiguous `TokenKind::Vision` run and its immediately flanking `<|vision_start|>` /
/// `<|vision_end|>` (`TokenKind::Special`) delimiters receive `H3_VIDEO_TAG` (`0`), while
/// surrounding text tokens (picture/video headers, `<X.X seconds>` timestamp labels, and prompt
/// text) keep `H3_TEXT_TAG` (`1`).
pub fn h3_token_tags_from_token_kinds(kinds: &[strassen::author::TokenKind]) -> Vec<u8> {
    use strassen::author::TokenKind;

    let mut tags = vec![H3_TEXT_TAG; kinds.len()];
    let mut i = 0usize;
    while i < kinds.len() {
        if kinds[i] == TokenKind::Vision {
            let start = i;
            while i < kinds.len() && kinds[i] == TokenKind::Vision {
                i += 1;
            }
            let end = i;
            tags[start..end].fill(H3_VIDEO_TAG);
            if start > 0 && kinds[start - 1] == TokenKind::Special {
                tags[start - 1] = H3_VIDEO_TAG;
            }
            if end < kinds.len() && kinds[end] == TokenKind::Special {
                tags[end] = H3_VIDEO_TAG;
            }
        } else {
            i += 1;
        }
    }
    tags
}

// ============================================================================
// Exact 3D Video + 1D Audio RoPE Position IDs & Cos/Sin Tables + Patchify
// ============================================================================

/// Aspect-normalized spatial rotary coordinate axis (`np.linspace(left, left + ratio, dim / patch, endpoint=False) * 32`).
pub fn spatial_position_grid(latent_dim: u32, patch: u32, sqrt_area: f64) -> Vec<f64> {
    let count = (latent_dim / patch) as usize;
    let ratio = f64::from(latent_dim) / sqrt_area;
    let left = (1.0 - ratio) / 2.0;
    let step = ratio / (count as f64);
    (0..count)
        .map(|i| (left + (i as f64) * step) * H3_ROPE_SPATIAL_SCALE)
        .collect()
}

/// Non-uniform rotary temporal coordinates starting at `origin` with spacing `5/3 * (1, 4, 4, 4, 4)`.
pub fn temporal_position_grid(num_latent_frames: u32, origin: f64) -> Vec<f64> {
    let n = num_latent_frames as usize;
    if n == 0 {
        return Vec::new();
    }
    let mut times = Vec::with_capacity(n);
    let mut acc = 0.0_f64;
    times.push(origin);
    for idx in 0..(n - 1) {
        acc += H3_ROPE_FRAME_RESCALE * H3_ROPE_FRAMES_PER_LATENT[idx % 5];
        times.push(origin + acc);
    }
    times
}

/// Build the exact `[total_tokens, 3]` fp64 `(t, h, w)` rotary coordinate grid matching
/// `MiniMaxH3PrepareLayoutStep.build_packed_sequence` in Diffusers.
pub fn build_h3_position_ids(geom: &H3SequenceGeometry) -> Vec<[f64; 3]> {
    let mut pos = vec![[0.0_f64; 3]; geom.total_tokens];

    // 1. Text rows sit along `t = 0..text_tokens`, `h = 0, w = 0`.
    for (i, p) in pos.iter_mut().take(geom.text_tokens).enumerate() {
        p[0] = i as f64;
    }

    // 2. Spatial `(h, w)` grid for one latent frame.
    let sqrt_area = (f64::from(geom.latent_height) * f64::from(geom.latent_width)).sqrt();
    let h_grid = spatial_position_grid(geom.latent_height, H3_PATCH_SIZE[1], sqrt_area);
    let w_grid = spatial_position_grid(geom.latent_width, H3_PATCH_SIZE[2], sqrt_area);
    let w_left = w_grid[0];
    let w_right = *w_grid.last().unwrap_or(&w_left);

    let mut frame_hw = Vec::with_capacity(geom.rows_per_frame);
    for &hv in &h_grid {
        for &wv in &w_grid {
            frame_hw.push((hv, wv));
        }
    }

    let media_origin = geom.text_tokens as f64;

    // 3. Keyframe conditioning anchors (`"first"` at `media_origin`, `"last"` at end of video span).
    for (anchor_idx, anchor) in geom.keyframe_anchors.iter().enumerate() {
        let anchor_time = match anchor {
            KeyframeAnchor::First => media_origin,
            KeyframeAnchor::At(frame) => media_origin + H3_ROPE_FRAME_RESCALE * f64::from(*frame),
            KeyframeAnchor::Last => {
                let mut total_span = 0.0_f64;
                for i in 0..(geom.num_latent_frames as usize) {
                    total_span += H3_ROPE_FRAME_RESCALE * H3_ROPE_FRAMES_PER_LATENT[i % 5];
                }
                media_origin + total_span - H3_ROPE_FRAME_RESCALE
            }
        };
        let base = geom.condition_start + anchor_idx * geom.rows_per_frame;
        for (r, &(hv, wv)) in frame_hw.iter().enumerate() {
            pos[base + r] = [anchor_time, hv, wv];
        }
    }

    // 4. Stereo audio rows (channel-major): `t = media_origin + 0..num_audio_latents`,
    //    `h = 0.0`, `w = w_left` (ch 0) and `w_right` (ch 1).
    let n_aud = geom.num_audio_latents_per_channel;
    for ch in 0..(H3_AUDIO_CHANNELS as usize) {
        let w_coord = if ch == 0 { w_left } else { w_right };
        let ch_base = geom.audio_start + ch * n_aud;
        for i in 0..n_aud {
            pos[ch_base + i] = [media_origin + (i as f64), 0.0, w_coord];
        }
    }

    // 5. Target video frames: non-uniform `t` grid + `(h, w)` frame grid.
    let video_times = temporal_position_grid(geom.num_latent_frames, media_origin);
    for (f_idx, &tv) in video_times.iter().enumerate() {
        let base = geom.video_start + f_idx * geom.rows_per_frame;
        for (r, &(hv, wv)) in frame_hw.iter().enumerate() {
            pos[base + r] = [tv, hv, wv];
        }
    }

    pos
}

/// Precompute MiniMax-H3 3-axis RoPE `(cos_half, sin_half)` tables in `f32` of shape
/// `[seq_len, 3 * rope_freq_dim]` (`[seq_len, 48]`), matching `MiniMaxH3RotaryPosEmbed`.
///
/// Each row stores `[axis_t (16) | axis_h (16) | axis_w (16)]`. Applying split-half rotation
/// pairs `(c, c + 48)` for `c in 0..48` and leaves trailing channels `96..128` unchanged.
pub fn build_h3_rope_tables(
    position_ids: &[[f64; 3]],
    rope_freq_dim: usize,
    rope_theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half_rotary = 3 * rope_freq_dim;
    let seq_len = position_ids.len();
    let mut cos_table = Vec::with_capacity(seq_len * half_rotary);
    let mut sin_table = Vec::with_capacity(seq_len * half_rotary);

    // Match PyTorch `1.0 / (rope_theta ** (arange(0, 2*d, 2, float32) / (2*d)))`.
    let denom = (2 * rope_freq_dim) as f64;
    let inv_freq: Vec<f32> = (0..rope_freq_dim)
        .map(|j| (1.0_f64 / rope_theta.powf((2 * j) as f64 / denom)) as f32)
        .collect();

    for pos in position_ids {
        for &coord in pos {
            let p = coord as f32;
            for &omega in &inv_freq {
                let angle = p * omega;
                cos_table.push(angle.cos());
                sin_table.push(angle.sin());
            }
        }
    }

    (cos_table, sin_table)
}

/// Exact Diffusers `Timesteps(num_channels=freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0)`
/// evaluated at **unscaled** MiniMax-H3 timestep `t in [0, 1]`, returned in `f32`.
pub fn timestep_sinusoidal_f32(t: f32, freq_dim: usize) -> Vec<f32> {
    strassen::diffusion::sinusoidal_timestep_embedding_f32(
        &[t],
        freq_dim,
        strassen::diffusion::SinusoidalTimestepConfig::unscaled_f32(),
    )
    .expect("minimax-h3 timestep_sinusoidal_f32 requires finite timestep and positive even freq_dim")
}

/// Patchify `[C, F, H, W]` video latents into `[F * (H/2) * (W/2), C * 4]` rows
/// matching `before_denoise.py::patchify_video_latents` for `patch_size = (1, 2, 2)`.
pub fn patchify_video_latents(
    latents: &[f32],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>> {
    let expected = channels * frames * height * width;
    if latents.len() != expected {
        return Err(MinimaxH3Error::Geometry(format!(
            "patchify expected {expected} elements, got {}",
            latents.len()
        )));
    }
    if !height.is_multiple_of(2) || !width.is_multiple_of(2) {
        return Err(MinimaxH3Error::Geometry(format!(
            "latent spatial dims ({height}, {width}) must be even for (1, 2, 2) patchify"
        )));
    }
    let ph = height / 2;
    let pw = width / 2;
    let patch_dim = channels * 4;
    let mut out = vec![0.0_f32; frames * ph * pw * patch_dim];
    for f in 0..frames {
        for r in 0..ph {
            for c in 0..pw {
                let row_idx = (f * ph + r) * pw + c;
                let dst_base = row_idx * patch_dim;
                for ch in 0..channels {
                    let ch_base = ((ch * frames + f) * height) * width;
                    let d = dst_base + ch * 4;
                    out[d] = latents[ch_base + (2 * r) * width + (2 * c)];
                    out[d + 1] = latents[ch_base + (2 * r) * width + (2 * c + 1)];
                    out[d + 2] = latents[ch_base + (2 * r + 1) * width + (2 * c)];
                    out[d + 3] = latents[ch_base + (2 * r + 1) * width + (2 * c + 1)];
                }
            }
        }
    }
    Ok(out)
}

/// Inverse of [`patchify_video_latents`]: unpack `[F * (H/2) * (W/2), C * 4]` back to `[C, F, H, W]`.
pub fn unpatchify_video_latents(
    packed: &[f32],
    channels: usize,
    frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>> {
    if !height.is_multiple_of(2) || !width.is_multiple_of(2) {
        return Err(MinimaxH3Error::Geometry(format!(
            "latent spatial dims ({height}, {width}) must be even for (1, 2, 2) unpatchify"
        )));
    }
    let ph = height / 2;
    let pw = width / 2;
    let patch_dim = channels * 4;
    let expected = frames * ph * pw * patch_dim;
    if packed.len() != expected {
        return Err(MinimaxH3Error::Geometry(format!(
            "unpatchify expected {expected} elements, got {}",
            packed.len()
        )));
    }
    let mut out = vec![0.0_f32; channels * frames * height * width];
    for f in 0..frames {
        for r in 0..ph {
            for c in 0..pw {
                let row_idx = (f * ph + r) * pw + c;
                let src_base = row_idx * patch_dim;
                for ch in 0..channels {
                    let ch_base = ((ch * frames + f) * height) * width;
                    let s = src_base + ch * 4;
                    out[ch_base + (2 * r) * width + (2 * c)] = packed[s];
                    out[ch_base + (2 * r) * width + (2 * c + 1)] = packed[s + 1];
                    out[ch_base + (2 * r + 1) * width + (2 * c)] = packed[s + 2];
                    out[ch_base + (2 * r + 1) * width + (2 * c + 1)] = packed[s + 3];
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Exact MiniMax-H3 Scheduler (PDD-8 Turbo & Full Rectified-Flow Data-Ward Euler)
// ============================================================================

/// Exact single-modality `MiniMaxH3Scheduler` matching `diffusers/schedulers/scheduling_minimax_h3.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinimaxH3Scheduler {
    pub shift: f32,
    /// Strictly decreasing float32 sigmas ending at `0.0` (length = `evaluations + 1`).
    pub sigmas: Vec<f32>,
    /// Strictly increasing float32 timesteps `t = 1 - sigma` for each model evaluation (`t = 1` clean).
    pub timesteps: Vec<f32>,
}

impl MinimaxH3Scheduler {
    /// Build a schedule from `grid_points` (`linspace(1, 0, grid_points)` pushed through the
    /// exponential shift `s * sigma / (1 + (s - 1) * sigma)` in float32, collapsing consecutive
    /// float32 duplicates). Drives `sigmas.len() - 1` transformer evaluations.
    pub fn from_grid_points(shift: f32, grid_points: usize) -> Result<Self> {
        if !shift.is_finite() || shift <= 0.0 {
            return Err(MinimaxH3Error::Schedule(format!(
                "shift must be finite and positive, got {shift}"
            )));
        }
        if grid_points < 2 {
            return Err(MinimaxH3Error::Schedule(format!(
                "grid_points must be >= 2, got {grid_points}"
            )));
        }
        let denom = (grid_points - 1) as f32;
        let mut sigmas = Vec::with_capacity(grid_points);
        for i in 0..grid_points {
            let base = if i + 1 == grid_points {
                0.0_f32
            } else {
                1.0_f32 - (i as f32) / denom
            };
            let shifted = (shift * base) / (1.0_f32 + (shift - 1.0_f32) * base);
            if sigmas.last().copied() != Some(shifted) {
                sigmas.push(shifted);
            }
        }
        let timesteps = sigmas[..sigmas.len() - 1]
            .iter()
            .map(|&s| 1.0_f32 - s)
            .collect();
        Ok(Self {
            shift,
            sigmas,
            timesteps,
        })
    }

    /// Build a schedule targeting `evaluations` transformer calls (`grid_points = evaluations + 1`).
    pub fn for_evaluations(shift: f32, evaluations: usize) -> Result<Self> {
        Self::from_grid_points(shift, evaluations.saturating_add(1))
    }

    /// Exact PDD-8 Turbo schedule (8 evaluations, 9 sigmas on the 32-interval PDD grid).
    pub fn pdd8_turbo(shift: f32) -> Result<Self> {
        Self::for_evaluations(shift, H3_TURBO_EVALUATIONS)
    }

    /// Construct a schedule from explicit `sigmas` (`len = evaluations + 1`) and `timesteps`
    /// (`len = evaluations`), used by Regenerate-2K shifted refine grids.
    pub fn from_explicit(shift: f32, sigmas: Vec<f32>, timesteps: Vec<f32>) -> Result<Self> {
        if !shift.is_finite() || shift <= 0.0 {
            return Err(MinimaxH3Error::Schedule(format!(
                "shift must be finite and positive, got {shift}"
            )));
        }
        if timesteps.is_empty() || sigmas.len() != timesteps.len() + 1 {
            return Err(MinimaxH3Error::Schedule(format!(
                "explicit schedule requires sigmas.len() == timesteps.len() + 1 >= 2, got sigmas={} timesteps={}",
                sigmas.len(),
                timesteps.len()
            )));
        }
        Ok(Self {
            shift,
            sigmas,
            timesteps,
        })
    }

    /// Number of transformer forward evaluations (`sigmas.len() - 1`).
    #[inline]
    pub fn num_evaluations(&self) -> usize {
        self.timesteps.len()
    }

    /// Rectified-flow forward noising (`x_t = t * x_0 + (1 - t) * noise`), used for keyframe
    /// `noise_aug = 0.999` conditioning.
    pub fn scale_noise(clean: &[f32], noise: &[f32], timestep: f32) -> Result<Vec<f32>> {
        if clean.len() != noise.len() {
            return Err(MinimaxH3Error::Schedule(format!(
                "clean len ({}) != noise len ({})",
                clean.len(),
                noise.len()
            )));
        }
        let one_minus_t = 1.0_f32 - timestep;
        Ok(clean
            .iter()
            .zip(noise.iter())
            .map(|(&x0, &eps)| timestep * x0 + one_minus_t * eps)
            .collect())
    }
}

/// Paired video (`shift = 12.0`) and audio (`shift = 3.0`) MiniMax-H3 schedules.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct H3DualSchedule {
    pub turbo: bool,
    pub video: MinimaxH3Scheduler,
    pub audio: MinimaxH3Scheduler,
    pub sol_dense_steps: usize,
}

impl H3DualSchedule {
    /// Official PDD-8 Turbo schedule (8 evaluations, 4 dense + 4 sparse).
    pub fn pdd8_turbo() -> Result<Self> {
        Ok(Self {
            turbo: true,
            video: MinimaxH3Scheduler::pdd8_turbo(H3_VIDEO_FLOW_SHIFT)?,
            audio: MinimaxH3Scheduler::pdd8_turbo(H3_AUDIO_FLOW_SHIFT)?,
            sol_dense_steps: H3_SOL_DENSE_STEPS_TURBO,
        })
    }

    /// Official full flow-matching schedule for `evaluations` steps (e.g. 30 or 50; 10 dense prefix).
    pub fn full(evaluations: usize) -> Result<Self> {
        Ok(Self {
            turbo: false,
            video: MinimaxH3Scheduler::for_evaluations(H3_VIDEO_FLOW_SHIFT, evaluations)?,
            audio: MinimaxH3Scheduler::for_evaluations(H3_AUDIO_FLOW_SHIFT, evaluations)?,
            sol_dense_steps: H3_SOL_DENSE_STEPS_FULL,
        })
    }

    /// Build either PDD-8 Turbo (when `turbo == true` and `steps == 8`) or custom `steps` evaluation
    /// dual schedule with official shifts `(12.0, 3.0)`.
    pub fn build(steps: usize, turbo: bool) -> Result<Self> {
        if turbo && steps == H3_TURBO_EVALUATIONS {
            Self::pdd8_turbo()
        } else {
            let mut s = Self::full(steps)?;
            s.turbo = turbo;
            if turbo {
                s.sol_dense_steps = H3_SOL_DENSE_STEPS_TURBO.min(steps);
            }
            Ok(s)
        }
    }

    /// Build the exact Open-H3-Regenerate-2K refine schedule from an [`Upscale2kPlan`]:
    /// video walks `plan.sigmas` / `plan.video_timesteps`, while clean silent audio is held fixed
    /// at `t = 1.0` (`sigma = 0.0`, `dt = 0.0`).
    pub fn upscale_2k(plan: &crate::upscale::Upscale2kPlan) -> Result<Self> {
        let steps = plan.num_steps();
        let video = MinimaxH3Scheduler::from_explicit(
            plan.shift as f32,
            plan.sigmas.clone(),
            plan.video_timesteps.clone(),
        )?;
        let audio = MinimaxH3Scheduler::from_explicit(
            H3_AUDIO_FLOW_SHIFT,
            vec![0.0_f32; steps + 1],
            plan.audio_timesteps.clone(),
        )?;
        Ok(Self {
            turbo: false,
            video,
            audio,
            sol_dense_steps: plan.dense_steps,
        })
    }

    /// Build a single-step H3-2K upscale refine schedule for step `step_idx` (used when refining
    /// multi-window clips with temporal velocity blending between steps).
    pub fn upscale_2k_step(
        plan: &crate::upscale::Upscale2kPlan,
        step_idx: usize,
    ) -> Result<Self> {
        let steps = plan.num_steps();
        if step_idx >= steps {
            return Err(MinimaxH3Error::Schedule(format!(
                "upscale_2k_step index {step_idx} out of bounds for {steps} steps"
            )));
        }
        let video = MinimaxH3Scheduler::from_explicit(
            plan.shift as f32,
            vec![plan.sigmas[step_idx], plan.sigmas[step_idx + 1]],
            vec![plan.video_timesteps[step_idx]],
        )?;
        let audio = MinimaxH3Scheduler::from_explicit(
            H3_AUDIO_FLOW_SHIFT,
            vec![0.0_f32, 0.0_f32],
            vec![plan.audio_timesteps[step_idx]],
        )?;
        Ok(Self {
            turbo: false,
            video,
            audio,
            sol_dense_steps: usize::from(step_idx < plan.dense_steps),
        })
    }

    #[inline]
    pub fn num_evaluations(&self) -> usize {
        self.video
            .num_evaluations()
            .min(self.audio.num_evaluations())
    }
}

// ============================================================================
// Quantization Lane Policy & Sparse Kitchen Attention Rules
// ============================================================================

/// Returns `true` if `key` is one of the 313 reviewed quantizable DiT linear weights in
/// `packages/minimax-h3/minimax_h3/preparation/assets/h3-dit-quantization-plan.json`.
pub fn is_h3_quantizable_linear(key: &str) -> bool {
    if key == "context_embedder.weight" {
        return true;
    }
    let is_block =
        key.starts_with("token_refiner.refiner_blocks.") || key.starts_with("transformer_blocks.");
    if !is_block {
        return false;
    }
    key.ends_with(".attn.to_q.weight")
        || key.ends_with(".attn.to_k.weight")
        || key.ends_with(".attn.to_v.weight")
        || key.ends_with(".attn.to_out.0.weight")
        || key.ends_with(".ff.net.0.proj.weight")
        || key.ends_with(".ff.net.2.weight")
}

/// Returns `true` if transformer block `block_index` must execute exact 16-bit attention under
/// `policy`.
///
/// Owner decision (2026-12-21): Align H3 **video** exact-layer selection with upstream NVIDIA Sol
/// (`packages/minimax-h3/minimax_h3/official.py:165-170`, mirrored in
/// `strassen::adapter::AttentionTable`):
/// - For H3 video Sol policies (`policy.backend.is_sparse() || !policy.dense_layers.is_empty()`):
///   - `dense_layers = [0, 1]` run **dense Kitchen INT8 (`Int8Mma`)** on all steps (never sparse,
///     NOT forced BF16 cuDNN; `0.015` rel L2 on RTX 5090), escalating Block 1 to exact 16-bit ONLY
///     when the active dense attention backend quantizes coarser than INT8 (e.g. FP8) or when
///     `policy.outlier_layers` explicitly lists `block_index`.
///   - Blocks `2..49` (including `45, 48, 49`) run dense Kitchen INT8 on dense warmup steps and
///     Sol sparse INT8 on sparse steps without forced BF16 cuDNN overrides unless explicitly listed
///     in `policy.outlier_layers`.
/// - For `ImageDit` workloads (`minimax-h3-image` / `p-h3-image`, where `!policy.backend.is_sparse()`
///   and `policy.dense_layers.is_empty()`): keep `norm_k` outlier-key blocks (`has_outlier_keys`)
///   and Blocks `0..=1` exact 16-bit whenever the active dense attention backend is quantized.
#[inline]
pub fn h3_block_is_exact_layer(
    block_index: usize,
    has_outlier_keys: bool,
    policy: &strassen::adapter::AttentionPolicy,
) -> bool {
    if policy.outlier_layers.contains(&block_index) {
        return true;
    }
    if policy.backend.is_sparse() || !policy.dense_layers.is_empty() {
        let active_dense = if policy.backend.is_sparse() {
            policy.dense_step_backend
        } else {
            policy.backend
        };
        return block_index == 1 && active_dense.is_coarser_than_int8();
    }
    has_outlier_keys || (block_index <= 1 && policy.backend.is_quantized())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use strassen::adapter::{AttentionPolicy, InferenceProfile};
    use crate::plugin_video_req::h3_turbo_sparse_schedule;
    use strassen::author::MemoryWeightResolver;
    use strassen::exec::kernels::ExecTarget;
    use strassen::exec::schedule_opt::act_quant_layout;
    use strassen::exec::planner::{HardwareBudget, PlanSearchPolicy, compile_plan_ladder_prepared, compile_plan_ladder_prepared_with_policy};
    use strassen::exec::{AttentionMask, Sparsity, WeightEncoding, bind_cuda_plan};
    use strassen::prelude::*;
    use strassen::SmArch;

    use crate::pdd::Pdd8Schedule;
    use crate::prompt_format::{
        encoder_prompt, fl2va_text, normalize_prompt_headers, starts_with_section_header,
    };

    use super::*;

    #[test]
    fn minimax_h3_keys_and_shapes_match_tensorfs_family_100_percent() {
        let family_json: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tensorfs-tools/families/minimax-h3.json"
        ))
        .expect("valid minimax-h3.json");
        let keys_arr = family_json["components"]["transformer"]["keys"]
            .as_array()
            .expect("transformer keys array");
        let canonical: BTreeMap<String, Vec<u64>> = keys_arr
            .iter()
            .map(|e| {
                let p = e.as_array().unwrap();
                let shape = p[1].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
                (p[0].as_str().unwrap().to_owned(), shape)
            })
            .collect();

        let manifest = crate::runner::derive_h3_video_dit_manifest(&MinimaxH3Config::fl2va())
            .expect("derive MiniMax-H3 manifest");
        assert_eq!(manifest.weights.len(), H3_CANONICAL_TENSOR_COUNT);
        let rust_map: BTreeMap<String, Vec<u64>> = manifest
            .weights
            .iter()
            .map(|t| (t.key.clone(), t.shape.to_u64_vec()))
            .collect();
        assert_eq!(rust_map, canonical);
        assert_eq!(
            manifest.weights.iter().filter(|t| t.quantizable).count(),
            H3_QUANTIZABLE_LINEAR_COUNT
        );
    }

    #[test]
    fn h3_3d_rope_dual_modality_geometry_and_sol_sparsity_invariants() {
        let geom = H3SequenceGeometry::build(H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT, 362, 128, Vec::new()).unwrap();
        assert_eq!(geom.num_latent_frames, 107);
        assert_eq!(geom.num_audio_latents_per_channel, 603);
        assert_eq!(geom.audio_tokens, 1206);
        assert_eq!(geom.target_video_tokens, 107 * 24 * 42);
        assert_eq!(geom.total_tokens, 128 + 1206 + 107_856);

        let pos = build_h3_position_ids(&geom);
        assert_eq!(pos.len(), geom.total_tokens);
        let (cos, sin) = build_h3_rope_tables(&pos[..16], H3_ROPE_FREQ_DIM, H3_ROPE_THETA);
        assert_eq!(cos.len(), 16 * H3_ROPE_HALF_ROTARY_DIM);
        assert_eq!(sin.len(), 16 * H3_ROPE_HALF_ROTARY_DIM);
        assert!((cos[0] - 1.0).abs() < 1e-6 && sin[0].abs() < 1e-6);

        let sol = AttentionPolicy::from_sparse_schedule(
            h3_turbo_sparse_schedule(InferenceProfile::Fast),
            InferenceProfile::Fast,
            SmArch::Sm120,
        );
        assert!(!h3_block_is_exact_layer(0, false, &sol));
        assert!(!h3_block_is_exact_layer(1, false, &sol));
        assert!(!h3_block_is_exact_layer(45, true, &sol));
        assert_eq!(AttentionMask::sol_block_sparse(geom.protected_prefix, 1.0).required_sparsity(), Sparsity::BlockSparse);
    }

    #[test]
    fn h3_dit_block_sol_int8_attention_and_modulate_linear_bind_on_sm120() {
        let mut cfg = MinimaxH3Config::fl2va();
        cfg.num_layers = 3;
        cfg.hidden_size = 256;
        cfg.num_attention_heads = 2;
        cfg.attention_head_dim = 128;
        cfg.ffn_dim = 512;

        let mut r = MemoryWeightResolver::new();
        for i in 0..cfg.num_layers {
            let p = format!("transformer_blocks.{i}");
            r.insert_bf16("model", format!("{p}.norm1.weight"), vec![256]).unwrap();
            r.insert_bf16("model", format!("{p}.norm2.weight"), vec![256]).unwrap();
            r.insert_bf16("model", format!("{p}.attn.norm_q.weight"), vec![128]).unwrap();
            r.insert_bf16("model", format!("{p}.attn.norm_k.weight"), vec![128]).unwrap();
            for k in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"] {
                r.insert_shaped("model", format!("{p}.{k}.weight"), vec![256, 256], WeightEncoding::Int8).unwrap();
            }
            r.insert_shaped("model", format!("{p}.ff.net.0.proj.weight"), vec![1024, 256], WeightEncoding::Int8).unwrap();
            r.insert_shaped("model", format!("{p}.ff.net.2.weight"), vec![256, 512], WeightEncoding::Int8).unwrap();
        }
        let spec = crate::runner::H3DitBlockSpec {
            segments: vec![
                crate::runner::H3PackedSegment { start: 0, len: 64, t_slot: 0, tag: H3_TEXT_TAG },
                crate::runner::H3PackedSegment { start: 64, len: 192, t_slot: 0, tag: H3_VIDEO_TAG },
            ],
            step_idx: 4,
            total_steps: 8,
            global_seq_len: 16_384,
            protected_prefix: 64,
            attn_policy: AttentionPolicy::from_sparse_schedule(
                h3_turbo_sparse_schedule(InferenceProfile::Fast),
                InferenceProfile::Fast,
                SmArch::Sm120,
            ),
            outlier_key_blocks: vec![false; 3],
            sequence_parallel: true,
            ff_stripes: 1,
            fold_norm_weights: false,
        };
        let g = Ops::record(
            &[
                ("x", TensorDesc::contiguous(vec![256, 256], DType::Bf16)),
                ("adaln", TensorDesc::contiguous(vec![3, 2, 6, 256], DType::Bf16)),
                ("cos", TensorDesc::contiguous(vec![256, 48], DType::F32)),
                ("sin", TensorDesc::contiguous(vec![256, 48], DType::F32)),
            ],
            &r,
            |ops, xs| crate::runner::forward_h3_dit_blocks(ops, &cfg, &spec, xs[0], xs[1], xs[2], xs[3]),
        )
        .unwrap();
        let budget = HardwareBudget { usable_vram_bytes: 1 << 30, vram_cap_bytes: None, steps: 8 };
        let ladder = compile_plan_ladder_prepared(&g, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20)).unwrap();
        let plan = ladder.primary().unwrap();
        bind_cuda_plan(&g, plan).expect("H3 DiT block (Sol INT8 + partial RoPE + SwiGluLinear + INT8 GEMM) binds on Sm120");
        assert!(plan.arena.kernel_choices.iter().any(|k| k.kernel_id == "block_sparse_attention_int8_mma"));
        assert!(plan.arena.kernel_choices.iter().any(|k| k.kernel_id == "gemm_int8_mma"));
    }

    /// What a kernel asks for beside its operands: comfy-kitchen's attention in 8 bits a copy of Q, K and V and with Sol
    /// tables for each head, a projection in 8 bits its input in 8 bits, and any other little.
    fn room_of_its_own(graph: &strassen::exec::graph::OpGraph, node: &strassen::exec::graph::OpNode) -> u64 {
        use strassen::exec::graph::OpKind;
        let input = graph.value_desc(node.inputs[0]).unwrap();
        match &node.op {
            OpKind::Attention(params) => {
                let rows = input.shape[1];
                let scales = 3 * rows / 2;
                let for_sol = if matches!(params.mask, AttentionMask::Dense) { 0 } else { 43 * rows + rows * rows / 4096 * 17 / 8 };
                ((3 * rows * params.head_dim + scales + for_sol) * params.heads) as u64
            }
            OpKind::Linear { .. } => act_quant_layout(WeightEncoding::Int8, input.shape[0], input.shape[1]).unwrap().1,
            OpKind::SwiGluLinear { .. } => act_quant_layout(WeightEncoding::Int8, input.shape[0], input.shape[1] / 2).unwrap().1,
            _ => 1 << 20,
        }
    }

    /// A whole step of so many frames, dense and with Sol, first and last layer included, with its feed-forward in so many
    /// `parts`; its tokens, and the kernel of its attention. From 36 tokens of text, or by a clip of `clip` frames too: then the
    /// text encoder sees two of its frames for each second, and each pair is a stretch of words and one of picture. The clip's
    /// own rows lie behind the sound's.
    fn steps(frames: u32, clip: u32, parts: usize) -> [(strassen::exec::graph::OpGraph, usize, &'static str); 2] {
        steps_in(WeightEncoding::Int8, frames, clip, parts)
    }

    fn steps_in(encoding: WeightEncoding, frames: u32, clip: u32, parts: usize) -> [(strassen::exec::graph::OpGraph, usize, &'static str); 2] {
        let mut cfg = MinimaxH3Config::fl2va();
        // Every block needs the same, and checking each plan of all 50 takes an unoptimized build minutes.
        let blocks = std::mem::replace(&mut cfg.num_layers, 4);
        let geom = |frames| H3SequenceGeometry::build(H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT, frames, 36, Vec::new()).unwrap();
        let (audio, video) = (geom(frames).audio_tokens, geom(frames).target_video_tokens);
        let (clip, pairs) = if clip == 0 { (0, 0) } else { (geom(clip).target_video_tokens, clip.div_ceil(12).div_ceil(2) as usize) };
        let mut stretches = vec![(36, H3_TEXT_TAG)];
        stretches.extend((0..pairs).flat_map(|_| [(9, H3_TEXT_TAG), (1_010, H3_VIDEO_TAG)]));
        let text: usize = stretches.iter().map(|(len, _)| len).sum();
        stretches.extend([(audio, H3_AUDIO_TAG), (clip, H3_VIDEO_TAG), (video, H3_VIDEO_TAG)]);
        let mut rows = 0;
        let mut segments = Vec::new();
        for (len, tag) in stretches.into_iter().filter(|(len, _)| *len > 0) {
            segments.push(crate::runner::H3PackedSegment { start: rows, len, t_slot: 0, tag });
            rows += len;
        }
        let (h, ff, inner) = (cfg.hidden_size as usize, cfg.ffn_dim as usize, cfg.attn_inner_dim() as usize);
        let (hd, half) = (cfg.attention_head_dim as usize, H3_ROPE_HALF_ROTARY_DIM);
        let (video_width, audio_width) = (cfg.video_patch_dim() as usize, cfg.audio_in_channels as usize);
        let mut r = MemoryWeightResolver::new();
        let mut weight = |key: String, shape: Vec<usize>, encoding| _ = r.insert_shaped("model", format!("{key}.weight"), shape, encoding).unwrap();
        weight("proj_in".into(), vec![h, video_width], WeightEncoding::F32);
        weight("audio_proj_in".into(), vec![h, audio_width], WeightEncoding::F32);
        weight("norm_out.norm".into(), vec![h], WeightEncoding::Bf16);
        for i in 0..cfg.num_layers {
            let p = format!("transformer_blocks.{i}");
            weight(format!("{p}.attn.norm_q"), vec![hd], WeightEncoding::Bf16);
            weight(format!("{p}.attn.norm_k"), vec![hd], WeightEncoding::Bf16);
            for (key, shape) in [
                ("attn.to_q", [inner, h]),
                ("attn.to_k", [inner, h]),
                ("attn.to_v", [inner, h]),
                ("attn.to_out.0", [h, inner]),
                ("ff.net.0.proj", [2 * ff, h]),
                ("ff.net.2", [h, ff]),
            ] {
                weight(format!("{p}.{key}"), shape.to_vec(), encoding);
            }
        }
        for key in ["proj_in", "audio_proj_in"] {
            r.insert_shaped("model", format!("{key}.bias"), vec![h], WeightEncoding::F32).unwrap();
        }
        let card = if encoding == WeightEncoding::NvFp4 { SmArch::Sm120 } else { SmArch::Sm89 };
        let policy = AttentionPolicy::from_sparse_schedule(h3_turbo_sparse_schedule(InferenceProfile::Fast), InferenceProfile::Fast, card);
        [(0, "attention_int8_mma"), (6, "block_sparse_attention_int8_mma")].map(|(step_idx, kernel)| {
            let spec = crate::runner::H3Ref2VaStepSpec {
                blocks: crate::runner::H3DitBlockSpec {
                    segments: segments.clone(),
                    step_idx,
                    total_steps: 8,
                    global_seq_len: rows,
                    protected_prefix: text + audio,
                    attn_policy: policy.clone(),
                    outlier_key_blocks: vec![false; cfg.num_layers],
                    sequence_parallel: false,
                    ff_stripes: parts,
                    fold_norm_weights: true,
                },
                pack_runs: vec![
                    crate::runner::H3PackRun::Static { offset: 0, len: text },
                    crate::runner::H3PackRun::TargetAudio { offset: 0, len: audio },
                    crate::runner::H3PackRun::Static { offset: text, len: clip },
                    crate::runner::H3PackRun::TargetVideo { offset: 0, len: video },
                ]
                .into_iter()
                .filter(|run| !matches!(run, crate::runner::H3PackRun::Static { len: 0, .. }))
                .collect(),
                target_video_len: video,
                target_audio_len: audio,
                update_video: true,
                update_audio: true,
                video_proj_name: None,
            };
            let of = |shape: &[usize], dtype| TensorDesc::contiguous(shape.to_vec(), dtype);
            let inputs = [
                ("video", of(&[video, video_width], DType::F32)),
                ("audio", of(&[audio, audio_width], DType::F32)),
                ("given", of(&[text + clip, h], DType::Bf16)),
                ("adaln", of(&[blocks, spec.blocks.segments.len(), 6, h], DType::Bf16)),
                ("norm_out", of(&[2, 2, h], DType::Bf16)),
                ("cos", of(&[rows, half], DType::F32)),
                ("sin", of(&[rows, half], DType::F32)),
                ("video_head", of(&[video_width, h], DType::F32)),
                ("video_bias", of(&[video_width], DType::F32)),
                ("audio_head", of(&[audio_width, h], DType::F32)),
                ("audio_bias", of(&[audio_width], DType::F32)),
                ("dt", of(&[1], DType::F32)),
            ];
            let g = Ops::record_multi(&inputs, &r, |ops, xs| {
                let (video, audio) = crate::runner::forward_h3_ref2va_dit_velocities(
                    ops, &cfg, &spec, xs[0], Some(xs[1]), Some(xs[2]), None, xs[3], xs[4], xs[5], xs[6], Some((xs[7], xs[8])), Some((xs[9], xs[10])),
                )?;
                Ok(vec![ops.add(xs[0], ops.scale_by(video.unwrap(), xs[11])?)?, ops.add(xs[1], ops.scale_by(audio.unwrap(), xs[11])?)?])
            });
            (g.unwrap(), rows, kernel)
        })
    }

    /// The least a plan of `graph` needs. Every plan there is within `usable` is checked as it is before it runs, those whose
    /// weights come and go too.
    fn least(graph: &strassen::exec::graph::OpGraph, kernel: &str, tight: bool, usable: u64) -> u64 {
        ladder(graph, kernel, tight, false, usable).least_bytes().unwrap()
    }

    fn ladder(graph: &strassen::exec::graph::OpGraph, kernel: &str, tight: bool, over_operands: bool, usable: u64) -> strassen::exec::planner::PlanLadder {
        let budget = HardwareBudget { usable_vram_bytes: usable, vram_cap_bytes: None, steps: 8 };
        let policy = PlanSearchPolicy { tight, over_operands, ..PlanSearchPolicy::default() };
        // Only an RTX 50 multiplies in 4 bits.
        let is_in = |format| graph.nodes.iter().any(|node| matches!(&node.op, strassen::exec::graph::OpKind::Linear { weight, .. } if weight.encoding == format));
        let target = if is_in(WeightEncoding::NvFp4) { ExecTarget::Sm120 } else { ExecTarget::Sm89 };
        let ladder = compile_plan_ladder_prepared_with_policy(graph, target, &budget, policy, |node, _| Ok(room_of_its_own(graph, node))).unwrap();
        for plan in ladder.plans().unwrap() {
            assert!(!tight || is_in(WeightEncoding::Fp8) || plan.quant_act_scratch_bytes > 0);
            strassen::exec::check::verify_schedule(graph, plan).unwrap();
            bind_cuda_plan(graph, plan).unwrap();
            assert!(plan.arena.kernel_choices.iter().any(|choice| choice.kernel_id == kernel));
        }
        ladder
    }

    fn least_in_groups(graph: &strassen::exec::graph::OpGraph, kernel: &str, groups: usize) -> u64 {
        let cut = strassen::exec::heads::in_groups(graph, groups).expect("H3's attention can be taken apart");
        let needs = least(&cut, kernel, true, 60 << 30);
        assert_eq!(least(&cut, kernel, true, needs), needs);
        needs
    }

    /// What a whole step of 15 s from text needs, with its attention in groups of heads. 8 GiB leave some 7,470 MiB on an
    /// RTX 4090, 6 GiB leave 5,420 and 5 GiB 4,400 (cr-619, cr-664).
    #[test]
    fn a_step_of_15_s_fits_in_6_gib_by_groups_of_heads() {
        // What the session asked for on an RTX 4090 in this very step, whole and in 2, 4 and 8 groups, by its log.
        let on_a_card = [[10_358, 6_578, 5_082, 4_172], [10_940, 6_868, 5_082, 4_172]];
        let calculated = steps(362, 0, 8).map(|(step, _, kernel)| {
            [least(&step, kernel, false, 60 << 30), least_in_groups(&step, kernel, 2), least_in_groups(&step, kernel, 4), least_in_groups(&step, kernel, 8)].map(|bytes| bytes >> 20)
        });
        eprintln!("15 s: {calculated:?} MiB whole and in 2, 4 and 8 groups, on a card {on_a_card:?}");
        assert!(calculated.iter().flatten().zip(on_a_card.iter().flatten()).all(|(calculated, card): (&u64, &u64)| calculated.abs_diff(*card) <= 4));
    }

    /// W4A8 is INT8 with each weight unpacked first: the same steps are merged, and a step needs no more than room for its largest
    /// layer on top. `least` checks every plan, whole and by groups of heads.
    #[test]
    fn a_step_in_w4a8_is_int8s_and_one_unpacked_layer() {
        let largest = MinimaxH3Config::fl2va();
        let largest = WeightEncoding::Int8.device_bytes(&[2 * largest.ffn_dim as usize, largest.hidden_size as usize]).unwrap();
        for ((four, _, kernel), (eight, ..)) in steps_in(WeightEncoding::W4a8, 124, 0, 8).into_iter().zip(steps(124, 0, 8)) {
            let merged = |graph: &strassen::exec::graph::OpGraph| {
                let budget = HardwareBudget { usable_vram_bytes: 60 << 30, vram_cap_bytes: None, steps: 8 };
                let ladder = compile_plan_ladder_prepared_with_policy(graph, ExecTarget::Sm89, &budget, PlanSearchPolicy::default(), |node, _| Ok(room_of_its_own(graph, node))).unwrap();
                let plans = &ladder.primary().unwrap().segment_opts;
                plans.iter().map(|seg| (seg.plan.fused_mod_quant.clone(), seg.plan.split_linear_in.clone(), seg.plan.swiglu_linear_out.len(), seg.plan.skip_ops.clone())).collect::<Vec<_>>()
            };
            let in_eight = merged(&eight);
            assert!(in_eight.iter().any(|(norms, ..)| !norms.is_empty()));
            assert_eq!(merged(&four), in_eight);
            for tight in [false, true] {
                let (four, eight) = (least(&four, kernel, tight, 60 << 30), least(&eight, kernel, tight, 60 << 30));
                eprintln!("{kernel}, tight {tight}: {} MiB in W4A8, {} in INT8", four >> 20, eight >> 20);
                assert!(four <= eight + largest, "{four} against {eight}");
            }
            least_in_groups(&four, kernel, 8);
        }
    }

    /// On a card that has 160 MiB less than it says, where the count leaves the step nothing to spare (cr-741): whole, in 2 or in
    /// 4 groups of heads. It gets through in finer ones, with Sol and without.
    #[test]
    fn a_step_gets_through_on_a_card_with_less_than_it_says() {
        use strassen::exec::finer::gets_through;
        for (frames, clip) in [(124, 0), (362, 0), (124, 124)] {
            for (step, _, kernel) in steps(frames, clip, 8) {
                for said in [least(&step, kernel, false, 60 << 30), least_in_groups(&step, kernel, 2), least_in_groups(&step, kernel, 4)] {
                    let there = said - (160 << 20);
                    let needs = gets_through(&step, said, there, false, room_of_its_own);
                    eprintln!("{frames} frames by {clip}, {kernel}: {} MiB said, 160 less there: {:?}", said >> 20, needs.map(|needs| needs >> 20));
                    assert!(needs.is_some_and(|needs| needs <= there));
                }
            }
        }
    }

    #[test]
    fn plans_at_cards() {
        for (frames, clip) in [(362, 0), (362, 124), (124, 124)] {
            for (step, _, kernel) in steps(frames, clip, 8) {
                let target = strassen::exec::ExecTarget::Sm89;
                strassen::exec::finer::at_cards(&format!("H3 {frames} frames from {clip}, {kernel}"), &step, target, room_of_its_own);
            }
        }
    }

    /// The least that a step needs with its sums by rows and its attention's results in RAM: the last thing the session tries
    /// (`plans_with_values_in_ram`).
    fn least_with_values_in_ram(step: &strassen::exec::graph::OpGraph, kernel: &str) -> u64 {
        use strassen::exec::{heads::{in_groups, sums_by_rows}, waiting::{in_ram, next_kind, of_kinds}};
        let on_the_card = sums_by_rows(&in_groups(step, 8).unwrap()).unwrap();
        let plans = ladder(&on_the_card, kernel, true, true, 60 << 30);
        let results = next_kind(&on_the_card, &plans.primary().unwrap().arena).into_iter().collect();
        let waits = in_ram(&on_the_card, &of_kinds(&on_the_card, &results)).map(|graph| ladder(&graph, kernel, true, true, 60 << 30).least_bytes().unwrap());
        waits.unwrap_or(u64::MAX).min(plans.least_bytes().unwrap())
    }

    /// What an operation is merged with in `plan`: each merged step by the names of what is in it, in the order they run.
    fn merged_steps(graph: &strassen::exec::graph::OpGraph, plan: &strassen::exec::planner::CompiledPlan) -> Vec<String> {
        use strassen::exec::planner::ScheduleOp;
        let name = |op: usize| match &plan.schedule[op] {
            ScheduleOp::ComputeNode { node_id, .. } => format!("{} {}", graph.nodes[node_id.index()].op.tag(), graph.nodes[node_id.index()].name),
            other => format!("{other:?}"),
        };
        let value = |value: strassen::exec::graph::ValId| (graph.values[value.index()].name.clone(), graph.values[value.index()].desc.shape.clone());
        let mut steps = Vec::new();
        for plan in plan.segment_opts.iter().map(|segment| &segment.plan) {
            // A slice is skipped where it's read in its place, which merges nothing. What waits in RAM comes back as rows of its own.
            steps.extend(plan.skip_ops.iter().map(|&op| format!("skipped {}", name(op))).filter(|step| !step.starts_with("skipped slice ")));
            steps.extend(plan.fused_mod_quant.iter().map(|(&op, &norm)| format!("{} with {:?}", name(op), value(norm))));
            steps.extend(plan.fused_act_prologues.keys().map(|&op| format!("{} with what is before it", name(op))));
            steps.extend(plan.swiglu_linear_out.keys().map(|&op| format!("{} with its gate", name(op))));
            steps.extend(plan.segmented_broadcast.iter().map(|(&of, segments)| format!("{:?} from {} rows", value(of), segments.len())));
        }
        steps.sort_unstable();
        steps
    }

    /// 15 s and 5 s by a clip of 15 s (cr-732), in less than a card with 7.5 and with 5.5 GiB free leaves the step: that takes the
    /// attention's results in RAM. Every step is merged with the same others as with all of them on the card.
    #[test]
    fn a_long_clip_fits_on_smaller_cards_with_values_in_ram() {
        use strassen::exec::{heads::{in_groups, sums_by_rows}, waiting::plans_with_values_in_ram};
        for (frames, room, ram) in [(362, 6_000 << 20, 3_189), (124, 4_200 << 20, 2_213)] {
            for (step, rows, kernel) in steps(frames, 362, 8) {
                let plans = plans_with_values_in_ram(&step, room, |graph, _| Some(ladder(graph, kernel, true, true, 60 << 30))).unwrap();
                let (needs, plan) = (plans.least_bytes().unwrap(), plans.primary().unwrap());
                eprintln!("{frames} frames by 362, {rows} tokens, {kernel}: {} MiB, {} in RAM", needs >> 20, plan.arena.ram_bytes >> 20);
                assert_eq!(plan.arena.ram_bytes >> 20, ram);
                let on_the_card = sums_by_rows(&in_groups(&step, 8).unwrap()).unwrap();
                let without = ladder(&on_the_card, kernel, true, true, 60 << 30);
                let (merged, before) = (merged_steps(&plans.graph, plan), merged_steps(&on_the_card, without.primary().unwrap()));
                let mut differs = std::collections::BTreeMap::<&str, i64>::new();
                merged.iter().for_each(|step| *differs.entry(step).or_default() += 1);
                before.iter().for_each(|step| *differs.entry(step).or_default() -= 1);
                differs.retain(|_, more| *more != 0);
                assert!(!merged.is_empty() && differs.is_empty(), "{} merged steps, {} before: {:#?}", merged.len(), before.len(), differs.iter().take(12).collect::<Vec<_>>());
            }
        }
    }

    /// The rows of a clip of 15 s before the first step (cr-732), in 32 bits first: made a few at a time they need little more than
    /// twice what they are, and all at once three times.
    #[test]
    fn a_long_clips_rows_need_less_a_few_at_a_time() {
        use crate::runner::{H3StaticRun, forward_h3_project_static_rows};
        let cfg = MinimaxH3Config::ref2va();
        let (h, width, sound_width, clip, sound) = (cfg.hidden_size as usize, cfg.video_patch_dim() as usize, cfg.audio_in_channels as usize, 107_000, 380);
        let mut r = MemoryWeightResolver::new();
        for (name, width) in [("proj_in", width), ("audio_proj_in", sound_width)] {
            r.insert_shaped("model", format!("{name}.weight"), vec![h, width], WeightEncoding::F32).unwrap();
            r.insert_shaped("model", format!("{name}.bias"), vec![h], WeightEncoding::F32).unwrap();
        }
        let runs = [H3StaticRun::CondAudio { offset: 0, len: sound }, H3StaticRun::CondVideo { offset: 0, len: clip }];
        let of = |shape: [usize; 2], dtype| TensorDesc::contiguous(shape.to_vec(), dtype);
        let inputs = [("clip", of([clip, width], DType::F32)), ("sound", of([sound, sound_width], DType::F32))];
        let made = ((clip + sound) * h * 2) as u64;
        let needs = |at_a_time: usize| {
            let graph = Ops::record_multi(&inputs, &r, |ops, xs| {
                Ok(vec![forward_h3_project_static_rows(ops, &cfg, &runs, DType::Bf16, None, Some(xs[0]), Some(xs[1]), at_a_time)?])
            });
            let graph = graph.unwrap();
            let budget = HardwareBudget { usable_vram_bytes: 60 << 30, vram_cap_bytes: None, steps: 8 };
            let plans = compile_plan_ladder_prepared_with_policy(&graph, ExecTarget::Sm89, &budget, PlanSearchPolicy::default(), |node, _| Ok(room_of_its_own(&graph, node))).unwrap();
            bind_cuda_plan(&graph, plans.primary().unwrap()).unwrap();
            plans.least_bytes().unwrap()
        };
        let (at_once, a_few) = (needs(usize::MAX), needs(8192));
        eprintln!("{} MiB of rows: {} MiB all at once, {} a few at a time", made >> 20, at_once >> 20, a_few >> 20);
        assert!(at_once > made * 29 / 10 && a_few < made * 23 / 10);
    }

    /// A clip's rows are used up before the blocks. On the card for the whole step they'd be missing there: at 10 GiB it has 912
    /// MiB to spare with a clip of 15 s, by the log on an RTX 4090 (cr-664). From 512 MiB on, inputs are read in place.
    #[test]
    fn a_clips_rows_dont_stay_on_the_card_for_a_whole_step() {
        for (step, ..) in steps(362, 362, 8) {
            let bytes = |val: &strassen::exec::graph::ValId| step.value_desc(*val).unwrap().byte_len().unwrap();
            assert!(step.inputs.iter().any(|input| bytes(input) > 1_200 << 20));
            assert!(step.large_inputs_of_blocks().iter().map(bytes).sum::<u64>() < 512 << 20);
        }
    }

    /// With the smallest budget that admission lets a run in with, and with larger ones, a step fits beside the run's own
    /// tensors. Its feed-forward goes in fewer parts with a larger budget, and 15 s by a clip as long were let in at 10 GiB
    /// where they needed 10.3 (cr-664).
    #[test]
    fn a_step_fits_wherever_admission_lets_it_in() {
        const MIB: u64 = 1 << 20;
        let cfg = MinimaxH3Config::fl2va();
        let (h, ff) = (cfg.hidden_size as u64, cfg.ffn_dim as usize);
        let mut short = Vec::new();
        // What the card held of the run's own tensors beside a step of 5, 10 and 15 s, by the sessions' logs on an RTX 4090; 10 s
        // lie between the others.
        let lengths = [(124, 244 * MIB), (243, 271 * MIB), (362, 298 * MIB)];
        for (frames, clip, kept) in lengths.into_iter().flat_map(|(frames, kept)| [0, 124, 243, 362].map(|clip| (frames, clip, kept))) {
            let of_step = steps(frames, clip, 8);
            let rows = of_step[0].1;
            let a_block = 372 * MIB;
            // The words, the sound and the video; and the clip's rows and sound, and a pair of stretches for each second of it.
            let stretches = if clip == 0 { 3 } else { 5 + 2 * clip.div_ceil(12).div_ceil(2) as usize };
            let tables = crate::runner::modulation_bytes(&cfg, stretches);
            let made = steps(frames, 0, 8)[0].1;
            let counted = strassen::models::least_step_bytes(made as u64, (rows - made) as u64, h, tables) + a_block;
            for budget in [counted, 9_600 * MIB].into_iter().filter(|&budget| budget >= counted) {
                let given = HardwareBudget { usable_vram_bytes: budget, vram_cap_bytes: None, steps: 8 };
                let parts = strassen::exec::recommend_ffn_row_stripes(&given, rows, ff);
                for (step, _, kernel) in steps(frames, clip, parts) {
                    // Its inputs leave the card if the step doesn't fit beside them, and then they take RAM.
                    let bytes = |val: &strassen::exec::graph::ValId| step.value_desc(*val).unwrap().byte_len().unwrap();
                    let inputs = step.inputs.iter().map(bytes).sum::<u64>();
                    let on_the_card = least_in_groups(&step, kernel, 8) + kept + inputs <= budget;
                    let needs = if on_the_card { least_in_groups(&step, kernel, 8) + inputs } else { least_with_values_in_ram(&step, kernel) };
                    eprintln!("{frames} frames by {clip}, {rows} tokens, {} MiB, {parts} parts, {kernel}: {} MiB, tables {}, kept {}, inputs {}{}", budget / MIB, needs / MIB, tables / MIB, kept / MIB, inputs / MIB, if on_the_card { "" } else { " in RAM" });
                    if needs + kept > budget {
                        short.push(format!("{rows} tokens in {parts} parts need {} and {} of {} MiB", needs / MIB, kept / MIB, budget / MIB));
                    }
                }
            }
        }
        assert!(short.is_empty(), "{short:#?}");
    }

    /// In 4 bits and in `fp8` the attention doesn't go by groups of heads, and admission has to know that.
    #[test]
    fn a_step_whose_attention_stays_whole_fits_where_admission_lets_it_in() {
        const MIB: u64 = 1 << 20;
        let cfg = MinimaxH3Config::fl2va();
        let mut short = Vec::new();
        for encoding in [WeightEncoding::NvFp4, WeightEncoding::Fp8] {
            for (frames, clip, kept) in [(124, 0, 244), (124, 124, 244), (124, 362, 244), (362, 0, 298), (362, 362, 298)] {
                for (step, rows, kernel) in steps_in(encoding, frames, clip, 8) {
                    assert!(!strassen::exec::heads::has_groups(&step));
                    let stretches = if clip == 0 { 3 } else { 5 + 2 * clip.div_ceil(12).div_ceil(2) as usize };
                    let made = steps(frames, 0, 8)[0].1;
                    let counted = strassen::models::whole_step_bytes(made as u64, (rows - made) as u64, cfg.hidden_size as u64, crate::runner::modulation_bytes(&cfg, stretches));
                    let inputs = step.inputs.iter().map(|val| step.value_desc(*val).unwrap().byte_len().unwrap()).sum::<u64>();
                    let needs = least(&step, kernel, true, 60 << 30) + inputs + kept * MIB;
                    eprintln!("{encoding:?}, {frames} frames by {clip}, {rows} tokens, {kernel}: {} MiB, {} counted, inputs {}", needs / MIB, counted / MIB, inputs / MIB);
                    if needs > counted || counted > needs + needs / 5 {
                        short.push(format!("{encoding:?} {rows} {kernel}: {} of {} MiB", needs / MIB, counted / MIB));
                    }
                }
            }
        }
        assert!(short.is_empty(), "{short:#?}");
    }

    #[test]
    fn sigma_schedule_and_pdd8_turbo_plan_selection_invariants() {
        let turbo = H3DualSchedule::build(H3_TURBO_EVALUATIONS, true).unwrap();
        assert_eq!(turbo.num_evaluations(), 8);
        assert_eq!(turbo.sol_dense_steps, H3_SOL_DENSE_STEPS_TURBO);
        assert_eq!(turbo.video.sigmas.len(), 9);
        assert_eq!(turbo.audio.sigmas.len(), 9);
        assert!((turbo.video.sigmas[0] - 1.0).abs() < 1e-6);
        assert!(turbo.video.sigmas[8].abs() < 1e-6);
        for i in 0..8 {
            assert!(turbo.video.sigmas[i] > turbo.video.sigmas[i + 1]);
            assert!(turbo.audio.sigmas[i] > turbo.audio.sigmas[i + 1]);
            assert!(turbo.video.sigmas[i] >= turbo.audio.sigmas[i] - 1e-5);
        }

        let pdd = Pdd8Schedule::canonical().unwrap();
        assert_eq!(pdd.evaluations(), 8);
        assert_eq!(pdd.video_timesteps().len(), 8);
        assert_eq!(pdd.audio_timesteps().len(), 8);
        // Step 0 starts at sigma=1.0 (t=0.0) and advances monotonically across all 8 PDD-8 blocks.
        assert!(pdd.video_timesteps().iter().all(|&t| t >= 0.0 && t <= 1.0));
        assert!(pdd.audio_timesteps().iter().all(|&t| t >= 0.0 && t <= 1.0));
        assert!(pdd.video_timesteps().windows(2).all(|w| w[0] < w[1]));
        assert!(pdd.audio_timesteps().windows(2).all(|w| w[0] < w[1]));

        let full = H3DualSchedule::build(30, false).unwrap();
        assert_eq!(full.num_evaluations(), 30);
        assert_eq!(full.sol_dense_steps, H3_SOL_DENSE_STEPS_FULL);
        assert_eq!(full.video.sigmas.len(), 31);
        assert!((full.video.sigmas[0] - 1.0).abs() < 1e-6);
        assert!(full.video.sigmas[30].abs() < 1e-6);
    }

    #[test]
    fn prompt_wrapping_and_header_invariants() {
        let wrapped = fl2va_text("A golden retriever running on a sunny beach.");
        assert!(wrapped.contains("integrated_multimodal_description:"));
        assert!(wrapped.contains("A golden retriever running on a sunny beach."));
        assert!(wrapped.contains("non_diegetic_music:"));

        let normalized = normalize_prompt_headers(&wrapped);
        assert!(normalized.contains("detailed_description:"));
        assert_eq!(
            normalize_prompt_headers(&normalized),
            normalized,
            "normalize_prompt_headers must be idempotent"
        );
        assert!(starts_with_section_header(&wrapped));

        let ref_prompt = encoder_prompt(false, "Keep the dog's fur bright.");
        assert!(ref_prompt.contains("Keep the dog's fur bright."));
    }

    #[test]
    fn h3_token_tags_tag_vision_runs_and_flanking_special_delimiters_only() {
        // Empty input and pure T2I (including stray non-vision Special/Pad tokens) stay TEXT(1).
        assert!(h3_token_tags_from_token_kinds(&[]).is_empty());
        assert_eq!(
            h3_token_tags_from_token_kinds(&[TokenKind::Text; 5]),
            vec![H3_TEXT_TAG; 5],
        );
        assert_eq!(
            h3_token_tags_from_token_kinds(&[
                TokenKind::Special,
                TokenKind::Text,
                TokenKind::Special,
                TokenKind::Pad,
            ]),
            vec![H3_TEXT_TAG; 4],
        );

        // 3-image minimax-h3-image:
        // Picture 1: <vs><v><v><ve>Picture 2: <vs><v><v><v><ve>Picture 3: <vs><v><ve>prompt
        let mut three_img_kinds = Vec::new();
        three_img_kinds.extend([TokenKind::Text; 3]); // Picture 1:
        three_img_kinds.push(TokenKind::Special); // <|vision_start|>
        three_img_kinds.extend([TokenKind::Vision; 2]);
        three_img_kinds.push(TokenKind::Special); // <|vision_end|>
        three_img_kinds.extend([TokenKind::Text; 3]); // Picture 2:
        three_img_kinds.push(TokenKind::Special); // <|vision_start|>
        three_img_kinds.extend([TokenKind::Vision; 3]);
        three_img_kinds.push(TokenKind::Special); // <|vision_end|>
        three_img_kinds.extend([TokenKind::Text; 3]); // Picture 3:
        three_img_kinds.push(TokenKind::Special); // <|vision_start|>
        three_img_kinds.push(TokenKind::Vision);
        three_img_kinds.push(TokenKind::Special); // <|vision_end|>
        three_img_kinds.extend([TokenKind::Text; 2]); // prompt

        let three_img_tags = h3_token_tags_from_token_kinds(&three_img_kinds);
        let mut expected_three_img = Vec::new();
        expected_three_img.extend([H3_TEXT_TAG; 3]);
        expected_three_img.extend([H3_VIDEO_TAG; 4]);
        expected_three_img.extend([H3_TEXT_TAG; 3]);
        expected_three_img.extend([H3_VIDEO_TAG; 5]);
        expected_three_img.extend([H3_TEXT_TAG; 3]);
        expected_three_img.extend([H3_VIDEO_TAG; 3]);
        expected_three_img.extend([H3_TEXT_TAG; 2]);
        assert_eq!(three_img_tags, expected_three_img);
        let mut three_img_segs = Vec::new();
        crate::plugin_image_shared::push_text_tag_segments(
            &mut three_img_segs,
            &three_img_tags,
            three_img_tags.len(),
            H3_TEXT_TAG,
        )
        .unwrap();
        let runs: Vec<_> = three_img_segs
            .into_iter()
            .map(|s| (s.start..s.start + s.len, s.tag))
            .collect();
        assert_eq!(
            runs,
            vec![
                (0..3, H3_TEXT_TAG),
                (3..7, H3_VIDEO_TAG),
                (7..10, H3_TEXT_TAG),
                (10..15, H3_VIDEO_TAG),
                (15..18, H3_TEXT_TAG),
                (18..21, H3_VIDEO_TAG),
                (21..23, H3_TEXT_TAG),
            ],
        );

        // Video clip with 2 temporal pairs separated by <0.5 seconds> / <1.5 seconds> (TokenKind::Text).
        let mut video_kinds = Vec::new();
        video_kinds.extend([TokenKind::Text; 3]); // <Video 1>:
        video_kinds.extend([TokenKind::Text; 3]); // <0.5 seconds>
        video_kinds.push(TokenKind::Special); // <|vision_start|>
        video_kinds.extend([TokenKind::Vision; 2]);
        video_kinds.push(TokenKind::Special); // <|vision_end|>
        video_kinds.extend([TokenKind::Text; 3]); // <1.5 seconds>
        video_kinds.push(TokenKind::Special); // <|vision_start|>
        video_kinds.extend([TokenKind::Vision; 2]);
        video_kinds.push(TokenKind::Special); // <|vision_end|>
        video_kinds.extend([TokenKind::Text; 2]); // prompt

        let mut expected_video = Vec::new();
        expected_video.extend([H3_TEXT_TAG; 6]); // <Video 1>: + <0.5 seconds>
        expected_video.extend([H3_VIDEO_TAG; 4]); // <vs> + pair 0 + <ve>
        expected_video.extend([H3_TEXT_TAG; 3]); // <1.5 seconds>
        expected_video.extend([H3_VIDEO_TAG; 4]); // <vs> + pair 1 + <ve>
        expected_video.extend([H3_TEXT_TAG; 2]); // prompt
        assert_eq!(h3_token_tags_from_token_kinds(&video_kinds), expected_video);

        // Directly adjacent vision blocks with no intervening text stay VIDEO(0) across the seam.
        assert_eq!(
            h3_token_tags_from_token_kinds(&[
                TokenKind::Special,
                TokenKind::Vision,
                TokenKind::Special,
                TokenKind::Special,
                TokenKind::Vision,
                TokenKind::Special,
            ]),
            vec![H3_VIDEO_TAG; 6],
        );
    }
}
