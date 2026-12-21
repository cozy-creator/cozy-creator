//! Pure-Rust Strassen implementation of **`TensorForger/Steppe-H3-Video`** (`#4311`),
//! authored cleanly on `strassen::author::Net` + `strassen::exec::CudaExecBackend` +
//! `OomStepDownRunner`: 259.9M shifted-window DiT latent 2× spatial + 2× temporal upscaler
//! for MiniMax-H3 video latents.
//!
//! Operates directly in MiniMax-H3's normalized 24-channel video latent space `[B, 24, T, H, W]`
//! (zero VAE re-normalization needed) right before `H3ViTDecoder::decode_video_streaming_rgb8`:
//! - **Modes:** Spatial 2× (`768p -> 1536p` or low-res -> 2×), Temporal 2× (`24fps -> 48fps`,
//!   `T_t = 2 * T_s - 2` requiring `T_s >= 7` on H3's `2 + 5n` grid), or Spatiotemporal 2×+2×.
//! - **Checkpoints:** Supports both `steppe_h3_video_259M_4step` (377 tensors, guided 4-step
//!   distilled student) and `steppe_h3_video_259M_base` (373 tensors, 30-step rectified flow with
//!   optional HFF CFG).
//! - **Architecture:** 2-block residual `SourceEncoder` with `PixelShuffle(2)` + temporal pair
//!   correction, 16 DiT blocks (`width=768, 12H×64D, ffn=3072`), circular shifted `8×8` windows
//!   (`shift=4` on odd blocks), interleaved 2D/3D axial RoPE (`ROPE_BASE=100.0`), bidirectional
//!   3-tap gated depthwise temporal conv, 3D spatiotemporal window attention on blocks `3, 7, 11, 15`,
//!   depthwise `3×3` conv + `gelu_tanh` FFN, and exact block-level spatial tiling + chunk-aligned
//!   temporal windowing.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod config;
pub mod model;
pub mod pipeline;
#[cfg(test)]
mod tests;

pub use config::{
    STEPPE_4STEP_PARAM_COUNT, STEPPE_4STEP_TENSOR_COUNT, STEPPE_BASE_PARAM_COUNT,
    STEPPE_BASE_TENSOR_COUNT, STEPPE_FREQUENCY_DIM, STEPPE_H3_CHUNK_FRAMES,
    STEPPE_H3_LATENTS_PER_CHUNK, STEPPE_H3_SPATIAL_COMPRESSION, STEPPE_H3_TOKEN_DROP,
    STEPPE_LATENT_CHANNELS, STEPPE_NUM_MODES, STEPPE_NUM_PHASES, STEPPE_ROPE_BASE,
    STEPPE_WINDOW_SHIFT, STEPPE_WINDOW_SIZE, SteppeH3VideoConfig, SteppeUpscaleMode,
    TemporalInterpStep, latent_time_centers, looks_like_steppe_h3_video_component, pixel_frames_of,
    source_spatial_padding, target_frame_count, temporal_interpolation, validate_source_frames,
};
pub use model::{
    PreparedSteppeSource, SpatialTilingConfig, SteppeH3VideoTransformer, SteppeResidualStats,
    SteppeWeightSource, align_source_f32, compute_rope_2d_cos_sin, compute_rope_3d_cos_sin,
    derive_steppe_manifest_from_author_forward, record_steppe_blocks_and_head_graph,
    record_steppe_conditioning_graph, record_steppe_source_backbone_graph,
    record_steppe_source_head_graph, record_steppe_stem_graph, replicate_pad_2d_f32, roll_hw_f32,
    sinusoidal_embedding,
};
pub use pipeline::{
    SteppeH3VideoPipeline, SteppeMode, SteppeRunHooks, SteppeSamplerSchedule, SteppeUpscaleOptions,
    SteppeUpscaleResult, TemporalTilingConfig, TemporalWindow, compute_sigma_schedule,
    plan_temporal_windows,
};

/// Typed error surface for `steppe-h3-video`.
#[derive(Debug, thiserror::Error)]
pub enum SteppeH3VideoError {
    #[error("invalid Steppe-H3-Video configuration: {0}")]
    Config(String),
    #[error("invalid Steppe-H3-Video geometry: {0}")]
    Geometry(String),
    #[error("invalid Steppe-H3-Video schedule: {0}")]
    Schedule(String),
    #[error("strassen error: {0}")]
    Strassen(#[from] strassen::Error),
    #[error("tensorfs format error: {0}")]
    Format(#[from] tensorfs::format::Error),
}

/// Crate-wide result alias for `steppe-h3-video`.
pub type Result<T> = std::result::Result<T, SteppeH3VideoError>;
