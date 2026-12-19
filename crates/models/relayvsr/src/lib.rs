//! RelayVSR video super-resolution crate on `strassen::v1` (`xs-238` FINAL Tier 2 crate).
//!
//! Pure-Rust, zero-unsafe port of `relayvsr` (`WanVSR` 834-tensor one-step distilled
//! Wan2.2-TI2V-5B keyframe denoiser + `FlashVSR` 200-tensor 32M GQA streaming decoder +
//! exact 2D shifted-inward `window_attention` & half-open truncated GQA `local_attention` +
//! streaming `1080p`/`1440p`/`2160p` video super-resolution pipeline).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod attention;
pub mod config;
pub mod flash_vsr;
pub mod pipeline;
pub mod plugin;
pub mod wan_vsr;

#[cfg(test)]
mod tests;

pub use plugin::{
    RelayVsrInputs, RelayVsrPlugin, RelayVsrSession, build_relayvsr_dry_run_tape,
    build_relayvsr_graph_key, resolve_relayvsr_flash_component,
};

pub use attention::{SpatialWindow, local_attention, window_attention};
pub use config::{
    ARCHITECTURE_NAME, DEFAULT_MODEL_ID, FLASH_COMPONENT_NAME, FLASH_ENCODER_SCALE,
    FLASH_VSR_EXPECTED_TENSOR_COUNT, FRAME_STRIDE, FlashVariant, FlashVsrConfig, RelayVsrConfig,
    RelayVsrModel, WAN_COMPONENT_NAME, WAN_FIXED_TIMESTEP, WAN_LQ_UNSHUFFLE_FACTOR,
    WAN_VSR_EXPECTED_TENSOR_COUNT, WanVsrConfig, looks_like_flash_vsr_component,
    looks_like_wan_vsr_component,
};
pub use flash_vsr::{
    FlashAttention, FlashBlock, FlashCondition, FlashConditionCache, FlashConditionEncoder,
    FlashConditionKey, FlashDecodeCache, FlashDecodeKey, FlashHistory, FlashLrEncoder, FlashShared,
    FlashSwiGlu, FlashVsr, build_flash_rope_table,
};
pub use pipeline::{
    AspectRatio, DEFAULT_WINDOW_SIZE, DeterministicNoiseRng, MAX_WINDOW_SIZE, MIN_WINDOW_SIZE,
    RelayVsrPipeline, Resolution, RgbFrame, UpscaleOptions, UpscaleResult, bilinear_upsample_2d,
    finish_frame_to_rgb8, frame_rgb8_to_padded_tensor, output_sizes,
};
pub use wan_vsr::{
    KvRingCache, WanAttention, WanBlock, WanConditionEmbedder, WanKeyframeCache, WanLqProj,
    WanShared, WanVsr, build_wan_rope_table,
};
