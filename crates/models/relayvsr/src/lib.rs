//! RelayVSR video super-resolution crate authored cleanly on `strassen::author` +
//! `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.
//!
//! Pure-Rust, zero-unsafe port of `relayvsr` (`WanVSR` 834-tensor one-step distilled
//! Wan2.2-TI2V-5B keyframe denoiser + `FlashVSR` 200-tensor 32M GQA streaming decoder +
//! exact 2D shifted-inward `window_attention_net` & half-open truncated GQA `local_attention_net`
//! + streaming `1080p`/`1440p`/`2160p` video super-resolution pipeline).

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

pub use attention::{
    SpatialWindow, local_attention, local_attention_net, window_attention, window_attention_net,
};
pub use config::{
    ARCHITECTURE_NAME, DEFAULT_MODEL_ID, FLASH_COMPONENT_NAME, FLASH_ENCODER_SCALE,
    FLASH_VSR_EXPECTED_TENSOR_COUNT, FRAME_STRIDE, FlashVariant, FlashVsrConfig, RelayVsrConfig,
    RelayVsrModel, WAN_COMPONENT_NAME, WAN_FIXED_TIMESTEP, WAN_LQ_UNSHUFFLE_FACTOR,
    WAN_VSR_EXPECTED_TENSOR_COUNT, WanVsrConfig, looks_like_flash_vsr_component,
    looks_like_wan_vsr_component,
};
pub use flash_vsr::{
    FlashCondition, FlashHistory, FlashVsr, build_flash_rope_cos_sin,
    derive_flash_manifest_from_author_forward, record_flash_cond_conv_graph,
    record_flash_condition_blocks_graph, record_flash_decode_blocks_and_head_graph,
    record_flash_lr_conv_graph,
};
pub use pipeline::{
    AspectRatio, DEFAULT_WINDOW_SIZE, DeterministicNoiseRng, MAX_WINDOW_SIZE, MIN_WINDOW_SIZE,
    RelayVsrPipeline, Resolution, RgbFrame, UpscaleOptions, UpscaleResult, bf16_to_rgb8_lut,
    bilinear_upsample_2d_f32, finish_frame_to_rgb8, frame_rgb8_to_padded_bf16_bytes,
    frame_rgb8_to_padded_f32, output_sizes,
};
pub use plugin::{RelayVsrPlugin, RelayVsrSession, resolve_relayvsr_flash_component};
pub use wan_vsr::{
    KvRingCache, WanVsr, build_wan_rope_cos_sin, derive_wan_manifest_from_author_forward,
    record_wan_all_blocks_and_head_graph, record_wan_block_cross_kv_graph, record_wan_block_graph,
    record_wan_condition_embedder_graph, record_wan_head_graph, record_wan_lq_conv1_graph,
    record_wan_lq_conv2_graph, record_wan_lq_norm1_silu_graph, record_wan_lq_norm2_out_graph,
    record_wan_patch_embedding_graph,
};
