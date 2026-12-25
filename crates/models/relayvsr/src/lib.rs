//! RelayVSR (`_/relayvsr`, alias `_/relay-vsr`) streaming 4× video super-resolution package
//! authored purely on `strassen::prelude::*` `#[entrypoint]` + `TypedEntrypointPackage` +
//! `Ops<'g>` (`WanVSR` 834-tensor one-step distilled Wan2.2-TI2V-5B keyframe denoiser +
//! `FlashVSR` 200-tensor 32M GQA streaming decoder + fused `window_attention_3d` &
//! `interpolate_2d_bicubic`) with ZERO `ModelPlugin` / `ModelSession` boilerplate.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod config;
pub mod entrypoints;
pub mod flash_vsr;
pub mod pipeline;
pub mod wan_vsr;

#[cfg(test)]
mod tests;

pub use config::{
    ARCHITECTURE_NAME, DEFAULT_MODEL_ID, FLASH_COMPONENT_NAME, FLASH_ENCODER_SCALE,
    FLASH_VSR_EXPECTED_TENSOR_COUNT, FRAME_STRIDE, FlashVariant, FlashVsrConfig, RelayVsrConfig,
    SpatialWindow, WAN_COMPONENT_NAME, WAN_FIXED_TIMESTEP, WAN_LQ_UNSHUFFLE_FACTOR,
    WAN_VSR_EXPECTED_TENSOR_COUNT, WanVsrConfig, looks_like_flash_vsr_component,
    looks_like_wan_vsr_component,
};
pub use entrypoints::{
    RelayVsrResolvedRequest, UPSCALE, UPSCALE_REGISTRATION, mount_relayvsr_checkpoints, package,
    populate_synthetic_relayvsr_weights, resolve_relayvsr_flash_component,
};
pub use flash_vsr::{
    FlashCondition, FlashHistory, build_flash_rope, flash_condition_forward, flash_decode_forward,
};
pub use pipeline::{
    AspectRatio, DEFAULT_WINDOW_SIZE, DeterministicNoiseRng, MAX_WINDOW_SIZE, MIN_WINDOW_SIZE,
    Resolution, RgbFrame, UpscaleOptions, UpscaleResult, finish_frame_to_rgb8,
    frame_rgb8_to_padded_host_tensor, output_sizes, upscale_rgb_frames,
    upscale_rgb_frames_streaming,
};
pub use wan_vsr::{
    WanKvRing, WanKvRingStorageMode, WanStaticPromptState, build_wan_rope,
    select_wan_kv_ring_storage_mode, wan_keyframe_forward, wan_keyframe_gpu_ring_bytes,
    wan_keyframe_kv_slot_bytes, wan_precompute_static_prompt,
};
