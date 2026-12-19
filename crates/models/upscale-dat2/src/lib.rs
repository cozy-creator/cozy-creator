//! Dual Aggregation Transformer v2 (`upscale-dat2`) image super-resolution crate on `strassen::v1`.
//!
//! Port of `upscale-models` (`packages@origin/release/0.28.0`, DAT2 ONLY per Owner Decision)
//! with `#![forbid(unsafe_code)]`, strict FP32 inference, checkpoint shape inference (`Dat2Config`),
//! exact overlap-tiled linear-ramp blending, min-16 replicate padding, and Lanczos-3 final resize
//! with alpha pass-through.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod config;
pub mod model;
pub mod plugin;
pub mod tiling;

#[cfg(test)]
mod tests;

pub use config::{
    ART_MODEL_ID, COMPONENT_NAME, Dat2Config, PHOTO_MODEL_ID, ResiConnection, Upsampler,
    infer_dat2_config_from_component, looks_like_upscale_dat2_component,
};
pub use plugin::{
    UpscaleDat2Inputs, UpscaleDat2Plugin, UpscaleDat2Session, build_dat2_dry_run_tape,
};
pub use model::{
    AdaptiveChannelAttention, AdaptiveSpatialAttention, AimBranch, BatchNorm2d, Dat2Model,
    DatAttention, DatBlock, DynamicPosBias, ResiConv, ResidualGroup, Sgfn, SpatialAttention,
    SpatialGate, UpsampleHead,
};
pub use tiling::{
    ALIGN, DAT_RGB_MEAN, MIN_SIDE, OVERLAP, Resolution, RgbImage, RgbaImage, TILE, TileAxisPlan,
    TilePlan, UpscaleOutput, linear_ramp, linear_ramp_with_overlap, nchw_f32_to_rgb8, passes,
    picture_size, plan_tiles, plan_tiles_2d, plan_tiles_with, plane_extrema_u8,
    replicate_pad_min16, resize_lanczos3_plane_u8, resize_lanczos3_rgb8, rgb8_to_nchw_f32,
    upscale_rgba_with_fn,
};
