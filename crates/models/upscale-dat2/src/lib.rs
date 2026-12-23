//! Dual Aggregation Transformer v2 (`_/upscale-models`, alias `_/upscale-dat2`) image
//! super-resolution package authored purely on `strassen::prelude::*` `#[entrypoint]` +
//! `TypedEntrypointPackage` + `Ops<'g>` + `Request::tile_map` (`ALIGN = 32`,
//! `edge = overlap * scale`, `Accum::F64`) with ZERO `ModelPlugin` / `ModelSession` boilerplate
//! and ZERO raw request JSON parsing.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![deny(unused_variables)]
#![deny(clippy::rest_pat_in_fully_bound_structs)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod config;
pub mod entrypoints;
pub mod model;

#[cfg(test)]
mod tests;

pub use config::{
    ART_MODEL_ID, COMPONENT_NAME, Dat2Config, PHOTO_MODEL_ID, ResiConnection, Upsampler,
    infer_dat2_config_from_component, looks_like_upscale_dat2_component,
};
pub use entrypoints::{
    UPSCALE_IMAGE, UPSCALE_IMAGE_REGISTRATION, UpscaleDat2ResolvedRequest, dat2_upscale_pass_rgb8,
    package,
};
pub use model::{
    ALIGN, DAT_RGB_MEAN, MIN_SIDE, OVERLAP, Resolution, RgbImage, RgbaImage, TILE, UpscaleOutput,
    build_rpe_biases, crop_nchw_f32, dat2_forward, dat2_tile_plan, denormalize_nchw_f32,
    mount_dat2_checkpoint, nchw_f32_to_rgb8, normalize_nchw_f32, passes, picture_size,
    plane_extrema_u8, populate_synthetic_dat2_weights, replicate_pad_min16,
    resize_lanczos3_plane_u8, resize_lanczos3_rgb8, rgb8_to_nchw_f32, upscale_rgba_with_fn,
};
