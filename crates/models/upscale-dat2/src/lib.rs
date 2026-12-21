//! Dual Aggregation Transformer v2 (`upscale-dat2`) image super-resolution crate on
//! `strassen::author` + `strassen::exec::CudaExecBackend`.
//!
//! Pure DAT2 forward math recorded directly into `strassen::exec::OpGraph` via
//! `strassen::author::Net`, with 2D overlapping tiling, open-ramp seam blending, plan caching,
//! OOM residency step-down, and automatic tile halving delegated entirely to
//! `strassen::author::run_tiled_2d`.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod config;
pub mod model;
pub mod plugin;

#[cfg(test)]
mod tests;

pub use config::{
    ART_MODEL_ID, COMPONENT_NAME, Dat2Config, PHOTO_MODEL_ID, ResiConnection, Upsampler,
    infer_dat2_config_from_component, looks_like_upscale_dat2_component,
};
pub use model::{
    ALIGN, DAT_RGB_MEAN, Dat2Model, MIN_SIDE, OVERLAP, Resolution, RgbImage, RgbaImage, TILE,
    UpscaleOutput, dat2_forward, nchw_f32_to_rgb8, passes, picture_size, plane_extrema_u8,
    replicate_pad_min16, resize_lanczos3_plane_u8, resize_lanczos3_rgb8, rgb8_to_nchw_f32,
    upscale_rgba_with_fn,
};
pub use plugin::{UpscaleDat2Plugin, UpscaleDat2Session};
