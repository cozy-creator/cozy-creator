//! BiRefNet (`_/birefnet`) high-resolution dichotomous image segmentation / background removal
//! package (`Swin-L` backbone + `ASPPDeformable` DCNv2 + `BiRefNet` decoder with `SimpleConvs`
//! input patch injectors and `gdt_convs` gradient attention gates) authored purely on
//! `strassen::prelude::*` `#[entrypoint]` + `TypedEntrypointPackage` with ZERO `ModelPlugin` /
//! `ModelSession` boilerplate and ZERO raw request JSON parsing.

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
    BiRefNetConfig, CANONICAL_ASPP_PARALLEL_SIZES, CANONICAL_INPUT_SIZE, COMPONENT_NAME,
    CheckpointAudit, DEFAULT_MODEL_ID, DecChannelsInter, DecoderAttention, IMAGENET_MEAN,
    IMAGENET_STD, LatBlock, MulScaleInput, SqueezeBlock, infer_birefnet_config_from_component,
    looks_like_birefnet_component,
};
pub use entrypoints::{
    BiRefNetOutputMode, BiRefNetResolvedRequest, REMOVE_BACKGROUND, REMOVE_BACKGROUND_REGISTRATION,
    package,
};
pub use model::{
    AlphaMatte, BackgroundRemovalOutput, RgbImage, RgbaImage, birefnet_alpha_forward,
    birefnet_logits_forward, composite_on_rgb, composite_on_white, composite_rgba_cutout,
    image2patches_split, mount_birefnet_checkpoint, populate_synthetic_birefnet_weights,
    predict_alpha_with_fn, preprocess_rgb_imagenet, remove_background_with_fn,
    resize_bilinear_plane, resize_bilinear_rgb8,
};
