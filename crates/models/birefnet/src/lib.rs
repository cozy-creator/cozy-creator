//! BiRefNet (`birefnet`) high-resolution dichotomous image segmentation / background removal
//! crate on `strassen::author` + `strassen::exec::CudaExecBackend`.
//!
//! Port of `packages/birefnet` (`zhengpeng7/birefnet@0.1.0`, `Swin-L` backbone +
//! `ASPPDeformable` modulated deformable convolutions + `BiRefNet` decoder with `SimpleConvs`
//! input patch injectors and `gdt_convs` gradient attention gates) with `#![forbid(unsafe_code)]`,
//! zero duplicated runtime/VRAM/session/graph boilerplate, and zero Python/PyTorch/ONNX deps.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod config;
pub mod model;
pub mod plugin;

#[cfg(test)]
mod tests;

pub use config::{
    BiRefNetConfig, CANONICAL_ASPP_PARALLEL_SIZES, CANONICAL_INPUT_SIZE, COMPONENT_NAME,
    CheckpointAudit, DEFAULT_MODEL_ID, DecChannelsInter, DecoderAttention, IMAGENET_MEAN,
    IMAGENET_STD, LatBlock, MulScaleInput, SqueezeBlock, infer_birefnet_config_from_component,
    looks_like_birefnet_component,
};
pub use model::{
    AlphaMatte, BackgroundRemovalOutput, BiRefNet, RgbImage, RgbaImage, birefnet_alpha_forward,
    birefnet_logits_forward, composite_on_rgb, composite_on_white, composite_rgba_cutout,
    image2patches_split, predict_alpha, predict_alpha_with_fn, preprocess_rgb_imagenet,
    remove_background, remove_background_with_fn, resize_bilinear_plane, resize_bilinear_rgb8,
};
pub use plugin::{BiRefNetOutputMode, BiRefNetPlugin, BiRefNetSession};
