//! BiRefNet (`birefnet`) high-resolution dichotomous image segmentation / background removal
//! crate on `strassen::v1`.
//!
//! Port of `packages/birefnet` (`zhengpeng7/birefnet@0.1.0`, `Swin-L` backbone +
//! `ASPPDeformable` modulated deformable convolutions + `BiRefNet` decoder with `SimpleConvs`
//! input patch injectors and `gdt_convs` gradient attention gates) with `#![forbid(unsafe_code)]`,
//! strict FP32 numerical safety, and zero Python/PyTorch/ONNX dependencies.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod config;
pub mod decoder;
pub mod deform_conv;
pub mod model;
pub mod plugin;
pub mod swin;

#[cfg(test)]
mod tests;

pub use config::{
    BiRefNetConfig, CANONICAL_ASPP_PARALLEL_SIZES, CANONICAL_INPUT_SIZE, COMPONENT_NAME,
    CheckpointAudit, DEFAULT_MODEL_ID, DecChannelsInter, DecoderAttention, IMAGENET_MEAN,
    IMAGENET_STD, LatBlock, MulScaleInput, SqueezeBlock, infer_birefnet_config_from_component,
    looks_like_birefnet_component,
};
pub use plugin::{
    BiRefNetInputs, BiRefNetOutputMode, BiRefNetPlugin, BiRefNetSession,
    build_birefnet_dry_run_tape, build_birefnet_graph_key,
};
pub use decoder::{BasicDecBlk, BasicLatBlk, BiRefNetDecoder, GdtGate, SimpleConvs};
pub use deform_conv::{
    AsppDeformable, AsppModuleDeformable, DeformConv2dConfig, DeformableConv2d, deform_conv2d,
    deform_conv2d_host,
};
pub use model::{
    AlphaMatte, BackgroundRemovalOutput, BiRefNet, RgbImage, RgbaImage, SqueezeModule,
    composite_on_rgb, composite_on_white, composite_rgba_cutout, preprocess_rgb_imagenet,
    remove_background, remove_background_with_fn, resize_bilinear_plane, resize_bilinear_rgb8,
};
pub use swin::{
    BasicLayer, BatchNorm2d, PatchEmbed, PatchMerging, SwinMlp, SwinTransformer,
    SwinTransformerBlock, WindowAttention,
};
