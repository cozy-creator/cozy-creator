//! Multi-Face Auto-Crop & Diffusion `FaceDetailer` crate on `strassen::v1` (`cozy-creator#4347`).
//!
//! Strictly `#![forbid(unsafe_code)]`, `#![deny(unreachable_pub)]`, 100% commercially clean
//! (MIT/Apache-2.0 architectures only, zero Python / ONNX Runtime dependencies):
//! - [`detector`]: Native Strassen port of OpenCV Zoo **YuNet** (`face_detection_yunet_2023mar`,
//!   MIT license, ~75k params: `ConvHead` + `ConvDPUnit` depthwise-separable blocks + `TFPN`
//!   3-scale feature pyramid at strides `8/16/32` + decoupled `cls`/`obj`/`bbox`/`kps` heads +
//!   anchor-free decoding + NMS), plus a pluggable [`FaceDetector`] trait.
//! - [`crop`]: Tight head-and-hair-inclusive reference face-crop extraction, Pass-2 zoomed
//!   detailer tile planning (grid-snapped to 16/32 px), and smooth elliptical/landmark-aware
//!   feathered alpha mask generation.
//! - [`matcher`]: Optimal bipartite (Hungarian / Kuhn-Munkres) multi-face reference-to-target
//!   matching with pluggable [`FaceEmbedder`] (e.g. 512-D ArcFace or built-in
//!   [`HistogramGeometryEmbedder`]), spatial tie-breaking, and bystander rejection.
//! - [`composite`]: Seamless CIE L\*a\*b\* / RGB border-ring color-matched feathered compositing.
//! - [`pipeline`]: End-to-end model-agnostic [`FaceDetailerPipeline`] exposing Strategy A
//!   (`augment_references_with_face_crops`) and Strategy B (`detail_faces`) for any Strassen
//!   multi-reference diffusion pipeline.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod composite;
pub mod crop;
pub mod detector;
pub mod matcher;
pub mod pipeline;

#[cfg(test)]
mod tests;

use thiserror::Error;

/// Unified error type for `face-detailer`.
#[derive(Debug, Error)]
pub enum FaceDetailerError {
    #[error("face-detailer configuration error: {0}")]
    Config(String),
    #[error("face-detailer geometry error: {0}")]
    Geometry(String),
    #[error("face-detailer refiner error: {0}")]
    Refiner(String),
    #[error("strassen error: {0}")]
    Strassen(#[from] strassen::Error),
    #[error("strassen-media error: {0}")]
    Media(#[from] strassen_media::MediaError),
}

/// Convenience result alias for `face-detailer`.
pub type Result<T> = std::result::Result<T, FaceDetailerError>;

pub use composite::{
    ColorMatchMode, CompositeConfig, color_match_tile, composite_face_tile, lab_to_rgb_u8,
    rgb_u8_to_lab,
};
pub use crop::{
    DetailerTile, DetailerTileConfig, DetailerTilePlan, FaceMaskConfig, FeatherFalloff,
    FeatheredMask, ReferenceCropConfig, ReferenceFaceCrop, ResampleFilter, extract_detailer_tile,
    extract_reference_face_crop, generate_feathered_face_mask, plan_detailer_tile,
};
pub use detector::{
    BatchNorm2d, Conv4LayerBlock, ConvDPUnit, ConvHead, DetectedFace, FaceDetector,
    InputColorOrder, TFPN, YUNET_COMPONENT_NAME, YUNET_DIVISOR, YUNET_MODEL_ID, YUNET_STRIDES,
    YuNet, YuNetBackbone, YuNetConfig, YuNetDetector, YuNetHead, YuNetLevelOutput,
    YuNetPreprocess, YuNetRawOutputs, YuNetVariant, bbox_iou, decode_yunet_outputs,
    infer_yunet_config_from_component, looks_like_yunet_component, nms_faces,
    preprocess_yunet_input,
};
pub use matcher::{
    FaceEmbedder, FaceMatch, HistogramGeometryEmbedder, MatchReport, MatcherConfig,
    cosine_similarity, match_faces, match_faces_with_embeddings,
};
pub use pipeline::{
    AugmentedReference, DetailerConfig, ExtractedReferenceFace, FaceDetailRecord,
    FaceDetailerOutput, FaceDetailerPipeline, FaceRefineRequest, FaceRefiner, FnFaceRefiner,
    ReferenceAugmentConfig, ReferenceAugmentOutput, ReferenceKind,
    augment_references_with_face_crops,
};
