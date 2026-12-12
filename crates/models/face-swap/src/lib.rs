//! Post-gen Face Swap & Identity Lock crate on `strassen::v1` (`cozy-creator#4347`, Phase 2).
//!
//! Builds directly on [`face_detailer`] (zero code duplication, zero new external crates) with
//! strict `#![forbid(unsafe_code)]`, `#![deny(unreachable_pub)]`, competing swap backends, and
//! explicit commercial-license provenance enforcement:
//! - [`align`]: Closed-form FP64 5-point Umeyama 2D similarity alignment, canonical `112`/`128`/`256`
//!   templates, bilinear forward warp, analytical inverse, and feathered inverse-warp paste-back.
//! - [`embedder`]: Native Strassen **IR-SE50 / ArcFace-50** (and compact ResNet-18 / tiny) 512-D
//!   L2-normalized face identity encoder implementing [`face_detailer::FaceEmbedder`], plus
//!   outlier-rejecting [`MultiRefIdentity`].
//! - [`occluder`]: Smooth anatomical landmark-hull blending masks in aligned crop space with
//!   optional learned [`FaceOccluder`] multiplication (preserving glasses, hands, microphones, hair).
//! - [`swapper`]: Explicit [`WeightLicenseClass`] + [`SwapPolicy`] license provenance gate and
//!   pluggable [`FaceSwapBackend`] with two competing native implementations:
//!   [`DiffusionFaceSwapBackend`] (`CommercialSafe`) and [`AdaInLatentSwapper`] (native Strassen
//!   U-Net + AdaIN residual identity injection, `HyperSwap-256` / `InSwapper-128` class).
//! - [`temporal`]: Video [`TemporalFaceTracker`] with IoU + embedding association, EMA landmark
//!   smoothing to eliminate frame-to-frame warp jitter, and identity locking across occlusions.
//! - [`pipeline`]: End-to-end [`FaceSwapPipeline`] for single-image, multi-face (with bystander
//!   protection), and video frame sequence face swapping.

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod align;
pub mod embedder;
pub mod occluder;
pub mod pipeline;
pub mod swapper;
pub mod temporal;

#[cfg(test)]
mod tests;

use thiserror::Error;

/// Unified error type for `face-swap`.
#[derive(Debug, Error)]
pub enum FaceSwapError {
    #[error("face-swap configuration error: {0}")]
    Config(String),
    #[error("face-swap geometry error: {0}")]
    Geometry(String),
    #[error(
        "face-swap refused non-commercial backend '{model}' (license={license:?}): {reason}"
    )]
    LicenseRefused {
        model: String,
        license: swapper::WeightLicenseClass,
        reason: String,
    },
    #[error("face-swap backend error: {0}")]
    Backend(String),
    #[error("face-detailer error: {0}")]
    Detailer(#[from] face_detailer::FaceDetailerError),
    #[error("strassen error: {0}")]
    Strassen(#[from] strassen::Error),
    #[error("strassen-media error: {0}")]
    Media(#[from] strassen_media::MediaError),
}

/// Convenience result alias for `face-swap`.
pub type Result<T> = std::result::Result<T, FaceSwapError>;

pub use align::{
    ARCFACE_112_TEMPLATE, AlignTemplate, AlignedFace, HYPERSWAP_256_TEMPLATE,
    INSWAPPER_128_TEMPLATE, SimilarityTransform, estimate_similarity_transform,
    paste_back_warped_face, warp_affine_rgb_bilinear, warp_face_align,
};
pub use embedder::{
    ARCFACE_COMPONENT_NAME, ArcFaceConfig, ArcFaceEmbedder, ArcFaceResNet, IrBasicBlock,
    MultiRefConfig, MultiRefIdentity, PReLU, SeBlock, preprocess_arcface_112,
};
pub use occluder::{
    FaceOccluder, OccluderMaskConfig, build_landmark_hull_mask, combine_hull_and_occluder_mask,
};
pub use pipeline::{
    FaceSwapConfig, FaceSwapOutput, FaceSwapPipeline, SourceIdentity, SwappedFaceRecord,
    VideoFrameSwapOutput,
};
pub use swapper::{
    AdaInLatentSwapper, AdaInResBlock, AdaInSwapperConfig, AdaInSwapperNet,
    AlignedDiffusionRefiner, DiffusionFaceSwapBackend, FaceSwapBackend, FnAlignedDiffusionRefiner,
    SwapPolicy, WeightLicenseClass,
};
pub use temporal::{
    FaceTrack, TemporalFaceTracker, TemporalTrackerConfig, TrackedDetection,
};
