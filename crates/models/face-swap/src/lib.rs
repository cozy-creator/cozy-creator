//! Post-gen Face Swap & Identity Lock crate on `strassen::v1` (`cozy-creator#4347`, Phase 2).
//!
//! Builds directly on [`face_detailer`] (zero code duplication, zero new external crates) with
//! strict `#![forbid(unsafe_code)]`, `#![deny(unreachable_pub)]`, and competing swap backends:
//! - [`align`]: Closed-form FP64 5-point Umeyama 2D similarity alignment, canonical `112`/`128`/`256`
//!   templates, bilinear forward warp, analytical inverse, and feathered inverse-warp paste-back.
//! - [`embedder`]: Native Strassen **IR-SE50 / ArcFace-50** (and compact ResNet-18 / tiny) 512-D
//!   L2-normalized face identity encoder implementing [`face_detailer::FaceEmbedder`], plus
//!   outlier-rejecting [`MultiRefIdentity`].
//! - [`occluder`]: Smooth anatomical landmark-hull blending masks in aligned crop space with
//!   optional learned [`FaceOccluder`] multiplication (preserving glasses, hands, microphones, hair).
//! - [`swapper`]: Pluggable [`FaceSwapBackend`] with two competing native implementations:
//!   [`DiffusionFaceSwapBackend`] and [`AdaInLatentSwapper`] (native Strassen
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
pub mod plugin;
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
pub use plugin::{
    BoundFaceComponent, DEFAULT_EXTRACT_TARGET_SIZE, DEFAULT_FACE_LOCK_STRENGTH,
    DEFAULT_FACE_REFINE_STRENGTH, DEFAULT_MAX_CROPS_PER_REFERENCE, DEFAULT_MAX_FACE_AREA_FRACTION,
    DEFAULT_MAX_FACES, DEFAULT_MAX_TOTAL_CROPS, FaceExtractInputs, FaceIdentityBindings,
    FaceIdentityEntrypoint, FaceIdentityMode, FaceIdentityPlugin, FaceIdentityPostPassOptions,
    FaceIdentityPostPassResult, FaceIdentitySession, FaceRefineInputs, FaceSwapInputs,
    LoadedFaceIdentityModels, MAX_ALLOWED_FACES, ReferenceGuidedTileRefiner,
    augment_reference_rgb_with_face_crops, build_face_identity_dry_run_tape,
    extract_face_identity_bindings, infer_adain_swapper_config_from_component,
    infer_arcface_config_from_component, looks_like_adain_swapper_component,
    looks_like_arcface_component, run_face_lock_pass, run_face_lock_video_pass,
    run_face_refine_pass,
};
pub use swapper::{
    AdaInLatentSwapper, AdaInResBlock, AdaInSwapperConfig, AdaInSwapperNet,
    AlignedDiffusionRefiner, DiffusionFaceSwapBackend, FaceSwapBackend, FnAlignedDiffusionRefiner,
};
pub use temporal::{
    FaceTrack, TemporalFaceTracker, TemporalTrackerConfig, TrackedDetection,
};
