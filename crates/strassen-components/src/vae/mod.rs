//! Shared cross-model VAE architectures lifted into [`crate`] to eliminate cross-model crate
//! dependencies:
//! - [`autoencoder_kl`]: Conv2d `AutoencoderKL` (SDXL `z = 4`) & `AutoencoderKLFlux2` (`z = 32`,
//!   BN stats, 2×2 patchify/unpatchify, asymmetric MOSS-Image `[96, 192, 384, 384]` decoder,
//!   overlap-tiled decode, CUDA [`autoencoder_kl::gpu`] runner, and [`autoencoder_kl::Flux2Vae`]
//!   shared across `sdxl`, `flux-2`, `flux-3-klein`, `moss-image`, and `fibo-2`).
//! - [`qwen_image`]: `AutoencoderKLQwenImage21` (238-tensor RGBA 16× `z = 64`) and lone-frame
//!   `AutoencoderKLQwenImage` (194-tensor RGB 8× `z = 16`, exact row-strip tiled decoder, shared
//!   across `qwen-image-2`, `krea-2`, and `anima`).

pub mod autoencoder_kl;
pub mod qwen_image;

use std::sync::Arc;

/// Canonical [`strassen_model::WeightSlots`] shared-resource key for a host-pooled [`Flux2Vae`].
pub const SHARED_FLUX2_VAE_RESOURCE_KEY: &str = "shared_flux2_vae";

/// Host-pooled [`Flux2Vae`] + owning [`strassen::Engine`] passed into migrated plugins via
/// `WeightSlots::insert_resource(SHARED_FLUX2_VAE_RESOURCE_KEY, ...)`.
#[derive(Clone)]
pub struct SharedFlux2VaeHandle {
    pub vae: Arc<Flux2Vae>,
    pub engine: Arc<strassen::Engine>,
}

impl std::fmt::Debug for SharedFlux2VaeHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedFlux2VaeHandle")
            .field("config", &self.vae.config)
            .finish()
    }
}

#[cfg(any(feature = "cuda", feature = "metal"))]
pub use autoencoder_kl::gpu;
pub use autoencoder_kl::{
    DecodedFlux2Image, EncodedReferences, Flux2Vae, ReferencePrepPlan, VaeConfig, VaeDecoder,
    VaeDecoderModel, VaeEncoder, VaeEncoderModel, VaeExpectedTensor, VaeTileConfig, VaeVariant,
    check_finite_rgb, flux2_patchify_bn_f32, flux2_unpatchify_bn_f32, plan_reference_prep,
    prepare_reference_rgb,
};
pub use qwen_image::{
    DecodedImage, PixelFormat, QWEN_IMAGE_RGB_EXPECTED_VAE_TENSORS, QWEN_IMAGE_RGB_LATENTS_MEAN,
    QWEN_IMAGE_RGB_LATENTS_STD, QWEN2_EXPECTED_VAE_TENSORS, QWEN2_VAE_ALPHA_NOISE_BAND,
    QWEN2_VAE_DEFAULT_STRIP_BUDGET_BYTES, QWEN2_VAE_LATENTS_MEAN, QWEN2_VAE_LATENTS_STD,
    QWEN2_VAE_RMS_NORM_EPS, QWEN2_VAE_SCALE_FACTOR, QWEN2_VAE_TRANSPARENT_FRACTION_THRESHOLD,
    QwenImage2VaeMetadata, QwenImage21Vae, QwenImage21VaeConfig, QwenImageVaeVariant,
    RowStripConfig, VaeRowStripPlan, VaeRowStripStage, avg_down_3d_lone_frame,
    denormalize_latents_nchw, dup_up_3d_lone_frame, normalize_latents_nchw, pack_latents,
    postprocess_decoded_nchw_f32, postprocess_decoded_tensor, preprocess_rgba8_to_nchw_f32,
    unpack_latents, validate_vae_dtype, validate_vae_dtype_for_config,
};
