//! Shared Conv2d `AutoencoderKL` (SDXL `z=4`) & `AutoencoderKLFlux2` (`z=32`) VAE re-exports.
//!
//! The canonical implementation lives in [`strassen_components::vae::autoencoder_kl`]; this
//! module re-exports its public surface for source compatibility with `sdxl` and downstream
//! callers.

#[cfg(any(feature = "cuda", feature = "metal"))]
pub use strassen_components::vae::autoencoder_kl::gpu;
pub use strassen_components::vae::autoencoder_kl::{
    DecodedFlux2Image, EncodedReferences, Flux2Vae, VaeConfig, VaeDecoder, VaeDecoderModel,
    VaeEncoder, VaeEncoderModel, VaeExpectedTensor, VaeTileConfig, VaeVariant, check_finite_rgb,
    flux2_patchify_bn_f32, flux2_unpatchify_bn_f32,
};
