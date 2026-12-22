//! Shared cross-model VAE architectures lifted into [`crate`] to eliminate cross-model crate
//! dependencies:
//! - [`autoencoder_kl`]: Conv2d `AutoencoderKL` (SDXL `z = 4`) & `AutoencoderKLFlux2` (`z = 32`,
//!   BN stats, 2×2 patchify/unpatchify, asymmetric MOSS-Image `[96, 192, 384, 384]` decoder,
//!   overlap-tiled decode, and [`autoencoder_kl::Flux2Vae`] shared across `sdxl`, `flux-2`,
//!   `flux-3-klein`, `moss-image`, `fibo-2`, and `ideogram-4-6`).
//! - [`qwen_image`]: `AutoencoderKLQwenImage21` (238-tensor RGBA 16× `z = 64`) and lone-frame
//!   `AutoencoderKLQwenImage` (194-tensor RGB 8× `z = 16`, exact row-strip tiled decoder, shared
//!   across `qwen-image-2`, `krea-2`, and `anima`).
//! - [`hunyuan3d`]: Unified 3D Hunyuan VAE ([`HunyuanVae3d`]) covering `Hunyuan-Image-3`
//!   (`AutoencoderKLConv3D`, 280 tensors) and `Kandinsky-6` / `HunyuanVideo`
//!   (`AutoencoderKLHunyuanVideo`, 248 tensors).
//! - [`dcae`]: Apache/MIT `DC-AE-V` (`dc-ae-v-1.0-f32t4c32`, 340 tensors, `Hy-Nomas`).

pub mod audio_net;
pub mod autoencoder_kl;
pub mod autoencoder_kl_net;
pub mod dcae;
pub mod hunyuan3d;
pub mod qwen_image;
pub mod qwen_image_net;
pub mod video_3d_net;

use std::sync::Arc;

/// Canonical latent normalization/scaling descriptor for a model family's VAE (or pixel-space DiT).
#[derive(Debug, Clone, PartialEq)]
pub enum LatentScaling {
    /// Affine latent scaling `z_scaled = (z - shift_factor) * scaling_factor`.
    Affine {
        scaling_factor: f64,
        shift_factor: f64,
    },
    /// Checkpoint running-mean / running-var batch normalization on `patch_size × patch_size` patches.
    BatchNorm { eps: f32, patch_size: usize },
    /// Per-channel standardization `z_norm = (z - mean[c]) / std[c]`.
    ChannelMeanStd {
        mean: &'static [f32],
        std: &'static [f32],
    },
    /// Unscaled latent space (`scaling_factor = 1.0`, `shift_factor = 0.0`).
    Identity,
    /// Native pixel-space model with no VAE (e.g. `hidream-o1`).
    PixelSpace,
}

impl LatentScaling {
    pub const fn sdxl() -> Self {
        Self::Affine {
            scaling_factor: 0.13025,
            shift_factor: 0.0,
        }
    }
    pub const fn flux_2() -> Self {
        Self::BatchNorm {
            eps: 1e-4,
            patch_size: 2,
        }
    }
    pub const fn flux_3_klein() -> Self {
        Self::flux_2()
    }
    pub const fn fibo_2() -> Self {
        Self::flux_2()
    }
    pub const fn ideogram_4_6() -> Self {
        Self::flux_2()
    }
    pub const fn moss_image() -> Self {
        Self::flux_2()
    }
    pub const fn qwen_image_2() -> Self {
        Self::ChannelMeanStd {
            mean: &QWEN2_VAE_LATENTS_MEAN,
            std: &QWEN2_VAE_LATENTS_STD,
        }
    }
    pub const fn krea_2() -> Self {
        Self::ChannelMeanStd {
            mean: &QWEN_IMAGE_RGB_LATENTS_MEAN,
            std: &QWEN_IMAGE_RGB_LATENTS_STD,
        }
    }
    pub const fn anima() -> Self {
        Self::krea_2()
    }
    pub const fn hidream_o1() -> Self {
        Self::PixelSpace
    }
    pub const fn hunyuan_image_3() -> Self {
        Self::Affine {
            scaling_factor: HUNYUAN_IMAGE_3_VAE_SCALING_FACTOR,
            shift_factor: 0.0,
        }
    }
    pub const fn kandinsky_6() -> Self {
        Self::Affine {
            scaling_factor: HUNYUAN_VIDEO_VAE_SCALING_FACTOR,
            shift_factor: 0.0,
        }
    }
    pub const fn hy_nomas() -> Self {
        Self::Identity
    }
}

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

pub use audio_net::{
    AudioCausalityAxis, AudioVaeNetConfig, AudioVaeNormKind, audio_latents_patchify,
    audio_latents_unpatchify, audio_vae_decode, audio_vae_encode, audio_vae_encode_moments,
};
pub use autoencoder_kl::{
    DecodedFlux2Image, EncodedReferences, Flux2Vae, ReferencePrepPlan, VaeConfig, VaeDecoder,
    VaeDecoderModel, VaeEncoder, VaeEncoderModel, VaeExpectedTensor, VaeTileConfig, VaeVariant,
    check_finite_rgb, flux2_patchify_bn_f32, flux2_unpatchify_bn_f32, plan_reference_prep,
    prepare_reference_rgb,
};
pub use autoencoder_kl_net::{
    AutoencoderKlConfig, autoencoder_kl_decode, autoencoder_kl_decode_ops, autoencoder_kl_encode,
    autoencoder_kl_encode_moments, autoencoder_kl_encode_ops, decode_flux2_tokens_adaptive,
    encode_flux2_rgb_adaptive, flux2_latent_nchw_to_tokens, flux2_tokens_to_latent_nchw,
    flux2_vae_decode_tokens, flux2_vae_encode_tokens, mount_autoencoder_kl_slot,
};
pub use dcae::{
    DCAE_V_F32T4C32_TENSOR_COUNT, DcaeV, DcaeVConfig, DcaeVDecoder, DcaeVEncoder, DcaeVTileConfig,
    RmsNorm3d, pixel_shuffle_3d, pixel_unshuffle_3d,
};
pub use hunyuan3d::{
    HUNYUAN_IMAGE_3_VAE_SCALING_FACTOR, HUNYUAN_IMAGE_3_VAE_TENSOR_COUNT, HUNYUAN_VAE_TILE_LATENT,
    HUNYUAN_VAE_TILE_OVERLAP_LATENT, HUNYUAN_VIDEO_VAE_SCALING_FACTOR,
    HUNYUAN_VIDEO_VAE_TENSOR_COUNT, HunyuanVae3d, HunyuanVae3dConfig, HunyuanVae3dTileConfig,
    HunyuanVae3dVariant,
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
pub use qwen_image_net::{
    QwenImageVaeConfig, mount_qwen_image_vae_bf16, qwen_image_vae_decode,
    qwen_image_vae_decode_packed_on_request, qwen_image_vae_decode_raw, qwen_image_vae_encode,
    qwen_image_vae_encode_moments, qwen_image_vae_encode_packed_on_request,
};
pub use video_3d_net::{
    Hunyuan3dVaeConfig, hunyuan3d_vae_decode, hunyuan3d_vae_encode, hunyuan3d_vae_encode_moments,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_family_vae_presets_and_latent_scaling_descriptors_are_consistent() {
        assert_eq!(VaeConfig::flux_2(), VaeConfig::flux2());
        assert_eq!(VaeConfig::flux_3_klein(), VaeConfig::flux2());
        assert_eq!(VaeConfig::fibo_2(), VaeConfig::flux2());
        assert_eq!(VaeConfig::ideogram_4_6(), VaeConfig::flux2());
        assert_eq!(VaeConfig::moss_image(), VaeConfig::moss_flux2());
        assert_eq!(
            QwenImage21VaeConfig::qwen_image_2(),
            QwenImage21VaeConfig::qwen_image_21()
        );
        assert_eq!(
            QwenImage21VaeConfig::krea_2(),
            QwenImage21VaeConfig::qwen_image_rgb()
        );
        assert_eq!(
            QwenImage21VaeConfig::anima(),
            QwenImage21VaeConfig::qwen_image_rgb()
        );
        assert_eq!(
            HunyuanVae3dConfig::hunyuan_video(),
            HunyuanVae3dConfig::kandinsky_6()
        );
        assert_eq!(DcaeVConfig::hy_nomas(), DcaeVConfig::f32t4c32());

        assert_eq!(
            LatentScaling::sdxl(),
            LatentScaling::Affine {
                scaling_factor: 0.13025,
                shift_factor: 0.0
            }
        );
        assert_eq!(LatentScaling::flux_3_klein(), LatentScaling::flux_2());
        assert_eq!(LatentScaling::fibo_2(), LatentScaling::flux_2());
        assert_eq!(LatentScaling::ideogram_4_6(), LatentScaling::flux_2());
        assert_eq!(LatentScaling::moss_image(), LatentScaling::flux_2());
        assert_eq!(LatentScaling::anima(), LatentScaling::krea_2());
        assert_eq!(LatentScaling::hidream_o1(), LatentScaling::PixelSpace);
        assert_eq!(LatentScaling::hy_nomas(), LatentScaling::Identity);
        assert!(
            matches!(LatentScaling::qwen_image_2(), LatentScaling::ChannelMeanStd { mean, std } if mean.len() == 64 && std.len() == 64)
        );
        assert!(
            matches!(LatentScaling::hunyuan_image_3(), LatentScaling::Affine { scaling_factor, .. } if (scaling_factor - HUNYUAN_IMAGE_3_VAE_SCALING_FACTOR).abs() < 1e-9)
        );
        assert!(
            matches!(LatentScaling::kandinsky_6(), LatentScaling::Affine { scaling_factor, .. } if (scaling_factor - HUNYUAN_VIDEO_VAE_SCALING_FACTOR).abs() < 1e-9)
        );
    }
}
