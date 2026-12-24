//! Shared cross-model VAE architectures lifted into [`crate`] to eliminate cross-model crate
//! dependencies:
//! - [`autoencoder_kl`]: Conv2d `AutoencoderKL` (SDXL `z = 4`) & `AutoencoderKLFlux2` (`z = 32`,
//!   BN stats, 2×2 patchify/unpatchify, asymmetric MOSS-Image `[96, 192, 384, 384]` decoder)
//!   configuration and reference-image preparation; [`autoencoder_kl_net`] is the network.
//! - [`qwen_image`]: `AutoencoderKLQwenImage21` (238-tensor RGBA 16× `z = 64`) and lone-frame
//!   `AutoencoderKLQwenImage` (194-tensor RGB 8× `z = 16`) configuration and pixel conversion;
//!   [`qwen_image_net`] is the network.
//! - [`hunyuan3d`]: 3D Hunyuan VAE configuration for `Hunyuan-Image-3` (`AutoencoderKLConv3D`,
//!   280 tensors) and `Kandinsky-6` / `HunyuanVideo` (`AutoencoderKLHunyuanVideo`, 248 tensors);
//!   [`video_3d_net`] is the network.

pub mod audio_net;
pub mod autoencoder_kl;
pub mod autoencoder_kl_net;
pub mod hunyuan3d;
pub mod qwen_image;
pub mod qwen_image_net;
pub mod video_3d_net;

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

pub use audio_net::{AudioCausalityAxis, AudioVaeNetConfig, AudioVaeNormKind, audio_latents_patchify, audio_latents_unpatchify, audio_vae_decode, audio_vae_encode, audio_vae_encode_moments};
pub use autoencoder_kl::{ReferencePrepPlan, VaeConfig, VaeVariant, flux2_patchify_bn_f32, flux2_unpatchify_bn_f32, plan_reference_prep, prepare_reference_rgb};
pub use autoencoder_kl_net::{AutoencoderKlConfig, autoencoder_kl_decode_ops, autoencoder_kl_encode_ops, decode_flux2_tokens_adaptive, encode_flux2_rgb_adaptive, flux2_latent_nchw_to_tokens, flux2_tokens_to_latent_nchw, flux2_vae_decode_tokens, flux2_vae_encode_tokens, mount_autoencoder_kl_slot};
pub use hunyuan3d::{HUNYUAN_IMAGE_3_VAE_SCALING_FACTOR, HUNYUAN_IMAGE_3_VAE_TENSOR_COUNT, HUNYUAN_VIDEO_VAE_SCALING_FACTOR, HUNYUAN_VIDEO_VAE_TENSOR_COUNT, HunyuanVae3dConfig, HunyuanVae3dVariant};
pub use qwen_image::{DecodedImage, PixelFormat, QWEN_IMAGE_RGB_EXPECTED_VAE_TENSORS, QWEN_IMAGE_RGB_LATENTS_MEAN, QWEN_IMAGE_RGB_LATENTS_STD, QWEN2_EXPECTED_VAE_TENSORS, QWEN2_VAE_ALPHA_NOISE_BAND, QWEN2_VAE_LATENTS_MEAN, QWEN2_VAE_LATENTS_STD, QWEN2_VAE_RMS_NORM_EPS, QWEN2_VAE_SCALE_FACTOR, QWEN2_VAE_TRANSPARENT_FRACTION_THRESHOLD, QwenImage21VaeConfig, QwenImageVaeVariant, postprocess_decoded_nchw_f32, validate_vae_dtype, validate_vae_dtype_for_config};
pub use qwen_image_net::{QwenImageVaeConfig, mount_qwen_image_vae_bf16, qwen_image_vae_decode, qwen_image_vae_decode_packed_on_request, qwen_image_vae_decode_raw, qwen_image_vae_encode, qwen_image_vae_encode_moments, qwen_image_vae_encode_packed_on_request};
pub use video_3d_net::{Hunyuan3dVaeConfig, hunyuan3d_vae_decode, hunyuan3d_vae_encode, hunyuan3d_vae_encode_moments};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use strassen::author::{
        AuthorResult, MemoryWeightResolver, Net, Ops, ProbeWeightResolver,
        derive_manifest_from_graph,
    };
    use strassen::exec::{OpGraph, TensorDesc};
    use strassen::{DType, Layout};

    use super::*;

    /// `(key, shape without unit dimensions)` of every VAE tensor of one published checkpoint.
    fn checkpoint_tensors(family_json: &str) -> BTreeMap<String, Vec<usize>> {
        let root: serde_json::Value = serde_json::from_str(family_json).unwrap();
        root["components"]["vae"]["keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| {
                let dims = entry[1].as_array().unwrap().iter();
                let shape = dims.map(|d| d.as_u64().unwrap() as usize).filter(|&d| d != 1);
                (entry[0].as_str().unwrap().to_owned(), shape.collect())
            })
            .collect()
    }

    /// `bf16` weights in the shapes `graph`, recorded without a checkpoint, asks for.
    pub(super) fn sized_weights(graph: &OpGraph) -> MemoryWeightResolver {
        let mut r = MemoryWeightResolver::new();
        for w in derive_manifest_from_graph(graph, |_| false).unwrap().weights {
            let mut shape = w.shape.to_vec();
            // Checkpoints store the Qwen VAE's RMSNorm scale with the axes it broadcasts over.
            if w.key.ends_with(".gamma") {
                shape.resize(if w.key.ends_with(".norm.gamma") { 3 } else { 4 }, 1);
            }
            r.insert_bf16("model", w.key, shape).unwrap();
        }
        r
    }

    /// Tensors one network reads, recorded without a checkpoint.
    fn network_tensors(
        input: &[usize],
        record: impl FnOnce(&[(&str, TensorDesc)]) -> AuthorResult<OpGraph>,
    ) -> BTreeMap<String, Vec<usize>> {
        let layout = if input.len() == 4 { Layout::Nchw } else { Layout::Contiguous };
        let desc = TensorDesc::new(input.to_vec(), DType::Bf16, layout);
        let graph = record(&[("x", desc)]).unwrap();
        derive_manifest_from_graph(&graph, |_| false)
            .unwrap()
            .weights
            .into_iter()
            .map(|w| (w.key, w.shape.iter().copied().filter(|&d| d != 1).collect()))
            .collect()
    }

    #[test]
    fn vae_networks_read_exactly_the_tensors_of_the_published_checkpoints() {
        for (family, json, cfg, count) in [
            ("sdxl", include_str!("../../../tensorfs-tools/families/sdxl.json"), VaeConfig::sdxl(), 248),
            ("flux-2", include_str!("../../../tensorfs-tools/families/flux-2.json"), VaeConfig::flux2(), 248),
            ("moss", include_str!("../../../tensorfs-tools/families/moss.json"), VaeConfig::moss_flux2(), 248),
        ] {
            let cfg = AutoencoderKlConfig::try_from(&cfg).unwrap();
            let mut want = checkpoint_tensors(json);
            // Batch-norm statistics are applied to the tokens, outside the encoder and decoder.
            want.retain(|k, _| !k.starts_with("bn."));
            assert_eq!(want.len(), count, "{family}");
            let mut got = network_tensors(&[1, cfg.in_channels, 32, 32], |x| {
                Ops::record(x, &ProbeWeightResolver, |ops, xs| autoencoder_kl_encode_ops(ops, xs[0], &cfg))
            });
            got.extend(network_tensors(&[1, cfg.latent_channels, 4, 4], |x| {
                Ops::record(x, &ProbeWeightResolver, |ops, xs| autoencoder_kl_decode_ops(ops, xs[0], &cfg))
            }));
            assert_eq!(got, want, "{family}");
        }

        for (family, json, cfg, count) in [
            (
                "qwen-image-2",
                include_str!("../../../tensorfs-tools/families/qwen-image-2.json"),
                QwenImageVaeConfig::qwen_image_21(),
                QWEN2_EXPECTED_VAE_TENSORS,
            ),
            (
                "krea-2",
                include_str!("../../../tensorfs-tools/families/krea-2.json"),
                QwenImageVaeConfig::qwen_image_rgb(),
                QWEN_IMAGE_RGB_EXPECTED_VAE_TENSORS,
            ),
        ] {
            let mut want = checkpoint_tensors(json);
            assert_eq!(want.len(), count, "{family}");
            // The convolutions over time, which a single image doesn't use.
            want.retain(|k, _| !k.contains(".time_conv."));
            let mut got = network_tensors(&[1, cfg.in_channels, 32, 32], |x| {
                Ops::record(x, &ProbeWeightResolver, |ops, xs| qwen_image_vae_encode(ops, xs[0], &cfg))
            });
            got.extend(network_tensors(&[1, cfg.z_dim, 2, 2], |x| {
                Ops::record(x, &ProbeWeightResolver, |ops, xs| qwen_image_vae_decode(ops, xs[0], &cfg))
            }));
            assert_eq!(got, want, "{family}");
        }

        let cfg = Hunyuan3dVaeConfig::kandinsky_6();
        let want = checkpoint_tensors(include_str!("../../../tensorfs-tools/families/kandinsky-6.json"));
        assert_eq!(want.len(), HUNYUAN_VIDEO_VAE_TENSOR_COUNT);
        let mut got = network_tensors(&[1, cfg.in_channels, 5, 16, 16], |x| {
            Net::record(x, &ProbeWeightResolver, |net, xs| hunyuan3d_vae_encode(net, xs[0], &cfg))
        });
        got.extend(network_tensors(&[1, cfg.latent_channels, 2, 2, 2], |x| {
            Net::record(x, &ProbeWeightResolver, |net, xs| hunyuan3d_vae_decode(net, xs[0], &cfg))
        }));
        assert_eq!(got, want, "kandinsky-6");
    }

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
