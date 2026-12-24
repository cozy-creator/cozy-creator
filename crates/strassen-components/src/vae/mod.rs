//! Shared cross-model stateless [`strassen::prelude::Ops`] VAE architectures lifted into [`crate`]
//! to eliminate cross-model crate dependencies:
//! - [`autoencoder_kl_net`]: Conv2d `AutoencoderKL` (SDXL `z = 4`) & `AutoencoderKLFlux2` (`z = 32`,
//!   BN stats, 2×2 patchify/unpatchify, asymmetric decoder channels, adaptive tiled encode/decode).
//! - [`qwen_image_net`]: `AutoencoderKLQwenImage21` (238-tensor RGBA 16× `z = 64`) and lone-frame
//!   `AutoencoderKLQwenImage` (194-tensor RGB 8× `z = 16`).

pub mod autoencoder_kl_net;
pub mod qwen_image_net;

pub use autoencoder_kl_net::{
    AutoencoderKlConfig, VaeConfig, VaeVariant, autoencoder_kl_decode_ops,
    autoencoder_kl_encode_ops, decode_flux2_tokens_adaptive, encode_flux2_rgb_adaptive,
    flux2_latent_nchw_to_tokens, flux2_tokens_to_latent_nchw, flux2_vae_decode_tokens,
    flux2_vae_encode_tokens, mount_autoencoder_kl_slot,
};
pub use qwen_image_net::{
    DecodedImage, PixelFormat, QWEN_IMAGE_RGB_LATENTS_MEAN, QWEN_IMAGE_RGB_LATENTS_STD,
    QWEN2_VAE_ALPHA_NOISE_BAND, QWEN2_VAE_LATENTS_MEAN, QWEN2_VAE_LATENTS_STD,
    QWEN2_VAE_RMS_NORM_EPS, QWEN2_VAE_SCALE_FACTOR, QWEN2_VAE_TRANSPARENT_FRACTION_THRESHOLD,
    QwenImage21VaeConfig, QwenImageVaeConfig, QwenImageVaeVariant, mount_qwen_image_vae_bf16,
    postprocess_decoded_nchw_f32, qwen_image_vae_decode,
    qwen_image_vae_decode_packed_on_request, qwen_image_vae_decode_raw, qwen_image_vae_encode,
    qwen_image_vae_encode_moments, qwen_image_vae_encode_packed_on_request,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use strassen::author::{
        AuthorResult, MemoryWeightResolver, Ops, ProbeWeightResolver,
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
                238,
            ),
            (
                "krea-2",
                include_str!("../../../tensorfs-tools/families/krea-2.json"),
                QwenImageVaeConfig::qwen_image_rgb(),
                194,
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
    }

    #[test]
    fn model_family_vae_presets_are_consistent() {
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
    }
}
