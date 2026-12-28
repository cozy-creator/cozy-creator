//! Shared cross-model stateless [`strassen::prelude::Ops`] VAE architectures lifted into [`crate`]
//! to eliminate cross-model crate dependencies:
//! - [`autoencoder_kl_net`]: Conv2d `AutoencoderKL` (SDXL `z = 4`) & `AutoencoderKLFlux2` (`z = 32`,
//!   BN stats, 2×2 patchify/unpatchify, asymmetric decoder channels, adaptive tiled encode/decode).
//! - [`qwen_image_net`]: `AutoencoderKLQwenImage21` (238-tensor RGBA 16× `z = 64`) and lone-frame
//!   `AutoencoderKLQwenImage` (194-tensor RGB 8× `z = 16`).

pub mod autoencoder_kl_net;
mod channels_last;
pub mod qwen_image_net;

use strassen::exec::WeightEncoding;
use strassen::prelude::{AuthorError, AuthorResult, Request};

/// The slot that holds an FP16 VAE's weights in BF16, for [`in_fp16_or_bf16`].
#[inline]
pub fn vae_bf16_fallback_slot(slot: &str) -> String {
    format!("{slot}_bf16")
}

/// What `run` makes on `slot`, a VAE. An FP16 one whose values outgrow the type, or that has a convolution cuDNN doesn't take in it,
/// runs again on its BF16 slot. `run` says beside its result whether it's finite.
pub(crate) async fn in_fp16_or_bf16<'r, T>(
    req: &mut Request<'r>,
    slot: &str,
    probe_key: &str,
    what: &str,
    run: impl AsyncFn(&mut Request<'r>, &str) -> AuthorResult<(T, bool)>,
) -> AuthorResult<T> {
    let not_finite = || AuthorError::InvalidOp { op: what.to_owned(), detail: "it produced values that aren't finite".into() };
    let failed = match run(req, slot).await {
        Ok((made, true)) => return Ok(made),
        Ok((_, false)) => not_finite(),
        Err(err) if err.is_declined() => err,
        Err(err) => return Err(err),
    };
    let fallback = vae_bf16_fallback_slot(slot);
    if req.weight_encoding(Some(slot), probe_key) != Some(WeightEncoding::F16)
        || req.weight_encoding(Some(&fallback), probe_key) != Some(WeightEncoding::Bf16)
    {
        return Err(failed);
    }
    tracing::warn!(slot, fallback = %fallback, "{what} in FP16: {failed}; it runs again in BF16");
    match run(req, &fallback).await? {
        (made, true) => Ok(made),
        (_, false) => Err(not_finite()),
    }
}

pub use autoencoder_kl_net::{
    AutoencoderKlConfig, VaeConfig, VaeVariant, autoencoder_kl_decode_ops,
    autoencoder_kl_encode_ops, decode_autoencoder_kl_nchw_adaptive, decode_flux2_tokens_adaptive,
    encode_autoencoder_kl_nchw_adaptive, encode_flux2_rgb_adaptive, flux2_latent_nchw_to_tokens,
    flux2_tokens_to_latent_nchw, flux2_vae_decode_tokens, flux2_vae_encode_tokens,
    mount_autoencoder_kl_slot,
};
pub use qwen_image_net::{
    DecodedImage, PixelFormat, QWEN_IMAGE_RGB_LATENTS_MEAN, QWEN_IMAGE_RGB_LATENTS_STD,
    QWEN2_VAE_ALPHA_NOISE_BAND, QWEN2_VAE_LATENTS_MEAN, QWEN2_VAE_LATENTS_STD,
    QWEN2_VAE_RMS_NORM_EPS, QWEN2_VAE_SCALE_FACTOR, QWEN2_VAE_TRANSPARENT_FRACTION_THRESHOLD,
    QwenImage21VaeConfig, QwenImageVaeConfig, QwenImageVaeVariant, mount_qwen_image_vae_fp16,
    postprocess_decoded_nchw_f32, qwen_image_vae_decode,
    qwen_image_vae_decode_packed_on_request, qwen_image_vae_decode_raw, qwen_image_vae_encode,
    qwen_image_vae_encode_moments, qwen_image_vae_encode_packed_on_request,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use strassen::author::{
        AuthorResult, MemoryWeightResolver, Ops, ProbeWeightResolver, WeightResolver,
        derive_manifest_from_graph,
    };
    use strassen::exec::{
        ElementwiseOp, ExecTarget, HardwareBudget, OpGraph, OpKind, TensorDesc, compile_plan_ladder_prepared,
        verify_schedule,
    };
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

    /// Weights in `enc` matching the exact shapes `graph` asks for.
    pub(super) fn sized_weights_with(
        graph: &OpGraph,
        enc: strassen::exec::WeightEncoding,
    ) -> MemoryWeightResolver {
        let mut r = MemoryWeightResolver::new();
        for w in derive_manifest_from_graph(graph, |_| false).unwrap().weights {
            let mut shape = w.shape.to_vec();
            // Checkpoints store the Qwen VAE's RMSNorm scale with the axes it broadcasts over.
            if w.key.ends_with(".gamma") {
                shape.resize(if w.key.ends_with(".norm.gamma") { 3 } else { 4 }, 1);
            }
            r.insert_shaped("model", w.key, shape, enc).unwrap();
        }
        r
    }

    /// `bf16` weights in the shapes `graph`, recorded without a checkpoint, asks for.
    pub(super) fn sized_weights(graph: &OpGraph) -> MemoryWeightResolver {
        sized_weights_with(graph, strassen::exec::WeightEncoding::Bf16)
    }

    /// Drive an immediately-ready CPU `strassen::author` future or `Pending` handle to completion in tests.
    pub(super) fn block_on_ready<F: std::future::IntoFuture>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut.into_future());
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        match std::future::Future::poll(fut.as_mut(), &mut cx) {
            std::task::Poll::Ready(v) => v,
            std::task::Poll::Pending => panic!("expected CPU strassen future to resolve synchronously"),
        }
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
        for (family, json, cfg, count) in [(
            "flux-3-klein",
            include_str!("../../../tensorfs-tools/families/flux-3-klein.json"),
            VaeConfig::flux_3_klein(),
            248,
        )] {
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

        for (family, json, cfg, count) in [(
            "qwen-image-2",
            include_str!("../../../tensorfs-tools/families/qwen-image-2.json"),
            QwenImageVaeConfig::qwen_image_21(),
            238,
        )] {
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

    /// cr-541: half a tensor lay between input and result of two of the encoder's merged GroupNorm + SiLU steps, and
    /// the kernel works on all groups at once.
    #[test]
    fn no_group_norm_of_the_encoder_writes_over_groups_it_still_reads() {
        let cfg = AutoencoderKlConfig::flux2();
        let x = [("x", TensorDesc::new(vec![1, cfg.in_channels, 512, 512], DType::Bf16, Layout::Nchw))];
        let record = |r: &dyn WeightResolver| Ops::record(&x, r, |ops, xs| autoencoder_kl_encode_ops(ops, xs[0], &cfg)).unwrap();
        let graph = record(&sized_weights(&record(&ProbeWeightResolver)));
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 40,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        // cuDNN's convolution keeps a second copy of input and result.
        let ladder = compile_plan_ladder_prepared(&graph, ExecTarget::Sm120, &budget, |node, _| {
            let bytes = |v| graph.value_desc(v).unwrap().byte_len().unwrap();
            Ok(if matches!(node.op, OpKind::Conv2d { .. }) { bytes(node.inputs[0]) + bytes(node.outputs[0]) } else { 0 })
        })
        .unwrap();
        let plan = ladder.primary().unwrap();
        verify_schedule(&graph, plan).unwrap();
        let merged = &plan.segment_opts[0].plan.fused_gn_silu;
        let (mut together, mut apart) = (0, 0);
        for (at, pair) in graph.nodes.windows(2).enumerate() {
            let [norm, silu] = pair else { unreachable!() };
            let silu_of_norm = matches!(silu.op, OpKind::Elementwise(ElementwiseOp::Silu)) && silu.inputs == norm.outputs;
            if !matches!(norm.op, OpKind::GroupNorm { .. }) || !silu_of_norm {
                continue;
            }
            let (input, result) = (plan.arena.value_slices[&norm.inputs[0]], plan.arena.value_slices[&silu.outputs[0]]);
            if input.overlaps_bytes(&result).unwrap() && input.offset != result.offset {
                assert!(!merged.contains_key(&at), "{}: {result:?} over {input:?}", norm.name);
                apart += 1;
            } else {
                assert!(merged.contains_key(&at), "{}", norm.name);
                together += 1;
            }
        }
        assert!(apart > 0 && together > apart, "{together} merged, {apart} not");
    }
}
