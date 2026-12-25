//! Targeted mathematical & structural invariants for SeedVR2 7B on Strassen v2.

use std::sync::Arc;

use strassen::SmArch;
use strassen::author::CheckpointWeightStore;
use strassen::engine::Engine;
use strassen::prelude::*;
use strassen_model::{HostAuthorSession, LocalRunHarness};

use crate::color::{ColorCorrection, correct_frame_chw};
use crate::config::{
    SEEDVR2_DIT_EXPECTED_TENSOR_COUNT, SEEDVR2_VAE_EXPECTED_TENSOR_COUNT, SeedVr2Config,
};
use crate::dit::{build_window_plan, dit_precompute_static};
use crate::entrypoints::{package, populate_synthetic_seedvr2_weights};
use crate::pipeline::{
    AspectRatio, Resolution, RestoreOptions, RgbFrame, blend_overlapping_frames, extend_frames,
    output_sizes, picture_size, restore_window,
};

#[test]
fn canonical_weight_specs_match_exact_1128_and_250_counts() {
    let cfg = SeedVr2Config::canonical();
    cfg.validate().unwrap();
    let dit_specs = cfg.dit.weight_specs(DType::Bf16).unwrap();
    let vae_specs = cfg.vae.weight_specs(DType::Fp16).unwrap();
    assert_eq!(dit_specs.len(), SEEDVR2_DIT_EXPECTED_TENSOR_COUNT);
    assert_eq!(vae_specs.len(), SEEDVR2_VAE_EXPECTED_TENSOR_COUNT);
    let dit_u: std::collections::BTreeSet<&str> = dit_specs.iter().map(|(k, _, _)| k.as_str()).collect();
    let vae_u: std::collections::BTreeSet<&str> = vae_specs.iter().map(|(k, _, _)| k.as_str()).collect();
    assert_eq!(dit_u.len(), SEEDVR2_DIT_EXPECTED_TENSOR_COUNT);
    assert_eq!(vae_u.len(), SEEDVR2_VAE_EXPECTED_TENSOR_COUNT);
}

#[test]
fn window_plan_bijection_and_per_window_rope_invariants() {
    let cfg = SeedVr2Config::canonical();
    for shifted in [false, true] {
        // 1080p latent patch grid (t=5, ph=68, pw=120) -> exercises non-uniform shifted windows.
        let plan = build_window_plan([5, 68, 120], &cfg.dit, shifted);
        let n = 5 * 68 * 120;
        assert_eq!(plan.fwd_rows.len(), n);
        assert_eq!(plan.inv_rows.len(), n);
        for i in 0..n {
            assert_eq!(plan.fwd_rows[plan.inv_rows[i] as usize] as usize, i);
        }
        let sum_runs: usize = plan.runs.iter().map(|&(c, l)| c * l).sum();
        assert_eq!(sum_runs, n);
        // Unrotated dims 30..64 must have cos=1, sin=0.
        let half = cfg.dit.head_dim / 2;
        for k in 30..half {
            assert_eq!(plan.cos_f32[k], 1.0);
            assert_eq!(plan.sin_f32[k], 0.0);
        }
    }
}

#[test]
fn geometry_temporal_extend_blend_and_color_invariants() {
    assert_eq!(
        output_sizes(480, 270, Resolution::Hd1080p, None).unwrap(),
        ((1920, 1080), (1920, 1080))
    );
    assert_eq!(
        output_sizes(480, 480, Resolution::Hd1080p, Some(AspectRatio::Ratio16x9)).unwrap(),
        ((1080, 1080), (1920, 1080))
    );
    assert_eq!(picture_size(225, 225, Resolution::Uhd2160p).unwrap(), (2160, 2160));
    assert_eq!(picture_size(900, 1600, Resolution::Uhd2160p).unwrap(), (2160, 3840));
    assert_eq!(extend_frames(&[0, 1, 2], 2, false), vec![0, 1, 2, 1, 0]);
    assert_eq!(extend_frames(&[0, 1, 2], 2, true), vec![2, 1, 0, 1, 2]);
    assert_eq!(extend_frames(&[7], 3, false), vec![7, 7, 7, 7]);

    let a = vec![RgbFrame::new(2, 2, vec![0; 12]).unwrap(); 3];
    let b = vec![RgbFrame::new(2, 2, vec![200; 12]).unwrap(); 3];
    let blended = blend_overlapping_frames(&a, &b);
    assert_eq!(blended[0].rgb[0], 0);
    assert_eq!(blended[1].rgb[0], 100);
    assert_eq!(blended[2].rgb[0], 200);

    // Constant frame is preserved under all 6 colour correction methods.
    let c = vec![0.25_f32; 3 * 16 * 16];
    for m in [
        ColorCorrection::None,
        ColorCorrection::Wavelet,
        ColorCorrection::Lab,
        ColorCorrection::Adain,
        ColorCorrection::Hsv,
        ColorCorrection::WaveletAdaptive,
    ] {
        let out = correct_frame_chw(&c, &c, 16, 16, m);
        assert!(
            out.iter().all(|&v| (v - 0.25).abs() < 1e-2),
            "constant frame drifted under {m:?}"
        );
    }

    let pkg = package();
    assert_eq!(pkg.spec().id, "_/seedvr2");
    assert_eq!(pkg.entrypoints.len(), 2);
}

#[test]
fn tiny_end_to_end_restore_window_cpu_and_causal_slicing() {
    let cfg = SeedVr2Config::tiny_test();
    let store = Arc::new(CheckpointWeightStore::new().with_strict_slots(true));
    populate_synthetic_seedvr2_weights(&store, &cfg, 42).unwrap();

    let eng = Engine::cpu(SmArch::Sm120);
    let mut host = HostAuthorSession::open_for_cpu_test(Arc::clone(&eng), None, store).unwrap();
    let mut harness = LocalRunHarness::new().with_engine(eng);
    let mut env = harness.env();

    // 6 frames -> padded to 9 frames -> exercises causal slicing on BOTH encode (5 + 4) AND decode (2 + 1)!
    let frames: Vec<RgbFrame> = (0..6usize)
        .map(|f| {
            RgbFrame::new(
                16,
                16,
                (0..(16 * 16 * 3))
                    .map(|i| ((i * 17 + f * 37) % 256) as u8)
                    .collect(),
            )
            .unwrap()
        })
        .collect();

    let cfg_c = cfg.clone();
    let out = host
        .run_request(&mut env, 1, move |req| {
            Box::pin(async move {
                let st = dit_precompute_static(req, &cfg_c.dit, DType::Bf16).await?;
                restore_window(
                    req,
                    &cfg_c,
                    &st,
                    &frames,
                    16,
                    16,
                    RestoreOptions {
                        seed: 42,
                        color_correction: ColorCorrection::Adain,
                        input_noise_scale: 0.0,
                        latent_noise_scale: 0.0,
                    },
                    DType::Bf16,
                )
                .await
            })
        })
        .expect("tiny SeedVR2 restore_window CPU");

    assert_eq!(out.len(), 6);
    assert_eq!(out[0].width, 16);
    assert_eq!(out[0].height, 16);
}

#[test]
fn prepare_upscale_image_sets_single_image_rgba_contract_and_migrated_config_deserializes() {
    use cozy_plugin_spec::ImageFormat;
    use strassen_model::PrepareMeta;

    let pkg = package();
    let hints = pkg
        .prepare_invocation(
            "upscale_image",
            serde_json::json!({
                "image": "img0",
                "resolution": "1080p",
                "seed": 42,
            }),
            &PrepareMeta::default(),
            None,
        )
        .expect("prepare upscale_image");
    assert!(
        hints.output_meta.single_image_result,
        "upscale_image must set single_image_result=true for AppOutputs::SingleImage spooling"
    );
    assert!(
        hints.output_meta.has_alpha,
        "upscale_image must advertise has_alpha=true for RGBA preservation (xs-288)"
    );
    assert_eq!(hints.output_meta.format, ImageFormat::Png);

    // Partial cozytensors/2 synthesized configs must deserialize cleanly via #[serde(default)].
    let partial_dit: crate::config::SeedVr2DitConfig = serde_json::from_value(serde_json::json!({
        "vid_in_channels": 9,
        "vid_out_channels": 4,
        "vid_dim": 128,
        "txt_in_dim": 64,
        "txt_dim": 128,
        "sinusoidal_dim": 32,
        "emb_dim": 768,
        "heads": 2,
        "head_dim": 64,
        "expand_ratio": 2,
        "num_layers": 2,
        "rope_freq_count": 5
    }))
    .expect("deserialize partial SeedVr2DitConfig");
    partial_dit.validate().unwrap();
    assert_eq!(partial_dit.patch_size, [1, 2, 2]);
    assert_eq!(partial_dit.window, [4, 3, 3]);

    let partial_vae: crate::config::SeedVr2VaeConfig = serde_json::from_value(serde_json::json!({
        "latent_channels": 4,
        "block_out_channels": [8, 16, 16, 16],
        "layers_per_block": 1,
        "norm_num_groups": 4,
        "scaling_factor": 0.9152
    }))
    .expect("deserialize partial SeedVr2VaeConfig");
    partial_vae.validate().unwrap();
    assert_eq!(partial_vae.in_channels, 3);
    assert_eq!(partial_vae.out_channels, 3);
}
