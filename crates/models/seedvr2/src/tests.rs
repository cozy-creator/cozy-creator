//! Targeted mathematical & structural invariants for SeedVR2 7B on Strassen v2.

use strassen::prelude::*;
use strassen_media::aspect::{CanvasOrientation, ResolutionTier, fit_video_canvas, picture_size};
use strassen_media::color::{ColorCorrection, correct_frame_chw_f32};
use strassen_media::image::RgbImage;
use strassen_media::tiling::{TemporalFadeMode, crossfade_rgb8_overlap, mirror_extend_slice};

use crate::config::{
    SEEDVR2_DIT_EXPECTED_TENSOR_COUNT, SEEDVR2_VAE_EXPECTED_TENSOR_COUNT, SeedVr2Config,
};
use crate::dit::build_window_plan;
use crate::entrypoints::package;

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
        fit_video_canvas(
            480,
            270,
            ResolutionTier::R1080p,
            None,
            CanvasOrientation::FixedLandscape
        )
        .unwrap(),
        ((1920, 1080), (1920, 1080))
    );
    assert_eq!(
        fit_video_canvas(
            480,
            480,
            ResolutionTier::R1080p,
            Some((16, 9)),
            CanvasOrientation::FixedLandscape
        )
        .unwrap(),
        ((1080, 1080), (1920, 1080))
    );
    assert_eq!(picture_size(225, 225, ResolutionTier::R2160p).unwrap(), (2160, 2160));
    assert_eq!(picture_size(900, 1600, ResolutionTier::R2160p).unwrap(), (2160, 3840));
    assert_eq!(mirror_extend_slice(&[0, 1, 2], 2, false), vec![0, 1, 2, 1, 0]);
    assert_eq!(mirror_extend_slice(&[0, 1, 2], 2, true), vec![2, 1, 0, 1, 2]);
    assert_eq!(mirror_extend_slice(&[7], 3, false), vec![7, 7, 7, 7]);

    let a = vec![RgbImage::new(2, 2, vec![0; 12]).unwrap(); 3];
    let b = vec![RgbImage::new(2, 2, vec![200; 12]).unwrap(); 3];
    let blended = crossfade_rgb8_overlap(&a, &b, TemporalFadeMode::HannThird).unwrap();
    assert_eq!(blended[0].data[0], 0);
    assert_eq!(blended[1].data[0], 100);
    assert_eq!(blended[2].data[0], 200);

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
        let out = correct_frame_chw_f32(&c, &c, 16, 16, m);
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

    // v2 headers deserialize cleanly while legacy v1 headers are refused loudly.
    use std::collections::BTreeMap;
    use tensorfs::format::{
        COZY_ARCH_SEEDVR2_DIT, COZY_ARCH_SEEDVR2_VAE, ClassRef, Component, ComponentV2, Header,
        Metadata, V2_REQUIRED_ERROR,
    };
    let dit_comp = Component {
        name: crate::config::DIT_COMPONENT_NAME.into(),
        class: ClassRef::default(),
        config: serde_json::to_value(&partial_dit)
            .unwrap()
            .as_object()
            .unwrap()
            .clone(),
        tensors: Vec::new(),
        assets: BTreeMap::new(),
        config_file: None,
    };
    let vae_comp = Component {
        name: crate::config::VAE_COMPONENT_NAME.into(),
        class: ClassRef::default(),
        config: serde_json::to_value(&partial_vae)
            .unwrap()
            .as_object()
            .unwrap()
            .clone(),
        tensors: Vec::new(),
        assets: BTreeMap::new(),
        config_file: None,
    };
    let v1 = Header::new(
        Vec::new(),
        None,
        vec![dit_comp.clone(), vae_comp.clone()],
        Metadata::new(),
    )
    .unwrap();
    assert!(
        crate::config::SeedVr2DitConfig::from_v2_header(&v1)
            .unwrap_err()
            .to_string()
            .contains(V2_REQUIRED_ERROR)
    );
    assert!(
        crate::config::SeedVr2VaeConfig::from_v2_header(&v1)
            .unwrap_err()
            .to_string()
            .contains(V2_REQUIRED_ERROR)
    );
    let v2 = Header::new_v2(
        Vec::new(),
        None,
        vec![
            ComponentV2 {
                component: dit_comp,
                arch: COZY_ARCH_SEEDVR2_DIT.into(),
                groups: BTreeMap::new(),
                tensor_groups: Vec::new(),
            },
            ComponentV2 {
                component: vae_comp,
                arch: COZY_ARCH_SEEDVR2_VAE.into(),
                groups: BTreeMap::new(),
                tensor_groups: Vec::new(),
            },
        ],
        Metadata::new(),
    )
    .unwrap();
    assert_eq!(
        crate::config::SeedVr2DitConfig::from_v2_header(&v2).unwrap(),
        (crate::config::DIT_COMPONENT_NAME.into(), partial_dit)
    );
    assert_eq!(
        crate::config::SeedVr2VaeConfig::from_v2_header(&v2).unwrap(),
        (crate::config::VAE_COMPONENT_NAME.into(), partial_vae)
    );
}
