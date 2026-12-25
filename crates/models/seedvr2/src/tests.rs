//! Targeted mathematical & structural invariants for SeedVR2 7B on Strassen v2.

use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::pipeline::OperationId;
use strassen::author::{AuthorSession, RequestSpec};
use strassen::exec::planner::HardwareBudget;
use strassen::{Engine, SmArch};
use strassen_media::aspect::{CanvasOrientation, ResolutionTier, fit_video_canvas, picture_size};
use strassen_media::color::{ColorCorrection, correct_frame_chw_f32};
use strassen_media::image::RgbImage;
use strassen_media::tiling::{TemporalFadeMode, crossfade_rgb8_overlap, mirror_extend_slice};

use crate::config::SeedVr2Config;
use crate::dit::build_window_plan;
use crate::entrypoints::package;
use crate::pipeline::{Decoded, match_colors};

#[test]
fn window_plan_bijection_and_per_window_rope_invariants() {
    let cfg = SeedVr2Config::default();
    cfg.validate().unwrap();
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

/// The engine ends a run that shows no progress for 240 s, and the colors of a long video take longer than that (cr-607).
#[test]
fn matching_the_colors_counts_each_frame() {
    let (width, height, left, top) = (40usize, 24usize, 4usize, 4usize);
    let (canvas_w, canvas_h, decoded_frames, wanted) = (48usize, 32usize, 5usize, 3usize);
    let value = |c: usize, t: usize, y: usize, x: usize| ((c * 37 + t * 11 + y * 3 + x) % 256) as f32 / 127.5 - 1.0;
    // The border and the frames that only fill up the decoder's count hold what must not be seen.
    let mut cthw = vec![9.0_f32; 3 * decoded_frames * canvas_h * canvas_w];
    for c in 0..3 {
        for t in 0..wanted {
            for y in 0..height {
                for x in 0..width {
                    cthw[((c * decoded_frames + t) * canvas_h + top + y) * canvas_w + left + x] = value(c, t, y, x);
                }
            }
        }
    }
    let sources = vec![vec![128u8; width * height * 3]; wanted];
    let budget = HardwareBudget {
        usable_vram_bytes: 256 << 20,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 0.1,
    };
    let mut session = AuthorSession::new(
        Engine::cpu(SmArch::Sm120),
        RequestSpec::new(1, OperationId::new("seedvr2", "colors"), budget),
    );
    let mut counted = Vec::new();
    let mut host = SessionRequestHost::new(&mut session)
        .with_progress_cb(|done, total, _| counted.push((done, total)));
    let decoded = Decoded { cthw: &cthw, frames: decoded_frames, width: canvas_w, height: canvas_h, left, top };
    let frames = with_request(&mut host, |req| {
        match_colors(req, &decoded, &sources, width, height, ColorCorrection::None)
    })
    .unwrap();
    drop(host);
    assert_eq!(counted, [(1, 3), (2, 3), (3, 3)]);
    for (t, frame) in frames.iter().enumerate() {
        for (i, &got) in frame.data.iter().enumerate() {
            let want = (value(i % 3, t, i / 3 / width, i / 3 % width) + 1.0) * 0.5 * 255.0;
            assert_eq!(got, want as u8, "frame {t} byte {i}");
        }
    }
}
