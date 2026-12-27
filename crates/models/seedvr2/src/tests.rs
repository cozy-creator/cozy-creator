//! Targeted mathematical & structural invariants for SeedVR2 7B on Strassen v2.

use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::pipeline::OperationId;
use strassen::author::{AuthorSession, RequestSpec};
use strassen::exec::planner::HardwareBudget;
use strassen::{Engine, SmArch};
use strassen_media::aspect::{ResolutionTier, fit_video_canvas_by_area, picture_size};
use strassen_media::color::{ColorCorrection, correct_frame_chw_f32};
use strassen_media::image::RgbImage;
use strassen_media::tiling::{TemporalFadeMode, crossfade_rgb8_overlap, mirror_extend_slice};

use crate::config::SeedVr2Config;
use crate::dit::{build_window_plan, compute_720p_windows};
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
        fit_video_canvas_by_area(480, 270, ResolutionTier::R1080p, None).unwrap(),
        ((1920, 1080), (1920, 1080))
    );
    // Portrait 9:16 video preserves portrait orientation (never pillarboxed to 608x1080).
    assert_eq!(
        fit_video_canvas_by_area(720, 1280, ResolutionTier::R1080p, None).unwrap(),
        ((1080, 1920), (1080, 1920))
    );
    // Explicit aspect_ratio overrides still fit/letterbox onto the requested canvas cleanly.
    assert_eq!(
        fit_video_canvas_by_area(480, 480, ResolutionTier::R1080p, Some((16, 9))).unwrap(),
        ((1080, 1080), (1920, 1080))
    );
    assert_eq!(
        fit_video_canvas_by_area(720, 1280, ResolutionTier::R1080p, Some((16, 9))).unwrap(),
        ((608, 1080), (1920, 1080))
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

    // Declarative mount plan & `from_config`: deserialize v2 configs cleanly while refusing
    // legacy v1 headers, empty configs, and wrong-arch v2 checkpoints loudly.
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use strassen::author::CheckpointWeightStore;
    use strassen_model::{HostAuthorSession, LocalRunHarness, WeightSlots};
    use tensorfs::format::{
        COZY_ARCH_SEEDVR2_CONDITIONING, COZY_ARCH_SEEDVR2_DIT, COZY_ARCH_SEEDVR2_VAE, ClassRef,
        Component, ComponentV2, Header, Metadata, V2_REQUIRED_ERROR,
    };
    use crate::config::{
        CONDITIONING_COMPONENT_NAME, DIT_COMPONENT_NAME, SeedVr2DitConfig, SeedVr2VaeConfig,
        VAE_COMPONENT_NAME,
    };

    let dit_comp = Component {
        name: DIT_COMPONENT_NAME.into(),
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
        name: VAE_COMPONENT_NAME.into(),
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
    let cond_comp = Component {
        name: CONDITIONING_COMPONENT_NAME.into(),
        class: ClassRef::default(),
        config: serde_json::Map::new(),
        tensors: Vec::new(),
        assets: BTreeMap::new(),
        config_file: None,
    };

    // Empty config refused loudly via `from_config`.
    let mut empty_dit = dit_comp.clone();
    empty_dit.config.clear();
    assert!(
        SeedVr2DitConfig::from_config(&empty_dit)
            .unwrap_err()
            .to_string()
            .contains(V2_REQUIRED_ERROR)
    );
    let mut empty_vae = vae_comp.clone();
    empty_vae.config.clear();
    assert!(
        SeedVr2VaeConfig::from_config(&empty_vae)
            .unwrap_err()
            .to_string()
            .contains(V2_REQUIRED_ERROR)
    );

    // Direct `from_config` parses both components cleanly.
    assert_eq!(SeedVr2DitConfig::from_config(&dit_comp).unwrap(), partial_dit);
    assert_eq!(SeedVr2VaeConfig::from_config(&vae_comp).unwrap(), partial_vae);

    let tmp = tempfile::tempdir().unwrap();
    let tfs_store = tensorfs::store::Store::shared(tmp.path()).unwrap();
    let view = |hdr: &Header| {
        Arc::new(
            tfs_store
                .view(&hdr.to_cbor().unwrap(), &[])
                .expect("view checkpoint"),
        )
    };
    let make_v2 = |dit_arch: &str, vae_arch: &str| {
        Header::new_v2(
            Vec::new(),
            None,
            vec![
                ComponentV2 {
                    component: dit_comp.clone(),
                    arch: dit_arch.into(),
                    groups: BTreeMap::new(),
                    tensor_groups: Vec::new(),
                },
                ComponentV2 {
                    component: vae_comp.clone(),
                    arch: vae_arch.into(),
                    groups: BTreeMap::new(),
                    tensor_groups: Vec::new(),
                },
                ComponentV2 {
                    component: cond_comp.clone(),
                    arch: COZY_ARCH_SEEDVR2_CONDITIONING.into(),
                    groups: BTreeMap::new(),
                    tensor_groups: Vec::new(),
                },
            ],
            Metadata::new(),
        )
        .unwrap()
    };

    let v1_ckpt = view(
        &Header::new(
            Vec::new(),
            None,
            vec![dit_comp.clone(), vae_comp.clone(), cond_comp.clone()],
            Metadata::new(),
        )
        .unwrap(),
    );
    let wrong_dit_ckpt = view(&make_v2("cozy.wrong/1", COZY_ARCH_SEEDVR2_VAE));
    let wrong_vae_ckpt = view(&make_v2(COZY_ARCH_SEEDVR2_DIT, "cozy.wrong/1"));
    let v2_ckpt = view(&make_v2(COZY_ARCH_SEEDVR2_DIT, COZY_ARCH_SEEDVR2_VAE));

    // Legacy cozytensors/1 checkpoint refused loudly by declarative mount plan.
    let mut v1_slots = WeightSlots::new();
    v1_slots.insert_checkpoint("model", v1_ckpt, None);
    let v1_plan = pkg.build_mount_plan(&v1_slots, &hints).unwrap().unwrap();
    let mut v1_host = HostAuthorSession::open_cpu(
        Engine::cpu(SmArch::Sm120),
        Arc::new(CheckpointWeightStore::new().with_strict_slots(true)),
    )
    .unwrap();
    let v1_err = v1_host.mount_plan(&v1_slots, &v1_plan).unwrap_err().to_string();
    assert!(v1_err.contains(V2_REQUIRED_ERROR), "{v1_err}");

    // Wrong-arch cozytensors/2 checkpoints refused loudly for both `dit` and `vae`.
    for (ckpt, expected_arch) in [
        (wrong_dit_ckpt, COZY_ARCH_SEEDVR2_DIT),
        (wrong_vae_ckpt, COZY_ARCH_SEEDVR2_VAE),
    ] {
        let mut slots = WeightSlots::new();
        slots.insert_checkpoint("model", ckpt, None);
        let plan = pkg.build_mount_plan(&slots, &hints).unwrap().unwrap();
        let mut host = HostAuthorSession::open_cpu(
            Engine::cpu(SmArch::Sm120),
            Arc::new(CheckpointWeightStore::new().with_strict_slots(true)),
        )
        .unwrap();
        let err = host.mount_plan(&slots, &plan).unwrap_err().to_string();
        assert!(
            err.contains(expected_arch),
            "expected arch refusal mentioning `{expected_arch}`, got: {err}"
        );
    }

    // Valid cozytensors/2 checkpoint mounts cleanly and exposes both typed slot configs.
    let mut slots = WeightSlots::new();
    slots.insert_checkpoint("model", v2_ckpt, None);
    let plan = pkg.build_mount_plan(&slots, &hints).unwrap().unwrap();
    let eng = Engine::cpu(SmArch::Sm120);
    let mut host = HostAuthorSession::open_cpu(
        Arc::clone(&eng),
        Arc::new(CheckpointWeightStore::new().with_strict_slots(true)),
    )
    .unwrap();
    host.mount_plan(&slots, &plan).unwrap();
    let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&eng));
    let mut env = harness.env();
    let (mounted_dit, mounted_vae): (SeedVr2DitConfig, SeedVr2VaeConfig) = host
        .run_request(&mut env, 1, |req| {
            Box::pin(async move {
                Ok((
                    req.config(DIT_COMPONENT_NAME)?,
                    req.config(VAE_COMPONENT_NAME)?,
                ))
            })
        })
        .unwrap();
    assert_eq!(mounted_dit, partial_dit);
    assert_eq!(mounted_vae, partial_vae);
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
        .with_count_cb(|done, total, _| counted.push((done, total)));
    let decoded = Decoded { cthw: &cthw, frames: decoded_frames, width: canvas_w, height: canvas_h, left, top };
    let frames = with_request(&mut host, |req| {
        match_colors(req, &decoded, &sources, width, height, ColorCorrection::None, None)
    })
    .unwrap();
    drop(host);
    assert_eq!(counted, [(1, 3), (2, 3), (3, 3)]);
    for (t, frame) in frames.iter().enumerate() {
        for (i, &got) in frame.data.iter().enumerate() {
            let want = (value(i % 3, t, i / 3 / width, i / 3 % width) + 1.0) * 0.5 * 255.0;
            assert_eq!(got, want.round().clamp(0.0, 255.0) as u8, "frame {t} byte {i}");
        }
    }
}

#[test]
fn compute_720p_windows_matches_upstream_resized_round_and_span_trunc() {
    // At 720p patch grid (h=45, w=80), num_windows=[4, 3, 3] gives wh = 45/3 = 15 (odd).
    // With shifted=true (sh = 0.5), upstream `window.py` cuts shifted spans with `int(...)`
    // truncation toward zero: -7.5 -> 0, 7.5 -> 7, 22.5 -> 22, 37.5 -> 37, 52.5 -> 45.
    let wins = compute_720p_windows([1, 45, 80], [4, 3, 3], true);
    let mut h_spans: Vec<(usize, usize)> = wins.iter().map(|w| w[1]).collect();
    h_spans.sort_unstable();
    h_spans.dedup();
    assert_eq!(h_spans, vec![(0, 7), (7, 22), (22, 37), (37, 45)]);

    // `resized_h` / `resized_w` follow Python `round()` (round-half-to-even):
    // at h=18, w=128, scale = sqrt(3600 / (18 * 128)) = 1.25 (exact binary float), so
    // `18 * 1.25 = 22.5` rounds to even `22` (`wh = 22.div_ceil(22) = 1`), not `23` (`wh = 2`).
    let banker_wins = compute_720p_windows([1, 18, 128], [1, 22, 1], false);
    let mut banker_h: Vec<(usize, usize)> = banker_wins.iter().map(|w| w[1]).collect();
    banker_h.sort_unstable();
    banker_h.dedup();
    assert_eq!(banker_h.len(), 18);
    assert_eq!(banker_h[0], (0, 1));

    // Full partition bijection still holds across odd and even grids.
    let cfg = SeedVr2Config::default();
    for size in [[5, 45, 80], [9, 68, 120], [4, 135, 240]] {
        let plan = build_window_plan(size, &cfg.dit, true);
        let n = size[0] * size[1] * size[2];
        assert_eq!(plan.fwd_rows.len(), n);
        for i in 0..n {
            assert_eq!(plan.fwd_rows[plan.inv_rows[i] as usize] as usize, i);
        }
    }
}
