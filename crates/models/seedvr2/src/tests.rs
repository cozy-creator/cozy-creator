//! Targeted mathematical & structural invariants for SeedVR2 7B on Strassen v2.

use strassen::author::facade::{SessionRequestHost, with_request};
use strassen::author::pipeline::OperationId;
use strassen::author::{AuthorSession, CheckpointWeightStore, ProbeWeightResolver, RequestSpec, WeightResolver, derive_manifest_from_graph};
use strassen::exec::planner::HardwareBudget;
use strassen::exec::{ExecTarget, OpGraph, ValId, compile_plan_ladder_prepared, recommend_ffn_row_stripes};
use strassen::prelude::*;
use strassen::{Engine, SmArch};
use strassen_media::aspect::{ResolutionTier, fit_video_canvas_by_area, picture_size};
use strassen_media::color::{ColorCorrection, correct_frame_chw_f32};
use strassen_media::image::RgbImage;
use strassen_media::tiling::{TemporalFadeMode, crossfade_rgb8_overlap, mirror_extend_slice};

use crate::config::SeedVr2Config;
use crate::dit::{build_window_plan, compute_720p_windows, dit_block_ops, least_bytes_of_a_block, most_tokens_at_once, upload_window_plan, windows_in_stripes};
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
    assert!(
        plan.slots
            .iter()
            .any(|s| s.slot_name == crate::vae::VAE_BF16_FALLBACK_SLOT),
        "SeedVR2 mount plan must register lazy BF16 fallback VAE slot"
    );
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

#[test]
fn seedvr2_vae_decode_and_encode_fall_back_to_bf16_on_fp16_overflow_or_a_declined_convolution() {
    use std::sync::Arc;
    use strassen::author::CheckpointWeightStore;
    use strassen::exec::{PlanError, WeightEncoding};
    use strassen::prelude::{AuthorError, AuthorResult, DType, Request};
    use strassen::toolkit::noise::Noise;
    use crate::config::{SeedVr2VaeConfig, VAE_COMPONENT_NAME};
    use crate::vae::{MemoryState, Slices, VAE_BF16_FALLBACK_SLOT, encode_spatial_tile, in_fp16_or_bf16, vae_decode_video, vae_encode_video};

    let cfg = SeedVr2VaeConfig {
        in_channels: 3,
        out_channels: 3,
        latent_channels: 2,
        block_out_channels: [2, 2, 2, 2],
        layers_per_block: 1,
        norm_num_groups: 2,
        norm_eps: 1e-6,
        temporal_scale_num: 0,
        spatial_downsample_factor: 8,
        temporal_downsample_factor: 1,
        slicing_sample_min_size: 4,
        slicing_latent_min_size: 1,
        scaling_factor: 1.0,
    };
    cfg.validate().unwrap();

    fn block_on_ready<F: std::future::IntoFuture>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut.into_future());
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        match std::future::Future::poll(fut.as_mut(), &mut cx) {
            std::task::Poll::Ready(v) => v,
            std::task::Poll::Pending => {
                panic!("expected CPU strassen future to resolve synchronously")
            }
        }
    }

    let c = 2usize;
    let c_lat = cfg.latent_channels;
    let populate_store = |with_fallback: bool| -> Arc<CheckpointWeightStore> {
        let store = CheckpointWeightStore::new().with_strict_slots(true);
        let ins = |key: &str, shape: Vec<usize>, v: f32| {
            let n: usize = shape.iter().product();
            store
                .insert_f32(VAE_COMPONENT_NAME, key, shape, &vec![v; n])
                .unwrap();
        };
        let ins_res = |pfx: &str| {
            for n in ["norm1", "norm2"] {
                ins(&format!("{pfx}.{n}.weight"), vec![c], 1.0);
                ins(&format!("{pfx}.{n}.bias"), vec![c], 0.0);
            }
            for cv in ["conv1", "conv2"] {
                ins(&format!("{pfx}.{cv}.weight"), vec![c, c, 3, 3, 3], 0.01);
                ins(&format!("{pfx}.{cv}.bias"), vec![c], 0.0);
            }
        };
        let ins_mid = |pfx: &str| {
            ins_res(&format!("{pfx}.resnets.0"));
            ins_res(&format!("{pfx}.resnets.1"));
            ins(&format!("{pfx}.attentions.0.group_norm.weight"), vec![c], 1.0);
            ins(&format!("{pfx}.attentions.0.group_norm.bias"), vec![c], 0.0);
            for lin in ["to_q", "to_k", "to_v", "to_out.0"] {
                ins(&format!("{pfx}.attentions.0.{lin}.weight"), vec![c, c], 0.05);
                ins(&format!("{pfx}.attentions.0.{lin}.bias"), vec![c], 0.0);
            }
        };

        // Overflow FP16 (> 65,504) at conv_in while remaining well within BF16 range (~1e6).
        ins("encoder.conv_in.weight", vec![c, 3, 3, 3, 3], 1000.0);
        ins("encoder.conv_in.bias", vec![c], 0.0);
        for bi in 0..4 {
            ins_res(&format!("encoder.down_blocks.{bi}.resnets.0"));
            if bi < 3 {
                ins(
                    &format!("encoder.down_blocks.{bi}.downsamplers.0.conv.weight"),
                    vec![c, c, 1, 3, 3],
                    0.01,
                );
                ins(
                    &format!("encoder.down_blocks.{bi}.downsamplers.0.conv.bias"),
                    vec![c],
                    0.0,
                );
            }
        }
        ins_mid("encoder.mid_block");
        ins("encoder.conv_norm_out.weight", vec![c], 1.0);
        ins("encoder.conv_norm_out.bias", vec![c], 0.0);
        ins("encoder.conv_out.weight", vec![2 * c_lat, c, 3, 3, 3], 0.01);
        ins("encoder.conv_out.bias", vec![2 * c_lat], 0.0);

        ins("decoder.conv_in.weight", vec![c, c_lat, 3, 3, 3], 1000.0);
        ins("decoder.conv_in.bias", vec![c], 0.0);
        ins_mid("decoder.mid_block");
        for bi in 0..4 {
            for li in 0..=cfg.layers_per_block {
                ins_res(&format!("decoder.up_blocks.{bi}.resnets.{li}"));
            }
            if bi < 3 {
                ins(
                    &format!("decoder.up_blocks.{bi}.upsamplers.0.upscale_conv.weight"),
                    vec![c * 4, c, 1, 1, 1],
                    0.01,
                );
                ins(
                    &format!("decoder.up_blocks.{bi}.upsamplers.0.upscale_conv.bias"),
                    vec![c * 4],
                    0.0,
                );
                ins(
                    &format!("decoder.up_blocks.{bi}.upsamplers.0.conv.weight"),
                    vec![c, c, 3, 3, 3],
                    0.01,
                );
                ins(
                    &format!("decoder.up_blocks.{bi}.upsamplers.0.conv.bias"),
                    vec![c],
                    0.0,
                );
            }
        }
        ins("decoder.conv_norm_out.weight", vec![c], 1.0);
        ins("decoder.conv_norm_out.bias", vec![c], 0.0);
        ins("decoder.conv_out.weight", vec![3, c, 3, 3, 3], 0.01);
        ins("decoder.conv_out.bias", vec![3], 0.0);

        if with_fallback {
            store
                .mount_cast_slot(
                    VAE_BF16_FALLBACK_SLOT,
                    VAE_COMPONENT_NAME,
                    WeightEncoding::Bf16,
                    |_| true,
                )
                .unwrap();
        }
        store
            .mount_cast_slot(
                VAE_COMPONENT_NAME,
                VAE_COMPONENT_NAME,
                WeightEncoding::F16,
                |_| true,
            )
            .unwrap();
        Arc::new(store)
    };

    let budget = HardwareBudget {
        usable_vram_bytes: 256 << 20,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 0.1,
    };
    let pixels = vec![100.0_f32; 3 * 1 * 8 * 8];
    let latent = vec![100.0_f32; 1 * 1 * 1 * c_lat];

    // Without BF16 fallback slot mounted, FP16 overflow surfaces loudly (never silent NaN pixels).
    let no_fb_store = populate_store(false);
    let mut sess_no_fb = AuthorSession::new(
        Engine::cpu(SmArch::Sm120),
        RequestSpec::new(1, OperationId::new("seedvr2", "vae_no_fb"), budget.clone()),
    );
    sess_no_fb.rebind_weights(no_fb_store);
    let mut host = SessionRequestHost::new(&mut sess_no_fb);
    let enc_err = with_request(&mut host, |req| {
        block_on_ready(async {
            let mut rng = Noise::torch_cpu(42);
            vae_encode_video(req, &cfg, &pixels, 1, 8, 8, &mut rng).await
        })
    })
    .unwrap_err()
    .to_string();
    assert!(
        enc_err.contains("no BF16 fallback slot mounted"),
        "expected FP16 encode overflow error, got: {enc_err}"
    );
    let dec_err = with_request(&mut host, |req| {
        block_on_ready(vae_decode_video(req, &cfg, &latent, 1, 1, 1))
    })
    .unwrap_err()
    .to_string();
    assert!(
        dec_err.contains("no BF16 fallback slot mounted"),
        "expected FP16 decode overflow error, got: {dec_err}"
    );
    drop(host);

    // With lazy `vae_bf16` fallback mounted, both encode and decode retry cleanly in BF16.
    let fb_store = populate_store(true);
    let mut sess_fb = AuthorSession::new(
        Engine::cpu(SmArch::Sm120),
        RequestSpec::new(2, OperationId::new("seedvr2", "vae_fb"), budget),
    );
    sess_fb.rebind_weights(fb_store);
    let mut host = SessionRequestHost::new(&mut sess_fb);
    let (enc_out, t_lat, h_lat, w_lat) = with_request(&mut host, |req| {
        block_on_ready(async {
            let mut rng = Noise::torch_cpu(42);
            vae_encode_video(req, &cfg, &pixels, 1, 8, 8, &mut rng).await
        })
    })
    .expect("SeedVR2 encode must fall back to BF16 on FP16 overflow");
    assert_eq!((t_lat, h_lat, w_lat), (1, 1, 1));
    assert!(
        enc_out.iter().all(|v| v.is_finite()),
        "BF16 fallback encode output must be finite"
    );

    let (dec_out, t_out, h_out, w_out) = with_request(&mut host, |req| {
        block_on_ready(vae_decode_video(req, &cfg, &latent, 1, 1, 1))
    })
    .expect("SeedVR2 decode must fall back to BF16 on FP16 overflow");
    assert_eq!((t_out, h_out, w_out), (1, 8, 8));
    assert!(
        dec_out.iter().all(|v| v.is_finite()),
        "BF16 fallback decode output must be finite"
    );

    // cuDNN declining a convolution in the second slice of a tile starts that tile over in BF16, and it comes out as if FP16
    // had never been tried.
    let clip: Vec<f32> = (0..3 * 9 * 16 * 16).map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0).collect();
    let slices = [(0, 5, MemoryState::Initializing), (5, 9, MemoryState::Active)];
    async fn encode<'r>(
        req: &mut Request<'r>, (slot, dtype): (&str, DType), cfg: &SeedVr2VaeConfig, clip: &[f32], slices: &[(usize, usize, MemoryState)],
    ) -> AuthorResult<Option<Vec<f32>>> {
        let frames = slices.last().unwrap().1;
        encode_spatial_tile(req, slot, dtype, cfg, clip, 9, 16, 16, 0, 16, 0, 16, frames, 2, 2, slices, &Slices::of(2)).await
    }
    let tried = std::cell::RefCell::new(Vec::new());
    let (started_over, in_bf16) = with_request(&mut host, |req| {
        block_on_ready(async {
            let started_over = in_fp16_or_bf16(req, "encoder.conv_in.weight", "vae_encode_video", async |req, slot, dtype| {
                tried.borrow_mut().push((slot.to_owned(), dtype));
                if dtype == DType::Fp16 {
                    encode(req, (slot, dtype), &cfg, &clip, &slices[..1]).await?;
                    return Err(AuthorError::Exec(PlanError::KernelDeclined { kernel_id: "cudnn_conv3d_ndhwc_f16".into(), node_name: "encoder.conv_in".into() }.into()));
                }
                encode(req, (slot, dtype), &cfg, &clip, &slices).await
            })
            .await?;
            let in_bf16 = encode(req, (VAE_BF16_FALLBACK_SLOT, DType::Bf16), &cfg, &clip, &slices).await?.expect("finite");
            Ok::<_, AuthorError>((started_over, in_bf16))
        })
    })
    .expect("a declined convolution must go to BF16");
    assert_eq!(*tried.borrow(), [(VAE_COMPONENT_NAME.to_owned(), DType::Fp16), (VAE_BF16_FALLBACK_SLOT.to_owned(), DType::Bf16)]);
    assert_eq!(started_over.len(), 2 * c_lat * 9 * 2 * 2);
    assert!(started_over.iter().any(|v| *v != started_over[0]), "the tile isn't one colour");
    assert_eq!(started_over, in_bf16);
}

#[test]
fn vae_finite_guard_accepts_clean_buffers_and_rejects_nan_or_inf_loudly() {
    use crate::vae::ensure_finite_vae_slice;

    ensure_finite_vae_slice(&[0.0, -1.0, 1.0, 12.5], "vae_encode_video").unwrap();

    let nan_err = ensure_finite_vae_slice(&[0.5, f32::NAN, -0.25], "vae_decode_video")
        .unwrap_err()
        .to_string();
    assert!(nan_err.contains("vae_decode_video"), "{nan_err}");
    assert!(nan_err.contains("1/3"), "{nan_err}");
    assert!(nan_err.contains("index 1"), "{nan_err}");

    let inf_err = ensure_finite_vae_slice(&[0.0, 1.0, f32::INFINITY, f32::NEG_INFINITY], "vae_encode_video")
        .unwrap_err()
        .to_string();
    assert!(inf_err.contains("2/4"), "{inf_err}");
    assert!(inf_err.contains("index 2"), "{inf_err}");
}

/// One block over a grid of windows, with what it reads.
fn block(cfg: &crate::config::SeedVr2DitConfig, grid: [usize; 3], stripes: usize, dtype: DType, weights: &dyn WeightResolver) -> OpGraph {
    let (tokens, plan) = (grid.iter().product(), build_window_plan(grid, cfg, false));
    let of = |shape: &[usize]| TensorDesc::contiguous(shape.to_vec(), dtype);
    let (row, turn) = (TensorDesc::contiguous(vec![tokens], DType::I32), TensorDesc::contiguous(vec![tokens, cfg.head_dim / 2], DType::F32));
    let read = [("vid", of(&[1, tokens, cfg.vid_dim])), ("txt", of(&[1, cfg.text_tokens, cfg.vid_dim])), ("emb", of(&[2, 3, cfg.vid_dim])), ("fwd", row.clone()), ("inv", row), ("cos", turn.clone()), ("sin", turn)];
    Ops::record_multi(&read, weights, |ops, x| {
        let (vid, txt) = dit_block_ops(ops, 0, x[0], x[1], x[2], x[3], x[4], x[5], x[6], &plan.runs, plan.total_windows, cfg, tokens, stripes, dtype)?;
        Ok(vec![vid, txt])
    })
    .unwrap()
}

/// A run is let in by what `least_bytes_of_a_block` says, and then has to fit, on a card with more memory as well, where the windows
/// go in fewer parts.
#[test]
fn a_block_fits_wherever_it_is_let_in() {
    const GIB: u64 = 1 << 30;
    let cfg = SeedVr2Config::default().dit;
    // Its largest block and what is pinned beside it are under half a GiB.
    let weights = GIB / 2;
    for (what, frames, (width, height)) in [("a picture at 2160p", 1, (3840_usize, 2160_usize)), ("a second at 1080p", 25, (1920, 1088)), ("15 s at 1080p", 360, (1920, 1088)), ("15 s at 2160p", 360, (3840, 2160))] {
        let in_a_frame = width.div_ceil(16) * height.div_ceil(16);
        let tokens = most_tokens_at_once(frames, width, height);
        let counted = least_bytes_of_a_block(tokens);
        for usable in [counted + weights, 6 * GIB, 9 * GIB, 12 * GIB, 16 * GIB, 24 * GIB] {
            let budget = HardwareBudget { usable_vram_bytes: usable, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 100.0 };
            let parts = recommend_ffn_row_stripes(&budget, tokens, cfg.mlp_hidden_dim());
            let graph = block(&cfg, [tokens / in_a_frame, height.div_ceil(16), width.div_ceil(16)], parts, DType::Bf16, &ProbeWeightResolver);
            let plans = compile_plan_ladder_prepared(&graph, ExecTarget::Sm120, &HardwareBudget { usable_vram_bytes: 64 * GIB, ..budget }, |_, _| Ok(1 << 20)).unwrap();
            let bytes = |values: &[ValId]| values.iter().map(|&value| graph.value_desc(value).unwrap().byte_len().unwrap()).sum::<u64>();
            let needs = plans.least_bytes().unwrap() + bytes(&graph.inputs) + bytes(&graph.outputs);
            println!("{what}, {tokens} tokens: {parts} parts need {} MiB of {}, counted {}", needs >> 20, usable >> 20, counted >> 20);
            assert!(needs + weights <= usable, "{what} in {parts} parts needs {needs} of {usable}");
            assert!(parts < 8 || needs <= counted, "{what} needs {needs}, and only {counted} are counted");
        }
    }
}

fn ready<F: IntoFuture>(work: F) -> F::Output {
    let mut work = std::pin::pin!(work.into_future());
    loop {
        if let std::task::Poll::Ready(made) = work.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())) {
            return made;
        }
        std::thread::yield_now();
    }
}

#[test]
fn windows_in_parts_give_what_they_give_together() {
    let cfg = crate::config::SeedVr2DitConfig { vid_dim: 128, txt_dim: 128, heads: 2, head_dim: 64, emb_dim: 768, num_layers: 1, text_tokens: 5, ..Default::default() };
    let grid = [5, 9, 14];
    let plan = build_window_plan(grid, &cfg, false);
    let tokens: usize = grid.iter().product();
    for stripes in [1, 2, 3, 8, 1000] {
        let groups = windows_in_stripes(&plan.runs, stripes);
        let each = |runs: &[(usize, usize)]| runs.iter().flat_map(|&(count, len)| vec![len; count]).collect::<Vec<_>>();
        assert_eq!(each(&groups.concat()), each(&plan.runs), "{stripes} parts have the same windows in the same order");
        assert!(groups.len() >= stripes.min(2), "{stripes}: {groups:?}");
    }

    let shapes = derive_manifest_from_graph(&block(&cfg, grid, 1, DType::F32, &ProbeWeightResolver), |_| false).unwrap();
    let store = std::sync::Arc::new(CheckpointWeightStore::new());
    let mut noise = strassen::toolkit::noise::Noise::torch_cpu(7);
    for weight in &shapes.weights {
        let shape: Vec<usize> = weight.shape.to_u64_vec().into_iter().map(|len| len as usize).collect();
        let values: Vec<f32> = noise.randn_f32(shape.iter().product()).into_iter().map(|x| x * 0.1).collect();
        store.insert_f32("model", &weight.key, shape, &values).unwrap();
    }
    let read = [noise.randn_f32(tokens * cfg.vid_dim), noise.randn_f32(cfg.text_tokens * cfg.vid_dim), noise.randn_f32(6 * cfg.vid_dim)];
    let made = |stripes: usize| {
        let budget = HardwareBudget { usable_vram_bytes: 4 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
        let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), RequestSpec::new(1, OperationId::new("seedvr2", "parts"), budget));
        session.rebind_weights(std::sync::Arc::clone(&store));
        let mut host = SessionRequestHost::new(&mut session).with_resolver(store.as_ref());
        with_request(&mut host, |req| {
            ready(async {
                let x = [
                    req.import(HostTensor::from_f32(&read[0], [1, tokens, cfg.vid_dim])?).await?,
                    req.import(HostTensor::from_f32(&read[1], [1, cfg.text_tokens, cfg.vid_dim])?).await?,
                    req.import(HostTensor::from_f32(&read[2], [2, 3, cfg.vid_dim])?).await?,
                ];
                let on_card = upload_window_plan(req, &plan, cfg.head_dim).await?;
                let inputs = [x.to_vec(), vec![on_card.fwd_rows, on_card.inv_rows, on_card.cos, on_card.sin]].concat();
                let out = req.compute_many(&inputs, |ops, x| {
                    let (vid, txt) = dit_block_ops(ops, 0, x[0], x[1], x[2], x[3], x[4], x[5], x[6], &plan.runs, plan.total_windows, &cfg, tokens, stripes, DType::F32)?;
                    Ok(vec![vid, txt])
                });
                let out = out.await?;
                Ok::<_, AuthorError>([req.readback(&out[0]).await?.to_f32()?, req.readback(&out[1]).await?.to_f32()?])
            })
        })
        .unwrap()
    };
    let together = made(1);
    for stripes in [2, 8] {
        for (a, b) in made(stripes).iter().zip(&together) {
            let off = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            println!("{stripes} parts: off by {off:e} at most");
            assert!(off < 1e-5, "{stripes} parts are off by {off}");
        }
    }
}
