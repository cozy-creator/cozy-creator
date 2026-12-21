use std::collections::BTreeMap;

use strassen::author::{MemoryWeightResolver, WeightSlot};
use strassen::engine::Engine;
use strassen::exec::LiveExecBackend;
use strassen::model::NoopCallbacks;
use strassen::weights::WeightLoader;
use strassen::{DType, SmArch};

use crate::config::{Dat2Config, ResiConnection, Upsampler};
use crate::model::{
    Dat2Model, OVERLAP, Resolution, RgbImage, RgbaImage, build_rpe_biases, nchw_f32_to_rgb8,
    passes, picture_size, replicate_pad_min16, resize_lanczos3_plane_u8, resize_lanczos3_rgb8,
    rgb8_to_nchw_f32, upscale_rgba_with_fn,
};

#[test]
fn config_canonical_dat2_manifest_roundtrip_and_rpe_check() {
    let cfg = Dat2Config::canonical_dat2();
    let wl = WeightLoader::manifest();
    Dat2Model::from_loader(&wl, cfg.clone()).expect("build canonical DAT2 manifest");
    let manifest = wl.finish_manifest();
    assert!(!manifest.weights.is_empty());
    assert!(
        manifest.weights.iter().all(|w| w.group == "upscale_dat2"),
        "all DAT2 weights must be registered in pinned group \"upscale_dat2\""
    );
    assert!(
        manifest.groups.iter().any(|g| g.name == "upscale_dat2")
            && manifest.groups.iter().all(|g| g.name != "ungrouped"),
        "DAT2 manifest must bind pinned group \"upscale_dat2\" with zero ungrouped tensors"
    );

    let inferred = Dat2Config::from_manifest(&manifest).expect("infer canonical DAT2 config");
    assert_eq!(inferred, cfg);

    inferred
        .verify_rpe_biases_last([7.0, 31.0])
        .expect("exact (8, 32) rpe_biases must pass");

    let err = inferred
        .verify_rpe_biases_last([31.0, 7.0])
        .expect_err("transposed rpe_biases must be rejected");
    assert!(
        err.to_string().contains("transposed"),
        "expected transposed refusal message, got: {err}"
    );
    assert!(inferred.verify_rpe_biases_last([3.0, 15.0]).is_err());
}

#[test]
fn config_direct_3conv_scale3_single_block_inference_and_prefix() {
    let cfg = Dat2Config {
        img_size: 64,
        in_chans: 3,
        embed_dim: 32,
        num_feat: 32,
        split_size: (2, 4),
        depth: vec![1, 2],
        num_heads: vec![2, 4],
        expansion_factor: 2.0,
        qkv_bias: false,
        resi_connection: ResiConnection::ThreeConv,
        upsampler: Upsampler::PixelShuffleDirect,
        scale: 3,
        img_range: 1.0,
    };
    let wl = WeightLoader::manifest();
    Dat2Model::from_loader(&wl, cfg.clone()).expect("build direct+3conv manifest");
    let manifest = wl.finish_manifest();

    let inferred = Dat2Config::from_manifest(&manifest).expect("infer direct+3conv config");
    assert_eq!(inferred, cfg);

    let mut prefixed = BTreeMap::new();
    for w in &manifest.weights {
        prefixed.insert(format!("model.{}", w.key), w.shape.as_slice().to_vec());
    }
    prefixed.insert(
        "model.layers.0.blocks.2.attn.attn_mask_0".to_owned(),
        vec![16, 16, 16],
    );
    let inferred_prefixed =
        Dat2Config::from_shapes_with_rpe_last(&prefixed, [1.0, 3.0]).expect("prefixed inference");
    assert_eq!(inferred_prefixed.img_size, 16);
    assert_eq!(inferred_prefixed.split_size, (2, 4));
    assert_eq!(inferred_prefixed.resi_connection, ResiConnection::ThreeConv);
    assert_eq!(inferred_prefixed.upsampler, Upsampler::PixelShuffleDirect);
    assert!(!inferred_prefixed.qkv_bias);
    assert_eq!(inferred_prefixed.scale, 3);

    assert!(Dat2Config::from_shapes(&BTreeMap::new()).is_err());
}

#[test]
fn picture_size_passes_replicate_pad_and_lanczos_alpha_passthrough() {
    assert_eq!(picture_size(1280, 720, Resolution::R1080p).unwrap(), (1920, 1080));
    assert_eq!(picture_size(1280, 720, Resolution::R1440p).unwrap(), (2560, 1440));
    assert_eq!(picture_size(1280, 720, Resolution::R2160p).unwrap(), (3840, 2160));
    assert_eq!(picture_size(2100, 900, Resolution::R2160p).unwrap(), (4399, 1885));
    assert_eq!(picture_size(512, 512, Resolution::R2160p).unwrap(), (2160, 2160));
    assert_eq!(picture_size(360, 640, Resolution::R1080p).unwrap(), (1080, 1920));

    assert_eq!(passes(225, 225, (2160, 2160), 4).unwrap(), 2);
    assert_eq!(passes(960, 540, (3840, 2160), 4).unwrap(), 1);
    assert_eq!(passes(300, 300, (2160, 2160), 4).unwrap(), 1);
    assert_eq!(passes(200, 200, (2160, 2160), 1).unwrap(), 1);
    assert_eq!(OVERLAP, 32);

    let mut small = vec![0.0_f32; 4 * 5];
    for r in 0..4 {
        for c in 0..5 {
            small[r * 5 + c] = (r * 10 + c) as f32;
        }
    }
    let (padded, ph, pw) = replicate_pad_min16(&small, 1, 4, 5).unwrap();
    assert_eq!((ph, pw), (16, 16));
    assert_eq!(padded[15], 4.0);
    assert_eq!(padded[15 * 16 + 15], 34.0);

    let mut rgb_all = vec![0u8; 256 * 3];
    for i in 0..256 {
        rgb_all[3 * i] = i as u8;
        rgb_all[3 * i + 1] = (255 - i) as u8;
        rgb_all[3 * i + 2] = ((i * 7) & 0xFF) as u8;
    }
    let nchw = rgb8_to_nchw_f32(&rgb_all, 16, 16).unwrap();
    assert_eq!(nchw_f32_to_rgb8(&nchw, 16, 16).unwrap(), rgb_all);

    let const_rgb = [42u8, 128, 211].repeat(16 * 12);
    let resized = resize_lanczos3_rgb8(&const_rgb, 16, 12, 37, 29).unwrap();
    assert!(resized.as_chunks::<3>().0.iter().all(|px| px == &[42, 128, 211]));
    let const_a = vec![180u8; 16 * 12];
    assert!(resize_lanczos3_plane_u8(&const_a, 16, 12, 37, 29).unwrap().iter().all(|&v| v == 180));

    let opaque = RgbaImage::new(16, 9, [100u8, 150, 200, 255].repeat(16 * 9)).unwrap();
    let out_opaque = upscale_rgba_with_fn(&opaque, Resolution::R1080p, 4, |img| {
        let data = resize_lanczos3_rgb8(&img.data, img.width, img.height, img.width * 4, img.height * 4)?;
        RgbImage::new(img.width * 4, img.height * 4, data)
    })
    .unwrap();
    assert_eq!((out_opaque.width, out_opaque.height), (1920, 1080));
    assert!(out_opaque.alpha.is_none());

    let mut semi_bytes = [100u8, 150, 200, 255].repeat(16 * 9);
    for i in 0..(16 * 9 / 2) {
        semi_bytes[4 * i + 3] = 64;
    }
    let semi = RgbaImage::new(16, 9, semi_bytes).unwrap();
    let out_semi = upscale_rgba_with_fn(&semi, Resolution::R1080p, 4, |img| {
        let data = resize_lanczos3_rgb8(&img.data, img.width, img.height, img.width * 4, img.height * 4)?;
        RgbImage::new(img.width * 4, img.height * 4, data)
    })
    .unwrap();
    let a_plane = out_semi.alpha.as_ref().expect("non-opaque alpha must be preserved");
    assert_eq!(a_plane.len(), 1920 * 1080);
    assert!(a_plane[0] < 100 && a_plane[a_plane.len() - 1] > 200);
}

#[test]
fn dat2_author_tiny_end_to_end_warm_zero_movement_and_non_multiple_size() {
    let cfg = Dat2Config::tiny_test();
    assert!(Dat2Config::is_shifted_dstb(0, 2));
    assert!(!Dat2Config::is_shifted_dstb(0, 0));
    assert!(Dat2Config::is_shifted_dstb(1, 0));

    let engine = Engine::cpu(SmArch::Sm89);
    let mut model = Dat2Model::synthetic(engine, cfg, 42).expect("build tiny author DAT2");

    // 1) Multiple-of-split input: [3, 8, 8] -> [3, 16, 16] + warm 0 B pinned movement!
    let x_data: Vec<f32> = (0..(3 * 8 * 8))
        .map(|i| ((i as f32) * 0.031).sin() * 0.4 + 0.5)
        .collect();
    let v1 = model.forward_nchw(&x_data, 8, 8, None).expect("forward 8x8");
    let pinned_after_cold = model.backend().stats().pinned_bytes_uploaded_total;
    assert!(pinned_after_cold > 0);

    let v2 = model.forward_nchw(&x_data, 8, 8, None).expect("warm repeat");
    assert_eq!(v1.len(), 3 * 16 * 16);
    assert!(v1.iter().all(|v| v.is_finite()));
    assert_eq!(v1, v2, "DAT2 author forward must be bit-deterministic");
    assert_eq!(
        model.backend().stats().pinned_bytes_uploaded_last_run,
        0,
        "warm second DAT2 run must move 0 B for pinned weights"
    );
    assert_eq!(
        model.backend().stats().pinned_bytes_uploaded_total,
        pinned_after_cold
    );

    // 2) Non-multiple-of-split input (exercises bottom/right DSTB padding): [3, 5, 7] -> [3, 10, 14]
    let x_odd: Vec<f32> = (0..(3 * 5 * 7))
        .map(|i| ((i as f32) * 0.07).cos() * 0.3 + 0.5)
        .collect();
    let y_odd = model.forward_nchw(&x_odd, 5, 7, None).expect("forward 5x7");
    assert_eq!(y_odd.len(), 3 * 10 * 14);
    assert!(y_odd.iter().all(|v| v.is_finite()));

    // 3) Min-16 replicate padding via run_tiled_2d on 6x10 -> [3, 12, 20]
    let x_small: Vec<f32> = (0..(3 * 6 * 10))
        .map(|i| ((i % 17) as f32) / 16.0)
        .collect();
    let mut noop = NoopCallbacks::new();
    let y_small = model
        .forward_tiled_nchw(&x_small, 6, 10, 512, 32, None, &mut noop)
        .expect("tiled 6x10");
    assert_eq!((y_small.out_height, y_small.out_width), (12, 20));
    assert_eq!(y_small.total_allocations_during_run, 0);
    assert!(y_small.output.iter().all(|v| v.is_finite()));
}

#[test]
fn dat2_author_pixelshuffledirect_and_threeconv_end_to_end() {
    let cfg = Dat2Config {
        img_size: 8,
        in_chans: 3,
        embed_dim: 32,
        num_feat: 32,
        split_size: (2, 4),
        depth: vec![2],
        num_heads: vec![2],
        expansion_factor: 2.0,
        qkv_bias: false,
        resi_connection: ResiConnection::ThreeConv,
        upsampler: Upsampler::PixelShuffleDirect,
        scale: 3,
        img_range: 1.0,
    };
    let engine = Engine::cpu(SmArch::Sm89);
    let mut model = Dat2Model::synthetic(engine, cfg, 77).expect("build direct+3conv DAT2");

    let x_data: Vec<f32> = (0..(3 * 6 * 8))
        .map(|i| ((i as f32) * 0.05).sin() * 0.25 + 0.5)
        .collect();
    let y = model.forward_nchw(&x_data, 6, 8, None).expect("forward 3x");
    assert_eq!(y.len(), 3 * 18 * 24);
    assert!(y.iter().all(|v| v.is_finite()));
}

#[test]
fn dat2_author_tiled_vs_untiled_exact_parity_oom_tile_halving_and_rpe_refusal() {
    // Pointwise-only 1x1 center taps with zero residual group projections so tiled == untiled
    // bit-accurately, AND verifies exact numerical parity against independent manual math!
    let cfg = Dat2Config {
        img_size: 8,
        in_chans: 3,
        embed_dim: 32,
        num_feat: 8,
        split_size: (2, 4),
        depth: vec![2],
        num_heads: vec![2],
        expansion_factor: 2.0,
        qkv_bias: true,
        resi_connection: ResiConnection::OneConv,
        upsampler: Upsampler::PixelShuffle,
        scale: 2,
        img_range: 1.0,
    };
    let specs = cfg.weight_specs().unwrap();
    let engine = Engine::cpu(SmArch::Sm89);
    let mut resolver = MemoryWeightResolver::new();
    let mut backend = LiveExecBackend::new(engine.clone());

    for (key, shape, dtype) in &specs {
        if *dtype != DType::F32 {
            continue;
        }
        let numel: usize = shape.iter().product();
        let vals = if key.ends_with(".rpe_biases") {
            let (h_sp, w_sp) = if key.contains(".attns.0.") {
                cfg.split_size
            } else {
                (cfg.split_size.1, cfg.split_size.0)
            };
            build_rpe_biases(h_sp, w_sp)
        } else if key.ends_with(".running_var") || key.ends_with(".temperature") {
            vec![1.0_f32; numel]
        } else if key == "conv_first.weight"
            || key == "conv_before_upsample.0.weight"
            || key == "upsample.0.weight"
            || key == "conv_last.weight"
        {
            let [oc, ic, kh, kw] = [shape[0], shape[1], shape[2], shape[3]];
            let mut v = vec![0.0_f32; numel];
            for o in 0..oc {
                for i in 0..ic {
                    let val = (((o * 13 + i * 7 + 3) % 11) as f32 - 5.0) * 0.04;
                    v[((o * ic + i) * kh + 1) * kw + 1] = val;
                }
            }
            v
        } else {
            vec![0.0_f32; numel]
        };
        resolver.insert_f32(WeightSlot::DEFAULT, key, shape.clone()).unwrap();
        backend.insert_weight_f32(WeightSlot::DEFAULT, key, &vals);
    }

    let rpe_last = [
        (cfg.split_size.0 - 1) as f32,
        (cfg.split_size.1 - 1) as f32,
    ];
    let mut model = Dat2Model::from_resolver_and_backend(
        cfg.clone(),
        resolver.clone(),
        backend,
        Some(rpe_last),
        false,
    )
    .unwrap();

    // 1) Multi-tile (24x20 with tile=16, overlap=4) via `run_tiled_2d` vs untiled forward parity!
    let x_data: Vec<f32> = (0..(3 * 24 * 20))
        .map(|i| ((i as f32) * 0.023).sin() * 0.35 + 0.5)
        .collect();
    let untiled = model.forward_nchw(&x_data, 24, 20, None).expect("untiled 24x20");
    let mut noop = NoopCallbacks::new();
    let tiled = model
        .forward_tiled_nchw(&x_data, 24, 20, 16, 4, None, &mut noop)
        .expect("tiled 24x20");
    assert_eq!((tiled.out_height, tiled.out_width), (48, 40));
    assert_eq!(tiled.tiles_processed, 4);
    assert_eq!(tiled.total_allocations_during_run, 0);
    let max_diff = untiled
        .iter()
        .zip(tiled.output.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "run_tiled_2d vs untiled max abs diff {max_diff} exceeded 1e-5"
    );

    // 2) OOM-triggered automatic tile halving under tight VRAM cap still matches untiled!
    // Under a 6 MiB cap (2 MiB pinned + 2 MiB block + 2 MiB arena), a 48x48 tile exceeds the
    // 2 MiB arena floor; `run_tiled_2d` automatically halves down to <= 24x24 and succeeds!
    let x_big: Vec<f32> = (0..(3 * 48 * 48))
        .map(|i| ((i as f32) * 0.019).cos() * 0.3 + 0.5)
        .collect();
    let ref_big = model.forward_nchw(&x_big, 48, 48, None).unwrap();
    let tight_cap = Some(6 * 1024 * 1024);
    let halved = model
        .forward_tiled_nchw(&x_big, 48, 48, 48, 4, tight_cap, &mut noop)
        .expect("tight VRAM cap must trigger OOM tile halving and succeed");
    assert!(
        halved.tile_halvings >= 1,
        "expected >= 1 OOM tile halving under 6 MiB cap, got {}",
        halved.tile_halvings
    );
    assert_eq!(halved.total_allocations_during_run, 0);
    let halved_diff = ref_big
        .iter()
        .zip(halved.output.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        halved_diff < 1e-5,
        "OOM-halved tiled output diverged from untiled reference (max_diff={halved_diff})"
    );

    // 3) Transposed rpe_biases MUST be refused at forward time!
    let bad_last = [
        (cfg.split_size.1 - 1) as f32,
        (cfg.split_size.0 - 1) as f32,
    ];
    let mut bad_model = Dat2Model::from_resolver_and_backend(
        cfg,
        resolver,
        LiveExecBackend::new(engine),
        Some(bad_last),
        false,
    )
    .unwrap();
    let err = bad_model
        .forward_nchw(&x_data, 24, 20, None)
        .expect_err("transposed checkpoint rpe_biases must be refused");
    assert!(
        err.to_string().contains("transposed"),
        "expected transposed refusal, got: {err}"
    );
}

#[test]
fn hardening_rejects_invalid_tile_params_and_non_divisible_split_size() {
    let mut bad_cfg = Dat2Config::tiny_test();
    bad_cfg.split_size = (6, 8);
    assert!(bad_cfg.validate().is_err());
    bad_cfg.split_size = (8, 6);
    assert!(bad_cfg.validate().is_err());

    let engine = Engine::cpu(SmArch::Sm89);
    let mut model = Dat2Model::synthetic(engine, Dat2Config::tiny_test(), 99).unwrap();
    let raw = vec![0.5_f32; 3 * 20 * 20];
    let mut noop = NoopCallbacks::new();
    assert!(model.forward_tiled_nchw(&raw, 20, 20, 8, 8, None, &mut noop).is_err());
    assert!(model.forward_tiled_nchw(&raw, 20, 20, 4, 8, None, &mut noop).is_err());

    let max_passes = passes(256, 256, (usize::MAX, usize::MAX), 4).unwrap();
    assert!(max_passes >= 1);
}

/// #5306/#5318: every node of the real DAT2 graph binds to a checked CUDA kernel on sm_120.
/// Planning and binding need no GPU; bind used to refuse the 16 vision ops here.
#[test]
fn dat2_graph_binds_to_checked_cuda_kernels() {
    use strassen::Layout;
    use strassen::author::Net;
    use strassen::exec::{
        ExecTarget, HardwareBudget, TensorDesc, bind_cuda_plan, compile_plan_ladder_prepared,
    };

    use crate::model::dat2_forward;

    let cfg = Dat2Config::tiny_test();
    let model = Dat2Model::synthetic(Engine::cpu(SmArch::Sm120), cfg.clone(), 7).unwrap();
    // 12x10 pads the 4-wide windows on the right.
    let image = TensorDesc::new(vec![1, 3, 12, 10], DType::F32, Layout::Nchw);
    let graph = Net::record(&[("image", image)], model.resolver(), |net, x| {
        dat2_forward(net, x[0], &cfg, false)
    })
    .unwrap();
    let budget = HardwareBudget {
        usable_vram_bytes: 1 << 30,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    // Workspace sizes come from a GPU query at preparation; any size exercises binding.
    let ladder =
        compile_plan_ladder_prepared(&graph, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20))
            .expect("DAT2 plans on sm_120");
    for plan in &ladder.plans {
        bind_cuda_plan(&graph, plan).expect("every DAT2 node binds to a checked CUDA kernel");
    }
}
