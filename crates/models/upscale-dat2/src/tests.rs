use std::collections::BTreeMap;

use strassen::SmArch;
use strassen::author::plan_tile_axis;
use strassen::engine::Engine;
use strassen::exec::LiveExecBackend;
use strassen::model::NoopCallbacks;
use strassen::weights::WeightLoader;

use crate::config::{Dat2Config, ResiConnection, Upsampler};
use crate::model::{
    ALIGN, Dat2Model, OVERLAP, Resolution, RgbImage, RgbaImage, TILE, nchw_f32_to_rgb8, passes,
    picture_size, replicate_pad_min16, resize_lanczos3_plane_u8, resize_lanczos3_rgb8,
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

/// Tiled DAT2 against the pre-#5306 tiling, with real (non-zero) weights: the fewest equal
/// 32-aligned tiles, `(i + 1) / (edge + 1)` seam ramps and f64 accumulation. The reference runs
/// each tile through the untiled forward and blends it here with the old `upscale_models` math.
#[test]
fn dat2_tiling_matches_the_pre_port_grid_and_seam_blend() {
    // One 1920x1080 pass at TILE/OVERLAP/ALIGN, as before #5306.
    let axis = |side| plan_tile_axis(side, TILE, OVERLAP, ALIGN).unwrap();
    assert_eq!(
        (axis(1920).origins, axis(1920).size),
        (vec![0, 469, 939, 1408], 512)
    );
    assert_eq!(
        (axis(1080).origins, axis(1080).size),
        (vec![0, 348, 696], 384)
    );

    let cfg = Dat2Config::tiny_test();
    let scale = cfg.scale;
    let mut model = Dat2Model::synthetic(Engine::cpu(SmArch::Sm120), cfg, 42).unwrap();
    // Rows at 0 and 8, columns at 0, 7 and 14 (the port's stride-and-clamp grid: 0, 12, 14).
    let (h, w, tile, overlap) = (24, 30, 16, 4);
    let (rows, cols) = ([0, 8], [0, 7, 14]);
    assert_eq!(
        plan_tile_axis(h, tile, overlap, ALIGN).unwrap().origins,
        rows
    );
    assert_eq!(
        plan_tile_axis(w, tile, overlap, ALIGN).unwrap().origins,
        cols
    );
    let x: Vec<f32> = (0..3 * h * w)
        .map(|i| ((i as f32) * 0.037).sin() * 0.4 + 0.5)
        .collect();

    let (oh, ow, ot, edge) = (h * scale, w * scale, tile * scale, overlap * scale);
    let denom = (edge + 1) as f32;
    let ramp = |at: usize, side: usize, i: usize| {
        let mut weight = 1.0_f32;
        if at > 0 && i < edge {
            weight = weight.min((i + 1) as f32 / denom);
        }
        if at + tile < side && ot - 1 - i < edge {
            weight = weight.min((ot - i) as f32 / denom);
        }
        weight
    };
    let mut acc = vec![0.0_f64; 3 * oh * ow];
    let mut weight_sum = vec![0.0_f64; oh * ow];
    for top in rows {
        for left in cols {
            let crop: Vec<f32> = (0..3 * tile * tile)
                .map(|i| {
                    let (c, r, col) = (i / (tile * tile), i / tile % tile, i % tile);
                    x[(c * h + top + r) * w + left + col]
                })
                .collect();
            let y = model.forward_nchw(&crop, tile, tile, None).unwrap();
            for r in 0..ot {
                for c in 0..ot {
                    let weight = f64::from(ramp(top, h, r) * ramp(left, w, c));
                    let g = (top * scale + r) * ow + left * scale + c;
                    weight_sum[g] += weight;
                    for ch in 0..3 {
                        acc[ch * oh * ow + g] += f64::from(y[(ch * ot + r) * ot + c]) * weight;
                    }
                }
            }
        }
    }
    let reference = acc
        .iter()
        .enumerate()
        .map(|(i, v)| (v / weight_sum[i % (oh * ow)]) as f32);

    let mut noop = NoopCallbacks::new();
    let tiled = model
        .forward_tiled_nchw(&x, h, w, tile, overlap, None, &mut noop)
        .unwrap();
    assert_eq!(tiled.tiles_processed, rows.len() * cols.len());
    let max_diff = tiled
        .output
        .iter()
        .zip(reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "tiled DAT2 differs from the pre-port tiling by {max_diff}"
    );
}

#[test]
fn dat2_refuses_transposed_rpe_biases() {
    let cfg = Dat2Config::tiny_test();
    let engine = Engine::cpu(SmArch::Sm120);
    let synthetic = Dat2Model::synthetic(engine.clone(), cfg.clone(), 42).unwrap();
    let transposed = [(cfg.split_size.1 - 1) as f32, (cfg.split_size.0 - 1) as f32];
    let mut model = Dat2Model::from_resolver_and_backend(
        cfg,
        synthetic.resolver().clone(),
        LiveExecBackend::new(engine),
        Some(transposed),
        false,
    )
    .unwrap();
    let err = model
        .forward_nchw(&[0.5; 3 * 8 * 8], 8, 8, None)
        .expect_err("transposed checkpoint rpe_biases must be refused");
    assert!(err.to_string().contains("transposed"), "got: {err}");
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
