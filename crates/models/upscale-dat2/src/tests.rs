use std::collections::BTreeMap;

use strassen::kernels::{QuantLane, SmArch};
use strassen::v1::ctx::StepCtx;
use strassen::v1::engine::Engine;
use strassen::v1::weights::WeightLoader;

use crate::config::{Dat2Config, ResiConnection, Upsampler};
use crate::model::{
    Dat2Model, build_relative_position_index, build_rpe_biases, calculate_shift_mask, erf_f64,
    gelu_erf_f32,
};
use crate::tiling::{
    ALIGN, OVERLAP, Resolution, RgbImage, RgbaImage, TILE, linear_ramp, nchw_f32_to_rgb8, passes,
    picture_size, plan_tiles, replicate_pad_min16, resize_lanczos3_plane_u8, resize_lanczos3_rgb8,
    rgb8_to_nchw_f32, upscale_rgba_with_fn,
};

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i64_to_le_bytes(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn config_canonical_dat2_manifest_roundtrip_and_rpe_check() {
    let cfg = Dat2Config::canonical_dat2();
    let wl = WeightLoader::manifest();
    Dat2Model::from_loader(&wl, cfg.clone()).expect("build canonical DAT2 manifest");
    let manifest = wl.finish_manifest();
    assert!(!manifest.weights.is_empty());
    assert!(
        manifest.weights.iter().all(|w| w.group == "upscale_dat2"),
        "all DAT2 weights must be registered in pinned group \"upscale_dat2\" (never \"ungrouped\")"
    );
    assert!(
        manifest.groups.iter().any(|g| g.name == "upscale_dat2")
            && manifest.groups.iter().all(|g| g.name != "ungrouped"),
        "DAT2 manifest must bind pinned group \"upscale_dat2\" with zero ungrouped tensors"
    );

    let inferred = Dat2Config::from_manifest(&manifest).expect("infer canonical DAT2 config");
    assert_eq!(inferred, cfg);

    // Valid rpe_biases[-1] + 1 == (8, 32) passes.
    inferred
        .verify_rpe_biases_last([7.0, 31.0])
        .expect("exact (8, 32) rpe_biases must pass");

    // Transposed (32, 8) MUST be refused loudly.
    let err = inferred
        .verify_rpe_biases_last([31.0, 7.0])
        .expect_err("transposed rpe_biases must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("transposed"),
        "expected transposed refusal message, got: {msg}"
    );

    // Wrong window (4, 16) MUST be refused loudly.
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

    // Verify component-prefixed `"model."` shape maps and `attn_mask_0` img_size inference.
    let mut prefixed = BTreeMap::new();
    for w in &manifest.weights {
        prefixed.insert(format!("model.{}", w.key), w.shape.as_slice().to_vec());
    }
    prefixed.insert(
        "model.layers.0.blocks.2.attn.attn_mask_0".to_owned(),
        vec![16, 16, 16], // sqrt(16 * 16) = 16
    );
    let inferred_prefixed =
        Dat2Config::from_shapes_with_rpe_last(&prefixed, [1.0, 3.0]).expect("prefixed inference");
    assert_eq!(inferred_prefixed.img_size, 16);
    assert_eq!(inferred_prefixed.split_size, (2, 4));
    assert_eq!(inferred_prefixed.resi_connection, ResiConnection::ThreeConv);
    assert_eq!(inferred_prefixed.upsampler, Upsampler::PixelShuffleDirect);
    assert!(!inferred_prefixed.qkv_bias);
    assert_eq!(inferred_prefixed.scale, 3);

    // Non-DAT map must fail loudly.
    let empty = BTreeMap::new();
    assert!(Dat2Config::from_shapes(&empty).is_err());
}

#[test]
fn tiling_picture_size_and_passes_match_upscale_models() {
    // 16:9 exact matches
    assert_eq!(picture_size(1280, 720, Resolution::R1080p).unwrap(), (1920, 1080));
    assert_eq!(picture_size(1280, 720, Resolution::R1440p).unwrap(), (2560, 1440));
    assert_eq!(picture_size(1280, 720, Resolution::R2160p).unwrap(), (3840, 2160));

    // 21:9 at 2160p (from upscale_models/__init__.py docstring): 4399x1885
    assert_eq!(picture_size(2100, 900, Resolution::R2160p).unwrap(), (4399, 1885));

    // Square at 2160p: short-side scale is 2160/S, area scale is sqrt(3840*2160)/S = 2880/S -> 2160x2160
    assert_eq!(picture_size(512, 512, Resolution::R2160p).unwrap(), (2160, 2160));

    // Portrait 9:16 at 1080p -> 1080x1920
    assert_eq!(picture_size(360, 640, Resolution::R1080p).unwrap(), (1080, 1920));

    // passes(): 225px JPEG to 2160p at 4x -> pass 1 = 900 (2*900 <= 2160) -> pass 2 = 3600 -> 2 passes
    assert_eq!(passes(225, 225, (2160, 2160), 4).unwrap(), 2);
    // 540px to 2160p at 4x -> pass 1 = 2160 -> 1 pass
    assert_eq!(passes(960, 540, (3840, 2160), 4).unwrap(), 1);
    // 300px to 2160p at 4x -> pass 1 = 1200 (2*1200 = 2400 > 2160) -> 1 pass
    assert_eq!(passes(300, 300, (2160, 2160), 4).unwrap(), 1);
    // 1x restoration model terminates in 1 pass
    assert_eq!(passes(200, 200, (2160, 2160), 1).unwrap(), 1);
}

#[test]
fn tiling_plan_and_linear_ramp_constant_field_invariance() {
    // 512px fits in one tile
    let p512 = plan_tiles(512);
    assert_eq!(p512.origins, vec![0]);
    assert_eq!(p512.tile_size, 512);

    // 1024px takes 3 tiles of 384 at [0, 320, 640] (matches upscale_models/model.py docstring)
    let p1024 = plan_tiles(1024);
    assert_eq!(p1024.tile_size, 384);
    assert_eq!(p1024.origins, vec![0, 320, 640]);
    assert_eq!(p1024.tile_size % ALIGN, 0);
    assert!(p1024.tile_size <= TILE);
    assert_eq!(*p1024.origins.last().unwrap() + p1024.tile_size, 1024);

    // Constant-field stitching invariance across both 1024x768 (multi-tile) and 512x512 (single-tile)
    for (h, w, scale) in [(768usize, 1024usize, 2usize), (512, 512, 4)] {
        let rows = plan_tiles(h);
        let cols = plan_tiles(w);
        let th = rows.tile_size;
        let tw = cols.tile_size;
        let oh = h * scale;
        let ow = w * scale;
        let mut acc = vec![0.0f64; oh * ow];
        let mut total = vec![0.0f64; oh * ow];
        let constant = 0.731_25f64;

        for &top in &rows.origins {
            for &left in &cols.origins {
                let toh = th * scale;
                let tow = tw * scale;
                let ramp = linear_ramp(
                    toh,
                    tow,
                    top > 0,
                    left > 0,
                    top + th < h,
                    left + tw < w,
                    scale,
                );
                let oy0 = top * scale;
                let ox0 = left * scale;
                for r in 0..toh {
                    for c in 0..tow {
                        let rw = f64::from(ramp[r * tow + c]);
                        let idx = (oy0 + r) * ow + (ox0 + c);
                        acc[idx] += constant * rw;
                        total[idx] += rw;
                    }
                }
            }
        }
        for idx in 0..(oh * ow) {
            assert!(total[idx] > 0.0, "zero blend weight at pixel {idx}");
            let stitched = acc[idx] / total[idx];
            assert!(
                (stitched - constant).abs() < 1e-6,
                "constant-field mismatch at {idx}: got {stitched}, expected {constant}"
            );
        }
    }
    assert_eq!(OVERLAP, 32);
}

#[test]
fn replicate_pad_min16_rgb8_and_lanczos_alpha_passthrough() {
    // Min-16 replicate padding on 4x5 single-channel image
    let mut small = vec![0.0f32; 4 * 5];
    for r in 0..4 {
        for c in 0..5 {
            small[r * 5 + c] = (r * 10 + c) as f32;
        }
    }
    let (padded, ph, pw) = replicate_pad_min16(&small, 1, 4, 5).unwrap();
    assert_eq!((ph, pw), (16, 16));
    assert_eq!(padded[0], 0.0);
    // Right edge replicated across columns 5..16
    assert_eq!(padded[15], 4.0);
    // Bottom-right corner replicated from (3, 4) = 34.0
    assert_eq!(padded[15 * 16 + 15], 34.0);

    // >= 16 is untouched
    let ok_img = vec![0.5f32; 3 * 16 * 20];
    let (_, ph2, pw2) = replicate_pad_min16(&ok_img, 3, 16, 20).unwrap();
    assert_eq!((ph2, pw2), (16, 20));

    // RGB8 <-> NCHW F32 exact round-trip across all 256 byte values
    let mut rgb_all = vec![0u8; 256 * 3];
    for i in 0..256 {
        rgb_all[3 * i] = i as u8;
        rgb_all[3 * i + 1] = (255 - i) as u8;
        rgb_all[3 * i + 2] = ((i * 7) & 0xFF) as u8;
    }
    let nchw = rgb8_to_nchw_f32(&rgb_all, 16, 16).unwrap();
    let rt = nchw_f32_to_rgb8(&nchw, 16, 16).unwrap();
    assert_eq!(rt, rgb_all);

    // Lanczos-3 preserves constant fields exactly and resizes RGB + alpha cleanly
    let const_rgb = [42u8, 128, 211].repeat(16 * 12);
    let resized = resize_lanczos3_rgb8(&const_rgb, 16, 12, 37, 29).unwrap();
    assert_eq!(resized.len(), 37 * 29 * 3);
    for px in resized.as_chunks::<3>().0 {
        assert_eq!(px, &[42, 128, 211]);
    }
    let const_a = vec![180u8; 16 * 12];
    let resized_a = resize_lanczos3_plane_u8(&const_a, 16, 12, 37, 29).unwrap();
    assert!(resized_a.iter().all(|&v| v == 180));

    // Opaque RGBA -> alpha omitted (None)
    let opaque = RgbaImage::new(
        16,
        9,
        [100u8, 150, 200, 255].repeat(16 * 9),
    )
    .unwrap();
    let out_opaque = upscale_rgba_with_fn(&opaque, Resolution::R1080p, 4, |img| {
        // Fake 4x nearest pass for unit test
        let data = resize_lanczos3_rgb8(&img.data, img.width, img.height, img.width * 4, img.height * 4)?;
        RgbImage::new(img.width * 4, img.height * 4, data)
    })
    .unwrap();
    assert_eq!((out_opaque.width, out_opaque.height), (1920, 1080));
    assert!(out_opaque.alpha.is_none());

    // Semi-transparent RGBA -> alpha preserved & resized to target dimensions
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
    assert!(a_plane[0] < 100);
    assert!(a_plane[a_plane.len() - 1] > 200);
}

#[test]
fn erf_and_gelu_erf_reference_accuracy() {
    assert!((erf_f64(0.0) - 0.0).abs() < 1e-14);
    assert!((erf_f64(1.0) - 0.842_700_792_949_714_9).abs() < 1e-12);
    assert!((erf_f64(2.5) - 0.999_593_047_982_555).abs() < 1e-12);
    assert!((erf_f64(-1.5) - (-0.966_105_146_475_310_8)).abs() < 1e-12);
    assert!((gelu_erf_f32(1.0) - 0.841_344_7).abs() < 1e-6);
    assert!((gelu_erf_f32(-1.0) - (-0.158_655_26)).abs() < 1e-6);

    // Verify shift mask places -100.0 across boundary windows and 0.0 inside interior windows.
    let mask = calculate_shift_mask(8, 8, 2, 4, 1, 2);
    assert_eq!(mask.len(), 8 * 8 * 8);
    // Window 0 is strictly inside region (0, 0), so all entries are 0.0.
    assert!(mask[0..64].iter().all(|&v| v == 0.0));
    // Last window (index 7) spans both row & col cyclic wrap boundaries, so it has -100.0 entries.
    assert!(mask[7 * 64..8 * 64].iter().any(|&v| v == -100.0));
}

#[test]
fn dat2_tiny_end_to_end_pixelshuffle_dstb_dctb_sgfn_and_non_multiple_size() {
    let cfg = Dat2Config::tiny_test();
    assert!(Dat2Config::is_shifted_dstb(0, 2));
    assert!(!Dat2Config::is_shifted_dstb(0, 0));
    assert!(Dat2Config::is_shifted_dstb(1, 0));

    let engine = Engine::cpu(SmArch::Sm89);
    let wl = WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, 42);
    let model = Dat2Model::from_loader(&wl, cfg.clone()).expect("load tiny DAT2");
    let ctx = StepCtx::with_engine(engine, 32 * 1024 * 1024).expect("ctx");

    // 1) Multiple-of-split input: [1, 3, 8, 8] -> [1, 3, 16, 16]
    let x_data: Vec<f32> = (0..(3 * 8 * 8))
        .map(|i| ((i as f32) * 0.031).sin() * 0.4 + 0.5)
        .collect();
    let x = ctx.from_host_f32(&x_data, [1, 3, 8, 8]).unwrap();
    let y1 = model.forward(&ctx, &x).expect("forward 8x8");
    let y2 = model.forward(&ctx, &x).expect("deterministic repeat");
    assert_eq!(y1.shape(), &[1, 3, 16, 16]);
    let v1 = ctx.to_host_f32(&y1).unwrap();
    let v2 = ctx.to_host_f32(&y2).unwrap();
    assert!(v1.iter().all(|v| v.is_finite()));
    assert_eq!(v1, v2, "DAT2 forward must be deterministic");

    // 2) Non-multiple-of-split input (exercises bottom/right padding inside DSTB): [1, 3, 5, 7] -> [1, 3, 10, 14]
    let x_odd: Vec<f32> = (0..(3 * 5 * 7))
        .map(|i| ((i as f32) * 0.07).cos() * 0.3 + 0.5)
        .collect();
    let x_odd_t = ctx.from_host_f32(&x_odd, [1, 3, 5, 7]).unwrap();
    let y_odd = model.forward(&ctx, &x_odd_t).expect("forward 5x7");
    assert_eq!(y_odd.shape(), &[1, 3, 10, 14]);
    assert!(ctx.to_host_f32(&y_odd).unwrap().iter().all(|v| v.is_finite()));

    // 3) Min-16 replicate padding via forward_tiled on 6x10 -> [1, 3, 12, 20]
    let x_small: Vec<f32> = (0..(3 * 6 * 10))
        .map(|i| ((i % 17) as f32) / 16.0)
        .collect();
    let x_small_t = ctx.from_host_f32(&x_small, [1, 3, 6, 10]).unwrap();
    let y_small = model.forward_tiled(&ctx, &x_small_t).expect("forward_tiled 6x10");
    assert_eq!(y_small.shape(), &[1, 3, 12, 20]);
    assert!(ctx.to_host_f32(&y_small).unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn dat2_pixelshuffledirect_and_threeconv_end_to_end() {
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
    let wl = WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, 77);
    let model = Dat2Model::from_loader(&wl, cfg).expect("load direct+3conv DAT2");
    let ctx = StepCtx::with_engine(engine, 32 * 1024 * 1024).expect("ctx");

    let x_data: Vec<f32> = (0..(3 * 6 * 8))
        .map(|i| ((i as f32) * 0.05).sin() * 0.25 + 0.5)
        .collect();
    let x = ctx.from_host_f32(&x_data, [1, 3, 6, 8]).unwrap();
    let y = model.forward(&ctx, &x).expect("forward direct+3conv 3x");
    assert_eq!(y.shape(), &[1, 3, 18, 24]);
    let vals = ctx.to_host_f32(&y).unwrap();
    assert!(vals.iter().all(|v| v.is_finite()));
}

#[test]
fn dat2_tiled_vs_untiled_parity_and_rpe_transposed_refusal() {
    // Build a real host-mapped DAT2 model (not synthetic) with:
    // - valid canonical rpe_biases & relative_position_index
    // - zeroed residual-group projections so the skip path `conv_first -> conv_before_upsample -> upsample -> conv_last`
    //   is strictly local (receptive field well inside the overlap margin), making tiled == untiled exact!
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
    let manifest_wl = WeightLoader::manifest();
    Dat2Model::from_loader(&manifest_wl, cfg.clone()).unwrap();
    let manifest = manifest_wl.finish_manifest();

    let mut host_map: BTreeMap<String, (Vec<u8>, strassen::v1::tensor::DimVec, strassen::v1::tensor::DType)> =
        BTreeMap::new();
    for w in &manifest.weights {
        let numel = w.shape.numel().unwrap();
        let bytes = if w.key.ends_with(".rpe_biases") {
            let (h_sp, w_sp) = if w.key.contains(".attns.0.") {
                cfg.split_size
            } else {
                (cfg.split_size.1, cfg.split_size.0)
            };
            f32_to_le_bytes(&build_rpe_biases(h_sp, w_sp))
        } else if w.key.ends_with(".relative_position_index") {
            let (h_sp, w_sp) = if w.key.contains(".attns.0.") {
                cfg.split_size
            } else {
                (cfg.split_size.1, cfg.split_size.0)
            };
            let idx_i64: Vec<i64> = build_relative_position_index(h_sp, w_sp)
                .into_iter()
                .map(|v| v as i64)
                .collect();
            i64_to_le_bytes(&idx_i64)
        } else if w.key.ends_with(".running_var") || w.key.ends_with(".temperature") {
            f32_to_le_bytes(&vec![1.0f32; numel])
        } else if w.key == "conv_first.weight"
            || w.key == "conv_before_upsample.0.weight"
            || w.key == "upsample.0.weight"
            || w.key == "conv_last.weight"
        {
            // Pointwise-only 1x1 center tap (zero border halo) so local tiled == untiled bit-accurately!
            let [oc, ic, kh, kw] = [w.shape[0], w.shape[1], w.shape[2], w.shape[3]];
            let mut vals = vec![0.0f32; numel];
            for o in 0..oc {
                for i in 0..ic {
                    let v = (((o * 13 + i * 7 + 3) % 11) as f32 - 5.0) * 0.04;
                    vals[((o * ic + i) * kh + 1) * kw + 1] = v;
                }
            }
            f32_to_le_bytes(&vals)
        } else {
            f32_to_le_bytes(&vec![0.0f32; numel])
        };
        host_map.insert(w.key.clone(), (bytes, w.shape, w.dtype));
    }

    let engine = Engine::cpu(SmArch::Sm89);
    let wl = WeightLoader::from_host_bytes_on_engine(engine.clone(), host_map.clone()).unwrap();
    let model = Dat2Model::from_loader(&wl, cfg.clone()).expect("load host-mapped DAT2");
    let ctx = StepCtx::with_engine(engine.clone(), 32 * 1024 * 1024).unwrap();

    // 1) Multi-tile (24x20 with tile=16, overlap=4, align=4) vs untiled forward parity!
    let x_data: Vec<f32> = (0..(3 * 24 * 20))
        .map(|i| ((i as f32) * 0.023).sin() * 0.35 + 0.5)
        .collect();
    let x = ctx.from_host_f32(&x_data, [1, 3, 24, 20]).unwrap();
    let untiled = model.forward(&ctx, &x).expect("untiled 24x20");
    let tiled = model
        .forward_tiled_with(&ctx, &x, 16, 4, 4)
        .expect("tiled 24x20");
    assert_eq!(untiled.shape(), &[1, 3, 48, 40]);
    assert_eq!(tiled.shape(), &[1, 3, 48, 40]);
    let u_vals = ctx.to_host_f32(&untiled).unwrap();
    let t_vals = ctx.to_host_f32(&tiled).unwrap();
    let max_diff = u_vals
        .iter()
        .zip(t_vals.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "tiled vs untiled max abs diff {max_diff} exceeded 1e-5"
    );

    // 2) End-to-end RGBA upscale with semi-transparent alpha pass-through
    let mut rgba_bytes = vec![0u8; 16 * 16 * 4];
    for i in 0..(16 * 16) {
        rgba_bytes[4 * i] = (i % 256) as u8;
        rgba_bytes[4 * i + 1] = ((i * 3) % 256) as u8;
        rgba_bytes[4 * i + 2] = 128;
        rgba_bytes[4 * i + 3] = if i < 128 { 120 } else { 255 };
    }
    let rgba = RgbaImage::new(16, 16, rgba_bytes).unwrap();
    let rgb_out = model
        .upscale_rgb8_tiled(&ctx, &rgba.split_rgb_alpha().0)
        .expect("upscale_rgb8_tiled");
    assert_eq!((rgb_out.width, rgb_out.height), (32, 32));

    // 3) Transposed rpe_biases in a host-mapped checkpoint MUST be refused at forward time!
    let mut bad_map = host_map;
    let rpe_key = "layers.0.blocks.0.attn.attns.0.rpe_biases".to_owned();
    let (_, rpe_shape, rpe_dtype) = bad_map.get(&rpe_key).unwrap().clone();
    bad_map.insert(
        rpe_key,
        (
            f32_to_le_bytes(&build_rpe_biases(cfg.split_size.1, cfg.split_size.0)),
            rpe_shape,
            rpe_dtype,
        ),
    );
    let bad_wl = WeightLoader::from_host_bytes_on_engine(engine.clone(), bad_map).unwrap();
    let bad_model = Dat2Model::from_loader(&bad_wl, cfg).unwrap();
    let err = bad_model
        .forward(&ctx, &x)
        .expect_err("transposed checkpoint rpe_biases must be refused at forward");
    assert!(
        err.to_string().contains("transposed"),
        "expected transposed refusal, got: {err}"
    );
}

#[test]
fn hardening_rejects_invalid_tile_params_and_non_divisible_split_size() {
    // 1) Non-divisible split_size (6, 8) and (8, 6) MUST be refused cleanly by Dat2Config::validate.
    let mut bad_cfg = Dat2Config::tiny_test();
    bad_cfg.split_size = (6, 8);
    assert!(
        bad_cfg.validate().is_err(),
        "split_size (6, 8) must fail validation"
    );
    bad_cfg.split_size = (8, 6);
    assert!(
        bad_cfg.validate().is_err(),
        "split_size (8, 6) must fail validation"
    );

    // 2) forward_tiled_with MUST return Err(Error::Config) (not panic) for tile <= overlap or align == 0.
    let cfg = Dat2Config::tiny_test();
    let engine = Engine::cpu(SmArch::Sm89);
    let wl = WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, 99);
    let model = Dat2Model::from_loader(&wl, cfg).unwrap();
    let ctx = StepCtx::with_engine(engine, 16 * 1024 * 1024).unwrap();
    let x = ctx
        .from_host_f32(&vec![0.5f32; 3 * 20 * 20], [1, 3, 20, 20])
        .unwrap();

    assert!(
        model.forward_tiled_with(&ctx, &x, 8, 8, 4).is_err(),
        "tile == overlap must return Err"
    );
    assert!(
        model.forward_tiled_with(&ctx, &x, 4, 8, 4).is_err(),
        "tile < overlap must return Err"
    );
    assert!(
        model.forward_tiled_with(&ctx, &x, 16, 4, 0).is_err(),
        "align == 0 must return Err"
    );

    // 3) passes() terminates cleanly even at target == (usize::MAX, usize::MAX).
    let max_passes = passes(256, 256, (usize::MAX, usize::MAX), 4).unwrap();
    assert!(max_passes >= 1);
}
