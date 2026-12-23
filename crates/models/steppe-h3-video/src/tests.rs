//! Comprehensive unit & end-to-end tests for `steppe-h3-video` (`#4311`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::{QuantLane, SmArch};
use strassen::graph::{GraphState, StepGraph};
use strassen::tensor::DType;
use strassen::weights::WeightLoader;
use tensorfs::format::{Body, ClassRef, Component, Dtype as TfsDtype, Location, Tensor as TfsTensor};

use crate::{
    STEPPE_4STEP_PARAM_COUNT, STEPPE_4STEP_TENSOR_COUNT, STEPPE_BASE_PARAM_COUNT,
    STEPPE_BASE_TENSOR_COUNT, STEPPE_GRAPH_SLOT_NAMESPACE, SpatialTilingConfig,
    SteppeGraphState, SteppeH3VideoConfig, SteppeH3VideoPipeline, SteppeH3VideoTransformer,
    SteppeUpscaleMode, SteppeUpscaleOptions, TemporalTilingConfig, build_rope_2d, build_rope_3d,
    compute_sigma_schedule, latent_time_centers, looks_like_steppe_h3_video_component,
    pixel_frames_of, plan_temporal_windows, roll_hw, sinusoidal_embedding, target_frame_count,
    temporal_interpolation, validate_source_frames,
};

fn tiny_config(guided: bool, depth: usize, spatiotemporal_every: usize) -> SteppeH3VideoConfig {
    SteppeH3VideoConfig {
        in_channels: 24,
        width: 32,
        depth,
        head_dim: 16, // 2 heads × 16 dim (8 pairs -> 4/axis 2D, 2/axis 3D + 2 unrotated pairs!)
        mlp_ratio: 2, // ffn_dim = 64
        condition_dim: 32,
        frequency_dim: 16,
        source_encoder_blocks: 1,
        source_encoder_groups: 8,
        spatiotemporal_every,
        window_size: 8,
        rope_base: 100.0,
        norm_eps: 1e-6,
        guided,
    }
}

fn encode_f32_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_bf16_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7fff + lsb);
        let bf16 = (rounded >> 16) as u16;
        out.extend_from_slice(&bf16.to_le_bytes());
    }
    out
}

fn deterministic_latents(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i as u32).wrapping_mul(2654435761) ^ seed) as f32;
            (x * 0.0001).sin() * 0.5
        })
        .collect()
}

// 1. Verify exact 1:1 bijection between `SteppeH3VideoTransformer::load` manifests and
// `crates/tensorfs-tools/families/steppe-h3-video.json` for BOTH 377-tensor (`4step`) and 373-tensor (`base`)!
#[test]
fn manifest_matches_tensorfs_family_4step_and_base() {
    let fam: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tensorfs-tools/families/steppe-h3-video.json"
    ))
    .expect("valid steppe-h3-video.json family spec");
    assert_eq!(fam["name"].as_str(), Some("steppe-h3-video"));
    let def = &fam["components"]["upscaler"];
    let fam_4step: BTreeMap<String, Vec<usize>> = def["keys"]
        .as_array()
        .expect("upscaler keys array")
        .iter()
        .map(|entry| {
            let pair = entry.as_array().expect("key/shape pair");
            let key = pair[0].as_str().expect("tensor key string").to_owned();
            let shape = pair[1]
                .as_array()
                .expect("shape array")
                .iter()
                .map(|d| d.as_u64().expect("shape dim u64") as usize)
                .collect();
            (key, shape)
        })
        .collect();
    let optional: BTreeSet<&str> = def["optional"]
        .as_array()
        .expect("upscaler optional array")
        .iter()
        .map(|k| k.as_str().expect("optional key string"))
        .collect();
    let fam_base: BTreeMap<String, Vec<usize>> = fam_4step
        .iter()
        .filter(|(k, _)| !optional.contains(k.as_str()))
        .map(|(k, s)| (k.clone(), s.clone()))
        .collect();
    assert_eq!(fam_4step.len(), STEPPE_4STEP_TENSOR_COUNT);
    assert_eq!(fam_base.len(), STEPPE_BASE_TENSOR_COUNT);

    // 4-step manifest (377 tensors: 375 BF16 + 2 F32)
    let loader_4step = WeightLoader::manifest();
    let _model_4step =
        SteppeH3VideoTransformer::load(SteppeH3VideoConfig::canonical_4step(), &loader_4step)
            .expect("canonical 4step manifest load");
    let manifest_4step = loader_4step.finish_manifest();
    assert_eq!(manifest_4step.weights.len(), STEPPE_4STEP_TENSOR_COUNT);
    let mut got_4step = BTreeMap::new();
    let mut f32_keys = BTreeSet::new();
    let mut params_4step = 0u64;
    for t in &manifest_4step.weights {
        let shape: Vec<usize> = t.shape.as_slice().to_vec();
        params_4step += shape.iter().map(|&d| d as u64).product::<u64>();
        if t.dtype == DType::F32 {
            f32_keys.insert(t.key.clone());
        } else {
            assert_eq!(t.dtype, DType::Bf16, "unexpected dtype for {}", t.key);
        }
        got_4step.insert(t.key.clone(), shape);
    }
    assert_eq!(got_4step, fam_4step);
    assert_eq!(params_4step, STEPPE_4STEP_PARAM_COUNT);
    assert_eq!(
        f32_keys,
        BTreeSet::from(["residual_mean".to_owned(), "residual_std".to_owned()])
    );

    // Base manifest (373 tensors: 371 BF16 + 2 F32)
    let loader_base = WeightLoader::manifest();
    let _model_base =
        SteppeH3VideoTransformer::load(SteppeH3VideoConfig::canonical_base(), &loader_base)
            .expect("canonical base manifest load");
    let manifest_base = loader_base.finish_manifest();
    assert_eq!(manifest_base.weights.len(), STEPPE_BASE_TENSOR_COUNT);
    let mut got_base = BTreeMap::new();
    let mut params_base = 0u64;
    for t in &manifest_base.weights {
        let shape: Vec<usize> = t.shape.as_slice().to_vec();
        params_base += shape.iter().map(|&d| d as u64).product::<u64>();
        got_base.insert(t.key.clone(), shape);
    }
    assert_eq!(got_base, fam_base);
    assert_eq!(params_base, STEPPE_BASE_PARAM_COUNT);

    // Component detection & config inference for both variants
    let make_comp = |keys: &BTreeMap<String, Vec<usize>>| Component {
        name: "upscaler".into(),
        class: ClassRef::new("steppe", "1.4.0", "H3VideoMultistepStudentTransformer"),
        config: serde_json::Map::new(),
        tensors: keys
            .iter()
            .map(|(k, s)| TfsTensor {
                key: k.clone(),
                dtype: if k == "residual_mean" || k == "residual_std" {
                    TfsDtype::F32
                } else {
                    TfsDtype::BF16
                },
                shape: s.iter().map(|&d| d as u64).collect(),
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: 16,
                }),
            })
            .collect(),
        assets: BTreeMap::new(),
        config_file: None,
    };
    let comp_4step = make_comp(&fam_4step);
    assert!(looks_like_steppe_h3_video_component(&comp_4step));
    assert_eq!(
        SteppeH3VideoConfig::from_component(&comp_4step).unwrap(),
        SteppeH3VideoConfig::canonical_4step()
    );

    let comp_base = make_comp(&fam_base);
    assert!(looks_like_steppe_h3_video_component(&comp_base));
    assert_eq!(
        SteppeH3VideoConfig::from_component(&comp_base).unwrap(),
        SteppeH3VideoConfig::canonical_base()
    );
}

/// 2. Verify H3 frame geometry, `latent_time_centers`, `temporal_interpolation`, and sinusoidal freqs.
#[test]
fn h3_geometry_time_centers_and_sinusoidal_math() {
    assert_eq!(pixel_frames_of(1).unwrap(), 1);
    assert_eq!(pixel_frames_of(2).unwrap(), 5);
    assert_eq!(pixel_frames_of(7).unwrap(), 22);
    assert_eq!(pixel_frames_of(12).unwrap(), 39);
    assert_eq!(pixel_frames_of(22).unwrap(), 73);
    assert_eq!(pixel_frames_of(37).unwrap(), 124);

    assert_eq!(target_frame_count(7, true).unwrap(), 12);
    assert_eq!(target_frame_count(12, true).unwrap(), 22);
    assert_eq!(target_frame_count(22, true).unwrap(), 42);
    assert_eq!(target_frame_count(37, true).unwrap(), 72);
    assert_eq!(target_frame_count(1, false).unwrap(), 1);
    assert_eq!(target_frame_count(2, false).unwrap(), 2);

    // Invalid grids & temporal T_s < 7 must fail loudly.
    assert!(validate_source_frames(0, false).is_err());
    assert!(validate_source_frames(5, false).is_err());
    assert!(validate_source_frames(2, true).is_err());
    assert!(validate_source_frames(1, true).is_err());

    // Time centers match `latent_time_centers(22, 2.0)` (7 entries) -> `latent_time_centers(39, 1.0)` (12 entries).
    let src_tc = latent_time_centers(22, 2.0).unwrap();
    let tgt_tc = latent_time_centers(39, 1.0).unwrap();
    assert_eq!(src_tc.len(), 7);
    assert_eq!(tgt_tc.len(), 12);
    assert!((src_tc[0] - 0.0).abs() < 1e-6);
    assert!((tgt_tc[0] - 0.0).abs() < 1e-6);

    let interp = temporal_interpolation(7, 12).unwrap();
    assert_eq!(interp.len(), 12);
    assert_eq!(interp[0].first, 0);
    assert_eq!(interp[0].second, 0);
    assert_eq!(interp[0].weight, 0.0);
    for step in &interp {
        assert!(step.first <= step.second);
        assert!(step.second < 7);
        assert!((0.0..=1.0).contains(&step.weight));
    }

    // Sinusoidal embedding uses `half_dim` denominator (NOT `half_dim - 1`).
    let emb = sinusoidal_embedding(0.5, 1000.0, 256);
    assert_eq!(emb.len(), 256);
    // Index 0: freq = 1.0 -> sin(500.0), cos(500.0)
    assert!((emb[0] - 500.0_f32.sin()).abs() < 1e-5);
    assert!((emb[128] - 500.0_f32.cos()).abs() < 1e-5);
    // Last index 127: freq = exp(-ln(10000) * 127 / 128) (strictly > 1e-4, unlike 127/127 == 1e-4).
    let expected_freq_last = (-10_000.0_f32.ln() * 127.0 / 128.0).exp();
    assert!((emb[127] - (500.0 * expected_freq_last).sin()).abs() < 1e-5);
}

/// 3. Verify 4-step vs 30-step schedules and CFG+HFF execution paths.
#[test]
fn schedules_4step_and_30step_cfg_hff() {
    let s4 = compute_sigma_schedule(4, 1.0).unwrap();
    assert_eq!(s4, vec![1.0, 0.75, 0.5, 0.25, 0.0]);

    let s30 = compute_sigma_schedule(30, 2.0).unwrap();
    assert_eq!(s30.len(), 31);
    assert!((s30[0] - 1.0).abs() < 1e-6);
    assert!((s30[30] - 0.0).abs() < 1e-6);
    // Midpoint u = 0.5, shift = 2.0 -> 2*0.5 / (1 + 1*0.5) = 2/3
    assert!((s30[15] - (2.0 / 3.0)).abs() < 1e-5);
    for w in s30.windows(2) {
        assert!(w[0] > w[1], "sigma schedule must be strictly decreasing");
    }

    // Fast4Step rejects base (unguided) config, steps > 4, or shift != 1.0.
    let cfg_base = tiny_config(false, 2, 4);
    let cfg_4step = tiny_config(true, 2, 4);
    assert!(
        SteppeUpscaleOptions::fast_4step(SteppeUpscaleMode::Spatial)
            .resolve_schedule(&cfg_base)
            .is_err()
    );
    let mut bad_steps = SteppeUpscaleOptions::fast_4step(SteppeUpscaleMode::Spatial);
    bad_steps.steps = Some(5);
    assert!(bad_steps.resolve_schedule(&cfg_4step).is_err());
    let mut bad_shift = SteppeUpscaleOptions::fast_4step(SteppeUpscaleMode::Spatial);
    bad_shift.shift = Some(2.0);
    assert!(bad_shift.resolve_schedule(&cfg_4step).is_err());

    // End-to-end Base mode with HFF + CFG produces distinct finite output from unguided & null-HFF.
    let engine = Engine::cpu(SmArch::Sm120);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 101);
    let model = SteppeH3VideoTransformer::load(cfg_base, &loader).unwrap();
    let pipe = SteppeH3VideoPipeline::new(engine, model);

    let src = deterministic_latents(24 * 2 * 4 * 4, 7);
    let mut opt_null = SteppeUpscaleOptions::base_30step(SteppeUpscaleMode::Spatial);
    opt_null.steps = Some(2);
    opt_null.hff = None;
    opt_null.guidance = 1.0;

    let mut opt_hff = opt_null.clone();
    opt_hff.hff = Some(0.95);
    opt_hff.guidance = 1.0;

    let mut opt_cfg = opt_hff.clone();
    opt_cfg.guidance = 2.5;

    let r_null = pipe.upscale(&src, [1, 24, 2, 4, 4], &opt_null).unwrap();
    let r_hff = pipe.upscale(&src, [1, 24, 2, 4, 4], &opt_hff).unwrap();
    let r_cfg = pipe.upscale(&src, [1, 24, 2, 4, 4], &opt_cfg).unwrap();

    assert!(r_cfg.latents_f32.iter().all(|v| v.is_finite()));
    let diff_hff: f32 = r_null
        .latents_f32
        .iter()
        .zip(&r_hff.latents_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    let diff_cfg: f32 = r_hff
        .latents_f32
        .iter()
        .zip(&r_cfg.latents_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(diff_hff > 1e-4, "HFF=0.95 must differ from null_hff (diff={diff_hff})");
    assert!(diff_cfg > 1e-4, "CFG guidance=2.5 must differ from guidance=1.0 (diff={diff_cfg})");
}

// 4. Tiny-weight end-to-end tests: Spatial 2× (aligned & unaligned pad/crop), Temporal 2×,
// and Combined Spatiotemporal 2×+2×!
#[test]
fn end_to_end_spatial_temporal_and_spatiotemporal_2x() {
    let engine = Engine::cpu(SmArch::Sm120);
    let cfg = tiny_config(true, 4, 4); // depth=4 so block 3 is 3D spatiotemporal!
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
    let model = SteppeH3VideoTransformer::load(cfg, &loader).unwrap();
    let pipe = SteppeH3VideoPipeline::new(engine, model);

    // 4a. Spatial 2× aligned: [1, 24, 2, 4, 4] -> [1, 24, 2, 8, 8]
    let src_sp = deterministic_latents(24 * 2 * 4 * 4, 1);
    let opt_sp = SteppeUpscaleOptions::fast_4step(SteppeUpscaleMode::Spatial);
    let res_sp = pipe.upscale(&src_sp, [1, 24, 2, 4, 4], &opt_sp).unwrap();
    assert_eq!((res_sp.batch, res_sp.channels, res_sp.t_out, res_sp.h_out, res_sp.w_out), (1, 24, 2, 8, 8));
    assert_eq!(res_sp.pixel_frames_out, 5);
    assert_eq!(res_sp.steps, 4);
    assert!(res_sp.latents_f32.iter().all(|v| v.is_finite()));

    // 4b. Spatial 2× non-window-aligned (tests replicate pad -> crop): [1, 24, 2, 3, 5] -> [1, 24, 2, 6, 10]
    let src_odd = deterministic_latents(24 * 2 * 3 * 5, 2);
    let mut opt_odd = SteppeUpscaleOptions::fast_4step(SteppeUpscaleMode::Spatial);
    opt_odd.steps = Some(2);
    let res_odd = pipe.upscale(&src_odd, [1, 24, 2, 3, 5], &opt_odd).unwrap();
    assert_eq!((res_odd.t_out, res_odd.h_out, res_odd.w_out), (2, 6, 10));
    assert_eq!(res_odd.latents_f32.len(), 24 * 2 * 6 * 10);
    assert!(res_odd.latents_f32.iter().all(|v| v.is_finite()));

    // 4c. Temporal 2×: [1, 24, 7, 8, 8] -> [1, 24, 12, 8, 8] (T_t = 2*7 - 2 = 12)
    let src_t = deterministic_latents(24 * 7 * 8 * 8, 3);
    let mut opt_t = SteppeUpscaleOptions::fast_4step(SteppeUpscaleMode::Temporal);
    opt_t.steps = Some(2);
    let res_t = pipe.upscale(&src_t, [1, 24, 7, 8, 8], &opt_t).unwrap();
    assert_eq!((res_t.t_out, res_t.h_out, res_t.w_out), (12, 8, 8));
    assert_eq!(res_t.pixel_frames_out, 39);
    assert!(res_t.latents_f32.iter().all(|v| v.is_finite()));

    // 4d. Combined Spatiotemporal 2×+2×: [1, 24, 7, 4, 4] -> [1, 24, 12, 8, 8]
    let src_st = deterministic_latents(24 * 7 * 4 * 4, 4);
    let mut opt_st = SteppeUpscaleOptions::fast_4step(SteppeUpscaleMode::Spatiotemporal);
    opt_st.steps = Some(2);
    let res_st = pipe.upscale(&src_st, [1, 24, 7, 4, 4], &opt_st).unwrap();
    assert_eq!((res_st.t_out, res_st.h_out, res_st.w_out), (12, 8, 8));
    assert_eq!(res_st.pixel_frames_out, 39);
    assert!(res_st.latents_f32.iter().all(|v| v.is_finite()));
}

/// 5. Verify circular window shift=4 exactness (`roll_hw` wrap-around and cross-edge attention mixing).
#[test]
fn circular_window_shift_4_exactness() {
    let engine = Engine::cpu(SmArch::Sm120);
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();

    // Exact 2D grid test on [1, 16, 16, 2]
    let h = 16usize;
    let w = 16usize;
    let mut grid = Vec::with_capacity(h * w * 2);
    for r in 0..h {
        for c in 0..w {
            grid.push(r as f32);
            grid.push(c as f32);
        }
    }
    let t = ctx.from_host_f32(&grid, [1, h, w, 2]).unwrap();
    let rolled = roll_hw(&ctx, &t, -4, -4).unwrap();
    let rolled_vals = ctx.to_host_f32(&rolled).unwrap();
    for r in 0..h {
        for c in 0..w {
            let idx = (r * w + c) * 2;
            let expected_r = ((r + 4) % h) as f32;
            let expected_c = ((c + 4) % w) as f32;
            assert_eq!(rolled_vals[idx], expected_r);
            assert_eq!(rolled_vals[idx + 1], expected_c);
        }
    }
    let restored = roll_hw(&ctx, &rolled, 4, 4).unwrap();
    let restored_vals = ctx.to_host_f32(&restored).unwrap();
    assert_eq!(restored_vals, grid);

    // Cross-boundary mixing check:
    // On a 16×16 grid with window_size=8:
    // - Unshifted block (even): pixel (0, 0) is in window (0,0) = [0..8, 0..8]; pixel (15, 15) is in window (1,1) = [8..16, 8..16].
    //   With depth=1 (block 0 only, unshifted) and zeroed FFN/input_conv cross-edge kernels, perturbing (15, 15) does NOT affect (0, 0)!
    // - Shifted block (odd, shift=4): after roll(-4, -4), pixel (0, 0) lands at (12, 12) and pixel (15, 15) lands at (11, 11)?
    //   Wait: (0 - 4) mod 16 = 12, (15 - 4) mod 16 = 11 -> both in [8..16] = SAME window!
    //   So in an odd shifted block, pixel (0, 0) and pixel (15, 15) attend to each other via circular wrap-around!
    // Verify with a 2-block model where block 0 is identity (zero gates) and block 1 (shifted!) is active.
    let cfg = tiny_config(false, 2, 4);
    let loader_manifest = WeightLoader::manifest();
    let _ = SteppeH3VideoTransformer::load(cfg.clone(), &loader_manifest).unwrap();
    let manifest = loader_manifest.finish_manifest();

    let mut weights_map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for t_entry in &manifest.weights {
        let numel: usize = t_entry.shape.as_slice().iter().product();
        let vals = if t_entry.key == "blocks.0.modulation.1.weight"
            || t_entry.key == "blocks.0.modulation.1.bias"
            || t_entry.key == "input_conv.weight"
            || t_entry.key == "source_encoder.output.weight"
            || t_entry.key == "blocks.1.feed_forward_output.weight"
            || t_entry.key == "blocks.1.feed_forward_output.bias"
        {
            // Keep input_conv center tap (1,1) identity-like below; zero block 0 and block 1 FFN.
            vec![0.0f32; numel]
        } else {
            deterministic_latents(numel, 99)
        };
        let bytes = if t_entry.dtype == DType::F32 {
            encode_f32_le(&vals)
        } else {
            encode_bf16_le(&vals)
        };
        weights_map.insert(t_entry.key.clone(), bytes);
    }
    // Set 1×1 center tap of `input_conv.weight` [32, 48, 3, 3] so pixel (r,c) maps strictly locally!
    {
        let mut w = vec![0.0f32; 32 * 48 * 3 * 3];
        for oc in 0..32 {
            let ic = oc % 24;
            w[((oc * 48 + ic) * 3 + 1) * 3 + 1] = 1.0;
        }
        weights_map.insert("input_conv.weight".into(), encode_bf16_le(&w));
    }

    let loader = WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), weights_map, 1);
    let model = SteppeH3VideoTransformer::load(cfg.clone(), &loader).unwrap();
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();
    let rope_2d = build_rope_2d(&ctx, 8, cfg.head_dim, cfg.rope_base).unwrap();

    let src = ctx.from_host_f32(&vec![0.0f32; 24 * 2 * 16 * 16], [1, 24, 2, 16, 16]).unwrap();
    let prepared = model.prepare_source(&ctx, &src, SteppeUpscaleMode::Spatial, 2);
    // Use Temporal/unscaled spatial 16×16 directly via prepare_source with Spatial on 8×8 source!
    drop(prepared);
    let src8 = ctx.from_host_f32(&vec![0.0f32; 24 * 2 * 8 * 8], [1, 24, 2, 8, 8]).unwrap();
    let prepared = model
        .prepare_source(&ctx, &src8, SteppeUpscaleMode::Spatial, 2)
        .unwrap();

    let noisy_a = vec![0.1f32; 24 * 2 * 16 * 16];
    let mut noisy_b = noisy_a.clone();
    // Perturb ONLY pixel (15, 15) in frame 0 with a non-constant (zero-mean) channel pattern
    // so LayerNorm is not invariant to the perturbation!
    for ch in 0..24 {
        let idx = ((ch * 2) * 16 + 15) * 16 + 15;
        noisy_b[idx] += if ch % 2 == 0 { 5.0 } else { -5.0 };
    }
    let ta = ctx.from_host_f32(&noisy_a, [1, 24, 2, 16, 16]).unwrap();
    let tb = ctx.from_host_f32(&noisy_b, [1, 24, 2, 16, 16]).unwrap();

    let va_t = model
        .forward_velocity(
            &mut ctx,
            &ta,
            &prepared,
            0.5,
            None,
            1.0,
            SpatialTilingConfig::untiled(),
            &rope_2d,
            None,
            None,
        )
        .unwrap();
    let va = ctx.to_host_f32(&va_t).unwrap();
    let vb_t = model
        .forward_velocity(
            &mut ctx,
            &tb,
            &prepared,
            0.5,
            None,
            1.0,
            SpatialTilingConfig::untiled(),
            &rope_2d,
            None,
            None,
        )
        .unwrap();
    let vb = ctx.to_host_f32(&vb_t).unwrap();

    // Because block 1 is circularly shifted by (-4, -4), pixel (0, 0) wraps into window [8..16, 8..16]
    // alongside pixel (15, 15), so pixel (0, 0) MUST change when pixel (15, 15) is perturbed!
    let mut diff_corner_0_0 = 0.0f32;
    let mut diff_interior_4_4 = 0.0f32;
    for ch in 0..24 {
        let i00 = (ch * 2) * 16 * 16;
        let i44 = ((ch * 2) * 16 + 4) * 16 + 4;
        diff_corner_0_0 = diff_corner_0_0.max((va[i00] - vb[i00]).abs());
        diff_interior_4_4 = diff_interior_4_4.max((va[i44] - vb[i44]).abs());
    }
    assert!(
        diff_corner_0_0 > 1e-4,
        "circular shift=4 must couple wrapped corner (0,0) with (15,15) (diff={diff_corner_0_0})"
    );
    assert!(
        diff_interior_4_4 < 1e-6,
        "interior pixel (4,4) lies in shifted window [0..8,0..8] and must NOT see (15,15) (diff={diff_interior_4_4})"
    );
}

// 6. Prove exact spatiotemporal modulation chunk order:
// `chunks[6..9]` -> FFN, `chunks[9..12]` -> Spatiotemporal 3D Attention (even though ST-attn runs 3rd!).
#[test]
fn spatiotemporal_modulation_chunk_order_ffn_6_9_vs_st_9_12() {
    let engine = Engine::cpu(SmArch::Sm120);
    let cfg = tiny_config(false, 4, 4); // block 3 is spatiotemporal (12 chunks × 32 = 384)!
    let c = cfg.width;

    let loader_manifest = WeightLoader::manifest();
    let _ = SteppeH3VideoTransformer::load(cfg.clone(), &loader_manifest).unwrap();
    let manifest = loader_manifest.finish_manifest();

    let build_base_weights = |zero_st_out: bool, zero_ffn_out: bool, bias_chunk_start: Option<usize>| {
        let mut map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for t in &manifest.weights {
            let numel: usize = t.shape.as_slice().iter().product();
            let mut vals = deterministic_latents(numel, 31337);
            if t.key == "blocks.3.modulation.1.bias" {
                // Start at a known baseline, optionally bump a specific 3-chunk modulation triple.
                if let Some(chunk_idx) = bias_chunk_start {
                    for v in &mut vals[(chunk_idx * c)..((chunk_idx + 3) * c)] {
                        *v += 2.0;
                    }
                }
            }
            if zero_st_out
                && (t.key == "blocks.3.spatiotemporal.output.weight"
                    || t.key == "blocks.3.spatiotemporal.output.bias")
            {
                vals.fill(0.0);
            }
            if zero_ffn_out
                && (t.key == "blocks.3.feed_forward_output.weight"
                    || t.key == "blocks.3.feed_forward_output.bias")
            {
                vals.fill(0.0);
            }
            let bytes = if t.dtype == DType::F32 {
                encode_f32_le(&vals)
            } else {
                encode_bf16_le(&vals)
            };
            map.insert(t.key.clone(), bytes);
        }
        map
    };

    let run_once = |weights_map: BTreeMap<String, Vec<u8>>| -> Vec<f32> {
        let loader = WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), weights_map, 1);
        let model = SteppeH3VideoTransformer::load(cfg.clone(), &loader).unwrap();
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();
        let rope_2d = build_rope_2d(&ctx, 8, cfg.head_dim, cfg.rope_base).unwrap();
        let rope_3d = build_rope_3d(&ctx, 2, 8, cfg.head_dim, cfg.rope_base).unwrap();
        let src = ctx
            .from_host_f32(&deterministic_latents(24 * 2 * 4 * 4, 11), [1, 24, 2, 4, 4])
            .unwrap();
        let noisy = ctx
            .from_host_f32(&deterministic_latents(24 * 2 * 8 * 8, 22), [1, 24, 2, 8, 8])
            .unwrap();
        let prepared = model
            .prepare_source(&ctx, &src, SteppeUpscaleMode::Spatial, 2)
            .unwrap();
        let vel = model
            .forward_velocity(
                &mut ctx,
                &noisy,
                &prepared,
                0.5,
                None,
                1.0,
                SpatialTilingConfig::untiled(),
                &rope_2d,
                Some(&rope_3d),
                None,
            )
            .unwrap();
        ctx.to_host_f32(&vel).unwrap()
    };

    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    };

    // Case A: Zero out ST-attn output -> chunks[9..12] MUST have ZERO effect, chunks[6..9] MUST change output!
    let a_base = run_once(build_base_weights(true, false, None));
    let a_bump_st = run_once(build_base_weights(true, false, Some(9)));
    let a_bump_ffn = run_once(build_base_weights(true, false, Some(6)));
    assert!(
        max_diff(&a_base, &a_bump_st) < 1e-6,
        "with ST-attn output zeroed, chunks[9..12] must not affect output (diff={})",
        max_diff(&a_base, &a_bump_st)
    );
    assert!(
        max_diff(&a_base, &a_bump_ffn) > 1e-3,
        "with ST-attn output zeroed, chunks[6..9] (FFN) must affect output (diff={})",
        max_diff(&a_base, &a_bump_ffn)
    );

    // Case B: Zero out FFN output -> chunks[6..9] MUST have ZERO effect, chunks[9..12] MUST change output!
    let b_base = run_once(build_base_weights(false, true, None));
    let b_bump_ffn = run_once(build_base_weights(false, true, Some(6)));
    let b_bump_st = run_once(build_base_weights(false, true, Some(9)));
    assert!(
        max_diff(&b_base, &b_bump_ffn) < 1e-6,
        "with FFN output zeroed, chunks[6..9] must not affect output (diff={})",
        max_diff(&b_base, &b_bump_ffn)
    );
    assert!(
        max_diff(&b_base, &b_bump_st) > 1e-3,
        "with FFN output zeroed, chunks[9..12] (ST-attn) must affect output (diff={})",
        max_diff(&b_base, &b_bump_st)
    );
}

// 7. Verify tiled vs untiled numerical equivalence across shifted blocks, 3D ST blocks, and
// 3×3 depthwise-conv FFN (exact 1-pixel halo), plus chunk-aligned temporal windowing!
#[test]
fn spatial_tiled_vs_untiled_equivalence_and_temporal_windowing() {
    let engine = Engine::cpu(SmArch::Sm120);
    // 4 blocks: block 0 (even), block 1 (odd shifted=4), block 2 (even), block 3 (odd shifted=4 + 3D ST attn)!
    let cfg = tiny_config(true, 4, 4);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 777);
    let model = SteppeH3VideoTransformer::load(cfg, &loader).unwrap();
    let pipe = SteppeH3VideoPipeline::new(engine, model);

    // Source [1, 24, 2, 8, 8] -> Spatial 2× target [1, 24, 2, 16, 16] (2×2 windows of 8×8).
    let src = deterministic_latents(24 * 2 * 8 * 8, 55);
    let noise = deterministic_latents(24 * 2 * 16 * 16, 88);

    let mut opt_untiled = SteppeUpscaleOptions::fast_4step(SteppeUpscaleMode::Spatial);
    opt_untiled.steps = Some(2);
    opt_untiled.spatial_tiling = SpatialTilingConfig::untiled();

    let mut opt_banded = opt_untiled.clone();
    opt_banded.spatial_tiling = SpatialTilingConfig::new(8, 0); // row-banded only

    let mut opt_tiled = opt_untiled.clone();
    opt_tiled.spatial_tiling = SpatialTilingConfig::new(8, 8); // full 2×2 tile grid (8×8 tiles)

    let r_untiled = pipe
        .upscale_with_noise(&src, [1, 24, 2, 8, 8], &opt_untiled, Some(&noise))
        .unwrap();
    let r_banded = pipe
        .upscale_with_noise(&src, [1, 24, 2, 8, 8], &opt_banded, Some(&noise))
        .unwrap();
    let r_tiled = pipe
        .upscale_with_noise(&src, [1, 24, 2, 8, 8], &opt_tiled, Some(&noise))
        .unwrap();

    let diff_banded: f32 = r_untiled
        .latents_f32
        .iter()
        .zip(&r_banded.latents_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    let diff_tiled: f32 = r_untiled
        .latents_f32
        .iter()
        .zip(&r_tiled.latents_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);

    assert!(
        diff_banded < 1e-4,
        "row-banded spatial tiling must match untiled output within 1e-4 (got {diff_banded})"
    );
    assert!(
        diff_tiled < 1e-4,
        "2D tile_rows=8, tile_cols=8 spatial tiling must match untiled output within 1e-4 (got {diff_tiled})"
    );

    // Temporal window planning invariants on T_s = 37 (5s H3 clip -> T_t = 72)
    let t_cfg = TemporalTilingConfig {
        window_frames: 12,
        context_frames: 5,
        blend_overlap: true,
    };
    let wins = plan_temporal_windows(37, true, t_cfg).unwrap();
    assert!(wins.len() >= 3, "expected >= 3 temporal windows for T_s=37, got {}", wins.len());
    assert_eq!(wins.first().unwrap().target_start, 0);
    assert_eq!(wins.last().unwrap().target_end, 72);
    for (idx, w) in wins.iter().enumerate() {
        assert_eq!(w.src_start % 5, 0, "window start must preserve phase % 5 alignment");
        assert_eq!((w.src_end - 2) % 5, 0, "window end must lie on 2 + 5n grid");
        assert_eq!(w.target_len(), 2 * w.src_len() - 2);
        if idx > 0 {
            assert!(w.target_start <= wins[idx - 1].target_end);
            assert_eq!(w.keep_from, wins[idx - 1].target_end - w.target_start);
        }
    }

    // End-to-end temporal windowing run on T_s = 12 -> T_t = 22 (with 2 windows, both hard-cut & blended).
    let src_long = deterministic_latents(24 * 12 * 4 * 4, 123);
    for blend in [false, true] {
        let mut opt_tw = SteppeUpscaleOptions::fast_4step(SteppeUpscaleMode::Spatiotemporal);
        opt_tw.steps = Some(1);
        opt_tw.temporal_tiling = TemporalTilingConfig {
            window_frames: 7,
            context_frames: 5,
            blend_overlap: blend,
        };
        let res_tw = pipe.upscale(&src_long, [1, 24, 12, 4, 4], &opt_tw).unwrap();
        assert_eq!((res_tw.t_out, res_tw.h_out, res_tw.w_out), (22, 8, 8));
        assert_eq!(res_tw.num_temporal_windows, 2);
        assert!(res_tw.latents_f32.iter().all(|v| v.is_finite()));
    }
}

// 8. Verify StepGraph Warmup -> Capture -> Replay across Base HFF CFG (pos + neg passes)
//    at deterministic scratch cursor == 0, dedicated slot namespace, and geometry invalidation!
#[test]
fn step_graph_base_cfg_pos_neg_warmup_capture_replay_and_invalidation() {
    let engine = Engine::cpu(SmArch::Sm120);
    let cfg = tiny_config(false, 4, 4); // Base (unguided), 4 blocks (block 3 is 3D ST)
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 404);
    let model = SteppeH3VideoTransformer::load(cfg.clone(), &loader).unwrap();
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();

    let rope_2d = build_rope_2d(&ctx, cfg.window_size, cfg.head_dim, cfg.rope_base).unwrap();
    let rope_3d = build_rope_3d(&ctx, 2, cfg.window_size, cfg.head_dim, cfg.rope_base).unwrap();

    let src = ctx
        .from_host_f32(&deterministic_latents(24 * 2 * 4 * 4, 15), [1, 24, 2, 4, 4])
        .unwrap();
    let prepared = model
        .prepare_source(&ctx, &src, SteppeUpscaleMode::Spatial, 2)
        .unwrap();

    // Explicitly enable StepGraph on CPU using the dedicated Steppe slot namespace to test the
    // full Warmup -> Capture -> Replay state machine across alternating pos (hff=Some(0.95))
    // and neg (hff=None) CFG passes.
    let mut gs = SteppeGraphState {
        graph: StepGraph::with_slot_namespace(true, STEPPE_GRAPH_SLOT_NAMESPACE),
        tokens_buf: ctx.alloc_persistent([2, 8, 8, cfg.width], DType::F32).unwrap(),
        cond_buf: ctx.alloc_persistent([1, cfg.condition_dim], DType::F32).unwrap(),
        geometry_hash: 0, // intentionally stale to also exercise initial hash sync
    };

    let noisy = ctx
        .from_host_f32(&deterministic_latents(24 * 2 * 8 * 8, 16), [1, 24, 2, 8, 8])
        .unwrap();

    // 2 Euler steps × 2 CFG passes (pos hff=Some(0.95) + neg hff=None) = 4 passes total:
    //   Pass 0 (step 0 pos): Warmup (4 blocks)
    //   Pass 1 (step 0 neg): Capture (4 blocks) — MUST match cursor_start == 0 despite null_hff branch!
    //   Pass 2 (step 1 pos): Replay (4 blocks)
    //   Pass 3 (step 1 neg): Replay (4 blocks)
    let sigmas = [1.0f32, 0.5f32];
    for &sigma in &sigmas {
        for hff in [Some(0.95f32), None] {
            ctx.begin_step();
            assert_eq!(ctx.scratch().cursor(), 0);
            let vel = model
                .forward_velocity(
                    &mut ctx,
                    &noisy,
                    &prepared,
                    sigma,
                    hff,
                    1.0,
                    SpatialTilingConfig::untiled(),
                    &rope_2d,
                    Some(&rope_3d),
                    Some(&mut gs),
                )
                .unwrap();
            let vel_vals = ctx.to_host_f32(&vel).unwrap();
            assert!(vel_vals.iter().all(|v| v.is_finite()));
        }
    }

    let stats = gs.graph.stats();
    assert_eq!(stats.warmups, 4, "expected 4 block warmups, got {stats:?}");
    assert_eq!(stats.captures, 4, "expected 4 block captures, got {stats:?}");
    assert_eq!(stats.replays, 8, "expected 8 block replays across steps 1 pos+neg, got {stats:?}");
    for blk_idx in 0..cfg.depth {
        assert_eq!(gs.graph.state_of(blk_idx, 0), Some(GraphState::Captured));
    }

    // Changing geometry (e.g. spatial grid 8×8 -> 16×16) must invalidate stale graphs and
    // reallocate `tokens_buf` cleanly without panicking!
    let src16 = ctx
        .from_host_f32(&deterministic_latents(24 * 2 * 8 * 8, 17), [1, 24, 2, 8, 8])
        .unwrap();
    let prepared16 = model
        .prepare_source(&ctx, &src16, SteppeUpscaleMode::Spatial, 2)
        .unwrap();
    let noisy16 = ctx
        .from_host_f32(&deterministic_latents(24 * 2 * 16 * 16, 18), [1, 24, 2, 16, 16])
        .unwrap();
    let prev_hash = gs.geometry_hash;
    ctx.begin_step();
    let _vel16 = model
        .forward_velocity(
            &mut ctx,
            &noisy16,
            &prepared16,
            0.5,
            None,
            1.0,
            SpatialTilingConfig::new(8, 8),
            &rope_2d,
            Some(&rope_3d),
            Some(&mut gs),
        )
        .unwrap();
    assert_ne!(gs.geometry_hash, prev_hash);
    assert_eq!(gs.tokens_buf.shape(), &[2, 16, 16, cfg.width]);
    let stats_after = gs.graph.stats();
    assert_eq!(stats_after.invalidations, 4);
    assert_eq!(stats_after.warmups, 8);
}

#[test]
fn upscale_with_hooks_respects_cancellation_and_yield_gate_preemption() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use strassen::{StepYieldGate, YieldWaitOutcome};

    use crate::{SteppeH3VideoError, SteppeRunHooks};

    let engine = Engine::cpu(SmArch::Sm120);
    let cfg = tiny_config(true, 2, 4);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 77);
    let model = SteppeH3VideoTransformer::load(cfg, &loader).unwrap();
    let pipe = SteppeH3VideoPipeline::new(engine, model);

    let src = deterministic_latents(24 * 2 * 4 * 4, 19);
    let opts = SteppeUpscaleOptions::fast_4step(SteppeUpscaleMode::Spatial);
    let baseline = pipe.upscale(&src, [1, 24, 2, 4, 4], &opts).unwrap();

    // 1. Pre-entry cancellation exits immediately before step 0 without running any steps.
    let pre_cancel = AtomicBool::new(true);
    let mut pre_steps = 0usize;
    let mut on_pre_step = |_: usize, _: usize, _: f64| {
        pre_steps += 1;
    };
    let pre_err = pipe
        .upscale_with_hooks(
            &src,
            [1, 24, 2, 4, 4],
            &opts,
            None,
            SteppeRunHooks {
                yield_gate: None,
                cancel: Some(&pre_cancel),
                on_step: Some(&mut on_pre_step),
                on_tap: None,
            },
        )
        .unwrap_err();
    assert!(matches!(
        pre_err,
        SteppeH3VideoError::Strassen(strassen::Error::Cancelled)
    ));
    assert_eq!(pre_steps, 0, "pre-cancelled run must not execute any step");

    // 2. Final-step cancellation (triggered during the last step callback) returns Cancelled.
    let final_cancel = AtomicBool::new(false);
    let mut final_steps = 0usize;
    let mut on_final_step = |step: usize, total: usize, _: f64| {
        final_steps += 1;
        if step == total {
            final_cancel.store(true, Ordering::Release);
        }
    };
    let final_err = pipe
        .upscale_with_hooks(
            &src,
            [1, 24, 2, 4, 4],
            &opts,
            None,
            SteppeRunHooks {
                yield_gate: None,
                cancel: Some(&final_cancel),
                on_step: Some(&mut on_final_step),
                on_tap: None,
            },
        )
        .unwrap_err();
    assert!(matches!(
        final_err,
        SteppeH3VideoError::Strassen(strassen::Error::Cancelled)
    ));
    assert_eq!(final_steps, 4);

    // 3. StepYieldGate preemption pauses cleanly at step 0 and produces bit-identical output.
    let gate = StepYieldGate::new_arc();
    let handle = gate.request_yield();
    let waiter = std::thread::spawn(move || {
        let outcome = handle.wait_until_yielded();
        handle.release_yield();
        outcome
    });
    let cancel_ok = AtomicBool::new(false);
    let seen_steps = AtomicUsize::new(0);
    let mut on_yield_step = |_: usize, _: usize, _: f64| {
        seen_steps.fetch_add(1, Ordering::Relaxed);
    };
    let yielded_res = pipe
        .upscale_with_hooks(
            &src,
            [1, 24, 2, 4, 4],
            &opts,
            None,
            SteppeRunHooks {
                yield_gate: Some(Arc::clone(&gate)),
                cancel: Some(&cancel_ok),
                on_step: Some(&mut on_yield_step),
                on_tap: None,
            },
        )
        .unwrap();
    let outcome = waiter.join().unwrap();
    assert!(
        matches!(outcome, YieldWaitOutcome::Yielded { step_idx: 0, .. }),
        "expected step-0 yield, got {outcome:?}"
    );
    assert_eq!(gate.stats().yield_count, 1);
    assert_eq!(seen_steps.load(Ordering::Relaxed), 4);
    assert_eq!(yielded_res.latents_f32, baseline.latents_f32);
}
