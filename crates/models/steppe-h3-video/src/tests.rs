//! Comprehensive unit, numerical parity, warm-cache, OOM step-down, cancellation, and SM120
//! `cuda_bind` domain tests for `steppe-h3-video` (`#4311`, ported to `strassen::author`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use strassen::engine::Engine;
use strassen::exec::{
    ExecTarget, HardwareBudget, ResidencyMode, ScheduleOp, compile_plan_ladder_prepared,
};
use strassen::tensor::DType;
use strassen::weights::WeightLoader;
use strassen::{QuantLane, SmArch};
use tensorfs::format::{Body, ClassRef, Component, Dtype as TfsDtype, Location, Tensor as TfsTensor};

use crate::model::{
    record_steppe_block_ffn_graph, record_steppe_block_mixing_graph, record_steppe_block_mod_graph,
    record_steppe_head_graph,
};
use crate::{
    STEPPE_4STEP_PARAM_COUNT, STEPPE_4STEP_TENSOR_COUNT, STEPPE_BASE_PARAM_COUNT,
    STEPPE_BASE_TENSOR_COUNT, SpatialTilingConfig, SteppeH3VideoConfig, SteppeH3VideoError,
    SteppeH3VideoPipeline, SteppeH3VideoTransformer, SteppeRunHooks, SteppeUpscaleMode,
    SteppeUpscaleOptions, TemporalTilingConfig, compute_sigma_schedule, latent_time_centers,
    looks_like_steppe_h3_video_component, pixel_frames_of, plan_temporal_windows,
    record_steppe_blocks_and_head_graph, record_steppe_conditioning_graph,
    record_steppe_source_backbone_graph, record_steppe_source_head_graph, record_steppe_stem_graph,
    roll_hw_f32, sinusoidal_embedding, target_frame_count, temporal_interpolation,
    validate_source_frames,
};

fn tiny_config(guided: bool, depth: usize, spatiotemporal_every: usize) -> SteppeH3VideoConfig {
    SteppeH3VideoConfig {
        in_channels: 24,
        width: 32,
        depth,
        head_dim: 16, // 2 heads × 16 dim (8 pairs -> 4/axis 2D, 2/axis 3D + 2 unrotated pairs)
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
    assert!((emb[0] - 500.0_f32.sin()).abs() < 1e-5);
    assert!((emb[128] - 500.0_f32.cos()).abs() < 1e-5);
    let expected_freq_last = (-10_000.0_f32.ln() * 127.0 / 128.0).exp();
    assert!((emb[127] - (500.0 * expected_freq_last).sin()).abs() < 1e-5);
}

/// 3. Verify 4-step vs 30-step sampler schedules, loud refusals, and CFG+HFF execution paths.
#[test]
fn schedules_4step_and_30step_cfg_hff() {
    let s4 = compute_sigma_schedule(4, 1.0).unwrap();
    assert_eq!(s4, vec![1.0, 0.75, 0.5, 0.25, 0.0]);

    let s30 = compute_sigma_schedule(30, 2.0).unwrap();
    assert_eq!(s30.len(), 31);
    assert!((s30[0] - 1.0).abs() < 1e-6);
    assert!((s30[30] - 0.0).abs() < 1e-6);
    assert!((s30[15] - (2.0 / 3.0)).abs() < 1e-5);
    for w in s30.windows(2) {
        assert!(w[0] > w[1], "sigma schedule must be strictly decreasing");
    }

    // Fast4Step rejects base (unguided) config, steps > 4, shift != 1.0, and non-finite/negative params.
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
    let mut bad_guidance = SteppeUpscaleOptions::base_30step(SteppeUpscaleMode::Spatial);
    bad_guidance.guidance = -1.0;
    assert!(bad_guidance.resolve_schedule(&cfg_base).is_err());
    let mut bad_noise = SteppeUpscaleOptions::base_30step(SteppeUpscaleMode::Spatial);
    bad_noise.noise_scale = f32::NAN;
    assert!(bad_noise.resolve_schedule(&cfg_base).is_err());
    let mut bad_hff = SteppeUpscaleOptions::base_30step(SteppeUpscaleMode::Spatial);
    bad_hff.hff = Some(1.5);
    assert!(bad_hff.resolve_schedule(&cfg_base).is_err());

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
    assert_eq!(
        (res_sp.batch, res_sp.channels, res_sp.t_out, res_sp.h_out, res_sp.w_out),
        (1, 24, 2, 8, 8)
    );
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

/// 5. Verify circular window shift=4 exactness (`roll_hw_f32` wrap-around and cross-edge attention mixing).
#[test]
fn circular_window_shift_4_exactness() {
    let h = 16usize;
    let w = 16usize;
    let mut grid = Vec::with_capacity(h * w * 2);
    for r in 0..h {
        for c in 0..w {
            grid.push(r as f32);
            grid.push(c as f32);
        }
    }
    let rolled = roll_hw_f32(&grid, [1, h, w, 2], -4, -4).unwrap();
    for r in 0..h {
        for c in 0..w {
            let idx = (r * w + c) * 2;
            let expected_r = ((r + 4) % h) as f32;
            let expected_c = ((c + 4) % w) as f32;
            assert_eq!(rolled[idx], expected_r);
            assert_eq!(rolled[idx + 1], expected_c);
        }
    }
    let restored = roll_hw_f32(&rolled, [1, h, w, 2], 4, 4).unwrap();
    assert_eq!(restored, grid);

    // Cross-boundary mixing check:
    // Block 0 is identity (zero gates) and block 1 (shifted by -4,-4) is active with zeroed FFN.
    // After roll(-4, -4), pixel (0, 0) lands at (12, 12) and (15, 15) lands at (11, 11) — SAME window!
    // Interior pixel (4, 4) lands at (0, 0) in window [0..8, 0..8] and must NOT see (15, 15).
    let engine = Engine::cpu(SmArch::Sm120);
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
            vec![0.0_f32; numel]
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
    {
        let mut w_conv = vec![0.0_f32; 32 * 48 * 3 * 3];
        for oc in 0..32 {
            let ic = oc % 24;
            w_conv[((oc * 48 + ic) * 3 + 1) * 3 + 1] = 1.0;
        }
        weights_map.insert("input_conv.weight".into(), encode_bf16_le(&w_conv));
    }

    let loader = WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), weights_map, 1);
    let model = SteppeH3VideoTransformer::load(cfg, &loader).unwrap();
    let pipe = SteppeH3VideoPipeline::new(engine, model);

    let src8 = vec![0.0_f32; 24 * 2 * 8 * 8];
    let prepared = pipe
        .prepare_source(&src8, [1, 24, 2, 8, 8], SteppeUpscaleMode::Spatial, 2)
        .unwrap();

    let noisy_a = vec![0.1_f32; 24 * 2 * 16 * 16];
    let mut noisy_b = noisy_a.clone();
    for ch in 0..24 {
        let idx = ((ch * 2) * 16 + 15) * 16 + 15;
        noisy_b[idx] += if ch % 2 == 0 { 5.0 } else { -5.0 };
    }

    let va = pipe
        .forward_velocity(
            &noisy_a,
            &prepared,
            0.5,
            None,
            1.0,
            SpatialTilingConfig::untiled(),
            false,
        )
        .unwrap();
    let vb = pipe
        .forward_velocity(
            &noisy_b,
            &prepared,
            0.5,
            None,
            1.0,
            SpatialTilingConfig::untiled(),
            false,
        )
        .unwrap();

    let mut diff_corner_0_0 = 0.0_f32;
    let mut diff_interior_4_4 = 0.0_f32;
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
            if t.key == "blocks.3.modulation.1.bias"
                && let Some(chunk_idx) = bias_chunk_start
            {
                for v in &mut vals[(chunk_idx * c)..((chunk_idx + 3) * c)] {
                    *v += 2.0;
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
        let pipe = SteppeH3VideoPipeline::new(Arc::clone(&engine), model);
        let src = deterministic_latents(24 * 2 * 4 * 4, 11);
        let noisy = deterministic_latents(24 * 2 * 8 * 8, 22);
        let prepared = pipe
            .prepare_source(&src, [1, 24, 2, 4, 4], SteppeUpscaleMode::Spatial, 2)
            .unwrap();
        pipe.forward_velocity(
            &noisy,
            &prepared,
            0.5,
            None,
            1.0,
            SpatialTilingConfig::untiled(),
            false,
        )
        .unwrap()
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
    let cfg = tiny_config(true, 4, 4);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 777);
    let model = SteppeH3VideoTransformer::load(cfg, &loader).unwrap();
    let pipe = SteppeH3VideoPipeline::new(engine, model);

    let src = deterministic_latents(24 * 2 * 8 * 8, 55);
    let noise = deterministic_latents(24 * 2 * 16 * 16, 88);

    let mut opt_untiled = SteppeUpscaleOptions::fast_4step(SteppeUpscaleMode::Spatial);
    opt_untiled.steps = Some(2);
    opt_untiled.spatial_tiling = SpatialTilingConfig::untiled();

    let mut opt_banded = opt_untiled.clone();
    opt_banded.spatial_tiling = SpatialTilingConfig::new(8, 0);

    let mut opt_tiled = opt_untiled.clone();
    opt_tiled.spatial_tiling = SpatialTilingConfig::new(8, 8);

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
    assert!(
        wins.len() >= 3,
        "expected >= 3 temporal windows for T_s=37, got {}",
        wins.len()
    );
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

// 8. Verify strassen::author warm plan-cache reuse (0 B pinned weight re-upload across warm steps
//    and warm requests) AND deterministic OOM step-down parity!
#[test]
fn author_warm_plan_cache_zero_pinned_movement_and_oom_stepdown_parity() {
    let engine = Engine::cpu(SmArch::Sm120);
    let cfg = tiny_config(false, 4, 4);
    let model = SteppeH3VideoTransformer::synthetic(cfg.clone(), 404).unwrap();
    let pipe = SteppeH3VideoPipeline::new(Arc::clone(&engine), model.clone());

    let src = deterministic_latents(24 * 2 * 4 * 4, 15);
    let noise = deterministic_latents(24 * 2 * 8 * 8, 16);

    let mut opt = SteppeUpscaleOptions::base_30step(SteppeUpscaleMode::Spatial);
    opt.steps = Some(2);
    opt.hff = Some(0.95);
    opt.guidance = 2.0;

    // Cold run compiles & caches conditioning(pos/neg), source_backbone, source_head, stem, blocks_and_head.
    let cold = pipe
        .upscale_with_noise(&src, [1, 24, 2, 4, 4], &opt, Some(&noise))
        .unwrap();
    assert!(cold.latents_f32.iter().all(|v| v.is_finite()));
    let cached_after_cold = pipe.cached_plan_count();
    let misses_after_cold = pipe.plan_cache_misses();
    assert!(cached_after_cold >= 5, "expected cached Steppe subgraphs, got {cached_after_cold}");

    // Warm second run with identical geometry must hit 100% of cached plans and upload 0 B pinned weights!
    let warm = pipe
        .upscale_with_noise(&src, [1, 24, 2, 4, 4], &opt, Some(&noise))
        .unwrap();
    assert_eq!(warm.latents_f32, cold.latents_f32, "warm cached run must be bit-identical");
    assert_eq!(
        pipe.plan_cache_misses(),
        misses_after_cold,
        "warm run must have zero plan cache misses"
    );
    assert!(pipe.plan_cache_hits() > 0, "warm run must record plan cache hits");
    let stats = pipe.backend_stats();
    assert_eq!(
        stats.pinned_bytes_uploaded_last_run, 0,
        "warm Steppe run must move 0 B of pinned resident weights"
    );
    assert!(stats.warm_prepare_hits >= 1);

    // OOM step-down parity: force a tight VRAM ceiling via `set_oom_limit_bytes` on a fresh
    // pipeline configured with a multi-tier budget so `OomStepDownRunner` steps down from tier 0
    // (`FullResident`) to a tighter residency tier and matches the unthrottled velocity output!
    let prepared = pipe
        .prepare_source(&src, [1, 24, 2, 4, 4], SteppeUpscaleMode::Spatial, 2)
        .unwrap();
    let vel_ref = pipe
        .forward_velocity(
            &noise,
            &prepared,
            0.5,
            None,
            1.0,
            SpatialTilingConfig::untiled(),
            false,
        )
        .unwrap();
    assert!(
        pipe.last_residency_modes()
            .contains(&ResidencyMode::FullResident)
    );

    // Build a multi-tier ladder on `record_steppe_blocks_and_head_graph` and prove that stepping
    // down across residency tiers produces bit-identical output!
    let resolver = model.build_resolver(DType::F32).unwrap();
    let body_graph =
        record_steppe_blocks_and_head_graph(&cfg, 1, 2, 8, 8, DType::F32, &resolver).unwrap();
    let ladder = compile_plan_ladder_prepared(
        &body_graph,
        ExecTarget::CpuFallback,
        &HardwareBudget {
            usable_vram_bytes: 512 * 1024 * 1024,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 4,
            block_compute_ms_hint: 5.0,
        },
        |_, _| Ok(0),
    )
    .unwrap();
    assert!(
        ladder.plans.len() >= 2,
        "expected multi-tier residency ladder for 4-block Steppe body, got {} tier(s)",
        ladder.plans.len()
    );
    let tier0_peak = ladder.plans[0].peak_total_vram_bytes;
    let tight_peak = ladder.plans.last().unwrap().peak_total_vram_bytes;
    assert!(
        tight_peak < tier0_peak,
        "tighter residency tier ({tight_peak} B) must have strictly lower peak VRAM than FullResident ({tier0_peak} B)"
    );
    let pipe_oom = SteppeH3VideoPipeline::new(Arc::clone(&engine), model);
    let prepared_oom = pipe_oom
        .prepare_source(&src, [1, 24, 2, 4, 4], SteppeUpscaleMode::Spatial, 2)
        .unwrap();
    // Trigger OOM on tier 0 (`FullResident`) while allowing lower residency tiers to succeed.
    pipe_oom.set_oom_limit_bytes(Some(tier0_peak.saturating_sub(1)));
    let vel_oom = pipe_oom
        .forward_velocity(
            &noise,
            &prepared_oom,
            0.5,
            None,
            1.0,
            SpatialTilingConfig::untiled(),
            false,
        )
        .unwrap();
    assert!(
        pipe_oom.last_step_downs() >= 1,
        "tight oom_limit_bytes must trigger >= 1 residency step-down"
    );
    let max_err: f32 = vel_ref
        .iter()
        .zip(vel_oom.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(
        max_err < 1e-6,
        "OOM step-down velocity must match unthrottled output bit-for-bit (max_err={max_err})"
    );
}

// 9. Verify cooperative cancellation, `on_step` / `on_tap` hooks, AND strict SM120 `cuda_bind`
//    kernel-domain compliance on EVERY recorded Steppe subgraph!
#[test]
fn author_cancellation_hooks_and_sm120_cuda_bind_domain() {
    let engine = Engine::cpu(SmArch::Sm120);
    let cfg = tiny_config(true, 4, 4);
    let model = SteppeH3VideoTransformer::synthetic(cfg.clone(), 909).unwrap();
    let pipe = SteppeH3VideoPipeline::new(engine, model.clone());

    let src = deterministic_latents(24 * 2 * 4 * 4, 31);
    let mut opt = SteppeUpscaleOptions::fast_4step(SteppeUpscaleMode::Spatial);
    opt.steps = Some(3);

    // 9a. Hooks observe all steps & taps cleanly.
    let mut seen_steps = Vec::new();
    let mut seen_taps = Vec::new();
    let res = pipe
        .upscale_with_hooks(
            &src,
            [1, 24, 2, 4, 4],
            &opt,
            None,
            SteppeRunHooks {
                yield_gate: None,
                cancel: None,
                on_step: Some(&mut |step, total, _sigma| seen_steps.push((step, total))),
                on_tap: Some(&mut |name, idx, _shape, _vals| seen_taps.push((name.to_owned(), idx))),
            },
        )
        .unwrap();
    assert!(res.latents_f32.iter().all(|v| v.is_finite()));
    assert_eq!(seen_steps, vec![(1, 3), (2, 3), (3, 3)]);
    assert_eq!(seen_taps.first().map(|(n, _)| n.as_str()), Some("initial_noise"));
    assert_eq!(seen_taps.last().map(|(n, _)| n.as_str()), Some("final_latents"));

    // 9b. Cooperative cancellation after step 1 aborts immediately with `Error::Cancelled`.
    let cancel = AtomicBool::new(false);
    let mut steps_before_cancel = 0usize;
    let err = pipe
        .upscale_with_hooks(
            &src,
            [1, 24, 2, 4, 4],
            &opt,
            None,
            SteppeRunHooks {
                yield_gate: None,
                cancel: Some(&cancel),
                on_step: Some(&mut |step, _total, _sigma| {
                    steps_before_cancel = step;
                    cancel.store(true, Ordering::Release);
                }),
                on_tap: None,
            },
        )
        .expect_err("cancelled Steppe upscale must return Err(Cancelled)");
    assert!(
        matches!(err, SteppeH3VideoError::Strassen(strassen::Error::Cancelled)),
        "expected Strassen(Cancelled), got {err:?}"
    );
    assert_eq!(steps_before_cancel, 1);

    // 9c. Every single recorded Steppe subgraph in BF16 compiles cleanly for `ExecTarget::Sm120`
    //     and schedules strictly inside `crates/strassen/src/exec/cuda_bind.rs`'s kernel domain!
    const CUDA_BIND_ALLOWLIST: &[&str] = &[
        "rms_norm_bf16",
        "rms_norm_f16",
        "rms_norm_f32",
        "layer_norm_bf16",
        "layer_norm_f16",
        "layer_norm_f32",
        "group_norm_bf16",
        "group_norm_f16",
        "cublaslt_matmul_bf16",
        "cublaslt_matmul_f16",
        "cublaslt_matmul_f32",
        "cuda_backend::modulate_linear",
        "flash_attention_bf16",
        "flash_attention_d128_causal",
        "attention_int8_mma",
        "cudnn_sdpa_bf16",
        "cudnn_sdpa_causal_bf16",
        "cudnn_sdpa_f16",
        "cudnn_sdpa_causal_f16",
        "cuda_backend::rope",
        "qk_norm_rope_bf16",
        "cuda_backend::silu_mul",
        "cudnn_conv2d_bf16",
        "cudnn_conv2d_f16",
        "cuda_backend::conv2d_f32",
        "conv3d_bf16",
        "conv3d_f16",
        "conv3d_f32",
        "cuda_backend::elementwise",
        "cast",
        "copy_strided",
        "cuda_backend::concat",
        "cuMemcpyHtoDAsync",
        "block_enter",
        "block_exit",
    ];
    let allow: BTreeSet<&str> = CUDA_BIND_ALLOWLIST.iter().copied().collect();

    let canonical_cfg = SteppeH3VideoConfig::canonical_4step();
    let manifest = crate::derive_steppe_manifest_from_author_forward(&canonical_cfg).unwrap();
    let mut bf16_resolver = strassen::author::MemoryWeightResolver::new();
    for (key, shape, _dt) in &manifest {
        bf16_resolver
            .insert_bf16(strassen::author::WeightSlot::DEFAULT, key, shape.clone())
            .unwrap();
    }

    let graphs = [
        ("conditioning_hff", record_steppe_conditioning_graph(&canonical_cfg, true, DType::Bf16, &bf16_resolver).unwrap()),
        ("conditioning_null", record_steppe_conditioning_graph(&canonical_cfg, false, DType::Bf16, &bf16_resolver).unwrap()),
        ("source_backbone", record_steppe_source_backbone_graph(&canonical_cfg, 1, 4, 4, true, DType::Bf16, &bf16_resolver).unwrap()),
        ("source_head", record_steppe_source_head_graph(&canonical_cfg, 1, 8, 8, true, DType::Bf16, &bf16_resolver).unwrap()),
        ("stem", record_steppe_stem_graph(&canonical_cfg, 1, 8, 8, DType::Bf16, &bf16_resolver).unwrap()),
        ("blocks_and_head", record_steppe_blocks_and_head_graph(&canonical_cfg, 1, 2, 8, 8, DType::Bf16, &bf16_resolver).unwrap()),
        ("block_mod_st", record_steppe_block_mod_graph(&canonical_cfg, 3, 1, DType::Bf16, &bf16_resolver).unwrap()),
        ("block_mixing_st", record_steppe_block_mixing_graph(&canonical_cfg, 3, 1, 2, 8, 8, DType::Bf16, &bf16_resolver).unwrap()),
        ("block_ffn_halo", record_steppe_block_ffn_graph(&canonical_cfg, 3, 1, 2, 9, 9, 1, 8, 1, 8, DType::Bf16, &bf16_resolver).unwrap()),
        ("head", record_steppe_head_graph(&canonical_cfg, 1, 2, 8, 8, DType::Bf16, &bf16_resolver).unwrap()),
    ];

    let gpu_budget = HardwareBudget {
        usable_vram_bytes: 16 * 1024 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 4,
        block_compute_ms_hint: 5.0,
    };
    for (name, g) in &graphs {
        let ladder = compile_plan_ladder_prepared(g, ExecTarget::Sm120, &gpu_budget, |_, choice| {
            Ok(if choice.workspace_query.is_some() { 4096 } else { 0 })
        })
        .unwrap_or_else(|e| panic!("SM120 plan compilation failed for Steppe graph `{name}`: {e}"));
        let primary = ladder.plans.first().expect("at least one plan");
        for op in &primary.schedule {
            if let ScheduleOp::ComputeNode { kernel_id, .. } = op {
                assert!(
                    allow.contains(kernel_id.as_str()),
                    "Steppe graph `{name}` scheduled `{kernel_id}` which is NOT in cuda_bind.rs!"
                );
            }
        }
    }
}
