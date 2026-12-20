use std::collections::BTreeMap;
use std::sync::Arc;

use strassen::engine::Engine;
use strassen::{QuantLane, SmArch};
use strassen::{DenoiseGeometry, DitArchitecture};
use strassen::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use strassen::ctx::StepCtx;
use strassen::weights::WeightLoader;
use strassen_components::vae::autoencoder_kl::flux2_unpatchify_bn_f32;
use strassen_media::image::RgbImage;
use tensorfs::format::{Body, ClassRef, Component, Dtype, Location, Tensor as TfsTensor};

use crate::magic_prompt::*;
use crate::{
    IDEOGRAM46_DEFAULT_ALPHA, IDEOGRAM46_DEFAULT_MU, IDEOGRAM46_DEFAULT_STD,
    IDEOGRAM46_DEFAULT_STEPS, IDEOGRAM46_EXPECTED_TRANSFORMER_FUSED_TENSORS,
    IDEOGRAM46_EXPECTED_TRANSFORMER_TENSORS, IDEOGRAM46_IMAGE_POSITION_OFFSET,
    IDEOGRAM46_LATENT_SCALE, IDEOGRAM46_LATENT_SHIFT, IDEOGRAM46_MROPE_SECTION,
    IDEOGRAM46_ROPE_THETA, Ideogram46Config, Ideogram46DenoiseConditioning,
    Ideogram46Flux2VaeBnStats, Ideogram46GenerateParams, Ideogram46Model, Ideogram46Pipeline,
    Ideogram46ReferenceLatent, Ideogram46Transformer, Ideogram46Variant, LogitNormalSchedule,
    SnapbackParams, build_ideogram46_mrope, diff_snapback, flux2_tokens_to_ideogram46_ref_f32,
    ideogram46_compute_mrope_cos_sin, ideogram46_format_prompt, ideogram46_patchify_ref_norm_f32,
    ideogram46_sequence_position_ids, ideogram46_sinusoidal_embedding_f32, ideogram46_tensor_lane,
    ideogram46_tokens_to_flux2_bf16, ideogram46_unpatchify_denorm_f32,
    looks_like_ideogram46_component, ndtri_f64, resize_rgb8_bicubic, snap_reference_size,
    snapped_reference_tokens, v4_6_turbo_12_timesteps, verify_manifest_bijection,
    verify_manifest_bijection_fused,
};

const IDEOGRAM46_FAMILY_JSON: &str = include_str!("../../../tensorfs-tools/families/ideogram-4-6.json");

fn tiny_config(fused_qkv: bool) -> Ideogram46Config {
    Ideogram46Config {
        variant: Ideogram46Variant::Custom,
        emb_dim: 32,
        num_layers: 2,
        num_heads: 2, // head_dim = 16, half = 8
        intermediate_size: 48,
        adaln_dim: 16,
        in_channels: 128,
        ref_in_channels: 512,
        llm_features_dim: 64,
        rope_theta: IDEOGRAM46_ROPE_THETA,
        mrope_section: [3, 2, 2],
        norm_eps: 1e-5,
        llm_norm_eps: 1e-6,
        final_norm_eps: 1e-6,
        fused_qkv,
    }
}

fn make_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
        out.push(u * scale);
    }
    out
}

#[test]
fn manifest_bijection_529_split_and_461_fused() {
    let model_split = Ideogram46Model::dev();
    assert_eq!(model_split.family(), "ideogram-4-6");
    assert_eq!(model_split.variant_name(), "ideogram-4-6-dev");

    let split_count = verify_manifest_bijection(&model_split, IDEOGRAM46_FAMILY_JSON)
        .expect("Ideogram46Model::dev expected_tensors must be 529/529 bijective");
    assert_eq!(split_count, IDEOGRAM46_EXPECTED_TRANSFORMER_TENSORS);
    assert_eq!(model_split.block_groups().len(), 1 + 34);

    let model_fused = Ideogram46Model::dev_fused();
    assert_eq!(model_fused.variant_name(), "ideogram-4-6-dev-fused");
    let fused_count = verify_manifest_bijection_fused(&model_fused, IDEOGRAM46_FAMILY_JSON)
        .expect("Ideogram46Model::dev_fused expected_tensors must be 461/461 bijective");
    assert_eq!(fused_count, IDEOGRAM46_EXPECTED_TRANSFORMER_FUSED_TENSORS);
    assert_eq!(model_fused.block_groups().len(), 1 + 34);

    // Verify component inference & detection on both layouts.
    let make_comp = |model: &Ideogram46Model, class_name: &str| Component {
        name: "transformer".into(),
        class: ClassRef::new("diffusers", "0.41.0", class_name),
        config: serde_json::Map::new(),
        tensors: model
            .expected_tensors()
            .into_iter()
            .map(|t| TfsTensor {
                key: t.key,
                dtype: Dtype::BF16,
                shape: t.shape,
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

    let split_comp = make_comp(&model_split, "Ideogram46Transformer2DModel");
    assert!(looks_like_ideogram46_component(&split_comp));
    assert_eq!(
        Ideogram46Model::from_component(&split_comp).unwrap().config,
        Ideogram46Config::dev()
    );

    let fused_comp = make_comp(&model_fused, "Ideogram4_6Transformer");
    assert!(looks_like_ideogram46_component(&fused_comp));
    assert_eq!(
        Ideogram46Model::from_component(&fused_comp).unwrap().config,
        Ideogram46Config::dev_fused()
    );

    // Must NOT misidentify Ideogram 4 (lacks ref_latent_proj.weight & reference_latent_indicator.weight).
    let mut ideogram4_comp = split_comp.clone();
    ideogram4_comp.class = ClassRef::new("diffusers", "0.41.0", "Ideogram4Transformer2DModel");
    ideogram4_comp.tensors.retain(|t| {
        t.key != "ref_latent_proj.weight" && t.key != "reference_latent_indicator.weight"
    });
    assert!(!looks_like_ideogram46_component(&ideogram4_comp));

    // Quantization lanes: block attention & FFN weights quantize; embedders/norms/adaln stay BF16.
    assert_eq!(
        ideogram46_tensor_lane(QuantLane::Int8ConvRot, "layers.0.attention.to_q.weight"),
        QuantLane::Int8ConvRot
    );
    assert_eq!(
        ideogram46_tensor_lane(QuantLane::Int8ConvRot, "layers.0.attention.qkv.weight"),
        QuantLane::Int8ConvRot
    );
    assert_eq!(
        ideogram46_tensor_lane(QuantLane::Fp8Rowwise, "layers.33.feed_forward.w2.weight"),
        QuantLane::Fp8Rowwise
    );
    assert_eq!(
        ideogram46_tensor_lane(QuantLane::Int8ConvRot, "layers.0.adaln_modulation.weight"),
        QuantLane::Bf16
    );
    assert_eq!(
        ideogram46_tensor_lane(QuantLane::Int8ConvRot, "final_layer.linear.weight"),
        QuantLane::Bf16
    );
}

#[test]
fn patchify_unpatchify_ph_pw_c_order_differs_from_flux2_and_roundtrips() {
    let grid_h = 2usize;
    let grid_w = 2usize;
    let tokens_len = grid_h * grid_w * 128;
    // Set unique identifiable values per (token, ph, pw, c).
    let mut tokens = vec![0.0_f32; tokens_len];
    for r in 0..grid_h {
        for col in 0..grid_w {
            let tok = r * grid_w + col;
            for ph in 0..2 {
                for pw in 0..2 {
                    for c in 0..32 {
                        let slot = (ph * 2 + pw) * 32 + c;
                        // Choose values so raw latent after denorm is cleanly identifiable.
                        let target_raw = (tok * 1000 + ph * 100 + pw * 10 + c) as f32 * 0.01;
                        tokens[tok * 128 + slot] =
                            (target_raw - IDEOGRAM46_LATENT_SHIFT[slot]) / IDEOGRAM46_LATENT_SCALE[slot];
                    }
                }
            }
        }
    }

    let raw_nchw = ideogram46_unpatchify_denorm_f32(&tokens, grid_h, grid_w).unwrap();
    let h_lat = grid_h * 2;
    let w_lat = grid_w * 2;

    // Verify exact spatial & channel placement in [1, 32, 4, 4].
    for r in 0..grid_h {
        for col in 0..grid_w {
            let tok = r * grid_w + col;
            for ph in 0..2 {
                for pw in 0..2 {
                    for c in 0..32 {
                        let got = raw_nchw[(c * h_lat + (r * 2 + ph)) * w_lat + (col * 2 + pw)];
                        let want = (tok * 1000 + ph * 100 + pw * 10 + c) as f32 * 0.01;
                        assert!(
                            (got - want).abs() < 1e-4,
                            "mismatch at (r={r}, col={col}, ph={ph}, pw={pw}, c={c}): got={got}, want={want}"
                        );
                    }
                }
            }
        }
    }

    // Prove Flux2 (C, ph, pw) unpatchify on the SAME token buffer produces a DIFFERENT layout!
    let wrong_flux2 = flux2_unpatchify_bn_f32(&tokens, None, None, grid_h, grid_w, 32, 1e-4);
    let max_layout_diff = raw_nchw
        .iter()
        .zip(wrong_flux2.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_layout_diff > 1.0,
        "Ideogram (ph, pw, C) and Flux2 (C, ph, pw) orders must differ sharply (diff={max_layout_diff})"
    );

    // Verify bridge through Flux2 BN stats round-trips cleanly to raw NCHW & 4x4 reference patchify.
    let bn = Ideogram46Flux2VaeBnStats {
        bn_mean: Some((0..128).map(|i| (i as f32 - 64.0) * 0.01).collect()),
        bn_var: Some((0..128).map(|i| 1.5 + (i as f32) * 0.02).collect()),
        bn_eps: 1e-4,
    };
    let flux2_bf16 = ideogram46_tokens_to_flux2_bf16(&tokens, grid_h, grid_w, &bn).unwrap();
    let (ref_f32, ref_gh, ref_gw) =
        flux2_tokens_to_ideogram46_ref_f32(&flux2_bf16, grid_h, grid_w, &bn).unwrap();
    assert_eq!((ref_gh, ref_gw), (1, 1));
    assert_eq!(ref_f32.len(), 512);

    // Compare against direct 4x4 reference patchify on raw_nchw (BF16 7-bit mantissa rel tol ~0.8%).
    let (direct_ref, d_gh, d_gw) =
        ideogram46_patchify_ref_norm_f32(&raw_nchw, h_lat, w_lat).unwrap();
    assert_eq!((d_gh, d_gw), (1, 1));
    let max_rel_err = ref_f32
        .iter()
        .zip(direct_ref.iter())
        .map(|(&a, &b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0_f32, f32::max);
    assert!(
        max_rel_err < 0.01,
        "Flux2 BN bridge -> Ideogram 4x4 ref patchify diverged: max_rel_err={max_rel_err}"
    );
}

#[test]
fn mrope_fp64_at_65536_and_axis_interleaving() {
    let positions = ideogram46_sequence_position_ids(5, &[(2, 3), (2, 2)], 2, 2);
    // 5 text + 6 ref0 + 4 ref1 + 4 output = 19 tokens.
    assert_eq!(positions.len(), 19);
    // Text tokens: (i, i, i).
    assert_eq!(positions[0], [0, 0, 0]);
    assert_eq!(positions[4], [4, 4, 4]);
    // Ref 0 anchored at start_position = num_text = 5: (5, 5, 5) .. (5, 6, 7).
    assert_eq!(positions[5], [5, 5, 5]);
    assert_eq!(positions[10], [5, 6, 7]);
    // Ref 1 starts at next_start + 1 shifted by (5 - 1) = 4:
    // ref0 had offset=1, max(2,3)=3 -> next_start=4 -> ref1 offset=5 -> shifted +4 = 9!
    assert_eq!(positions[11], [9, 9, 9]);
    assert_eq!(positions[14], [9, 10, 10]);
    // Output tokens start at IMAGE_POSITION_OFFSET = 65536.
    assert_eq!(positions[15], [65536, 65536, 65536]);
    assert_eq!(positions[16], [65536, 65536, 65537]);
    assert_eq!(positions[17], [65536, 65537, 65536]);
    assert_eq!(positions[18], [65536, 65537, 65537]);

    let (cos, sin) = ideogram46_compute_mrope_cos_sin(
        &positions,
        256,
        IDEOGRAM46_ROPE_THETA,
        IDEOGRAM46_MROPE_SECTION,
    );
    let half = 128usize;
    assert_eq!(cos.len(), positions.len() * half);
    assert_eq!(sin.len(), positions.len() * half);

    // Check output token (r=1, c=0) = positions[17] = [65536, 65537, 65536]:
    // H-axis slots (1, 4, ..., 58) must differ from token (r=0, c=0) = positions[15],
    // while T-axis slots (0, 3, ..., 57 and 60..128) and W-axis slots (2, 5, ..., 59) match!
    let base_00 = 15 * half;
    let base_10 = 17 * half;
    let base_01 = 16 * half;
    for i in 0..half {
        let is_h = i < 60 && i % 3 == 1;
        let is_w = i < 60 && i % 3 == 2;
        if is_h {
            assert!(
                (cos[base_10 + i] - cos[base_00 + i]).abs() > 1e-6
                    || (sin[base_10 + i] - sin[base_00 + i]).abs() > 1e-6,
                "H slot {i} should rotate when row changes"
            );
            assert_eq!(cos[base_01 + i], cos[base_00 + i], "H slot {i} must not change on col change");
        } else if is_w {
            assert!(
                (cos[base_01 + i] - cos[base_00 + i]).abs() > 1e-6
                    || (sin[base_01 + i] - sin[base_00 + i]).abs() > 1e-6,
                "W slot {i} should rotate when col changes"
            );
            assert_eq!(cos[base_10 + i], cos[base_00 + i], "W slot {i} must not change on row change");
        } else {
            // T-axis (0, 3, .. 57 AND 60..128): invariant across spatial (r, c)!
            assert_eq!(cos[base_10 + i], cos[base_00 + i], "T slot {i} must not change on row change");
            assert_eq!(cos[base_01 + i], cos[base_00 + i], "T slot {i} must not change on col change");
        }
        // Unit norm cos^2 + sin^2 == 1 at 65536!
        let norm2 = cos[base_10 + i] * cos[base_10 + i] + sin[base_10 + i] * sin[base_10 + i];
        assert!((norm2 - 1.0).abs() < 1e-5, "cos^2+sin^2={norm2} at slot {i}");
    }

    // Exact FP64 verification at slot 1 (`pos_h = 65537`):
    let inv1 = 1.0_f64 / IDEOGRAM46_ROPE_THETA.powf(2.0 / 256.0);
    let expected_cos1 = ((IDEOGRAM46_IMAGE_POSITION_OFFSET + 1) as f64 * inv1).cos() as f32;
    assert!((cos[base_10 + 1] - expected_cos1).abs() < 1e-6);
}

#[test]
fn v4_6_turbo_12_schedule_matches_logit_normal_reference() {
    // Check ndtri_f64 symmetry and known quantiles.
    assert!((ndtri_f64(0.5)).abs() < 1e-9);
    assert!((ndtri_f64(0.8413447460685429) - 1.0).abs() < 1e-7);
    assert!((ndtri_f64(0.0227501319481792) - (-2.0)).abs() < 1e-7);

    let ts = v4_6_turbo_12_timesteps(
        1024,
        1024,
        IDEOGRAM46_DEFAULT_STEPS,
        IDEOGRAM46_DEFAULT_MU,
        IDEOGRAM46_DEFAULT_STD,
        IDEOGRAM46_DEFAULT_ALPHA,
    );
    assert_eq!(ts.len(), 13);
    // Starts at t_min ≈ 0.00012339458, ends at t_max ≈ 0.9994472.
    assert!((ts[0] - 0.00012339458).abs() < 1e-6, "t[0]={}", ts[0]);
    assert!((ts[12] - 0.9994472).abs() < 1e-5, "t[12]={}", ts[12]);
    for w in ts.windows(2) {
        assert!(w[1] > w[0], "schedule must strictly increase: {:?}", ts);
    }

    // Resolution shift: 1024x1024 has mean = 1.25 + 0.25 * ln(4) ≈ 1.59657 > 1.25 (512x512).
    let s512 = LogitNormalSchedule::v4_6_turbo_12(512, 512);
    let s1024 = LogitNormalSchedule::v4_6_turbo_12(1024, 1024);
    assert!((s512.mean - 1.25).abs() < 1e-12);
    assert!((s1024.mean - (1.25 + 0.25 * (4.0_f64).ln())).abs() < 1e-12);
    // Higher mean -> smaller t at u = 0.5 (more time spent at higher noise for larger images).
    assert!(s1024.eval(0.5) < s512.eval(0.5));
}

#[test]
fn prompt_template_add_generation_prompt_t2i_vs_i2i() {
    let t2i = ideogram46_format_prompt("a ceramic teapot", false);
    assert_eq!(
        t2i,
        "<|im_start|>user\na ceramic teapot<|im_end|>\n<|im_start|>assistant\n"
    );
    let i2i = ideogram46_format_prompt("make it cobalt blue", true);
    assert_eq!(i2i, "<|im_start|>user\nmake it cobalt blue<|im_end|>\n");
    assert!(!i2i.contains("assistant"));
}

#[test]
fn sinusoidal_embedding_is_sin_first_with_half_minus_one() {
    let emb = ideogram46_sinusoidal_embedding_f32(&[0.25], 8);
    assert_eq!(emb.len(), 8);
    // k = 0 -> freq = 1.0 -> angle = 2500.0; emb[0] = sin(2500), emb[4] = cos(2500).
    assert!((emb[0] - (2500.0_f64).sin() as f32).abs() < 1e-5);
    assert!((emb[4] - (2500.0_f64).cos() as f32).abs() < 1e-5);
    // k = half - 1 = 3 -> freq = 1e-4 -> angle = 0.25; emb[3] = sin(0.25), emb[7] = cos(0.25).
    assert!((emb[3] - (0.25_f64).sin() as f32).abs() < 1e-6);
    assert!((emb[7] - (0.25_f64).cos() as f32).abs() < 1e-6);
}

#[test]
fn split_and_fused_dit_parity_tanh_gates_and_double_silu_final_layer() {
    let cfg_split = tiny_config(false);
    let cfg_fused = tiny_config(true);

    // Build shared synthetic weights in split layout, then derive exact fused weights (`[q; k; v]`).
    let m_split = Ideogram46Model::new(cfg_split.clone()).unwrap().weight_manifest();
    let mut split_map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for (idx, t) in m_split.to_expected_tensors().iter().enumerate() {
        let numel: usize = t.shape.iter().map(|&d| d as usize).product();
        let vals = if t.key.contains("norm") && t.key.ends_with(".weight") {
            vec![1.0_f32; numel]
        } else {
            deterministic_vec(numel, 1000 + idx as u64, 0.08)
        };
        split_map.insert(t.key.clone(), make_bf16_bytes(&vals));
    }

    let mut fused_map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for (k, v) in &split_map {
        if k.ends_with(".attention.to_q.weight")
            || k.ends_with(".attention.to_k.weight")
            || k.ends_with(".attention.to_v.weight")
        {
            continue;
        }
        if let Some(prefix) = k.strip_suffix(".attention.to_out.0.weight") {
            fused_map.insert(format!("{prefix}.attention.o.weight"), v.clone());
        } else {
            fused_map.insert(k.clone(), v.clone());
        }
    }
    for i in 0..cfg_split.num_layers {
        let mut qkv = Vec::new();
        qkv.extend_from_slice(&split_map[&format!("layers.{i}.attention.to_q.weight")]);
        qkv.extend_from_slice(&split_map[&format!("layers.{i}.attention.to_k.weight")]);
        qkv.extend_from_slice(&split_map[&format!("layers.{i}.attention.to_v.weight")]);
        fused_map.insert(format!("layers.{i}.attention.qkv.weight"), qkv);
    }

    let engine = Engine::cpu(SmArch::Sm90);
    let loader_s = WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), split_map.clone(), 0);
    let loader_f = WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), fused_map, 0);

    let mut dit_split = Ideogram46Transformer::load(&cfg_split, &loader_s).unwrap();
    let mut dit_fused = Ideogram46Transformer::load(&cfg_fused, &loader_f).unwrap();

    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
    let num_text = 4usize;
    let ref_grids = [(1usize, 2usize)];
    let grid_h = 2usize;
    let grid_w = 2usize;
    let positions = ideogram46_sequence_position_ids(num_text, &ref_grids, grid_h, grid_w);
    let rope = build_ideogram46_mrope(&ctx, &cfg_split, &positions).unwrap();

    let llm_vals = deterministic_vec(num_text * cfg_split.llm_features_dim, 77, 0.5);
    let ref_vals = deterministic_vec(2 * cfg_split.ref_in_channels, 88, 0.5);
    let img_vals = deterministic_vec(4 * cfg_split.in_channels, 99, 0.5);

    let llm_t = ctx
        .from_host_f32(&llm_vals, [1, num_text, cfg_split.llm_features_dim])
        .unwrap();
    let ref_t = ctx
        .from_host_f32(&ref_vals, [1, 2, cfg_split.ref_in_channels])
        .unwrap();
    let img_t = ctx
        .from_host_f32(&img_vals, [1, 4, cfg_split.in_channels])
        .unwrap();

    let out_split = dit_split
        .forward(&mut ctx, &llm_t, &img_t, Some(&ref_t), &[0.35], &rope)
        .unwrap();
    let out_fused = dit_fused
        .forward(&mut ctx, &llm_t, &img_t, Some(&ref_t), &[0.35], &rope)
        .unwrap();

    let v_split = ctx.to_host_f32(&out_split).unwrap();
    let v_fused = ctx.to_host_f32(&out_fused).unwrap();
    let max_diff = v_split
        .iter()
        .zip(v_fused.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "Split (529) and Fused (461) DiT layouts must match identically (max_diff={max_diff})"
    );

    // Verify `tanh` gate saturation: set block 0 adaln_modulation bias gate slices to +50.0 vs +500.0.
    // Because `tanh(50) == tanh(500) == 1.0`, outputs must be identical!
    let mut map_g50 = split_map.clone();
    let mut map_g500 = split_map.clone();
    let d = cfg_split.emb_dim;
    let mut b50 = vec![0.0_f32; 4 * d];
    let mut b500 = vec![0.0_f32; 4 * d];
    for i in 0..d {
        b50[d + i] = 50.0; // gate_msa
        b50[3 * d + i] = 50.0; // gate_mlp
        b500[d + i] = 500.0;
        b500[3 * d + i] = 500.0;
    }
    map_g50.insert("layers.0.adaln_modulation.bias".into(), make_bf16_bytes(&b50));
    map_g500.insert("layers.0.adaln_modulation.bias".into(), make_bf16_bytes(&b500));
    let mut dit_50 = Ideogram46Transformer::load(
        &cfg_split,
        &WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), map_g50, 0),
    )
    .unwrap();
    let mut dit_500 = Ideogram46Transformer::load(
        &cfg_split,
        &WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), map_g500, 0),
    )
    .unwrap();
    let out_50 = dit_50
        .forward(&mut ctx, &llm_t, &img_t, Some(&ref_t), &[0.35], &rope)
        .unwrap();
    let o50 = ctx.to_host_f32(&out_50).unwrap();
    let out_500 = dit_500
        .forward(&mut ctx, &llm_t, &img_t, Some(&ref_t), &[0.35], &rope)
        .unwrap();
    let o500 = ctx.to_host_f32(&out_500).unwrap();
    let gate_diff = o50
        .iter()
        .zip(o500.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        gate_diff < 1e-5,
        "tanh gates must saturate at 1.0 (50 vs 500 diff={gate_diff})"
    );

    // Verify FinalLayer double-SiLU explicitly: pass c = -2.0 (where silu(-2.0) ≈ -0.2384 != -2.0).
    let silu_neg2 = -2.0_f32 / (1.0 + (2.0_f32).exp());
    let h_in = ctx.from_host_f32(&vec![1.0_f32; d], [1, 1, d]).unwrap();
    let c_in = ctx
        .from_host_f32(&vec![-2.0_f32; cfg_split.adaln_dim], [1, cfg_split.adaln_dim])
        .unwrap();
    let fl_out = dit_split
        .pinned
        .with_pinned(&ctx, |p| p.final_layer.forward(&ctx, &h_in, &c_in))
        .unwrap();
    // Since h_in is constant 1.0 across all channels, LayerNorm(h_in) == 0 -> output == final_layer.linear.bias!
    // Use non-constant h_in so scale = 1 + W_adaln @ silu(c) + b_adaln actually affects output!
    let _ = fl_out;
    let h_var: Vec<f32> = (0..d).map(|i| (i as f32) - (d as f32) / 2.0).collect();
    let h_var_t = ctx.from_host_f32(&h_var, [1, 1, d]).unwrap();
    let fl_c = ctx
        .to_host_f32(
            &dit_split
                .pinned
                .with_pinned(&ctx, |p| p.final_layer.forward(&ctx, &h_var_t, &c_in))
                .unwrap(),
        )
        .unwrap();
    // Compare against manual analytical calculation with silu(c) applied!
    let w_adaln_raw = &split_map["final_layer.adaln_modulation.weight"];
    let b_adaln_raw = &split_map["final_layer.adaln_modulation.bias"];
    let w_lin_raw = &split_map["final_layer.linear.weight"];
    let b_lin_raw = &split_map["final_layer.linear.bias"];
    let to_f32 = |raw: &[u8]| -> Vec<f32> {
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect()
    };
    let w_adaln = to_f32(w_adaln_raw);
    let b_adaln = to_f32(b_adaln_raw);
    let w_lin = to_f32(w_lin_raw);
    let b_lin = to_f32(b_lin_raw);
    let mean = h_var.iter().sum::<f32>() / (d as f32);
    let var = h_var.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
    let inv_std = 1.0 / (var + 1e-6).sqrt();
    let mut scaled_ln = vec![0.0_f32; d];
    for i in 0..d {
        let mut s = b_adaln[i];
        for j in 0..cfg_split.adaln_dim {
            s += w_adaln[i * cfg_split.adaln_dim + j] * silu_neg2;
        }
        scaled_ln[i] = ((h_var[i] - mean) * inv_std) * (1.0 + s);
    }
    let mut expected_fl = vec![0.0_f32; cfg_split.in_channels];
    for o in 0..cfg_split.in_channels {
        let mut acc = b_lin[o];
        for i in 0..d {
            acc += w_lin[o * d + i] * scaled_ln[i];
        }
        expected_fl[o] = acc;
    }
    let fl_err = fl_c
        .iter()
        .zip(expected_fl.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        fl_err < 1e-4,
        "FinalLayer double-SiLU analytical check failed: max_err={fl_err}"
    );
}

#[test]
fn pipeline_end_to_end_t2i_and_multi_ref_i2i_with_graph_cache() {
    let cfg = tiny_config(false);
    let engine = Engine::cpu(SmArch::Sm90);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
    let transformer = Ideogram46Transformer::load(&cfg, &loader).unwrap();
    let mut pipe = Ideogram46Pipeline::new(Arc::clone(&engine), transformer);

    let llm_vals = deterministic_vec(5 * cfg.llm_features_dim, 123, 0.25);
    let cond_t2i = Ideogram46DenoiseConditioning {
        llm_features_bf16: make_bf16_bytes(&llm_vals),
        num_text_tokens: 5,
        llm_features_dim: cfg.llm_features_dim,
        reference_latents: Vec::new(),
    };
    let params = Ideogram46GenerateParams {
        width: 32,
        height: 32,
        steps: 3,
        ..Ideogram46GenerateParams::turbo_12(32, 32, 7)
    };
    assert!(
        !params.snapback,
        "Ideogram46GenerateParams::turbo_12 must default snapback=false (keep raw model output)"
    );
    let init_noise = deterministic_vec(4 * cfg.in_channels, 555, 1.0);

    // 1. First T2I invoke -> graph cache miss.
    let mut steps_seen = 0usize;
    let out1 = pipe
        .denoise(&params, &cond_t2i, init_noise.clone(), |_, _| steps_seen += 1, || false)
        .unwrap();
    assert_eq!(steps_seen, 3);
    assert_eq!(out1.steps_executed, 3);
    assert!(!out1.cancelled);
    assert_eq!(out1.latents_f32.len(), 4 * cfg.in_channels);
    assert!(out1.latents_f32.iter().all(|v| v.is_finite()));
    assert_eq!(pipe.graph_cache_misses(), 1);
    assert_eq!(pipe.graph_cache_hits(), 0);

    // 2. Second T2I invoke with same geometry -> warm cache hit and deterministic output!
    let out2 = pipe
        .denoise(&params, &cond_t2i, init_noise.clone(), |_, _| {}, || false)
        .unwrap();
    assert_eq!(pipe.graph_cache_hits(), 1);
    assert_eq!(out1.latents_f32, out2.latents_f32);

    // 3. Multi-ref I2I invoke (2 reference grids) -> new geometry miss, finite denoised output.
    let ref0 = Ideogram46ReferenceLatent {
        tokens_bf16: make_bf16_bytes(&deterministic_vec(2 * cfg.ref_in_channels, 11, 0.2)),
        grid_h: 1,
        grid_w: 2,
    };
    let ref1 = Ideogram46ReferenceLatent {
        tokens_bf16: make_bf16_bytes(&deterministic_vec(cfg.ref_in_channels, 22, 0.2)),
        grid_h: 1,
        grid_w: 1,
    };
    let cond_i2i = Ideogram46DenoiseConditioning {
        llm_features_bf16: make_bf16_bytes(&llm_vals),
        num_text_tokens: 5,
        llm_features_dim: cfg.llm_features_dim,
        reference_latents: vec![ref0, ref1],
    };
    let out_i2i = pipe
        .denoise(&params, &cond_i2i, init_noise, |_, _| {}, || false)
        .unwrap();
    assert_eq!(pipe.graph_cache_misses(), 2);
    assert!(out_i2i.latents_f32.iter().all(|v| v.is_finite()));
    // Reference conditioning must meaningfully change velocity predictions!
    let ref_impact = out1
        .latents_f32
        .iter()
        .zip(out_i2i.latents_f32.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(ref_impact > 1e-4, "reference latents must influence denoising (diff={ref_impact})");
}

#[test]
fn snapback_preserves_unchanged_pixels_and_blends_localized_edit() {
    let w = 256usize;
    let h = 256usize;
    let mut ref_data = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) * 3;
            ref_data[p] = ((x * 255) / w) as u8;
            ref_data[p + 1] = ((y * 255) / h) as u8;
            ref_data[p + 2] = 120;
        }
    }
    let reference = RgbImage {
        width: w,
        height: h,
        data: ref_data.clone(),
    };

    // 1. Sub-threshold global drift (+5 per channel < 15.0): snapback restores reference bit-exact!
    let slightly_drifted = RgbImage {
        width: w,
        height: h,
        data: ref_data.iter().map(|&v| v.saturating_add(5)).collect(),
    };
    let snapped_same =
        diff_snapback(&slightly_drifted, &reference, None, None, SnapbackParams::default())
            .unwrap();
    assert_eq!(
        snapped_same.data, reference.data,
        "unchanged image with sub-threshold drift must snap back to exact reference pixels"
    );

    // 2. Localized strong edit in a 32x32 center box + slight +6 global drift outside:
    let mut edited_data: Vec<u8> = ref_data.iter().map(|&v| v.saturating_add(6)).collect();
    for y in 112..144 {
        for x in 112..144 {
            let p = (y * w + x) * 3;
            edited_data[p] = 240;
            edited_data[p + 1] = 30;
            edited_data[p + 2] = 20;
        }
    }
    let edited = RgbImage {
        width: w,
        height: h,
        data: edited_data,
    };
    let snapped =
        diff_snapback(&edited, &reference, None, None, SnapbackParams::default()).unwrap();

    // Far corners (distance > 60px from center edit) must equal reference bit-for-bit!
    for &(x, y) in &[(0, 0), (10, 10), (250, 250), (0, 255), (255, 0)] {
        let p = (y * w + x) * 3;
        assert_eq!(
            &snapped.data[p..p + 3],
            &reference.data[p..p + 3],
            "far unchanged pixel ({x},{y}) must be restored bit-exact"
        );
    }

    // Center edited pixel must closely match the red edit (not the reference gradient!).
    let cp = (128 * w + 128) * 3;
    assert!(
        snapped.data[cp] > 200 && snapped.data[cp + 1] < 60,
        "center edited pixel must keep the edit, got {:?}",
        &snapped.data[cp..cp + 3]
    );

    // 3. Explicit user mask forces pixels into core even when diff == 0.
    let mut mask = vec![0u8; w * h];
    for y in 10..20 {
        for x in 10..20 {
            mask[y * w + x] = 255;
        }
    }
    let snapped_masked = diff_snapback(
        &slightly_drifted,
        &reference,
        Some((&mask, w, h)),
        None,
        SnapbackParams {
            feather: 0.0,
            shade_match: false,
            ..SnapbackParams::default()
        },
    )
    .unwrap();
    let mp = (15 * w + 15) * 3;
    assert_eq!(&snapped_masked.data[mp..mp + 3], &slightly_drifted.data[mp..mp + 3]);
    let up = (200 * w + 200) * 3;
    assert_eq!(&snapped_masked.data[up..up + 3], &reference.data[up..up + 3]);
}

#[test]
fn snap_reference_size_and_architecture_smoke() {
    assert_eq!(snap_reference_size(1024, 1024), (1024, 1024));
    assert_eq!(snap_reference_size(1000, 1000), (992, 992));
    assert_eq!(snap_reference_size(8192, 8192), (4096, 4096));
    assert_eq!(snapped_reference_tokens(1024, 1024), 1024);
    assert_eq!(snapped_reference_tokens(1000, 1000), 961);
    assert_eq!(snapped_reference_tokens(8192, 8192), 16384);

    let model = Ideogram46Model::dev();
    let geom = DenoiseGeometry::image_1024();
    let tape = <crate::Ideogram46Plugin as strassen_model::ModelPlugin>::build_dry_run_tape(
        &crate::Ideogram46Plugin::new(),
        SmArch::Sm89,
        1,
        0,
        &geom,
        &strassen_model::WeightSlots::new(),
    )
    .expect("ideogram-4-6 dry-run tape");
    let act_bytes = strassen::plan::DevicePrepPlan::prepare(
        &tape,
        &strassen::plan::OfflineUnknownResolver,
        1,
    )
    .working_activation_bytes();
    assert!(act_bytes > 64 * 1024 * 1024);
    let spec = model.block_graph_spec(0, &geom, QuantLane::Int8ConvRot);
    assert_eq!(spec.name, "layers.0");
    assert!(!spec.ops.is_empty());
}

#[test]
fn magic_prompt_aspect_ratio_and_reference_shrink_match_upstream() {
    assert_eq!(lowest_terms_aspect_ratio(1024, 1024).unwrap(), "1:1");
    assert_eq!(lowest_terms_aspect_ratio(1920, 1080).unwrap(), "16:9");
    assert_eq!(lowest_terms_aspect_ratio(1080, 1920).unwrap(), "9:16");
    // Clamped to 6:1 and 1:6 inclusive.
    assert_eq!(lowest_terms_aspect_ratio(7000, 1000).unwrap(), "6:1");
    assert_eq!(lowest_terms_aspect_ratio(1000, 7000).unwrap(), "1:6");
    assert_eq!(lowest_terms_aspect_ratio(6000, 1000).unwrap(), "6:1");
    assert!(lowest_terms_aspect_ratio(0, 1024).is_err());

    // References <= 1024 pass through unchanged; larger references shrink longest side to 1024.
    assert_eq!(shrink_reference_dimensions(800, 600), (800, 600));
    assert_eq!(shrink_reference_dimensions(1024, 1024), (1024, 1024));
    assert_eq!(shrink_reference_dimensions(2048, 1024), (1024, 512));
    assert_eq!(shrink_reference_dimensions(1024, 2048), (512, 1024));
}

#[test]
fn magic_prompt_chat_formatting_t2i_and_i2i_match_upstream() {
    let systems = Ideogram46MagicPromptSystems::default();
    let t2i = format_magic_prompt_t2i_chat(&systems.t2i_brief, "16:9", "a red bicycle");
    assert!(t2i.starts_with("<|im_start|>system\nYou receive short prompts"));
    assert!(t2i.contains("<|im_end|>\n<|im_start|>user\nAspect ratio: 16:9\nPrompt: a red bicycle<|im_end|>\n<|im_start|>assistant\n"));

    let i2i = format_magic_prompt_i2i_chat(
        &systems.image_to_image,
        "change the suit to navy wool",
        &[(2048, 1536), (1024, 1024)],
    )
    .unwrap();
    assert!(i2i.starts_with("<|im_start|>system\nYou are an image editing instruction assistant."));
    assert!(i2i.contains(
        "<|im_start|>user\n<__media__><__media__>REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 4:3\n  image 2: 1:1\n\nUSER PROMPT:\nchange the suit to navy wool<|im_end|>\n<|im_start|>assistant\n"
    ));
    assert!(format_magic_prompt_i2i_chat(&systems.image_to_image, "edit", &[]).is_err());
}

#[test]
fn magic_prompt_brief_and_caption_parsers_strip_fences_think_and_preserve_schema_order() {
    let raw_brief = "<think>planning</think>\n```json\n{\"aspect_ratio\":\"16:9\",\"prompt\":\"medium: photograph\\nscene: A red bicycle.\"}\n```";
    let brief = parse_magic_prompt_brief(raw_brief).unwrap();
    assert_eq!(brief, "medium: photograph\nscene: A red bicycle.");
    assert!(parse_magic_prompt_brief("{\"aspect_ratio\":\"1:1\",\"prompt\":\"   \"}").is_err());
    assert!(parse_magic_prompt_brief("not json").is_err());

    // T2I caption: drop aspect_ratio, drop bbox, preserve exact schema key order!
    let raw_caption = r##"```json
    {
      "compositional_deconstruction": {
        "elements": [
          {"desc": "A vintage red bicycle", "bbox": [10, 20, 90, 80], "type": "obj", "color_palette": ["#CC0000"]},
          {"desc": "Painted sign", "text": "CAFE", "type": "text"}
        ],
        "background": "Sunlit yellow plaster wall"
      },
      "aspect_ratio": "16:9",
      "high_level_description": "A red bicycle leaning against a yellow wall."
    }
    ```"##;
    let parsed_t2i = parse_magic_prompt_t2i_caption(raw_caption).unwrap();
    assert_eq!(
        parsed_t2i,
        r##"{"high_level_description":"A red bicycle leaning against a yellow wall.","compositional_deconstruction":{"background":"Sunlit yellow plaster wall","elements":[{"type":"obj","desc":"A vintage red bicycle","color_palette":["#CC0000"]},{"type":"text","text":"CAFE","desc":"Painted sign"}]}}"##
    );
    assert!(!parsed_t2i.contains("aspect_ratio"));
    assert!(!parsed_t2i.contains("bbox"));

    // I2I edit instruction caption: drop target_canvas, drop extra keys, preserve exact schema key order!
    let raw_edit = r#"<think>checking refs</think>
    {
      "target_canvas": "4:3",
      "instruction_caption": {
        "style_that_stay_the_same": [{"desc": "Natural daylight", "type": "lighting", "extra": "drop"}],
        "high_level_instruction": "Recolor the suit to navy wool.",
        "content_change_instructions": [{"desc": "Change suit to navy wool", "type": "obj", "bbox": [0, 0, 1, 1]}],
        "content_that_stay_the_same": [{"desc": "Keep the tiled room", "type": "background"}],
        "style_change_instructions": [],
        "unknown_field": "dropped"
      }
    }"#;
    let parsed_i2i = parse_magic_prompt_instruction_caption(raw_edit).unwrap();
    assert_eq!(
        parsed_i2i,
        r#"{"instruction_caption":{"high_level_instruction":"Recolor the suit to navy wool.","content_change_instructions":[{"type":"obj","desc":"Change suit to navy wool"}],"content_that_stay_the_same":[{"type":"background","desc":"Keep the tiled room"}],"style_change_instructions":[],"style_that_stay_the_same":[{"type":"lighting","desc":"Natural daylight"}]}}"#
    );
    assert!(!parsed_i2i.contains("target_canvas"));
    assert!(!parsed_i2i.contains("unknown_field"));
    assert!(!parsed_i2i.contains("bbox"));

    // Literal `</think>` inside JSON string values must NOT truncate the JSON object.
    let json_with_literal_tag =
        r#"{"high_level_description":"A neon sign reading </think> in Tokyo."}"#;
    let parsed_tag = parse_magic_prompt_t2i_caption(json_with_literal_tag).unwrap();
    assert_eq!(parsed_tag, json_with_literal_tag);

    // Caption missing both `high_level_description` and `compositional_deconstruction` must fail
    // so callers fall back to the raw prompt instead of passing `{}`.
    assert!(parse_magic_prompt_t2i_caption("{}").is_err());
    assert!(parse_magic_prompt_t2i_caption(r#"{"aspect_ratio":"1:1"}"#).is_err());
}

#[test]
fn magic_prompt_systems_loads_from_system_prompts_json() {
    let json = r#"{
        "text_to_image_brief": {"description": "d1", "text": "SYS_BRIEF"},
        "text_to_image_caption": {"description": "d2", "text": "SYS_CAPTION"},
        "image_to_image": {"description": "d3", "text": "SYS_I2I"}
    }"#;
    let loaded = Ideogram46MagicPromptSystems::from_system_prompts_json(json).unwrap();
    assert_eq!(loaded.t2i_brief, "SYS_BRIEF");
    assert_eq!(loaded.t2i_caption, "SYS_CAPTION");
    assert_eq!(loaded.image_to_image, "SYS_I2I");
    assert!(Ideogram46MagicPromptSystems::from_system_prompts_json("{}").is_err());
}

#[test]
fn non_square_portrait_and_landscape_patchify_mrope_and_resize_preserve_aspect() {
    // 1. Reference snapping keeps 768×1344 (9:16 portrait) and 1344×768 (16:9 landscape) exact,
    //    and snaps non-32-aligned portrait/landscape sizes without flipping orientation.
    assert_eq!(snap_reference_size(768, 1344), (768, 1344));
    assert_eq!(snap_reference_size(1344, 768), (1344, 768));
    assert_eq!(snapped_reference_tokens(768, 1344), 24 * 42);
    assert_eq!(snapped_reference_tokens(1344, 768), 42 * 24);
    assert_eq!(snap_reference_size(739, 1313), (736, 1312));
    assert_eq!(snap_reference_size(1313, 739), (1312, 736));

    // 2. `resize_rgb8_bicubic` uses zero-stretch cover-crop: a centered 20×20 square inside a
    //    100×200 portrait image resized to 200×100 landscape remains a ~40×40 square (1:1), never
    //    stretched to 40×10 (4:1).
    let mut portrait_data = vec![0u8; 100 * 200 * 3];
    for y in 90..110 {
        for x in 40..60 {
            let off = (y * 100 + x) * 3;
            portrait_data[off] = 255;
            portrait_data[off + 1] = 255;
            portrait_data[off + 2] = 255;
        }
    }
    let portrait_img = RgbImage::new(100, 200, portrait_data).unwrap();
    let resized = resize_rgb8_bicubic(&portrait_img, 200, 100);
    assert_eq!((resized.width, resized.height), (200, 100));
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (usize::MAX, 0usize, usize::MAX, 0usize);
    for y in 0..100 {
        for x in 0..200 {
            if resized.data[(y * 200 + x) * 3] > 128 {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    let bw = (max_x - min_x + 1) as f64;
    let bh = (max_y - min_y + 1) as f64;
    assert!(
        ((bw / bh) - 1.0).abs() < 0.10,
        "cover-crop bicubic resize must preserve square aspect ratio, got bbox {bw}x{bh}"
    );

    // 3. Non-square portrait (grid_h=4, grid_w=2) and landscape (grid_h=2, grid_w=4) unpatchify,
    //    Flux2 BN bridge, and 4×4 reference patchify round-trip without swapping H and W.
    let bn = Ideogram46Flux2VaeBnStats {
        bn_mean: Some((0..128).map(|i| (i as f32 - 64.0) * 0.01).collect()),
        bn_var: Some((0..128).map(|i| 1.5 + (i as f32) * 0.02).collect()),
        bn_eps: 1e-4,
    };
    for (grid_h, grid_w, want_ref_gh, want_ref_gw) in [(4usize, 2usize, 2usize, 1usize), (2, 4, 1, 2)]
    {
        let mut tokens = vec![0.0_f32; grid_h * grid_w * 128];
        for r in 0..grid_h {
            for col in 0..grid_w {
                let tok = r * grid_w + col;
                for ph in 0..2 {
                    for pw in 0..2 {
                        for c in 0..32 {
                            let slot = (ph * 2 + pw) * 32 + c;
                            let raw_val = ((r * 17 + col * 5 + ph * 3 + pw) * 32 + c) as f32 * 0.01;
                            tokens[tok * 128 + slot] = (raw_val - IDEOGRAM46_LATENT_SHIFT[slot])
                                / IDEOGRAM46_LATENT_SCALE[slot];
                        }
                    }
                }
            }
        }
        let raw_nchw = ideogram46_unpatchify_denorm_f32(&tokens, grid_h, grid_w).unwrap();
        let h_lat = grid_h * 2;
        let w_lat = grid_w * 2;
        for r in 0..grid_h {
            for col in 0..grid_w {
                for ph in 0..2 {
                    for pw in 0..2 {
                        for c in 0..32 {
                            let got = raw_nchw[(c * h_lat + (r * 2 + ph)) * w_lat + (col * 2 + pw)];
                            let want = ((r * 17 + col * 5 + ph * 3 + pw) * 32 + c) as f32 * 0.01;
                            assert!((got - want).abs() < 1e-4);
                        }
                    }
                }
            }
        }
        let flux2_bf16 = ideogram46_tokens_to_flux2_bf16(&tokens, grid_h, grid_w, &bn).unwrap();
        let (ref_f32, ref_gh, ref_gw) =
            flux2_tokens_to_ideogram46_ref_f32(&flux2_bf16, grid_h, grid_w, &bn).unwrap();
        assert_eq!((ref_gh, ref_gw), (want_ref_gh, want_ref_gw));
        let (direct_ref, d_gh, d_gw) =
            ideogram46_patchify_ref_norm_f32(&raw_nchw, h_lat, w_lat).unwrap();
        assert_eq!((d_gh, d_gw), (want_ref_gh, want_ref_gw));
        let max_rel_err = ref_f32
            .iter()
            .zip(direct_ref.iter())
            .map(|(&a, &b)| (a - b).abs() / b.abs().max(1.0))
            .fold(0.0_f32, f32::max);
        assert!(
            max_rel_err < 0.01,
            "non-square ({grid_h}x{grid_w}) Flux2->Ideogram ref roundtrip err={max_rel_err}"
        );
    }

    // 4. Multi-reference MRoPE position IDs keep each reference's own (grid_h, grid_w)
    //    independent of both sibling references and the output canvas.
    let num_text = 7usize;
    let ref0_grid = (42usize, 24usize); // 768×1344 portrait
    let ref1_grid = (24usize, 42usize); // 1344×768 landscape
    let out_grid = (84usize, 48usize); // 768×1344 portrait output
    let pos = ideogram46_sequence_position_ids(num_text, &[ref0_grid, ref1_grid], out_grid.0, out_grid.1);
    let ref0_count = ref0_grid.0 * ref0_grid.1;
    let ref1_count = ref1_grid.0 * ref1_grid.1;
    let out_count = out_grid.0 * out_grid.1;
    assert_eq!(pos.len(), num_text + ref0_count + ref1_count + out_count);

    // Ref 0 (portrait 42×24) anchored at t0 = num_text.
    let t0 = num_text as i64;
    assert_eq!(pos[num_text], [t0, t0, t0]);
    assert_eq!(pos[num_text + 1], [t0, t0, t0 + 1]); // next col
    assert_eq!(pos[num_text + 24], [t0, t0 + 1, t0]); // next row
    assert_eq!(pos[num_text + ref0_count - 1], [t0, t0 + 41, t0 + 23]);

    // Ref 1 (landscape 24×42) anchored at t1 = t0 + max(42, 24) + 1 = t0 + 43.
    let ref1_start = num_text + ref0_count;
    let t1 = t0 + 43;
    assert_eq!(pos[ref1_start], [t1, t1, t1]);
    assert_eq!(pos[ref1_start + 1], [t1, t1, t1 + 1]);
    assert_eq!(pos[ref1_start + 42], [t1, t1 + 1, t1]);
    assert_eq!(pos[ref1_start + ref1_count - 1], [t1, t1 + 23, t1 + 41]);

    // Output (portrait 84×48) anchored at IMAGE_POSITION_OFFSET = 65536.
    let out_start = ref1_start + ref1_count;
    let off = IDEOGRAM46_IMAGE_POSITION_OFFSET;
    assert_eq!(pos[out_start], [off, off, off]);
    assert_eq!(pos[out_start + 1], [off, off, off + 1]);
    assert_eq!(pos[out_start + 48], [off, off + 1, off]);
    assert_eq!(pos[out_start + out_count - 1], [off, off + 83, off + 47]);
}
