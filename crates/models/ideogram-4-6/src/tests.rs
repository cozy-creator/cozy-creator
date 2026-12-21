use std::collections::BTreeMap;
use std::sync::Arc;
use std::thread;

use cozy_plugin_spec::{ImageFormat, ModelOutput};
use serde_json::json;
use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
use strassen::author::{
    AuthorError, MemoryWeightResolver, WeightSlot, decode_f32_slice, encode_f32_slice,
};
use strassen::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, HardwareBudget, LiveBackendConfig, NodeId,
    OomStepDownRunner, ResidencyMode, WeightEncoding,
    compile_plan_ladder, verify_schedule,
};
use strassen::weights::WeightLoader;
use strassen::{DType, DitArchitecture, QuantLane, SmArch, StepYieldGate, YieldWaitOutcome};
use strassen_components::vae::autoencoder_kl::flux2_unpatchify_bn_f32;
use strassen_components::vae::{
    SHARED_FLUX2_VAE_RESOURCE_KEY, SharedFlux2VaeHandle, VaeConfig, VaeDecoder, VaeEncoder,
};
use strassen_media::image::RgbImage;
use strassen_model::{
    ErasedModelPlugin, LocalRunHarness, ModelError, ModelPlugin, ModelSession,
    compare_against_oracle,
};
use tensorfs::format::{Body, ClassRef, Component, Dtype, Location, Tensor as TfsTensor};

use crate::{
    IDEOGRAM46_DEFAULT_ALPHA, IDEOGRAM46_DEFAULT_MU, IDEOGRAM46_DEFAULT_STD,
    IDEOGRAM46_DEFAULT_STEPS, IDEOGRAM46_EXPECTED_TRANSFORMER_FUSED_TENSORS,
    IDEOGRAM46_EXPECTED_TRANSFORMER_TENSORS, IDEOGRAM46_IMAGE_POSITION_OFFSET,
    IDEOGRAM46_LATENT_SCALE, IDEOGRAM46_LATENT_SHIFT, IDEOGRAM46_MROPE_SECTION,
    IDEOGRAM46_ROPE_THETA, Ideogram46Config, Ideogram46DenoiseConditioning,
    Ideogram46Flux2VaeBnStats, Ideogram46GenerateParams, Ideogram46Model, Ideogram46Pipeline,
    Ideogram46Plugin, Ideogram46ReferenceLatent, Ideogram46Session, Ideogram46Variant,
    LogitNormalSchedule, SnapbackParams, compute_ideogram46_indicators_from_f32,
    derive_manifest_from_author_forward, diff_snapback,
    flux2_tokens_to_ideogram46_ref_f32, ideogram46_compute_mrope_cos_sin,
    ideogram46_encode_mrope_cos_sin_f32, ideogram46_format_prompt, ideogram46_patchify_ref_norm_f32,
    ideogram46_sequence_position_ids, ideogram46_sinusoidal_embedding_bytes,
    ideogram46_sinusoidal_embedding_f32, ideogram46_tensor_lane, ideogram46_tokens_to_flux2_bf16,
    ideogram46_unpatchify_denorm_f32, looks_like_ideogram46_component, ndtri_f64,
    populate_synthetic_ideogram46_weights, record_ideogram46_conditioning_graph,
    record_ideogram46_final_layer_graph, record_ideogram46_full_graph,
    record_ideogram46_step_graph, resize_rgb8_bicubic, snap_reference_size,
    snapped_reference_tokens, v4_6_turbo_12_timesteps, verify_manifest_bijection,
    verify_manifest_bijection_fused,
};

const IDEOGRAM46_FAMILY_JSON: &str =
    include_str!("../../../tensorfs-tools/families/ideogram-4-6.json");
const MIB: u64 = 1024 * 1024;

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
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
        out.push(u * scale);
    }
    out
}

fn build_backend_from_bf16_map(
    cfg: &Ideogram46Config,
    map: &BTreeMap<String, Vec<u8>>,
) -> (MemoryWeightResolver, CudaExecBackend) {
    let (expected, _) = derive_manifest_from_author_forward(cfg).unwrap();
    let mut resolver = MemoryWeightResolver::new();
    let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm90));
    for exp in expected {
        let shape: Vec<usize> = exp.shape.iter().map(|&d| d as usize).collect();
        resolver
            .insert_shaped(WeightSlot::DEFAULT, &exp.key, shape, WeightEncoding::Bf16)
            .unwrap();
        backend.insert_weight_bytes(WeightSlot::DEFAULT, &exp.key, map[&exp.key].clone());
    }
    (resolver, backend)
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
    let mut tokens = vec![0.0_f32; tokens_len];
    for r in 0..grid_h {
        for col in 0..grid_w {
            let tok = r * grid_w + col;
            for ph in 0..2 {
                for pw in 0..2 {
                    for c in 0..32 {
                        let slot = (ph * 2 + pw) * 32 + c;
                        let target_raw = (tok * 1000 + ph * 100 + pw * 10 + c) as f32 * 0.01;
                        tokens[tok * 128 + slot] = (target_raw - IDEOGRAM46_LATENT_SHIFT[slot])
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
    assert_eq!(positions.len(), 19);
    assert_eq!(positions[0], [0, 0, 0]);
    assert_eq!(positions[4], [4, 4, 4]);
    assert_eq!(positions[5], [5, 5, 5]);
    assert_eq!(positions[10], [5, 6, 7]);
    assert_eq!(positions[11], [9, 9, 9]);
    assert_eq!(positions[14], [9, 10, 10]);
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
            assert_eq!(cos[base_01 + i], cos[base_00 + i]);
        } else if is_w {
            assert!(
                (cos[base_01 + i] - cos[base_00 + i]).abs() > 1e-6
                    || (sin[base_01 + i] - sin[base_00 + i]).abs() > 1e-6,
                "W slot {i} should rotate when col changes"
            );
            assert_eq!(cos[base_10 + i], cos[base_00 + i]);
        } else {
            assert_eq!(cos[base_10 + i], cos[base_00 + i]);
            assert_eq!(cos[base_01 + i], cos[base_00 + i]);
        }
        let norm2 = cos[base_10 + i] * cos[base_10 + i] + sin[base_10 + i] * sin[base_10 + i];
        assert!((norm2 - 1.0).abs() < 1e-5, "cos^2+sin^2={norm2} at slot {i}");
    }

    let inv1 = 1.0_f64 / IDEOGRAM46_ROPE_THETA.powf(2.0 / 256.0);
    let expected_cos1 = ((IDEOGRAM46_IMAGE_POSITION_OFFSET + 1) as f64 * inv1).cos() as f32;
    assert!((cos[base_10 + 1] - expected_cos1).abs() < 1e-6);
}

#[test]
fn v4_6_turbo_12_schedule_matches_logit_normal_reference() {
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
    assert!((ts[0] - 0.00012339458).abs() < 1e-6, "t[0]={}", ts[0]);
    assert!((ts[12] - 0.9994472).abs() < 1e-5, "t[12]={}", ts[12]);
    for w in ts.windows(2) {
        assert!(w[1] > w[0], "schedule must strictly increase: {:?}", ts);
    }

    let s512 = LogitNormalSchedule::v4_6_turbo_12(512, 512);
    let s1024 = LogitNormalSchedule::v4_6_turbo_12(1024, 1024);
    assert!((s512.mean - 1.25).abs() < 1e-12);
    assert!((s1024.mean - (1.25 + 0.25 * (4.0_f64).ln())).abs() < 1e-12);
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
    assert!((emb[0] - (2500.0_f64).sin() as f32).abs() < 1e-5);
    assert!((emb[4] - (2500.0_f64).cos() as f32).abs() < 1e-5);
    assert!((emb[3] - (0.25_f64).sin() as f32).abs() < 1e-6);
    assert!((emb[7] - (0.25_f64).cos() as f32).abs() < 1e-6);
}

#[test]
fn split_and_fused_dit_parity_tanh_gates_and_double_silu_final_layer() {
    let cfg_split = tiny_config(false);
    let cfg_fused = tiny_config(true);

    let (expected_split, _) = derive_manifest_from_author_forward(&cfg_split).unwrap();
    let mut split_map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for (idx, t) in expected_split.iter().enumerate() {
        let numel: usize = t.shape.iter().map(|&d| d as usize).product();
        let vals = if t.key.contains("norm")
            && !t.key.contains("adaln_modulation")
            && t.key.ends_with(".weight")
        {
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

    let (res_split, mut be_split) = build_backend_from_bf16_map(&cfg_split, &split_map);
    let (res_fused, mut be_fused) = build_backend_from_bf16_map(&cfg_fused, &fused_map);

    let (num_text, num_ref, num_img) = (4usize, 2usize, 4usize);
    let ref_grids = [(1usize, 2usize)];
    let positions = ideogram46_sequence_position_ids(num_text, &ref_grids, 2, 2);
    let (cos_bytes, sin_bytes) = ideogram46_encode_mrope_cos_sin_f32(&cfg_split, &positions).unwrap();

    let llm_vals = deterministic_vec(num_text * cfg_split.llm_features_dim, 77, 0.5);
    let ref_vals = deterministic_vec(num_ref * cfg_split.ref_in_channels, 88, 0.5);
    let img_vals = deterministic_vec(num_img * cfg_split.in_channels, 99, 0.5);
    let t_sin_bytes = ideogram46_sinusoidal_embedding_bytes(&[0.35], cfg_split.emb_dim, DType::F32).unwrap();
    let ones_bytes = encode_f32_slice(&vec![1.0_f32; cfg_split.emb_dim], DType::F32).unwrap();
    let img_ind_f32 = decode_f32_slice(&split_map["embed_image_indicator.weight"], DType::Bf16).unwrap();
    let ref_ind_f32 = decode_f32_slice(&split_map["reference_latent_indicator.weight"], DType::Bf16).unwrap();
    let ind = compute_ideogram46_indicators_from_f32(&img_ind_f32, &ref_ind_f32, cfg_split.emb_dim, DType::F32).unwrap();

    let budget = HardwareBudget {
        usable_vram_bytes: 256 * MIB,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 5.0,
    };

    let run_full = |cfg: &Ideogram46Config,
                    res: &MemoryWeightResolver,
                    be: &mut CudaExecBackend|
     -> Vec<f32> {
        let g = record_ideogram46_full_graph(cfg, 1, num_text, num_ref, num_img, DType::F32, res)
            .unwrap();
        let l = compile_plan_ladder(&g, be.target(), &budget).unwrap();
        verify_schedule(&g, l.primary().unwrap()).unwrap();
        let ordered = vec![
            encode_f32_slice(&img_vals, DType::F32).unwrap(),
            t_sin_bytes.clone(),
            ones_bytes.clone(),
            ind.img_ind.clone(),
            cos_bytes.clone(),
            sin_bytes.clone(),
            encode_f32_slice(&llm_vals, DType::F32).unwrap(),
            ind.text_ind.clone(),
            encode_f32_slice(&ref_vals, DType::F32).unwrap(),
            ind.ref_ind.clone(),
        ];
        let mut ins = BTreeMap::new();
        for (&vid, b) in g.inputs.iter().zip(ordered) {
            ins.insert(vid, b);
        }
        let (out, _) = OomStepDownRunner::run(&g, &l, be, &ins).unwrap();
        assert_eq!(out.allocations_during_run, 0);
        decode_f32_slice(&out.outputs[&g.outputs[0]], DType::F32).unwrap()
    };

    let v_split = run_full(&cfg_split, &res_split, &mut be_split);
    let v_fused = run_full(&cfg_fused, &res_fused, &mut be_fused);
    let max_diff = v_split
        .iter()
        .zip(v_fused.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "Split (529) and Fused (461) DiT layouts must match identically (max_diff={max_diff})"
    );

    // Verify `tanh` gate saturation: +50 vs +500 saturate identically to +1.0!
    let mut map_g50 = split_map.clone();
    let mut map_g500 = split_map.clone();
    let d = cfg_split.emb_dim;
    let (mut b50, mut b500) = (vec![0.0_f32; 4 * d], vec![0.0_f32; 4 * d]);
    for i in 0..d {
        b50[d + i] = 50.0;
        b50[3 * d + i] = 50.0;
        b500[d + i] = 500.0;
        b500[3 * d + i] = 500.0;
    }
    map_g50.insert("layers.0.adaln_modulation.bias".into(), make_bf16_bytes(&b50));
    map_g500.insert("layers.0.adaln_modulation.bias".into(), make_bf16_bytes(&b500));
    let (r50, mut be50) = build_backend_from_bf16_map(&cfg_split, &map_g50);
    let (r500, mut be500) = build_backend_from_bf16_map(&cfg_split, &map_g500);
    let o50 = run_full(&cfg_split, &r50, &mut be50);
    let o500 = run_full(&cfg_split, &r500, &mut be500);
    let gate_diff = o50
        .iter()
        .zip(o500.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        gate_diff < 1e-5,
        "tanh gates must saturate at 1.0 (50 vs 500 diff={gate_diff})"
    );

    // Verify FinalLayer double-SiLU analytically against `c = -2.0`.
    let silu_neg2 = -2.0_f32 / (1.0 + (2.0_f32).exp());
    let h_var: Vec<f32> = (0..d).map(|i| (i as f32) - (d as f32) / 2.0).collect();
    let fl_g = record_ideogram46_final_layer_graph(&cfg_split, 1, 1, DType::F32, &res_split).unwrap();
    let fl_l = compile_plan_ladder(&fl_g, be_split.target(), &budget).unwrap();
    let mut fl_ins = BTreeMap::new();
    fl_ins.insert(fl_g.inputs[0], encode_f32_slice(&h_var, DType::F32).unwrap());
    fl_ins.insert(
        fl_g.inputs[1],
        encode_f32_slice(&vec![-2.0_f32; cfg_split.adaln_dim], DType::F32).unwrap(),
    );
    fl_ins.insert(fl_g.inputs[2], ones_bytes);
    let (fl_out, _) = OomStepDownRunner::run(&fl_g, &fl_l, &mut be_split, &fl_ins).unwrap();
    let fl_c = decode_f32_slice(&fl_out.outputs[&fl_g.outputs[0]], DType::F32).unwrap();

    let to_f32 = |raw: &[u8]| -> Vec<f32> {
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect()
    };
    let w_adaln = to_f32(&split_map["final_layer.adaln_modulation.weight"]);
    let b_adaln = to_f32(&split_map["final_layer.adaln_modulation.bias"]);
    let w_lin = to_f32(&split_map["final_layer.linear.weight"]);
    let b_lin = to_f32(&split_map["final_layer.linear.bias"]);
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
fn author_conditioning_split_matches_full_forward_and_shape_mismatch_refuses_at_record_time() {
    let cfg = tiny_config(false);
    let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let mut resolver =
        populate_synthetic_ideogram46_weights(&cfg, 19, DType::F32, &mut backend).unwrap();

    let (num_text, num_ref, num_img) = (3usize, 2usize, 4usize);
    let positions = ideogram46_sequence_position_ids(num_text, &[(1, 2)], 2, 2);
    let (cos_b, sin_b) = ideogram46_encode_mrope_cos_sin_f32(&cfg, &positions).unwrap();
    let img_b = encode_f32_slice(&deterministic_vec(num_img * cfg.in_channels, 1, 0.3), DType::F32).unwrap();
    let llm_b = encode_f32_slice(&deterministic_vec(num_text * cfg.llm_features_dim, 2, 0.3), DType::F32).unwrap();
    let ref_b = encode_f32_slice(&deterministic_vec(num_ref * cfg.ref_in_channels, 3, 0.3), DType::F32).unwrap();
    let t_sin_b = ideogram46_sinusoidal_embedding_bytes(&[0.5], cfg.emb_dim, DType::F32).unwrap();
    let ones_b = encode_f32_slice(&vec![1.0_f32; cfg.emb_dim], DType::F32).unwrap();
    let ind = compute_ideogram46_indicators_from_f32(
        &deterministic_vec(2 * cfg.emb_dim, 50, 0.1),
        &deterministic_vec(2 * cfg.emb_dim, 51, 0.1),
        cfg.emb_dim,
        DType::F32,
    )
    .unwrap();

    let budget = HardwareBudget {
        usable_vram_bytes: 256 * MIB,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 5.0,
    };

    // Full single-recording forward.
    let full_g = record_ideogram46_full_graph(&cfg, 1, num_text, num_ref, num_img, DType::F32, &resolver).unwrap();
    let full_l = compile_plan_ladder(&full_g, backend.target(), &budget).unwrap();
    let mut full_ins = BTreeMap::new();
    for (&vid, b) in full_g.inputs.iter().zip([
        img_b.clone(),
        t_sin_b.clone(),
        ones_b.clone(),
        ind.img_ind.clone(),
        cos_b.clone(),
        sin_b.clone(),
        llm_b.clone(),
        ind.text_ind.clone(),
        ref_b.clone(),
        ind.ref_ind.clone(),
    ]) {
        full_ins.insert(vid, b);
    }
    let (full_out, _) = OomStepDownRunner::run(&full_g, &full_l, &mut backend, &full_ins).unwrap();

    // Split conditioning + cached step forward MUST match full forward bit-for-bit!
    let cond_g = record_ideogram46_conditioning_graph(&cfg, 1, num_text, num_ref, DType::F32, &resolver).unwrap();
    let cond_l = compile_plan_ladder(&cond_g, backend.target(), &budget).unwrap();
    let mut cond_ins = BTreeMap::new();
    for (&vid, b) in cond_g.inputs.iter().zip([llm_b, ind.text_ind, ref_b, ind.ref_ind]) {
        cond_ins.insert(vid, b);
    }
    let (cond_out, _) = OomStepDownRunner::run(&cond_g, &cond_l, &mut backend, &cond_ins).unwrap();

    let step_g = record_ideogram46_step_graph(&cfg, 1, num_text + num_ref, num_img, DType::F32, &resolver).unwrap();
    let step_l = compile_plan_ladder(&step_g, backend.target(), &budget).unwrap();
    let mut step_ins = BTreeMap::new();
    for (&vid, b) in step_g.inputs.iter().zip([
        img_b,
        cond_out.outputs[&cond_g.outputs[0]].clone(),
        t_sin_b,
        ones_b,
        ind.img_ind,
        cos_b,
        sin_b,
    ]) {
        step_ins.insert(vid, b);
    }
    let (step_out, _) = OomStepDownRunner::run(&step_g, &step_l, &mut backend, &step_ins).unwrap();
    assert_eq!(
        step_out.outputs[&step_g.outputs[0]],
        full_out.outputs[&full_g.outputs[0]],
        "split conditioning + step forward must be bit-identical to full single-recording forward"
    );

    // Corrupt a single projection weight shape -> must refuse during Net::record before launch!
    resolver
        .insert_shaped(
            WeightSlot::DEFAULT,
            "layers.0.attention.to_q.weight",
            vec![cfg.emb_dim, cfg.emb_dim / 2],
            WeightEncoding::F32,
        )
        .unwrap();
    let err = record_ideogram46_step_graph(&cfg, 1, num_text + num_ref, num_img, DType::F32, &resolver)
        .expect_err("corrupted projection shape must refuse at record time");
    assert!(matches!(
        err,
        AuthorError::WeightShapeMismatch { ref key, .. } if key == "layers.0.attention.to_q.weight"
    ));
}

#[test]
fn author_residency_ladder_warm_cache_oom_stepdown_and_unplanned_alloc_guard() {
    let mut cfg = tiny_config(false);
    cfg.num_layers = 4;
    let (num_text, num_img) = (2usize, 4usize);
    let positions = ideogram46_sequence_position_ids(num_text, &[], 2, 2);
    let (cos_b, sin_b) = ideogram46_encode_mrope_cos_sin_f32(&cfg, &positions).unwrap();
    let img_b = encode_f32_slice(&vec![0.15_f32; num_img * cfg.in_channels], DType::Bf16).unwrap();
    let cond_b = encode_f32_slice(&vec![0.05_f32; num_text * cfg.emb_dim], DType::Bf16).unwrap();
    let t_sin_b = ideogram46_sinusoidal_embedding_bytes(&[0.6], cfg.emb_dim, DType::Bf16).unwrap();
    let ones_b = encode_f32_slice(&vec![1.0_f32; cfg.emb_dim], DType::Bf16).unwrap();
    let img_ind_b = encode_f32_slice(&vec![0.02_f32; cfg.emb_dim], DType::Bf16).unwrap();

    let mut be_full = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let resolver = populate_synthetic_ideogram46_weights(&cfg, 41, DType::Bf16, &mut be_full).unwrap();
    let graph = record_ideogram46_step_graph(&cfg, 1, num_text, num_img, DType::Bf16, &resolver).unwrap();
    assert_eq!(graph.blocks.len(), cfg.num_layers);

    let mut ins = BTreeMap::new();
    for (&vid, b) in graph
        .inputs
        .iter()
        .zip([img_b, cond_b, t_sin_b, ones_b, img_ind_b, cos_b, sin_b])
    {
        ins.insert(vid, b);
    }

    let open_budget = HardwareBudget {
        usable_vram_bytes: 256 * MIB,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 4,
        block_compute_ms_hint: 5.0,
    };
    let ladder = compile_plan_ladder(&graph, be_full.target(), &open_budget).unwrap();
    let (out_full, rec_full) = OomStepDownRunner::run(&graph, &ladder, &mut be_full, &ins).unwrap();
    assert_eq!(rec_full.winning_mode, ResidencyMode::FullResident);
    assert_eq!(out_full.allocations_during_run, 0);
    let pinned_cold = be_full.stats().pinned_bytes_uploaded_total;
    assert!(pinned_cold > 0);

    // Warm 2nd call moves 0 B for pinned weights!
    let (out_warm, _) = OomStepDownRunner::run(&graph, &ladder, &mut be_full, &ins).unwrap();
    assert_eq!(out_warm.outputs, out_full.outputs);
    assert_eq!(out_warm.allocations_during_run, 0);
    assert_eq!(be_full.stats().pinned_bytes_uploaded_last_run, 0);
    assert_eq!(be_full.stats().pinned_bytes_uploaded_total, pinned_cold);
    assert!(be_full.stats().warm_prepare_hits >= 1);

    // Tight injected OOM cap forces step-down from FullResident with bit-identical output!
    assert!(ladder.plans.len() >= 2, "4-layer graph must produce multi-tier ladder");
    let oom_cap = ladder.plans[0].peak_total_vram_bytes - 1;
    let mut be_oom = CudaExecBackend::with_config(
        Engine::cpu(SmArch::Sm120),
        LiveBackendConfig {
            enable_cuda_graphs: false,
            oom_limit_bytes: Some(oom_cap),
        },
    );
    let _ = populate_synthetic_ideogram46_weights(&cfg, 41, DType::Bf16, &mut be_oom).unwrap();
    let (out_oom, rec_oom) = OomStepDownRunner::run(&graph, &ladder, &mut be_oom, &ins).unwrap();
    assert!(rec_oom.step_downs >= 1, "expected OOM step-down, got {rec_oom:?}");
    assert_ne!(rec_oom.winning_mode, ResidencyMode::FullResident);
    assert!(be_oom.stats().drain_count >= 1);
    assert_eq!(out_oom.allocations_during_run, 0);
    assert_eq!(out_oom.outputs, out_full.outputs);

    // Unplanned allocation after Ready must fail loudly!
    let mut be_bad = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let _ = populate_synthetic_ideogram46_weights(&cfg, 41, DType::Bf16, &mut be_bad).unwrap();
    be_bad.inject_unplanned_alloc_at_node = Some(NodeId(0));
    let err = OomStepDownRunner::run(&graph, &ladder, &mut be_bad, &ins)
        .expect_err("unplanned allocation after Ready must fail loudly");
    assert!(matches!(err, ExecError::UnplannedAllocation { count: 1 }));
}

#[test]
fn pipeline_end_to_end_t2i_and_multi_ref_i2i_with_plan_cache() {
    let cfg = tiny_config(false);
    let engine = Engine::cpu(SmArch::Sm90);
    let mut pipe = Ideogram46Pipeline::synthetic(engine, cfg.clone(), 42, DType::F32, false).unwrap();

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

    // 1. First T2I invoke -> compiles Conditioning + Step plans (2 misses), reuses Step on steps 2..3 (2 hits).
    let mut steps_seen = 0usize;
    let out1 = pipe
        .denoise(&params, &cond_t2i, init_noise.clone(), |_, _| steps_seen += 1, || false)
        .unwrap();
    assert_eq!(steps_seen, 3);
    assert_eq!(out1.steps_executed, 3);
    assert!(!out1.cancelled);
    assert_eq!(out1.latents_f32.len(), 4 * cfg.in_channels);
    assert!(out1.latents_f32.iter().all(|v| v.is_finite()));
    let misses_after_first = pipe.plan_cache_misses();
    assert_eq!(misses_after_first, 2);

    // 2. Second T2I invoke with same geometry & conditioning -> 0 new misses, bit-identical output!
    let out2 = pipe
        .denoise(&params, &cond_t2i, init_noise.clone(), |_, _| {}, || false)
        .unwrap();
    assert_eq!(pipe.plan_cache_misses(), misses_after_first);
    assert!(pipe.plan_cache_hits() >= 5);
    assert_eq!(out1.latents_f32, out2.latents_f32);

    // 3. Multi-ref I2I invoke (2 reference grids) -> new geometry compiles new plans, finite denoised output.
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
    assert!(pipe.plan_cache_misses() > misses_after_first);
    assert!(out_i2i.latents_f32.iter().all(|v| v.is_finite()));
    let ref_impact = out1
        .latents_f32
        .iter()
        .zip(out_i2i.latents_f32.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        ref_impact > 1e-4,
        "reference latents must influence denoising (diff={ref_impact})"
    );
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

    let slightly_drifted = RgbImage {
        width: w,
        height: h,
        data: ref_data.iter().map(|&v| v.saturating_add(5)).collect(),
    };
    let snapped_same =
        diff_snapback(&slightly_drifted, &reference, None, None, SnapbackParams::default())
            .unwrap();
    assert_eq!(snapped_same.data, reference.data);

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

    for &(x, y) in &[(0, 0), (10, 10), (250, 250), (0, 255), (255, 0)] {
        let p = (y * w + x) * 3;
        assert_eq!(&snapped.data[p..p + 3], &reference.data[p..p + 3]);
    }
    let cp = (128 * w + 128) * 3;
    assert!(snapped.data[cp] > 200 && snapped.data[cp + 1] < 60);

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
    assert_eq!(model.family(), "ideogram-4-6");
    assert!(!model.block_groups().is_empty());
}

#[test]
fn non_square_portrait_and_landscape_patchify_mrope_and_resize_preserve_aspect() {
    assert_eq!(snap_reference_size(768, 1344), (768, 1344));
    assert_eq!(snap_reference_size(1344, 768), (1344, 768));
    assert_eq!(snapped_reference_tokens(768, 1344), 24 * 42);
    assert_eq!(snapped_reference_tokens(1344, 768), 42 * 24);
    assert_eq!(snap_reference_size(739, 1313), (736, 1312));
    assert_eq!(snap_reference_size(1313, 739), (1312, 736));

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
    assert!(((bw / bh) - 1.0).abs() < 0.10);

    let bn = Ideogram46Flux2VaeBnStats {
        bn_mean: Some((0..128).map(|i| (i as f32 - 64.0) * 0.01).collect()),
        bn_var: Some((0..128).map(|i| 1.5 + (i as f32) * 0.02).collect()),
        bn_eps: 1e-4,
    };
    for (grid_h, grid_w, want_ref_gh, want_ref_gw) in [(4usize, 2usize, 2usize, 1usize), (2, 4, 1, 2)] {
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
        assert!(max_rel_err < 0.01);
    }

    let num_text = 7usize;
    let ref0_grid = (42usize, 24usize);
    let ref1_grid = (24usize, 42usize);
    let out_grid = (84usize, 48usize);
    let pos = ideogram46_sequence_position_ids(num_text, &[ref0_grid, ref1_grid], out_grid.0, out_grid.1);
    let ref0_count = ref0_grid.0 * ref0_grid.1;
    let ref1_count = ref1_grid.0 * ref1_grid.1;
    let out_count = out_grid.0 * out_grid.1;
    assert_eq!(pos.len(), num_text + ref0_count + ref1_count + out_count);

    let t0 = num_text as i64;
    assert_eq!(pos[num_text], [t0, t0, t0]);
    assert_eq!(pos[num_text + 1], [t0, t0, t0 + 1]);
    assert_eq!(pos[num_text + 24], [t0, t0 + 1, t0]);
    assert_eq!(pos[num_text + ref0_count - 1], [t0, t0 + 41, t0 + 23]);

    let ref1_start = num_text + ref0_count;
    let t1 = t0 + 43;
    assert_eq!(pos[ref1_start], [t1, t1, t1]);
    assert_eq!(pos[ref1_start + 1], [t1, t1, t1 + 1]);
    assert_eq!(pos[ref1_start + 42], [t1, t1 + 1, t1]);
    assert_eq!(pos[ref1_start + ref1_count - 1], [t1, t1 + 23, t1 + 41]);

    let out_start = ref1_start + ref1_count;
    let off = IDEOGRAM46_IMAGE_POSITION_OFFSET;
    assert_eq!(pos[out_start], [off, off, off]);
    assert_eq!(pos[out_start + 1], [off, off, off + 1]);
    assert_eq!(pos[out_start + 48], [off, off + 1, off]);
    assert_eq!(pos[out_start + out_count - 1], [off, off + 83, off + 47]);
}

struct TinyMockIdeogramTextEncoder {
    hidden_dim: usize,
}

impl strassen_model::TextEncoderService for TinyMockIdeogramTextEncoder {
    fn encode(
        &self,
        req: &strassen_model::TextEncodeRequest,
    ) -> strassen_model::Result<strassen_model::TextEncodeOutput> {
        let seq = 2usize;
        let vals: Vec<f32> = (0..seq * self.hidden_dim)
            .map(|i| (((i + req.prompt.len()) as f32) * 0.03).sin() * 0.25)
            .collect();
        Ok(strassen_model::TextEncodeOutput {
            hidden_states: vals,
            hidden_states_bf16: None,
            shape: vec![seq, self.hidden_dim],
            attention_mask: None,
            image_pad_mask: None,
            pooled: None,
            token_count: seq,
        })
    }
}

fn build_tiny_flux2_vae_32() -> crate::Flux2Vae {
    let mut cfg = VaeConfig::flux2();
    cfg.latent_channels = 32;
    cfg.block_out_channels = vec![2, 2, 2, 2];
    cfg.decoder_block_out_channels = None;
    cfg.layers_per_block = 1;
    cfg.norm_num_groups = 1;
    cfg.patch_size = 2;
    cfg.has_batch_norm = false;
    let loader = WeightLoader::synthetic(QuantLane::Bf16, 99);
    let enc = VaeEncoder::load(cfg.clone(), &loader).expect("tiny encoder");
    let dec = VaeDecoder::load(cfg.clone(), &loader).expect("tiny decoder");
    crate::Flux2Vae::new(cfg, Some(enc), Some(dec), None, None).expect("tiny Flux2Vae")
}

#[test]
fn ideogram46_plugin_e2e_author_dit_vae_lora_yield_gate_and_cancellation() {
    let cfg = tiny_config(false);
    let engine = Engine::cpu(SmArch::Sm120);
    let vae = Arc::new(build_tiny_flux2_vae_32());
    let session =
        Ideogram46Session::synthetic(Arc::clone(&engine), cfg.clone(), 42, DType::Bf16, false)
            .unwrap();
    let plugin = Ideogram46Plugin::new().with_graphs(false);
    assert_eq!(plugin.spec().id, "_/ideogram-4-6");

    let gate = StepYieldGate::new_arc();
    let handle = gate.request_yield();
    let waiter = thread::spawn(move || {
        let outcome = handle.wait_until_yielded();
        handle.release_yield();
        outcome
    });

    let mut harness = LocalRunHarness::new()
        .with_engine(Arc::clone(&engine))
        .with_text_encoder(TinyMockIdeogramTextEncoder {
            hidden_dim: cfg.llm_features_dim,
        })
        .with_yield_gate(Arc::clone(&gate))
        .with_session(Box::new(session))
        .with_taps_enabled();
    harness.weights.insert_resource(
        SHARED_FLUX2_VAE_RESOURCE_KEY,
        Arc::new(SharedFlux2VaeHandle {
            vae: Arc::clone(&vae),
            engine: Arc::clone(&engine),
        }),
    );

    let payload = json!({
        "prompt": "clean typographic poster COZY",
        "aspect_ratio": "1:1",
        "megapixels": 0.0625,
        "steps": 2,
        "seed": 7
    });

    // 1. Cold run + StepYieldGate + oracle taps.
    let (output, report) = {
        let mut ctx = harness.ctx().unwrap();
        let out = plugin.run_wire(&mut ctx, "generate", payload.clone()).unwrap();
        let rep = ctx.oracle_report(plugin.spec().id, "bf16", 7);
        (out, rep)
    };
    assert_eq!(
        harness.sink.stages,
        vec!["loading text encoder", "encoding prompt", "denoising", "decoding"]
    );
    let outcome = waiter.join().unwrap();
    assert!(matches!(outcome, YieldWaitOutcome::Yielded { step_idx: 0, .. }));
    match output {
        ModelOutput::Image(img) => {
            assert_eq!((img.width, img.height), (256, 256));
            assert_eq!(img.seed, Some(7));
            assert_eq!(img.format, ImageFormat::Webp);
            assert!(img.byte_len > 0);
        }
        other => panic!("expected ModelOutput::Image, got {other:?}"),
    }
    let tap_names: Vec<&str> = report.taps.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(tap_names, vec!["text.hidden", "v.step0", "latent.final", "image"]);

    // 2. Warm second run hits cached plans with 0 B pinned movement & reproduces bit-identical taps!
    let (report_warm, warm_plans, warm_pinned_last) = {
        let mut ctx = harness.ctx().unwrap();
        let _ = plugin.run_wire(&mut ctx, "generate", payload.clone()).unwrap();
        let rep = ctx.oracle_report(plugin.spec().id, "bf16", 7);
        let sess = ctx.session_as_mut::<Ideogram46Session>().unwrap();
        (
            rep,
            sess.pipeline.cached_plan_count(),
            sess.pipeline.backend().stats().pinned_bytes_uploaded_last_run,
        )
    };
    assert!(warm_plans >= 2);
    assert_eq!(warm_pinned_last, 0);
    assert!(compare_against_oracle(&report, &report_warm, 0.9999, 60.0).unwrap().passed);

    // 3. Hot-swap LoRA via `set_loras` alters output cleanly!
    let lora_delta = LoraLayerDelta::new(
        "final_layer.linear",
        cfg.emb_dim,
        cfg.in_channels,
        2,
        4.0,
        vec![0.5_f32; 2 * cfg.emb_dim],
        vec![0.5_f32; cfg.in_channels * 2],
        None,
        LoraFormat::DiffusersLora,
    )
    .unwrap();
    let lora_set = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
        "ideogram-test-lora",
        LoraFormat::DiffusersLora,
        1.0,
        vec![lora_delta],
    )));
    let report_lora = {
        let mut ctx = harness.ctx().unwrap();
        ctx.session_as_mut::<Ideogram46Session>()
            .unwrap()
            .set_loras(lora_set)
            .unwrap();
        let _ = plugin.run_wire(&mut ctx, "generate", payload.clone()).unwrap();
        ctx.oracle_report(plugin.spec().id, "bf16", 7)
    };
    assert_ne!(
        report.output_digest, report_lora.output_digest,
        "LoRA hot-swap must change Ideogram 4.6 output"
    );

    // 4. Pre-cancelled invocation fails cleanly with ModelError::Cancelled!
    harness.cancel.store(true, std::sync::atomic::Ordering::Release);
    let cancel_err = {
        let mut ctx = harness.ctx().unwrap();
        plugin.run_wire(&mut ctx, "generate", payload).unwrap_err()
    };
    assert!(matches!(cancel_err, ModelError::Cancelled));
}
