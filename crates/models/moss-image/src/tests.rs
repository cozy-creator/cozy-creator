use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use cozy_plugin_spec::{MediaKind, ModelOutput, ResolvedStagedMedia, StagedInputs};
use serde_json::json;
use strassen::adapter::{
    AttentionBackend, InferenceProfile, LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet,
    QuantPolicy,
};
use strassen::author::{
    AuthorError, MemoryWeightResolver, Net, compile_plan_for, decode_f32_slice, encode_f32_slice,
};
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, HardwareBudget, LiveBackendConfig, OomStepDownRunner, ResidencyMode,
    TensorDesc, VMM_PAGE_GRANULARITY_BYTES, WeightEncoding,
};
use strassen::noise::Noise;
use strassen::{DType, DitArchitecture, QuantLane, SmArch, StepYieldGate, YieldWaitOutcome};
use strassen_components::vae::autoencoder_kl::{VaeConfig, VaeVariant};
use strassen_model::{
    ErasedModelPlugin, LocalRunHarness, ModelError, ModelPlugin, PrepareMeta, TextEncodeOutput,
    TextEncodeRequest, TextEncodeRgbImage, TextEncoderService, compare_against_oracle,
};
use tensorfs::format::{
    Body, ClassRef, Component, Dtype as TfsDtype, Location, Tensor as TfsTensor,
};

use crate::config::{
    MossImageConfig, MossImageModel, MossSnappedSampler, looks_like_moss_image_component,
    moss_tensor_lane,
};
use crate::model::{
    MossStepSpec, compute_moss_rope_tables_f32, encode_moss_rope_tables_f32, moss_image_positions,
    moss_image_positions_with_offset, moss_joint_positions, moss_joint_positions_with_offset,
    moss_reference_positions, moss_text_positions, moss_text_positions_with_offset,
    moss_timestep_sinusoidal_bytes, moss_vae_config,
    populate_synthetic_moss_weights, prepare_moss_control_rgb, prepare_moss_reference_rgb,
    record_moss_step_graph,
};
use crate::plugin::apply_lora_deltas_bytes;
use crate::{
    LayoutRegion, MOSS_CONTROL_DEFAULT_GUIDANCE, MOSS_CONTROL_DEFAULT_STEPS,
    MOSS_DEFAULT_GUIDANCE, MOSS_DEFAULT_I2I_STRENGTH, MOSS_DEFAULT_STEPS,
    MOSS_DEFAULT_UPSCALE_DENOISE, MOSS_EDIT_DEFAULT_GUIDANCE, MOSS_EDIT_DEFAULT_STEPS,
    MOSS_MAX_REFERENCES, MOSS_UPSCALE_PROMPT, MossImagePlugin, MossImageSession,
    compile_layout_prompt, moss_image_text_encode_request, pixel_box, resolve_moss_edit_dimensions,
};

const MOSS_FAMILY_JSON: &str = include_str!("../../../tensorfs-tools/families/moss.json");

fn tiny_config(uncond_skip_layers: Vec<usize>) -> MossImageConfig {
    MossImageConfig {
        dim: 32,
        num_heads: 2,
        head_dim: 16,
        ffn_dim: 48,
        num_layers: 4,
        text_embedder_layers: 2,
        text_dim: 24,
        freq_dim: 16,
        latent_channels: 8,
        rope_base: 10_000.0,
        eps: 1e-6,
        uncond_skip_layers,
        text_encoder_model: "Qwen3.5-9B".into(),
        text_encoder_norm_key: "language_model.norm.weight".into(),
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn build_component_from_moss_json() -> Component {
    let root: serde_json::Value = serde_json::from_str(MOSS_FAMILY_JSON).expect("parse moss.json");
    let keys = root["components"]["transformer"]["keys"]
        .as_array()
        .expect("transformer keys");
    let tensors = keys
        .iter()
        .map(|entry| {
            let key = entry[0].as_str().expect("key").to_owned();
            let shape: Vec<u64> = entry[1]
                .as_array()
                .expect("shape")
                .iter()
                .map(|d| d.as_u64().expect("dim"))
                .collect();
            TfsTensor {
                key,
                dtype: TfsDtype::BF16,
                shape,
                body: Body::Data(Location::default()),
            }
        })
        .collect();
    Component {
        name: "transformer".into(),
        class: ClassRef {
            name: "MOSSImageTransformer".into(),
            library: "moss".into(),
            version: "0.1.0".into(),
        },
        config: serde_json::Map::new(),
        tensors,
        assets: BTreeMap::new(),
        config_file: None,
    }
}

// ============================================================================
// 1. Exact 463/463 Manifest Bijection & Architecture Metadata Tests
// ============================================================================

#[test]
fn moss_json_463_tensor_manifest_exact_bijection() {
    let model = MossImageModel::production();
    let report = model
        .verify_moss_family_json(MOSS_FAMILY_JSON)
        .expect("exact 463/463 bijection against crates/tensorfs-tools/families/moss.json");
    assert_eq!(report.expected_count, 463);
    assert_eq!(report.actual_count, 463);
    assert_eq!(report.pinned_count, 43);
    assert_eq!(report.streamed_block_count, 42);
    assert_eq!(report.streamed_tensor_count, 420);

    let expected = model.expected_tensors();
    assert_eq!(expected.len(), 463);
    let quantizable_count = expected.iter().filter(|t| t.quantizable).count();
    assert_eq!(quantizable_count, 42 * 6);
    for t in &expected {
        let lane = moss_tensor_lane(QuantLane::Int8ConvRot, &t.key);
        if t.quantizable {
            assert_eq!(lane, QuantLane::Int8ConvRot, "expected quantizable {}", t.key);
        } else {
            assert_eq!(lane, QuantLane::Bf16, "expected BF16-only {}", t.key);
        }
    }

    assert_eq!(model.family(), "moss-image");
    assert_eq!(model.variant_name(), "moss-image-sft");
    assert_eq!(model.component_name(), "transformer");
}

#[test]
fn moss_author_manifest_preserves_463_tensors_and_block_projection_dims() {
    let model = MossImageModel::production();
    let manifest = model.weight_manifest();
    assert_eq!(
        manifest.weights.len(),
        463,
        "MOSS-Image author manifest must preserve exact 463-tensor count"
    );
    assert!(
        manifest.weights.iter().all(|w| !w.key.contains("__concat__")),
        "manifest must never expose synthetic concat keys"
    );
    let shape_of = |key: &str| {
        manifest
            .weights
            .iter()
            .find(|w| w.key == key)
            .unwrap_or_else(|| panic!("missing {key}"))
            .shape
            .to_u64_vec()
    };
    assert_eq!(shape_of("layers.0.proj.q.weight"), vec![3072, 3072]);
    assert_eq!(shape_of("layers.0.proj.k.weight"), vec![3072, 3072]);
    assert_eq!(shape_of("layers.0.proj.v.weight"), vec![3072, 3072]);
    assert_eq!(shape_of("layers.0.proj.ffn_up_gate.weight"), vec![16384, 3072]);
}

#[test]
fn moss_component_inference_and_detection_round_trip() {
    let comp = build_component_from_moss_json();
    assert!(looks_like_moss_image_component(&comp));
    let inferred = MossImageConfig::from_component(&comp).expect("infer production config");
    assert_eq!(inferred, MossImageConfig::production());

    let model = MossImageModel::production();
    let partial: Vec<(&str, &[u64])> = comp
        .tensors
        .iter()
        .skip(1)
        .map(|t| (t.key.as_str(), t.shape.as_slice()))
        .collect();
    assert!(model.verify_manifest_bijection(partial).is_err());

    let mut wrong_shapes: Vec<(String, Vec<u64>)> = comp
        .tensors
        .iter()
        .map(|t| (t.key.clone(), t.shape.clone()))
        .collect();
    wrong_shapes[0].1 = vec![999];
    assert!(
        model
            .verify_manifest_bijection(wrong_shapes.iter().map(|(k, s)| (k.as_str(), s.as_slice())))
            .is_err()
    );
}

#[test]
fn moss_asymmetric_vae_config_matches_moss_json_251_tensors() {
    let vae_cfg = moss_vae_config();
    assert_eq!(vae_cfg.variant, VaeVariant::Flux2);
    assert_eq!(vae_cfg.block_out_channels, vec![128, 256, 512, 512]);
    assert_eq!(
        vae_cfg.decoder_block_out_channels,
        Some(vec![96, 192, 384, 384])
    );
    assert_eq!(
        vae_cfg.effective_decoder_block_out_channels(),
        &[96, 192, 384, 384]
    );

    let root: serde_json::Value = serde_json::from_str(MOSS_FAMILY_JSON).expect("parse moss.json");
    let vae_keys = root["components"]["vae"]["keys"]
        .as_array()
        .expect("vae keys");
    assert_eq!(vae_keys.len(), 251);
    let pairs: Vec<(String, Vec<u64>)> = vae_keys
        .iter()
        .map(|e| {
            (
                e[0].as_str().unwrap().to_owned(),
                e[1].as_array()
                    .unwrap()
                    .iter()
                    .map(|d| d.as_u64().unwrap())
                    .collect(),
            )
        })
        .collect();
    let inferred = VaeConfig::from_manifest(
        Some("AutoencoderKLFlux2"),
        None,
        pairs.iter().map(|(k, s)| (k.as_str(), s.as_slice())),
    )
    .expect("infer MOSS asymmetric VAE from moss.json");
    assert_eq!(inferred.block_out_channels, vec![128, 256, 512, 512]);
    assert_eq!(
        inferred.decoder_block_out_channels,
        Some(vec![96, 192, 384, 384])
    );
    assert!(inferred.has_batch_norm);
}

// ============================================================================
// 2. Split-Half 4D RoPE `(r, f, h, w)` Exact Position & Rotation Parity Test
// ============================================================================

#[test]
fn split_half_4d_rope_matches_upstream_phase_and_rotate_math() {
    let cfg = tiny_config(vec![2]);

    let img_pos = moss_image_positions(2, 3, 4);
    assert_eq!(img_pos.len(), 6);
    assert_eq!(img_pos[0], [0.0, 4.0, -0.5, -1.0]);
    assert_eq!(img_pos[2], [0.0, 4.0, -0.5, 1.0]);
    assert_eq!(img_pos[5], [0.0, 4.0, 0.5, 1.0]);

    let txt_pos = moss_text_positions(4);
    assert_eq!(txt_pos[0], [0.0, 0.0, 0.0, 0.0]);
    assert_eq!(txt_pos[3], [0.0, 3.0, 0.0, 0.0]);

    let joint_pos = moss_joint_positions(2, 3, 4);
    assert_eq!(joint_pos.len(), 10);
    assert_eq!(&joint_pos[..6], img_pos.as_slice());
    assert_eq!(&joint_pos[6..], txt_pos.as_slice());

    let ctrl_img_pos = moss_image_positions_with_offset(2, 3, 4, -4);
    assert_eq!(ctrl_img_pos[0], [0.0, 0.0, -0.5, -1.0]);
    assert_eq!(ctrl_img_pos[5], [0.0, 0.0, 0.5, 1.0]);
    let ctrl_txt_pos = moss_text_positions_with_offset(4, -4);
    assert_eq!(ctrl_txt_pos[0], [0.0, -4.0, 0.0, 0.0]);
    assert_eq!(ctrl_txt_pos[3], [0.0, -1.0, 0.0, 0.0]);
    let ctrl_joint_pos = moss_joint_positions_with_offset(2, 3, 4, -4);
    assert_eq!(&ctrl_joint_pos[..6], ctrl_img_pos.as_slice());
    assert_eq!(&ctrl_joint_pos[6..], ctrl_txt_pos.as_slice());

    let ref_pos = moss_reference_positions(&[(2, 2), (1, 2)]);
    assert_eq!(ref_pos.len(), 6);
    assert_eq!(ref_pos[0], [1.0, 0.0, -0.5, -0.5]);
    assert_eq!(ref_pos[3], [1.0, 0.0, 0.5, 0.5]);
    assert_eq!(ref_pos[4], [2.0, 0.0, 0.0, -0.5]);
    assert_eq!(ref_pos[5], [2.0, 0.0, 0.0, 0.5]);

    let seq = joint_pos.len();
    let heads = cfg.num_heads;
    let hd = cfg.head_dim;
    let half = hd / 2;
    let num_bands = cfg.num_rope_bands();
    assert_eq!(num_bands, 2);

    let (cos_f32, sin_f32) = compute_moss_rope_tables_f32(&cfg, &joint_pos).expect("rope tables");
    let raw_f32: Vec<f32> = (0..seq * heads * hd)
        .map(|i| ((i as f32) * 0.137 - 1.25).sin())
        .collect();

    let graph = Net::record(
        &[
            ("x", TensorDesc::contiguous(vec![1, seq, heads, hd], DType::F32)),
            ("cos", TensorDesc::contiguous(vec![seq, half], DType::F32)),
            ("sin", TensorDesc::contiguous(vec![seq, half], DType::F32)),
        ],
        &MemoryWeightResolver::new(),
        |net, ins| net.rope(ins[0], ins[1], ins[2], false, cfg.rope_base as f32),
    )
    .expect("record split-half RoPE");
    let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm89));
    let budget = HardwareBudget {
        usable_vram_bytes: 64 << 20,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    let ladder = compile_plan_for(&graph, &backend, &budget).unwrap();
    let mut inputs = BTreeMap::new();
    inputs.insert(graph.inputs[0], encode_f32_slice(&raw_f32, DType::F32).unwrap());
    inputs.insert(graph.inputs[1], encode_f32_slice(&cos_f32, DType::F32).unwrap());
    inputs.insert(graph.inputs[2], encode_f32_slice(&sin_f32, DType::F32).unwrap());
    let (out, _) = OomStepDownRunner::run(&graph, &ladder, &mut backend, &inputs).unwrap();
    let got = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::F32).unwrap();

    let bands: Vec<f64> = (0..num_bands)
        .map(|i| 1.0 / cfg.rope_base.powf((i as f64) / (num_bands as f64)))
        .collect();
    let mut expected = vec![0.0_f32; raw_f32.len()];
    for (s, pos) in joint_pos.iter().enumerate() {
        let mut cos_row = Vec::with_capacity(half);
        let mut sin_row = Vec::with_capacity(half);
        for &coord in pos {
            let p = f64::from(coord);
            for &b in &bands {
                let angle = p * b;
                cos_row.push(angle.cos() as f32);
                sin_row.push(angle.sin() as f32);
            }
        }
        for h in 0..heads {
            let base = (s * heads + h) * hd;
            for i in 0..half {
                let a = raw_f32[base + i];
                let b = raw_f32[base + half + i];
                expected[base + i] = a * cos_row[i] - b * sin_row[i];
                expected[base + half + i] = a * sin_row[i] + b * cos_row[i];
            }
        }
    }

    let diff = max_abs_diff(&got, &expected);
    assert!(
        diff < 1e-5,
        "split-half 4D RoPE max abs diff {diff} exceeded 1e-5"
    );
}

// ============================================================================
// 3. SiTU Activation (`up` FIRST, `gate` SECOND) Formula Verification on `Net`
// ============================================================================

#[test]
fn situ_up_first_gate_second_matches_exact_formula_on_author_net() {
    let inner = 4usize;
    let up_vals = [2.0_f32, -3.5, 10.0, 0.5];
    let gate_vals = [-1.5_f32, 4.0, -0.25, 2.5];
    let packed: Vec<f32> = up_vals.iter().chain(gate_vals.iter()).copied().collect();

    let graph = Net::record(
        &[
            ("up_gate", TensorDesc::contiguous(vec![1, 2 * inner], DType::F32)),
            ("ones", TensorDesc::contiguous(vec![1, inner], DType::F32)),
        ],
        &MemoryWeightResolver::new(),
        |net, ins| {
            let up = net.slice(ins[0], 1, 0, inner)?;
            let gate = net.slice(ins[0], 1, inner, inner)?;
            let ones = ins[1];
            let tanh_g4 = net.subtract(net.two_sigmoid(net.scale(gate, 0.5)?)?, ones)?;
            let sig_g = net.sigmoid(gate)?;
            let gate_part = net.scale(net.mul(tanh_g4, sig_g)?, 4.0)?;
            let tanh_u25 = net.subtract(net.two_sigmoid(net.scale(up, 2.0 / 25.0)?)?, ones)?;
            let up_part = net.scale(tanh_u25, 25.0)?;
            net.mul(gate_part, up_part)
        },
    )
    .expect("record SiTU");

    let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm89));
    let budget = HardwareBudget {
        usable_vram_bytes: 64 << 20,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    };
    let ladder = compile_plan_for(&graph, &backend, &budget).unwrap();
    let mut inputs = BTreeMap::new();
    inputs.insert(graph.inputs[0], encode_f32_slice(&packed, DType::F32).unwrap());
    inputs.insert(graph.inputs[1], encode_f32_slice(&vec![1.0_f32; inner], DType::F32).unwrap());
    let (out, _) = OomStepDownRunner::run(&graph, &ladder, &mut backend, &inputs).unwrap();
    let got = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::F32).unwrap();

    let situ_exact = |u: f32, g: f32| -> f32 {
        let sig_g = 1.0 / (1.0 + (-g).exp());
        (4.0 * (g / 4.0).tanh() * sig_g) * (25.0 * (u / 25.0).tanh())
    };
    let expected: Vec<f32> = up_vals
        .iter()
        .zip(gate_vals.iter())
        .map(|(&u, &g)| situ_exact(u, g))
        .collect();
    let swapped: Vec<f32> = up_vals
        .iter()
        .zip(gate_vals.iter())
        .map(|(&u, &g)| situ_exact(g, u))
        .collect();

    assert!(
        max_abs_diff(&got, &expected) < 1e-5,
        "author SiTU did not match up-first/gate-second: got={got:?} expected={expected:?}"
    );
    assert!(
        max_abs_diff(&got, &swapped) > 1.0,
        "test inputs must distinguish up-first from gate-first"
    );
}

// ============================================================================
// 4. `strassen::author` Invariants: Shape Refusal, Warm 0 B, OOM Step-Down,
//    UNCOND_SKIP, RefKv, DoRA Preservation, and Request Setting Refusal
// ============================================================================

#[test]
fn single_projection_shape_mismatch_refuses_at_record_time_before_launch() {
    let cfg = tiny_config(vec![1]);
    let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm89));
    let mut resolver = populate_synthetic_moss_weights(&cfg, 7, DType::Bf16, &mut backend).unwrap();
    // Corrupt one single block projection weight shape `[dim, dim]` -> `[dim, dim / 2]`.
    resolver
        .insert_shaped(
            "model",
            "layers.0.proj.q.weight",
            vec![cfg.dim, cfg.dim / 2],
            WeightEncoding::Bf16,
        )
        .unwrap();

    let err = record_moss_step_graph(&cfg, &MossStepSpec::new(2, 2, 0, false), DType::Bf16, &resolver)
        .expect_err("corrupted projection shape must refuse during Net::record");
    assert!(matches!(
        err,
        AuthorError::WeightShapeMismatch { ref key, .. } if key == "layers.0.proj.q.weight"
    ));
}

#[test]
fn moss_author_warm_cache_oom_stepdown_uncond_skip_and_ref_kv_parity() {
    let cfg = tiny_config(vec![1]);
    let engine = Engine::cpu(SmArch::Sm89);
    let mut sess_full =
        MossImageSession::synthetic(Arc::clone(&engine), cfg.clone(), 19, DType::Bf16, None, false)
            .unwrap();

    let (rows, cols, txt_tokens) = (2usize, 2usize, 3usize);
    let img_tokens = rows * cols;
    let open_budget = HardwareBudget {
        usable_vram_bytes: 128 << 20,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 2,
        block_compute_ms_hint: 1.0,
    };

    let raw_txt: Vec<f32> = (0..txt_tokens * cfg.text_dim)
        .map(|i| ((i as f32) * 0.11).sin() * 0.3)
        .collect();
    let raw_txt_bytes = encode_f32_slice(&raw_txt, DType::Bf16).unwrap();
    let txt_h = sess_full
        .encode_text_cached(&open_budget, txt_tokens, 0, raw_txt_bytes)
        .unwrap();

    let lat_f32: Vec<f32> = (0..img_tokens * cfg.latent_channels)
        .map(|i| ((i as f32) * 0.19).cos() * 0.5)
        .collect();
    let lat_bytes = encode_f32_slice(&lat_f32, DType::Bf16).unwrap();
    let t_sin = moss_timestep_sinusoidal_bytes(500.0, cfg.freq_dim, DType::Bf16).unwrap();
    let pos = moss_joint_positions(rows, cols, txt_tokens);
    let (cos_j, sin_j) = encode_moss_rope_tables_f32(&cfg, &pos).unwrap();
    let spec_cond = MossStepSpec::new(img_tokens, txt_tokens, 0, false);

    // 1. Cold + warm step: warm second step moves 0 B for pinned weights and is bit-identical.
    let v_cold = sess_full
        .run_velocity_pass(
            &open_budget,
            spec_cond,
            lat_bytes.clone(),
            txt_h.clone(),
            t_sin.clone(),
            cos_j.clone(),
            sin_j.clone(),
            None,
        )
        .unwrap();
    let pinned_after_cold = sess_full.backend().stats().pinned_bytes_uploaded_total;
    let v_warm = sess_full
        .run_velocity_pass(
            &open_budget,
            spec_cond,
            lat_bytes.clone(),
            txt_h.clone(),
            t_sin.clone(),
            cos_j.clone(),
            sin_j.clone(),
            None,
        )
        .unwrap();
    assert_eq!(v_warm, v_cold, "warm step must be bit-identical");
    assert_eq!(
        sess_full.backend().stats().pinned_bytes_uploaded_total,
        pinned_after_cold,
        "warm step must move 0 B for pinned weights"
    );
    assert_eq!(sess_full.backend().stats().pinned_bytes_uploaded_last_run, 0);

    // 2. OOM-triggered step-down from FullResident -> PartialResidentPin/StreamTail stays bit-identical!
    let mut sess_oom =
        MossImageSession::synthetic(Arc::clone(&engine), cfg.clone(), 19, DType::Bf16, None, false)
            .unwrap();
    // 4 blocks * 2 MiB + arena(2 MiB) + pinned(2 MiB) = 12 MiB; cap at 10 MiB forces OOM step-down!
    *sess_oom.backend_mut().config_mut() = LiveBackendConfig {
        enable_cuda_graphs: false,
        oom_limit_bytes: Some(5 * VMM_PAGE_GRANULARITY_BYTES),
    };
    let v_oom = sess_oom
        .run_velocity_pass(
            &open_budget,
            spec_cond,
            lat_bytes.clone(),
            txt_h.clone(),
            t_sin.clone(),
            cos_j.clone(),
            sin_j.clone(),
            None,
        )
        .unwrap();
    assert!(sess_oom.last_step_downs() >= 1, "expected OOM step-down");
    assert!(sess_oom.backend().stats().drain_count >= 1);
    assert!(
        sess_oom
            .last_residency_modes()
            .iter()
            .all(|&m| m != ResidencyMode::FullResident)
    );
    assert_eq!(v_oom, v_cold, "OOM step-down must be bit-identical to FullResident");

    // 3. `UNCOND_SKIP = [1]` skips layer 1 on `is_uncond = true`, producing a distinct velocity.
    let v_uncond = sess_full
        .run_velocity_pass(
            &open_budget,
            MossStepSpec::new(img_tokens, txt_tokens, 0, true),
            lat_bytes.clone(),
            txt_h.clone(),
            t_sin.clone(),
            cos_j.clone(),
            sin_j.clone(),
            None,
        )
        .unwrap();
    assert!(
        max_abs_diff(&v_cold, &v_uncond) > 1e-4,
        "UNCOND_SKIP layer must change uncond velocity vs cond velocity"
    );

    // 4. `MossRefKv` precomputation at t=0 + static prefix attention alters velocity cleanly.
    let ref_grids = [(1usize, 2usize)];
    let ref_f32: Vec<f32> = (0..2 * cfg.latent_channels)
        .map(|i| ((i as f32) * 0.27).sin() * 0.6)
        .collect();
    let ref_bytes = encode_f32_slice(&ref_f32, DType::Bf16).unwrap();
    let ref_kv = sess_full
        .precompute_ref_kv(&open_budget, &ref_grids, ref_bytes)
        .unwrap();
    assert_eq!(ref_kv.num_layers(), cfg.num_layers);
    assert_eq!(ref_kv.ref_tokens, 2);
    let v_with_ref = sess_full
        .run_velocity_pass(
            &open_budget,
            MossStepSpec::new(img_tokens, txt_tokens, 2, false),
            lat_bytes,
            txt_h,
            t_sin,
            cos_j,
            sin_j,
            Some(&ref_kv),
        )
        .unwrap();
    assert!(v_with_ref.iter().all(|v| v.is_finite()));
    assert!(
        max_abs_diff(&v_cold, &v_with_ref) > 1e-4,
        "precomputed MossRefKv must influence denoising attention"
    );
}

#[test]
fn dora_row_magnitudes_are_preserved_in_weight_byte_source() {
    let base_f32 = [1.0_f32, 0.0, 0.0, 1.0];
    let base_bytes = encode_f32_slice(&base_f32, DType::F32).unwrap();
    let down = [0.5_f32, 0.25];
    let up = [0.4_f32, -0.2];
    let mag = [3.0_f32, 0.5];

    let lora_set = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
        "a",
        LoraFormat::DiffusersLora,
        1.0,
        vec![
            LoraLayerDelta::new(
                "layers.0.proj.q",
                2,
                2,
                1,
                1.0,
                down.to_vec(),
                up.to_vec(),
                None,
                LoraFormat::DiffusersLora,
            )
            .unwrap(),
        ],
    ));
    let dora_set = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
        "a",
        LoraFormat::Dora,
        1.0,
        vec![
            LoraLayerDelta::new(
                "layers.0.proj.q",
                2,
                2,
                1,
                1.0,
                down.to_vec(),
                up.to_vec(),
                Some(mag.to_vec()),
                LoraFormat::Dora,
            )
            .unwrap(),
        ],
    ));
    let lora_deltas = lora_set.deltas_for("layers.0.proj.q");
    let dora_deltas = dora_set.deltas_for("layers.0.proj.q");

    let w_lora = decode_f32_slice(
        &apply_lora_deltas_bytes(&base_bytes, DType::F32, &lora_deltas).unwrap(),
        DType::F32,
    )
    .unwrap();
    let w_dora = decode_f32_slice(
        &apply_lora_deltas_bytes(&base_bytes, DType::F32, &dora_deltas).unwrap(),
        DType::F32,
    )
    .unwrap();

    // Row 0 of DoRA must have exact L2 norm == 3.0; row 1 exact L2 norm == 0.5!
    let r0_norm = (w_dora[0] * w_dora[0] + w_dora[1] * w_dora[1]).sqrt();
    let r1_norm = (w_dora[2] * w_dora[2] + w_dora[3] * w_dora[3]).sqrt();
    assert!((r0_norm - 3.0).abs() < 1e-5, "row0 norm={r0_norm}");
    assert!((r1_norm - 0.5).abs() < 1e-5, "row1 norm={r1_norm}");
    assert!(
        max_abs_diff(&w_lora, &w_dora) > 0.5,
        "DoRA magnitude must not be dropped"
    );
}

#[test]
fn unsupported_request_settings_are_refused_loudly() {
    let plugin = MossImagePlugin::new();

    // 1. Explicit unsupported AttentionBackend (`Int8Mma`) refused loudly.
    let mut h_attn = LocalRunHarness::new()
        .with_text_encoder(SyntheticMossTextEncoder {
            hidden_dim: 24,
            batch_calls: Arc::new(AtomicUsize::new(0)),
        })
        .with_session(Box::new(synthetic_moss_session()));
    h_attn.attention_backend = Some(AttentionBackend::Int8Mma);
    let err = {
        let mut ctx = h_attn.ctx().unwrap();
        plugin.run_wire(&mut ctx, "generate", json!({"prompt": "hi", "width": 64, "height": 64, "steps": 1}))
    }
    .unwrap_err();
    assert!(err.to_string().contains("attention backend"), "got {err}");

    // 2. Explicit unsupported InferenceProfile (`Fast`) refused loudly.
    let mut h_prof = LocalRunHarness::new()
        .with_text_encoder(SyntheticMossTextEncoder {
            hidden_dim: 24,
            batch_calls: Arc::new(AtomicUsize::new(0)),
        })
        .with_session(Box::new(synthetic_moss_session()));
    h_prof.profile = InferenceProfile::Fast;
    let err = {
        let mut ctx = h_prof.ctx().unwrap();
        plugin.run_wire(&mut ctx, "generate", json!({"prompt": "hi", "width": 64, "height": 64, "steps": 1}))
    }
    .unwrap_err();
    assert!(err.to_string().contains("inference profile"), "got {err}");

    // 3. Explicit unsupported QuantPolicy (`ForceInt8`) refused loudly at load_session.
    let mut slots = strassen_model::WeightSlots::new();
    slots.insert_resource(
        strassen_model::QUANT_POLICY_RESOURCE_KEY,
        Arc::new(QuantPolicy::force_int8()),
    );
    let err = ModelPlugin::load_session(&plugin, Engine::cpu(SmArch::Sm89), &slots)
        .err()
        .expect("ForceInt8 must refuse loudly");
    assert!(err.to_string().contains("quant policy"), "got {err}");
}

// ============================================================================
// 5. Endpoint Router, Layout & Mention Rewriting Tests
// ============================================================================

#[test]
fn moss_plugin_entrypoint_routing_defaults_and_companion_loras() {
    let plugin = MossImagePlugin::new();
    let meta = PrepareMeta::default();

    let t2i = plugin
        .prepare("generate", json!({"prompt": "a snow owl"}), &meta)
        .expect("t2i prepare");
    assert_eq!(t2i.features["steps"], json!(MOSS_DEFAULT_STEPS));
    assert_eq!(t2i.features["guidance_scale"], json!(MOSS_DEFAULT_GUIDANCE));
    assert!(t2i.lora_activations.is_empty());
    assert!(t2i.text_pre_encode.is_some());

    let edit = plugin
        .prepare(
            "generate",
            json!({
                "prompt": {
                    "text": "make the sky golden",
                    "references": [{"key": "photo", "type": "image", "file": "in0", "role": "edit"}]
                }
            }),
            &meta,
        )
        .expect("edit prepare");
    assert_eq!(edit.features["steps"], json!(MOSS_EDIT_DEFAULT_STEPS));
    assert_eq!(edit.features["guidance_scale"], json!(MOSS_EDIT_DEFAULT_GUIDANCE));
    assert_eq!(edit.features["edit_preserve"], json!(true));
    assert_eq!(edit.lora_activations.get("edit_lora"), Some(&1.0));

    let ctrl = plugin
        .prepare(
            "generate",
            json!({
                "prompt": {
                    "text": "marble statue",
                    "references": [{"key": "ref", "type": "image", "file": "in0"}]
                },
                "control": [
                    {"kind": "depth", "image": {"file": "in1"}, "strength": 0.85},
                    {"kind": "canny", "image": {"file": "in2"}, "strength": 0.0}
                ]
            }),
            &meta,
        )
        .expect("control prepare");
    assert_eq!(ctrl.features["steps"], json!(MOSS_CONTROL_DEFAULT_STEPS));
    assert_eq!(ctrl.features["guidance_scale"], json!(MOSS_CONTROL_DEFAULT_GUIDANCE));
    assert_eq!(ctrl.features["control_count"], json!(1));
    assert_eq!(ctrl.lora_activations.get("depth"), Some(&0.85));
    assert!(!ctrl.lora_activations.contains_key("edit_lora"));
    assert!(!ctrl.lora_activations.contains_key("canny"));
    assert!(ctrl.text_pre_encode.is_none());

    let mut staged = StagedInputs::new();
    staged.insert(ResolvedStagedMedia::from_path(
        "in0",
        MediaKind::Image,
        PathBuf::from("/tmp/init.png"),
    ));
    let mut i2i = plugin
        .prepare(
            "image_to_image",
            json!({"image": {"file": "in0"}, "prompt": "oil painting"}),
            &meta,
        )
        .expect("i2i prepare");
    ModelPlugin::resolve_staged_prepared(&plugin, &mut i2i, &staged).expect("i2i resolve");
    assert_eq!(i2i.features["steps"], json!(MOSS_DEFAULT_STEPS));
    assert_eq!(i2i.features["guidance_scale"], json!(MOSS_DEFAULT_GUIDANCE));
    let _ = MOSS_DEFAULT_I2I_STRENGTH;

    let mut up = plugin
        .prepare("upscale", json!({"image": {"file": "in0"}}), &meta)
        .expect("upscale prepare");
    ModelPlugin::resolve_staged_prepared(&plugin, &mut up, &staged).expect("upscale resolve");
    assert_eq!(up.features["upscale"], json!(true));
    assert_eq!(up.features["denoise"], json!(MOSS_DEFAULT_UPSCALE_DENOISE));
    assert!(
        up.text_pre_encode
            .as_ref()
            .unwrap()
            .prompt
            .contains(MOSS_UPSCALE_PROMPT)
    );

    assert!(plugin.prepare("image", json!({"prompt": "a lantern"}), &meta).is_ok());
    assert!(plugin.prepare("edit", json!({"prompt": "add rain"}), &meta).is_ok());
    assert!(plugin.prepare("control", json!({"prompt": "neon alley"}), &meta).is_ok());
    assert!(plugin.prepare("text_to_image", json!({"prompt": "mountain dawn"}), &meta).is_ok());

    assert!(
        plugin
            .prepare("generate", json!({"prompt": "hi", "keep_unchanged": false}), &meta)
            .unwrap_err()
            .to_string()
            .contains("retired")
    );
    assert!(
        plugin
            .prepare("generate", json!({"prompt": "hi", "bogus_field": 1}), &meta)
            .is_err()
    );
}

#[test]
fn layout_prompt_compiler_matches_upstream_yxyx_centralized_json() {
    assert_eq!(
        compile_layout_prompt("A minimalist poster", &[], 1024, 1024).expect("plain"),
        "A minimalist poster"
    );
    let bbox = pixel_box([0.1, 0.06, 0.9, 0.2], 1024, 1024).expect("bbox");
    assert_eq!(bbox, [-451, -410, -307, 410]);

    let regions = vec![
        LayoutRegion {
            box_norm: [0.1, 0.06, 0.9, 0.2],
            prompt: "Large dark-blue uppercase title".into(),
            text: Some("EXPLORE".into()),
        },
        LayoutRegion {
            box_norm: [0.2, 0.32, 0.8, 0.9],
            prompt: "A flat blue mountain illustration".into(),
            text: None,
        },
    ];
    let compiled = compile_layout_prompt("  Travel poster  ", &regions, 1024, 1024).expect("layout");
    let parsed: serde_json::Value = serde_json::from_str(&compiled).expect("json");
    assert_eq!(parsed["summary"]["caption"], "Travel poster");
    assert_eq!(parsed["bbox_coord_space"], "abs_centralized");
    assert_eq!(parsed["bbox_format"], "yxyx");
    assert_eq!(parsed["items"][0]["label"], "text");
    assert_eq!(parsed["items"][0]["text"], "EXPLORE");
    assert_eq!(parsed["items"][1]["label"], "object");
    assert!(parsed["items"][1].get("text").is_none());
}

// ============================================================================
// 6. Negative `Error::Config` Tests (Zero Dims / Invalid Shapes / Bad Bounds)
// ============================================================================

#[test]
fn negative_config_validation_rejects_zero_dims_and_invalid_shapes() {
    let assert_config_err = |res: strassen::Result<()>, label: &str| match res {
        Err(strassen::Error::Config(_)) => {}
        other => panic!("{label}: expected Err(Error::Config), got {other:?}"),
    };

    let mut c = tiny_config(vec![1]);
    c.dim = 0;
    assert_config_err(c.validate(), "dim=0");

    let mut c = tiny_config(vec![1]);
    c.num_heads = 0;
    assert_config_err(c.validate(), "num_heads=0");

    let mut c = tiny_config(vec![1]);
    c.head_dim = 0;
    assert_config_err(c.validate(), "head_dim=0");

    let mut c = tiny_config(vec![1]);
    c.dim = 40;
    assert_config_err(c.validate(), "dim != num_heads * head_dim");

    let mut c = tiny_config(vec![1]);
    c.num_heads = 2;
    c.head_dim = 12;
    c.dim = 24;
    assert_config_err(c.validate(), "head_dim not multiple of 8");

    let mut c = tiny_config(vec![1]);
    c.ffn_dim = 0;
    assert_config_err(c.validate(), "ffn_dim=0");

    let mut c = tiny_config(vec![1]);
    c.num_layers = 0;
    c.uncond_skip_layers = vec![];
    assert_config_err(c.validate(), "num_layers=0");

    let mut c = tiny_config(vec![1]);
    c.text_dim = 0;
    assert_config_err(c.validate(), "text_dim=0");

    let mut c = tiny_config(vec![1]);
    c.freq_dim = 15;
    assert_config_err(c.validate(), "odd freq_dim");

    let mut c = tiny_config(vec![1]);
    c.latent_channels = 0;
    assert_config_err(c.validate(), "latent_channels=0");

    let mut c = tiny_config(vec![1]);
    c.rope_base = 0.0;
    assert_config_err(c.validate(), "rope_base=0");

    let mut c = tiny_config(vec![1]);
    c.eps = -1e-6;
    assert_config_err(c.validate(), "eps<0");

    let c = tiny_config(vec![4]);
    assert_config_err(c.validate(), "uncond_skip out of range");

    assert!(matches!(
        pixel_box([0.5, 0.2, 0.4, 0.8], 1024, 1024),
        Err(strassen::Error::Config(_))
    ));
}

#[test]
fn prepare_moss_reference_rgb_scales_to_512_without_upscaling_or_cropping() {
    let cases = [
        (1024u32, 1024u32, 512u32, 512u32),
        (1920, 1080, 512, 288),
        (768, 1024, 384, 512),
        (512, 384, 512, 384),
        (300, 200, 304, 208),
        (10, 5, 16, 16),
        (4096, 64, 512, 16),
    ];
    for (in_w, in_h, exp_w, exp_h) in cases {
        let rgb = vec![123u8; (in_w as usize) * (in_h as usize) * 3];
        let (out, ow, oh) = prepare_moss_reference_rgb(&rgb, in_w, in_h).expect("prepare ref");
        assert_eq!((ow, oh), (exp_w, exp_h), "unexpected dims for {in_w}x{in_h}");
        assert_eq!(out.len(), (exp_w as usize) * (exp_h as usize) * 3);
        assert!(ow % 16 == 0 && oh % 16 == 0);
        assert!(out.iter().all(|&b| b.abs_diff(123) <= 1));
    }

    let exact: Vec<u8> = (0..(64 * 48 * 3)).map(|i| (i % 251) as u8).collect();
    let (out_exact, ow, oh) = prepare_moss_reference_rgb(&exact, 64, 48).expect("exact");
    assert_eq!((ow, oh), (64, 48));
    assert_eq!(out_exact, exact);

    let (w, h) = (1024usize, 512usize);
    let mut striped = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 3;
            if x < 64 {
                striped[off] = 250;
            } else if x >= w - 64 {
                striped[off + 2] = 250;
            } else {
                striped[off + 1] = 200;
            }
        }
    }
    let (resized, rw, rh) =
        prepare_moss_reference_rgb(&striped, w as u32, h as u32).expect("striped");
    assert_eq!((rw, rh), (512, 256));
    let mid_y = (rh as usize) / 2;
    let left_px = &resized[(mid_y * (rw as usize) + 2) * 3..][..3];
    let right_px = &resized[(mid_y * (rw as usize) + (rw as usize - 3)) * 3..][..3];
    assert!(left_px[0] > 200 && left_px[1] < 30 && left_px[2] < 30);
    assert!(right_px[2] > 200 && right_px[0] < 30 && right_px[1] < 30);

    assert!(matches!(prepare_moss_reference_rgb(&[], 0, 64), Err(strassen::Error::Config(_))));
    assert!(matches!(prepare_moss_reference_rgb(&[], 64, 0), Err(strassen::Error::Config(_))));
    assert!(matches!(prepare_moss_reference_rgb(&[0u8; 10], 16, 16), Err(strassen::Error::Config(_))));
}

#[test]
fn prepare_moss_control_rgb_sizes_to_full_canvas_without_512_cap() {
    let src = vec![99u8; 640 * 480 * 3];
    let full = prepare_moss_control_rgb(&src, 640, 480, 1024, 768).expect("full canvas");
    assert_eq!(full.len(), 1024 * 768 * 3);
    assert!(full.iter().all(|&b| b.abs_diff(99) <= 1));

    let exact: Vec<u8> = (0..(32 * 16 * 3)).map(|i| (i % 251) as u8).collect();
    assert_eq!(
        prepare_moss_control_rgb(&exact, 32, 16, 32, 16).expect("identity"),
        exact
    );

    let tiny = vec![42u8; 3 * 5 * 3];
    let resized_tiny = prepare_moss_control_rgb(&tiny, 3, 5, 16, 16).expect("tiny odd");
    assert_eq!(resized_tiny.len(), 16 * 16 * 3);
    assert!(resized_tiny.iter().all(|&b| b.abs_diff(42) <= 1));

    assert!(matches!(prepare_moss_control_rgb(&[], 0, 16, 16, 16), Err(strassen::Error::Config(_))));
    assert!(matches!(
        prepare_moss_control_rgb(&[0u8; 16 * 16 * 3], 16, 16, 0, 16),
        Err(strassen::Error::Config(_))
    ));
    assert!(matches!(prepare_moss_control_rgb(&[0u8; 10], 16, 16, 16, 16), Err(strassen::Error::Config(_))));
}

#[test]
fn moss_edit_defaults_match_contract() {
    assert_eq!(MOSS_MAX_REFERENCES, 10);
    assert_eq!(MOSS_EDIT_DEFAULT_STEPS, 30);
    assert_eq!(MOSS_EDIT_DEFAULT_GUIDANCE, 4.0);
}

#[test]
fn resolve_moss_edit_dimensions_preserves_aspect_on_16px_grid() {
    assert_eq!(resolve_moss_edit_dimensions(1024, 1024, None).unwrap(), (2048, 2048));
    assert_eq!(resolve_moss_edit_dimensions(1920, 1080, None).unwrap(), (2736, 1536));
    assert_eq!(resolve_moss_edit_dimensions(768, 1024, None).unwrap(), (1776, 2368));
    assert_eq!(resolve_moss_edit_dimensions(1024, 1024, Some(1.0)).unwrap(), (1024, 1024));
    assert_eq!(resolve_moss_edit_dimensions(1920, 1080, Some(1.0)).unwrap(), (1360, 768));
    assert_eq!(resolve_moss_edit_dimensions(768, 1024, Some(1.0)).unwrap(), (880, 1184));
    let (w2, h2) = resolve_moss_edit_dimensions(1024, 1024, Some(2.0)).unwrap();
    assert_eq!((w2, h2), (1456, 1456));
    assert!(w2 % 16 == 0 && h2 % 16 == 0);

    assert!(resolve_moss_edit_dimensions(0, 512, None).is_err());
    assert!(resolve_moss_edit_dimensions(512, 0, None).is_err());
    assert!(resolve_moss_edit_dimensions(512, 512, Some(0.0)).is_err());
    assert!(resolve_moss_edit_dimensions(512, 512, Some(-1.0)).is_err());
    assert!(resolve_moss_edit_dimensions(512, 512, Some(f64::NAN)).is_err());
}

// ============================================================================
// 7. MossImagePlugin Text Encode, CFG `encode_batch`, Taps & StepYieldGate Tests
// ============================================================================

#[test]
fn moss_text_encode_request_formats_chat_template_and_control_pictures() {
    let plain = moss_image_text_encode_request("a misty cedar forest", Vec::new(), Some(4096));
    assert_eq!(
        plain.prompt,
        "<|im_start|>user\na misty cedar forest<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    assert!(plain.layer_indices.is_empty());
    assert!(!plain.add_special_tokens);
    assert!(plain.parse_special);
    assert_eq!(plain.max_tokens, 4096);
    assert_eq!(plain.expected_hidden_dim, Some(4096));
    assert!(plain.images.is_empty());

    let img = TextEncodeRgbImage::new(16, 16, vec![128u8; 16 * 16 * 3], None);
    let with_pic = moss_image_text_encode_request(
        "marble <__media__> bust",
        vec![img.clone()],
        Some(4096),
    );
    assert_eq!(
        with_pic.prompt,
        "<|im_start|>user\nPicture 1: <__media__>marble  bust<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    assert_eq!(with_pic.images.len(), 1);
    assert_eq!(with_pic.images[0], img);
}

struct SyntheticMossTextEncoder {
    hidden_dim: usize,
    batch_calls: Arc<AtomicUsize>,
}

impl TextEncoderService for SyntheticMossTextEncoder {
    fn encode(&self, req: &TextEncodeRequest) -> strassen_model::Result<TextEncodeOutput> {
        let seq_len = (req.prompt.split_whitespace().count()).clamp(2, 8);
        let mut noise = Noise::torch_cpu(req.prompt.len() as u64 ^ 0xA5A5);
        let vals = noise.randn_f32(seq_len * self.hidden_dim);
        Ok(TextEncodeOutput {
            hidden_states: vals,
            hidden_states_bf16: None,
            shape: vec![seq_len, self.hidden_dim],
            attention_mask: None,
            image_pad_mask: None,
            pooled: None,
            token_count: seq_len,
        })
    }

    fn encode_batch(
        &self,
        reqs: &[TextEncodeRequest],
    ) -> strassen_model::Result<Vec<TextEncodeOutput>> {
        self.batch_calls.fetch_add(1, Ordering::Relaxed);
        reqs.iter().map(|r| self.encode(r)).collect()
    }
}

fn synthetic_moss_session() -> MossImageSession {
    let cfg = tiny_config(vec![1]);
    let engine = Engine::cpu(SmArch::Sm89);
    MossImageSession::synthetic(engine, cfg, 42, DType::Bf16, None, false)
        .expect("load synthetic MOSS")
}

#[test]
fn moss_plugin_cfg_runs_single_batch_te_emits_taps_preempts_bit_identically_and_cancels() {
    let plugin = MossImagePlugin::new();

    let run_once = |with_yield: bool| {
        let sess = synthetic_moss_session();
        let batch_calls = Arc::new(AtomicUsize::new(0));
        let gate = StepYieldGate::new_arc();
        let waiter = if with_yield {
            let handle = gate.request_yield();
            Some(thread::spawn(move || {
                let outcome = handle.wait_until_yielded();
                handle.release_yield();
                outcome
            }))
        } else {
            None
        };

        let mut harness = LocalRunHarness::new()
            .with_text_encoder(SyntheticMossTextEncoder {
                hidden_dim: 24,
                batch_calls: Arc::clone(&batch_calls),
            })
            .with_session(Box::new(sess))
            .with_yield_gate(Arc::clone(&gate))
            .with_taps_enabled();

        let (output, report, emitted) = {
            let mut ctx = harness.ctx().expect("harness ctx");
            let out = plugin
                .run_wire(
                    &mut ctx,
                    "generate",
                    json!({
                        "prompt": "a quiet alpine cabin in winter",
                        "negative_prompt": "blurry",
                        "width": 64,
                        "height": 64,
                        "steps": 3,
                        "guidance": 3.0,
                        "seed": 7,
                    }),
                )
                .expect("MOSS CFG run");
            let report = ctx.oracle_report(plugin.spec().id, "bf16", 7);
            let emitted = ctx.take_emitted_images();
            (out, report, emitted)
        };

        if let Some(t) = waiter {
            let outcome = t.join().unwrap();
            assert_eq!(
                outcome,
                YieldWaitOutcome::Yielded {
                    step_idx: 0,
                    freed_vram_bytes: 0,
                }
            );
            assert_eq!(gate.stats().yield_count, 1);
        }
        assert_eq!(
            batch_calls.load(Ordering::Relaxed),
            1,
            "CFG must encode pos+neg in one batch"
        );
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].artifact.width, 64);
        assert_eq!(emitted[0].artifact.height, 64);
        (output, report, emitted[0].bytes.clone())
    };

    let (out_base, rep_base, png_base) = run_once(false);
    let (out_yield, rep_yield, png_yield) = run_once(true);

    assert!(matches!(out_base, ModelOutput::Image(ref img) if img.width == 64 && img.height == 64));
    assert!(matches!(out_yield, ModelOutput::Image(ref img) if img.width == 64 && img.height == 64));
    let tap_names: Vec<&str> = rep_base.taps.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(
        tap_names,
        vec!["text.hidden", "v.step0", "latent.final", "image"]
    );
    let cmp = compare_against_oracle(&rep_base, &rep_yield, 0.9999, 60.0).unwrap();
    assert!(
        cmp.passed,
        "StepYieldGate preemption must stay bit-identical: {cmp:?}"
    );
    assert_eq!(
        png_base, png_yield,
        "emitted PNG must be bit-identical across StepYieldGate yield"
    );

    let sess = synthetic_moss_session();
    let cancel_gate = StepYieldGate::new_arc();
    let handle = cancel_gate.request_yield();
    let gate_clone = Arc::clone(&cancel_gate);
    let mut harness = LocalRunHarness::new()
        .with_text_encoder(SyntheticMossTextEncoder {
            hidden_dim: 24,
            batch_calls: Arc::new(AtomicUsize::new(0)),
        })
        .with_session(Box::new(sess))
        .with_yield_gate(Arc::clone(&cancel_gate));
    let cancel_flag = Arc::clone(&harness.cancel);
    let waiter = thread::spawn(move || {
        let outcome = handle.wait_until_yielded();
        cancel_flag.store(true, Ordering::Release);
        gate_clone.cancel();
        handle.release_yield();
        outcome
    });
    let res = {
        let mut ctx = harness.ctx().expect("harness ctx");
        plugin.run_wire(
            &mut ctx,
            "generate",
            json!({
                "prompt": "cancelled run",
                "width": 64,
                "height": 64,
                "steps": 3,
                "guidance": 1.0,
                "seed": 7,
            }),
        )
    };
    let cancel_outcome = waiter.join().unwrap();
    assert_eq!(
        cancel_outcome,
        YieldWaitOutcome::Yielded {
            step_idx: 0,
            freed_vram_bytes: 0,
        }
    );
    assert!(
        matches!(res, Err(ModelError::Cancelled)),
        "expected ModelError::Cancelled when cancelled during yield, got {res:?}"
    );
    assert_eq!(harness.sink.progress_events.len(), 1);
}

#[test]
fn moss_plugin_single_image_schema_refuses_num_images_gt_1() {
    let plugin = MossImagePlugin::new();
    let single_meta = PrepareMeta {
        single_image_output: true,
        ..PrepareMeta::default()
    };
    let err = plugin
        .prepare(
            "generate",
            json!({"prompt": "a quiet forest", "num_images": 2}),
            &single_meta,
        )
        .unwrap_err();
    assert!(err.to_string().contains("single-image output schema"));
    assert!(
        plugin
            .prepare(
                "generate",
                json!({"prompt": "a quiet forest", "num_images": 1}),
                &single_meta,
            )
            .is_ok()
    );
}

#[test]
fn moss_snapped_sampler_matches_python_reference() {
    let sampler = MossSnappedSampler::default();
    let s8 = sampler.sigmas(8);
    let expected_8 = [1.0, 0.968, 0.926, 0.871, 0.791, 0.671, 0.463, 0.024, 0.0];
    assert_eq!(s8.len(), expected_8.len());
    for (i, &want) in expected_8.iter().enumerate() {
        assert!((s8[i] - want).abs() < 1e-6);
    }

    let s50 = sampler.sigmas(50);
    let s50_fn = crate::moss_snapped_schedule(
        50,
        crate::MOSS_DEFAULT_TRAIN_TIMESTEPS,
        crate::MOSS_DEFAULT_SHIFT,
        crate::MOSS_DEFAULT_TRAINING_SHIFT,
    );
    assert_eq!(s50, s50_fn);
    assert_eq!(s50.len(), 51);
    for (i, &want) in [1.0, 0.996, 0.992, 0.987, 0.983].iter().enumerate() {
        assert!((s50[i] - want).abs() < 1e-6);
    }
    assert!((s50[47] - 0.193).abs() < 1e-6);
    assert!((s50[48] - 0.115).abs() < 1e-6);
    assert!((s50[49] - 0.024).abs() < 1e-6);
    assert_eq!(s50[50], 0.0);
    assert!(s50.windows(2).all(|w| w[0] > w[1]));

    let t8 = sampler.timesteps(8);
    assert_eq!(t8.len(), 8);
    assert!((t8[0] - 1000.0).abs() < 1e-4);
    assert!((t8[7] - 24.0).abs() < 1e-4);
}
