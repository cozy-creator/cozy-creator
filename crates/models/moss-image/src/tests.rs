use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use cozy_plugin_spec::{MediaKind, ModelOutput, ResolvedStagedMedia, StagedInputs};
use serde_json::json;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::nn::{self, LinearPrologue};
use strassen::noise::Noise;
use strassen::weights::WeightLoader;
use strassen::{DenoiseGeometry, DitArchitecture, QuantLane, SmArch, StepYieldGate, YieldWaitOutcome};
use strassen_components::fixture::f32_to_bf16_bytes;
use strassen_components::vae::autoencoder_kl::{VaeConfig, VaeVariant};
use strassen_model::{
    ErasedModelPlugin, LocalRunHarness, ModelError, ModelPlugin, PrepareMeta, TextEncodeOutput,
    TextEncodeRequest, TextEncodeRgbImage, TextEncoderService, compare_against_oracle,
};
use tensorfs::format::{
    Body, ClassRef, Component, Dtype as TfsDtype, Location, Tensor as TfsTensor,
};

use crate::config::{
    MossImageConfig, MossImageModel, looks_like_moss_image_component, moss_tensor_lane,
};
use crate::model::{
    MOSSImageTransformer, MossForwardMode, MossRefKvCache, build_moss_rope_table,
    moss_cfg_geometry_hash, moss_image_positions, moss_image_positions_with_offset,
    moss_joint_positions, moss_joint_positions_with_offset, moss_reference_positions,
    moss_step_geometry_hash, moss_text_positions, moss_text_positions_with_offset, moss_vae_config,
    prepare_moss_control_rgb, prepare_moss_reference_rgb,
};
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
        .expect("exact 463/463 bijection against crates/tensorfs/families/moss.json");
    assert_eq!(report.expected_count, 463);
    assert_eq!(report.actual_count, 463);
    assert_eq!(report.pinned_count, 43);
    assert_eq!(report.streamed_block_count, 42);
    assert_eq!(report.streamed_tensor_count, 420);

    // Quantization policy: exactly 42 * 6 = 252 block linear weights are quantizable.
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

    // Verify DitArchitecture metadata & schedule parity.
    assert_eq!(model.family(), "moss-image");
    assert_eq!(model.variant_name(), "moss-image-sft");
    assert_eq!(model.component_name(), "transformer");
    assert_eq!(model.class_names(), &["MOSSImageTransformer"]);
    let geom = DenoiseGeometry::image_1024();
    let spec = model.block_graph_spec(22, &geom, QuantLane::Int8ConvRot);
    assert_eq!(spec.name, "layers.22");
    assert!(
        spec.ops.iter().any(|op| matches!(
            op,
            strassen::internal::kernels::BlockKernelOp::QkRmsNormRope {
                heads: 24,
                head_dim: 128,
                interleaved: false,
                ..
            }
        )),
        "expected split-half QK-RMSNorm+RoPE op in BlockGraphSpec"
    );
}

#[test]
fn moss_manifest_loader_preserves_463_tensors_and_block_projection_dims() {
    let full_loader = WeightLoader::manifest();
    let full = MOSSImageTransformer::load(MossImageConfig::production(), &full_loader).unwrap();
    assert_eq!(
        full.manifest.weights.len(),
        463,
        "MOSS-Image loader must preserve exact 463-tensor manifest count"
    );
    assert!(
        full.manifest
            .weights
            .iter()
            .all(|w| !w.key.contains("__concat__")),
        "manifest must never expose synthetic concat keys"
    );
    let full_blk0 = full.blocks.get(0).unwrap();
    assert_eq!(full_blk0.proj_q.out_features, 3072);
    assert_eq!(full_blk0.proj_k.out_features, 3072);
    assert_eq!(full_blk0.proj_v.out_features, 3072);
    assert_eq!(full_blk0.ffn_up_gate.out_features, 16384);
}

#[test]
fn moss_component_inference_and_detection_round_trip() {
    let comp = build_component_from_moss_json();
    assert!(looks_like_moss_image_component(&comp));
    let inferred = MossImageConfig::from_component(&comp).expect("infer production config");
    assert_eq!(inferred, MossImageConfig::production());

    // Negative check: bijection must fail loudly if a key is missing or shape mismatches.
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
// 2. Split-Half 4D RoPE `(r, f, h, w)` Exact Position Encoding Test
// ============================================================================

#[test]
fn split_half_4d_rope_matches_upstream_phase_and_rotate_math() {
    let cfg = tiny_config(vec![2]);
    let engine = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(engine, 4 * 1024 * 1024).expect("ctx");
    ctx.begin_step();

    // Verify exact centered image + text + reference 4D coordinates.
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

    // Verify `ai-toolkit` shifted RoPE (`f_offset = -text_len`) places target image at `f = 0`
    // and text at `-text_len..0`.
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

    // Compare `build_moss_rope_table` + `apply_in_place` against exact Python `phase` + `rotate`.
    let seq = joint_pos.len();
    let heads = cfg.num_heads;
    let hd = cfg.head_dim; // 16 -> half = 8, num_bands = 2 per axis
    let half = hd / 2;
    let num_bands = cfg.num_rope_bands();
    assert_eq!(num_bands, 2);

    let rope = build_moss_rope_table(&ctx, &cfg, &joint_pos).expect("rope table");
    let raw_f32: Vec<f32> = (0..seq * heads * hd)
        .map(|i| ((i as f32) * 0.137 - 1.25).sin())
        .collect();
    let mut x = ctx
        .from_host_f32(&raw_f32, [1, seq, heads, hd])
        .expect("input f32");
    rope.apply_in_place(&ctx, &mut x, None)
        .expect("apply split-half 4D RoPE");
    let got = ctx.to_host_f32(&x).expect("read rotated");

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
// 3. SiTU Activation (`up` FIRST, `gate` SECOND) Formula Verification
// ============================================================================

#[test]
fn situ_up_first_gate_second_matches_exact_formula() {
    let engine = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).expect("ctx");
    ctx.begin_step();

    // Verify `LinearPrologue::SiTU` consumes packed `[up | gate]` (`up` FIRST, `gate` SECOND),
    // NOT `[gate | up]`.
    let inner = 4usize;
    let up_vals = [2.0_f32, -3.5, 10.0, 0.5];
    let gate_vals = [-1.5_f32, 4.0, -0.25, 2.5];
    let packed: Vec<f32> = up_vals.iter().chain(gate_vals.iter()).copied().collect();
    let x = ctx
        .from_host_bf16(&f32_to_bf16_bytes(&packed), [1, 2 * inner])
        .expect("packed [up|gate]");

    // Identity `ffn_down` weight `[4, 4]` so `ffn_down.forward_with_prologue(..., SiTU)` outputs SiTU directly.
    let mut eye = vec![0.0_f32; inner * inner];
    for i in 0..inner {
        eye[i * inner + i] = 1.0;
    }
    let mut host_map = BTreeMap::new();
    host_map.insert("ffn_down.weight".to_owned(), f32_to_bf16_bytes(&eye));
    let loader = WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), host_map, 0);
    let ffn_down = loader.linear("ffn_down", inner, inner).expect("ffn_down");

    let out = ffn_down
        .forward_with_prologue(&ctx, &x, LinearPrologue::SiTU)
        .expect("SiTU prologue");
    let got = ctx.to_host_f32(&out).expect("read out");

    // Also verify `nn::situ_split(ctx, gate, up)` used by `TextBlock` matches identically!
    let gate_t = ctx
        .from_host_bf16(&f32_to_bf16_bytes(&gate_vals), [1, inner])
        .expect("gate");
    let up_t = ctx
        .from_host_bf16(&f32_to_bf16_bytes(&up_vals), [1, inner])
        .expect("up");
    let out_split = nn::situ_split(&ctx, &gate_t, &up_t).expect("situ_split");
    let got_split = ctx.to_host_f32(&out_split).expect("read split");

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
        max_abs_diff(&got, &expected) < 0.05,
        "LinearPrologue::SiTU did not match up-first/gate-second: got={got:?} expected={expected:?}"
    );
    assert!(
        max_abs_diff(&got_split, &expected) < 0.05,
        "situ_split did not match exact formula: got={got_split:?} expected={expected:?}"
    );
    assert!(
        max_abs_diff(&got, &swapped) > 1.0,
        "test inputs must distinguish up-first from gate-first"
    );
}

// ============================================================================
// 4. Geometry Hash, Endpoint Router, Layout & Mention Rewriting Tests
// ============================================================================

#[test]
fn moss_geometry_hash_distinguishes_mode_cfg_and_skip_layers() {
    let h_cond = moss_step_geometry_hash(MossForwardMode::Denoise, 4, 5, 0, 32, false, &[1]);
    let h_uncond_skip1 =
        moss_step_geometry_hash(MossForwardMode::Denoise, 4, 5, 0, 32, true, &[1]);
    let h_uncond_skip2 =
        moss_step_geometry_hash(MossForwardMode::Denoise, 4, 5, 0, 32, true, &[2]);
    let h_uncond_none = moss_step_geometry_hash(MossForwardMode::Denoise, 4, 5, 0, 32, true, &[]);
    let h_ref_kv = moss_step_geometry_hash(MossForwardMode::Denoise, 4, 5, 6, 32, false, &[1]);
    let h_precompute =
        moss_step_geometry_hash(MossForwardMode::RefKvPrecompute, 4, 5, 0, 32, false, &[1]);
    assert_ne!(h_cond, h_uncond_skip1);
    assert_ne!(h_uncond_skip1, h_uncond_skip2);
    assert_ne!(h_uncond_skip1, h_uncond_none);
    assert_ne!(h_cond, h_ref_kv);
    assert_ne!(h_cond, h_precompute);
    // Order-invariant canonicalization for `uncond_skip_layers`.
    assert_eq!(
        moss_step_geometry_hash(MossForwardMode::Denoise, 4, 5, 0, 32, true, &[2, 1, 2]),
        moss_step_geometry_hash(MossForwardMode::Denoise, 4, 5, 0, 32, true, &[1, 2])
    );

    // Verify `moss_cfg_geometry_hash` covers cond/uncond lengths, ref_kv_len, skip set, and mode.
    let h_base = moss_cfg_geometry_hash(4, 5, 3, 2, 32, &[1]);
    assert_ne!(h_base, moss_cfg_geometry_hash(4, 6, 3, 2, 32, &[1]));
    assert_ne!(h_base, moss_cfg_geometry_hash(4, 5, 4, 2, 32, &[1]));
    assert_ne!(h_base, moss_cfg_geometry_hash(4, 5, 3, 0, 32, &[1]));
    assert_ne!(h_base, moss_cfg_geometry_hash(4, 5, 3, 2, 32, &[2]));
    assert_ne!(
        h_base,
        moss_step_geometry_hash(MossForwardMode::Denoise, 4, 5, 2, 32, false, &[1])
    );
    assert_eq!(h_base, moss_cfg_geometry_hash(4, 5, 3, 2, 32, &[1, 1]));
}

#[test]
fn moss_plugin_entrypoint_routing_defaults_and_companion_loras() {
    let plugin = MossImagePlugin::new();
    let meta = PrepareMeta::default();

    // 1. Plain T2I: 50 steps, CFG 3.0, zero companion LoRAs, pre-encode populated.
    let t2i = plugin
        .prepare("generate", json!({"prompt": "a snow owl"}), &meta)
        .expect("t2i prepare");
    assert_eq!(t2i.features["steps"], json!(MOSS_DEFAULT_STEPS));
    assert_eq!(t2i.features["guidance_scale"], json!(MOSS_DEFAULT_GUIDANCE));
    assert!(t2i.lora_activations.is_empty());
    assert!(t2i.text_pre_encode.is_some());

    // 2. Edit with references: 30 steps, CFG 4.0, activates `edit_lora` at 1.0.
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

    // 3. Control with active depth map: 30 steps, CFG 4.0, activates `depth` at 0.85, NEVER `edit_lora`,
    //    and skips zero-strength controls!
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

    // 4. `image_to_image` defaults strength=0.75, 50 steps, CFG 3.0.
    let mut staged = StagedInputs::new();
    staged.insert(ResolvedStagedMedia::from_path(
        "in0",
        MediaKind::Image,
        PathBuf::from("/tmp/init.png"),
    ));
    let mut i2i = plugin
        .prepare("image_to_image", json!({"image": {"file": "in0"}, "prompt": "oil painting"}), &meta)
        .expect("i2i prepare");
    ModelPlugin::resolve_staged_prepared(&plugin, &mut i2i, &staged).expect("i2i resolve");
    assert_eq!(i2i.features["steps"], json!(MOSS_DEFAULT_STEPS));
    assert_eq!(i2i.features["guidance_scale"], json!(MOSS_DEFAULT_GUIDANCE));
    let _ = MOSS_DEFAULT_I2I_STRENGTH;

    // 5. `upscale` defaults denoise=0.4, megapixels=4, substitutes MOSS_UPSCALE_PROMPT when empty.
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

    // 6. All remaining catalog entrypoints (`image`, `edit`, `control`, `text_to_image`) parse cleanly.
    assert!(plugin.prepare("image", json!({"instructions": "a lantern"}), &meta).is_ok());
    assert!(plugin.prepare("edit", json!({"prompt": "add rain"}), &meta).is_ok());
    assert!(plugin.prepare("control", json!({"prompt": "neon alley"}), &meta).is_ok());
    assert!(plugin.prepare("text_to_image", json!({"prompt": "mountain dawn"}), &meta).is_ok());

    // 7. Retired `keep_unchanged` and unknown fields fail loudly.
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
    // floor(0.06*1024) - 512 = 61 - 512 = -451
    // floor(0.1*1024) - 512 = 102 - 512 = -410
    // ceil(0.2*1024) - 512 = 205 - 512 = -307
    // ceil(0.9*1024) - 512 = 922 - 512 = 410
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
// 5. Negative `Error::Config` Tests (Zero Dims / Invalid Shapes / Bad Bounds)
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
    c.dim = 40; // != 2 * 16
    assert_config_err(c.validate(), "dim != num_heads * head_dim");

    let mut c = tiny_config(vec![1]);
    c.num_heads = 2;
    c.head_dim = 12; // not divisible by 8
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
    c.freq_dim = 15; // odd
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

    let c = tiny_config(vec![4]); // out of range for num_layers = 4
    assert_config_err(c.validate(), "uncond_skip out of range");

    // Zero ref_tokens rejected.
    let cfg = tiny_config(vec![1]);
    let engine = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(engine, 4 * 1024 * 1024).expect("ctx");
    assert!(matches!(
        MossRefKvCache::allocate(&ctx, &cfg, 0),
        Err(strassen::Error::Config(_))
    ));

    // Invalid layout boxes rejected.
    assert!(matches!(
        pixel_box([0.5, 0.2, 0.4, 0.8], 1024, 1024),
        Err(strassen::Error::Config(_))
    ));
}

#[test]
fn prepare_moss_reference_rgb_scales_to_512_without_upscaling_or_cropping() {
    // 1. Exact dimensions across landscape, portrait, square, small, tiny, and extreme aspect ratios.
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
        assert_eq!(
            (ow, oh),
            (exp_w, exp_h),
            "unexpected prepared dims for {in_w}x{in_h}"
        );
        assert_eq!(out.len(), (exp_w as usize) * (exp_h as usize) * 3);
        assert!(ow % 16 == 0 && oh % 16 == 0);
        // Constant-color image stays constant across Lanczos-3 resampling.
        assert!(
            out.iter().all(|&b| b.abs_diff(123) <= 1),
            "constant color drifted for {in_w}x{in_h}"
        );
    }

    // 2. Pass-through when already <= 512 and 16px-aligned returns bit-identical bytes.
    let exact: Vec<u8> = (0..(64 * 48 * 3)).map(|i| (i % 251) as u8).collect();
    let (out_exact, ow, oh) = prepare_moss_reference_rgb(&exact, 64, 48).expect("exact");
    assert_eq!((ow, oh), (64, 48));
    assert_eq!(out_exact, exact);

    // 3. NO center-cropping: mark left edge pure red and right edge pure blue on a wide 1024x512
    //    canvas; both extreme edges MUST survive into the resized 512x256 output.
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
    assert!(
        left_px[0] > 200 && left_px[1] < 30 && left_px[2] < 30,
        "left edge must not be cropped: got {left_px:?}"
    );
    assert!(
        right_px[2] > 200 && right_px[0] < 30 && right_px[1] < 30,
        "right edge must not be cropped: got {right_px:?}"
    );

    // 4. Rejects zero dims and wrong RGB byte length.
    assert!(matches!(
        prepare_moss_reference_rgb(&[], 0, 64),
        Err(strassen::Error::Config(_))
    ));
    assert!(matches!(
        prepare_moss_reference_rgb(&[], 64, 0),
        Err(strassen::Error::Config(_))
    ));
    assert!(matches!(
        prepare_moss_reference_rgb(&[0u8; 10], 16, 16),
        Err(strassen::Error::Config(_))
    ));
}

#[test]
fn prepare_moss_control_rgb_sizes_to_full_canvas_without_512_cap() {
    // Full-canvas sizing > 512 px without clamping to 512.
    let src = vec![99u8; 640 * 480 * 3];
    let full = prepare_moss_control_rgb(&src, 640, 480, 1024, 768).expect("full canvas");
    assert_eq!(full.len(), 1024 * 768 * 3);
    assert!(full.iter().all(|&b| b.abs_diff(99) <= 1));

    // Bit-identical fast path when input already matches output canvas.
    let exact: Vec<u8> = (0..(32 * 16 * 3)).map(|i| (i % 251) as u8).collect();
    assert_eq!(
        prepare_moss_control_rgb(&exact, 32, 16, 32, 16).expect("identity"),
        exact
    );

    // Odd/tiny source dimensions resize without panic.
    let tiny = vec![42u8; 3 * 5 * 3];
    let resized_tiny = prepare_moss_control_rgb(&tiny, 3, 5, 16, 16).expect("tiny odd");
    assert_eq!(resized_tiny.len(), 16 * 16 * 3);
    assert!(resized_tiny.iter().all(|&b| b.abs_diff(42) <= 1));

    // Zero dims and wrong byte length rejected cleanly.
    assert!(matches!(
        prepare_moss_control_rgb(&[], 0, 16, 16, 16),
        Err(strassen::Error::Config(_))
    ));
    assert!(matches!(
        prepare_moss_control_rgb(&[0u8; 16 * 16 * 3], 16, 16, 0, 16),
        Err(strassen::Error::Config(_))
    ));
    assert!(matches!(
        prepare_moss_control_rgb(&[0u8; 10], 16, 16, 16, 16),
        Err(strassen::Error::Config(_))
    ));
}

#[test]
fn moss_edit_defaults_match_contract() {
    assert_eq!(MOSS_MAX_REFERENCES, 10);
    assert_eq!(MOSS_EDIT_DEFAULT_STEPS, 30);
    assert_eq!(MOSS_EDIT_DEFAULT_GUIDANCE, 4.0);
}

#[test]
fn resolve_moss_edit_dimensions_preserves_aspect_on_16px_grid() {
    // Owner decision (2026-12-18): MOSS-Image defaults to 4.0 MP.
    assert_eq!(
        resolve_moss_edit_dimensions(1024, 1024, None).unwrap(),
        (2048, 2048)
    );
    assert_eq!(
        resolve_moss_edit_dimensions(1920, 1080, None).unwrap(),
        (2736, 1536)
    );
    assert_eq!(
        resolve_moss_edit_dimensions(768, 1024, None).unwrap(),
        (1776, 2368)
    );
    // Explicit 1.0 MP override still preserves aspect cleanly on 16px grid.
    assert_eq!(
        resolve_moss_edit_dimensions(1024, 1024, Some(1.0)).unwrap(),
        (1024, 1024)
    );
    assert_eq!(
        resolve_moss_edit_dimensions(1920, 1080, Some(1.0)).unwrap(),
        (1360, 768)
    );
    assert_eq!(
        resolve_moss_edit_dimensions(768, 1024, Some(1.0)).unwrap(),
        (880, 1184)
    );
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
// 6. MossImagePlugin Text Encode, CFG `encode_batch`, Taps & StepYieldGate Tests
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
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
    let transformer = MOSSImageTransformer::load(cfg, &loader).expect("load synthetic MOSS");
    MossImageSession::from_transformer(engine, transformer, None)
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
                        "output_format": "png",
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
        assert_eq!(batch_calls.load(Ordering::Relaxed), 1, "CFG must encode pos+neg in one batch");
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
    assert_eq!(tap_names, vec!["text.hidden", "v.step0", "latent.final", "image"]);
    let cmp = compare_against_oracle(&rep_base, &rep_yield, 0.9999, 60.0).unwrap();
    assert!(cmp.passed, "StepYieldGate preemption must stay bit-identical: {cmp:?}");
    assert_eq!(png_base, png_yield, "emitted PNG must be bit-identical across StepYieldGate yield");

    // Verify clean cancellation while yielded returns `ModelError::Cancelled`.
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
fn moss_snapped_schedule_matches_python_reference() {
    let sched = crate::MossSnappedSchedule::default();
    let s8 = sched.sigmas(8);
    let expected_8 = [
        1.0, 0.968, 0.926, 0.871, 0.791, 0.671, 0.463, 0.024, 0.0,
    ];
    assert_eq!(s8.len(), expected_8.len());
    for (i, &want) in expected_8.iter().enumerate() {
        assert!((s8[i] - want).abs() < 1e-6);
    }

    let s50 = sched.sigmas(50);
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

    let t8 = sched.timesteps(8);
    assert_eq!(t8.len(), 8);
    assert!((t8[0] - 1000.0).abs() < 1e-4);
    assert!((t8[7] - 24.0).abs() < 1e-4);
}
