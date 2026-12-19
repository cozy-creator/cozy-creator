use std::collections::BTreeMap;
use std::sync::Arc;

use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use crate::MossImageGenerateRequest;
use strassen::model::{ReferenceMedia, ReferenceRole, TaskKind};
use strassen::nn::{self, LinearPrologue};
use strassen::weights::WeightLoader;
use strassen::{DenoiseGeometry, DitArchitecture, QuantLane, SmArch};
use strassen_components::fixture::f32_to_bf16_bytes;
use strassen_components::vae::autoencoder_kl::{VaeConfig, VaeVariant};
use tensorfs::format::{
    Body, ClassRef, Component, Dtype as TfsDtype, Location, Tensor as TfsTensor,
};

use crate::config::{
    MossImageConfig, MossImageModel, looks_like_moss_image_component, moss_tensor_lane,
};
use crate::model::{
    MOSSImageTransformer, MossEndpoint, MossForwardMode, MossImagePipeline, MossRefKvCache,
    build_moss_rope_table, moss_cfg_geometry_hash, moss_image_positions,
    moss_image_positions_with_offset, moss_joint_positions, moss_joint_positions_with_offset,
    moss_reference_positions, moss_step_geometry_hash, moss_text_positions,
    moss_text_positions_with_offset, moss_vae_config, prepare_moss_control_rgb,
    prepare_moss_reference_rgb,
};
use crate::{
    LayoutRegion, MOSS_EDIT_DEFAULT_GUIDANCE, MOSS_EDIT_DEFAULT_STEPS, MOSS_MAX_REFERENCES,
    compile_layout_prompt, load_moss_composed_view_loras, load_moss_lora_from_checkpoint,
    load_moss_loras_from_checkpoint, pixel_box, resolve_moss_edit_dimensions,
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
fn moss_pipeline_endpoint_router() {
    let req_t2i = MossImageGenerateRequest::text_to_image(32, 32, 2);
    assert_eq!(
        MossImagePipeline::resolve_endpoint(&req_t2i),
        MossEndpoint::TextToImage
    );

    let mut req_edit = MossImageGenerateRequest::text_to_image(32, 32, 2).with_task(TaskKind::ImageEdit);
    req_edit
        .references
        .push(ReferenceMedia::image(ReferenceRole::Subject, vec![0; 16], 16, 16));
    assert_eq!(
        MossImagePipeline::resolve_endpoint(&req_edit),
        MossEndpoint::Edit
    );

    let mut req_ctrl = MossImageGenerateRequest::text_to_image(32, 32, 2).with_task(TaskKind::ImageEdit);
    req_ctrl
        .references
        .push(ReferenceMedia::image(ReferenceRole::Canny, vec![0; 16], 16, 16));
    assert_eq!(
        MossImagePipeline::resolve_endpoint(&req_ctrl),
        MossEndpoint::Control
    );

    let mut req_i2i = MossImageGenerateRequest::text_to_image(32, 32, 2).with_task(TaskKind::ImageEdit);
    req_i2i.references.push(
        ReferenceMedia::image(ReferenceRole::StartFrame, vec![0; 16], 16, 16).with_weight(0.6),
    );
    assert_eq!(
        MossImagePipeline::resolve_endpoint(&req_i2i),
        MossEndpoint::ImageToImage
    );

    let req_up = MossImageGenerateRequest::text_to_image(32, 32, 2).with_task(TaskKind::Upscale);
    assert_eq!(
        MossImagePipeline::resolve_endpoint(&req_up),
        MossEndpoint::Upscale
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
// 6. LoRA Checkpoint Parsing & Target Key Mapping Tests
// ============================================================================

#[test]
fn load_moss_lora_from_checkpoint_honors_tensor_alpha_config_alpha_and_composed_views() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use tensorfs::format::{Config, Header, Metadata};
    use tensorfs::store::Store;

    static SEQ: AtomicU64 = AtomicU64::new(0);
    let tmp_dir = std::env::temp_dir().join(format!(
        "moss_image_lora_test_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    struct DirGuard(std::path::PathBuf);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _guard = DirGuard(tmp_dir.clone());
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let store = Store::open(&tmp_dir).unwrap();

    // Helper to pack aligned tensors into one chunk.
    let (d, r) = (8usize, 2usize);
    let mut chunk = Vec::new();
    let mut push_raw = |raw: &[u8]| -> (u64, u64) {
        let rem = chunk.len() % 4096;
        if rem != 0 {
            chunk.resize(chunk.len() + (4096 - rem), 0);
        }
        let off = chunk.len() as u64;
        chunk.extend_from_slice(raw);
        (off, raw.len() as u64)
    };
    let a_bytes = f32_to_bf16_bytes(&vec![0.5_f32; r * d]);
    let b_bytes = f32_to_bf16_bytes(&vec![-0.25_f32; d * r]);
    let alpha_bytes = 12.0_f32.to_le_bytes();
    let (a_off, a_len) = push_raw(&a_bytes);
    let (b_off, b_len) = push_raw(&b_bytes);
    let (al_off, al_len) = push_raw(&alpha_bytes);
    let chunk_obj = store.put_bytes(&chunk).unwrap();

    // 1. Standalone LoRA checkpoint: layer 0 has explicit per-tensor `.alpha = 12.0`,
    //    layer 1 falls back to component config `lora_alpha = 6.0`.
    let mut cfg = Config::new();
    cfg.insert("lora_alpha".into(), serde_json::json!(6.0));
    let comp = Component {
        name: "transformer".into(),
        class: ClassRef::new("moss.lora", "1", "MossEditLora"),
        config: cfg,
        tensors: vec![
            TfsTensor {
                key: "base_model.model.layers.0.proj.q.lora_A.weight".into(),
                dtype: TfsDtype::BF16,
                shape: vec![r as u64, d as u64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: a_off,
                    length: a_len,
                }),
            },
            TfsTensor {
                key: "base_model.model.layers.0.proj.q.lora_B.weight".into(),
                dtype: TfsDtype::BF16,
                shape: vec![d as u64, r as u64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: b_off,
                    length: b_len,
                }),
            },
            TfsTensor {
                key: "base_model.model.layers.0.proj.q.alpha".into(),
                dtype: TfsDtype::F32,
                shape: vec![1],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: al_off,
                    length: al_len,
                }),
            },
            TfsTensor {
                key: "layers.1.proj.k.lora_A.weight".into(),
                dtype: TfsDtype::BF16,
                shape: vec![r as u64, d as u64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: a_off,
                    length: a_len,
                }),
            },
            TfsTensor {
                key: "layers.1.proj.k.lora_B.weight".into(),
                dtype: TfsDtype::BF16,
                shape: vec![d as u64, r as u64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: b_off,
                    length: b_len,
                }),
            },
        ],
        assets: BTreeMap::new(),
        ..Default::default()
    };
    let hdr = Header::new(vec![chunk_obj.clone()], None, vec![comp], Metadata::new()).unwrap();
    let hdr_ref = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
    let ck = store.checkpoint_by_digest(&hdr_ref.sha256).unwrap();

    let adapter = load_moss_lora_from_checkpoint(&ck, "edit_lora", 0.8).expect("load standalone");
    assert_eq!(adapter.name, "edit_lora");
    assert!((adapter.strength - 0.8).abs() < 1e-6);
    let q_delta = adapter.get("layers.0.proj.q").expect("layers.0.proj.q");
    assert!(
        (q_delta.alpha - 12.0).abs() < 1e-6,
        "per-tensor .alpha must win"
    );
    let k_delta = adapter.get("layers.1.proj.k").expect("layers.1.proj.k");
    assert!(
        (k_delta.alpha - 6.0).abs() < 1e-6,
        "config lora_alpha must apply"
    );

    // 2. Composed adapter view (`model_adapters.json`) with 2 grafted adapters.
    let graph = serde_json::json!({
        "adapters": [
            {"ref": "chinoll/moss-image-edit", "scale": 1.0, "component": "transformer"},
            {"ref": "user/style-lora", "scale": 0.5, "component": "transformer"}
        ],
        "layers": [
            {
                "component": "transformer",
                "target": "layers.0.proj.q",
                "adapter": "adapter_0",
                "rank": r,
                "alpha": 4.0,
                "strength": 1.0
            },
            {
                "component": "transformer",
                "target": "layers.0.proj.o",
                "adapter": "adapter_1",
                "rank": r,
                "alpha": 8.0,
                "strength": 0.5
            }
        ]
    });
    let graph_obj = store
        .put_bytes(&serde_json::to_vec(&graph).unwrap())
        .unwrap();
    let mut composed_assets = BTreeMap::new();
    composed_assets.insert(
        strassen::internal::weights::COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(),
        graph_obj,
    );
    let composed_comp = Component {
        name: "transformer".into(),
        class: ClassRef::new("moss.dit", "1", "MOSSImageTransformer"),
        config: Config::default(),
        tensors: vec![
            TfsTensor {
                key: "layers.0.proj.q.lora_A.adapter_0.weight".into(),
                dtype: TfsDtype::BF16,
                shape: vec![r as u64, d as u64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: a_off,
                    length: a_len,
                }),
            },
            TfsTensor {
                key: "layers.0.proj.q.lora_B.adapter_0.weight".into(),
                dtype: TfsDtype::BF16,
                shape: vec![d as u64, r as u64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: b_off,
                    length: b_len,
                }),
            },
            TfsTensor {
                key: "layers.0.proj.o.lora_A.adapter_1.weight".into(),
                dtype: TfsDtype::BF16,
                shape: vec![r as u64, d as u64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: a_off,
                    length: a_len,
                }),
            },
            TfsTensor {
                key: "layers.0.proj.o.lora_B.adapter_1.weight".into(),
                dtype: TfsDtype::BF16,
                shape: vec![d as u64, r as u64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: b_off,
                    length: b_len,
                }),
            },
        ],
        assets: composed_assets,
        ..Default::default()
    };
    let composed_hdr =
        Header::new(vec![chunk_obj], None, vec![composed_comp], Metadata::new()).unwrap();
    let composed_ref = store.put_bytes(&composed_hdr.to_cbor().unwrap()).unwrap();
    let composed_ck = store.checkpoint_by_digest(&composed_ref.sha256).unwrap();

    let composed_list = load_moss_composed_view_loras(&composed_ck, 1.0).expect("load composed");
    assert_eq!(composed_list.len(), 2);
    assert_eq!(
        composed_list[0].name,
        "composed:adapter_0:chinoll/moss-image-edit"
    );
    assert!((composed_list[0].strength - 1.0).abs() < 1e-6);
    assert!((composed_list[0].get("layers.0.proj.q").unwrap().alpha - 4.0).abs() < 1e-6);
    assert_eq!(composed_list[1].name, "composed:adapter_1:user/style-lora");
    assert!((composed_list[1].strength - 0.5).abs() < 1e-6);
    assert!((composed_list[1].get("layers.0.proj.o").unwrap().alpha - 8.0).abs() < 1e-6);

    // `load_moss_loras_from_checkpoint` handles BOTH composed views and standalone checkpoints.
    assert_eq!(
        load_moss_loras_from_checkpoint(&composed_ck, "composed", 1.0)
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        load_moss_loras_from_checkpoint(&ck, "standalone", 1.0)
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn chinoll_moss_image_edit_model_component_loads_and_matches_all_dit_projections() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use tensorfs::format::{Config, Header, Metadata};
    use tensorfs::store::Store;

    let mut cfg = tiny_config(vec![1]);
    cfg.num_layers = 2;
    let d = cfg.dim;
    let ff = cfg.ffn_dim;
    let r = 4usize;

    static SEQ: AtomicU64 = AtomicU64::new(0);
    let tmp_dir = std::env::temp_dir().join(format!(
        "moss_image_edit_model_comp_test_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    struct DirGuard(std::path::PathBuf);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _guard = DirGuard(tmp_dir.clone());
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let store = Store::open(&tmp_dir).unwrap();

    let mut chunk = Vec::new();
    let mut push_bf16 = |vals: &[f32]| -> (u64, u64) {
        let rem = chunk.len() % 4096;
        if rem != 0 {
            chunk.resize(chunk.len() + (4096 - rem), 0);
        }
        let off = chunk.len() as u64;
        let raw = f32_to_bf16_bytes(vals);
        chunk.extend_from_slice(&raw);
        (off, raw.len() as u64)
    };

    // Build all 6 projections across all 2 layers in component `"model"` (exact `chinoll/moss-image-edit@0.1.0` layout:
    // NO `"transformer"` component!). Mix TensorFS `.lora_A.weight`/`.lora_B.weight` (layer 0) and raw
    // `adapter_model.safetensors` `.lora_A`/`.lora_B` (layer 1) to verify both spellings!
    let mut tensors = Vec::new();
    let mut modules_meta = serde_json::Map::new();
    let projs: [(&str, usize, usize); 6] = [
        ("q", d, d),
        ("k", d, d),
        ("v", d, d),
        ("o", d, d),
        ("ffn_up_gate", d, 2 * ff),
        ("ffn_down", ff, d),
    ];
    for layer_idx in 0..cfg.num_layers {
        for &(proj, in_f, out_f) in &projs {
            let target = format!("layers.{layer_idx}.proj.{proj}");
            let a_vals: Vec<f32> = (0..(r * in_f))
                .map(|i| (((i * 17 + layer_idx * 7) % 19) as f32 - 9.0) * 0.05)
                .collect();
            let b_vals: Vec<f32> = (0..(out_f * r))
                .map(|i| (((i * 13 + layer_idx * 5) % 23) as f32 - 11.0) * 0.05)
                .collect();
            let (a_off, a_len) = push_bf16(&a_vals);
            let (b_off, b_len) = push_bf16(&b_vals);
            let (a_key, b_key) = if layer_idx == 0 {
                (
                    format!("{target}.lora_A.weight"),
                    format!("{target}.lora_B.weight"),
                )
            } else {
                (format!("{target}.lora_A"), format!("{target}.lora_B"))
            };
            tensors.push(TfsTensor {
                key: a_key,
                dtype: TfsDtype::BF16,
                shape: vec![r as u64, in_f as u64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: a_off,
                    length: a_len,
                }),
            });
            tensors.push(TfsTensor {
                key: b_key,
                dtype: TfsDtype::BF16,
                shape: vec![out_f as u64, r as u64],
                body: Body::Data(Location {
                    chunk: 0,
                    offset: b_off,
                    length: b_len,
                }),
            });
            let alpha = if layer_idx == 0 && proj == "q" {
                8.0
            } else {
                4.0
            };
            modules_meta.insert(
                target,
                serde_json::json!({
                    "alpha": alpha,
                    "in_features": in_f,
                    "out_features": out_f,
                    "rank": r,
                }),
            );
        }
    }

    let chunk_obj = store.put_bytes(&chunk).unwrap();
    let mut model_cfg = Config::new();
    model_cfg.insert("format".into(), serde_json::json!("moss-edit-lora"));
    model_cfg.insert("format_version".into(), serde_json::json!(1));
    model_cfg.insert("lora_alpha".into(), serde_json::json!(4.0));
    model_cfg.insert("r".into(), serde_json::json!(r));
    model_cfg.insert("modules".into(), serde_json::Value::Object(modules_meta));

    let edit_comp = Component {
        name: "model".into(),
        class: ClassRef::new("", "", ""),
        config: model_cfg,
        tensors,
        assets: BTreeMap::new(),
        ..Default::default()
    };
    let hdr = Header::new(
        vec![chunk_obj.clone()],
        None,
        vec![edit_comp],
        Metadata::new(),
    )
    .unwrap();
    let ck_ref = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
    let edit_ck = store.checkpoint_by_digest(&ck_ref.sha256).unwrap();

    // 1. Must resolve `"model"` component and load all 12 (2 layers * 6 projections) deltas.
    let resolved = crate::resolve_moss_lora_component(&edit_ck)
        .expect("chinoll/moss-image-edit 'model' component must resolve");
    assert_eq!(resolved.name, "model");

    let adapter = load_moss_lora_from_checkpoint(&edit_ck, "image.models.edit_lora", 1.0)
        .expect("must load moss-edit-lora from 'model' component");
    assert_eq!(adapter.len(), cfg.num_layers * 6);
    // Per-module `modules.<target>.alpha` overrides top-level `lora_alpha`.
    assert!((adapter.get("layers.0.proj.q").unwrap().alpha - 8.0).abs() < 1e-6);
    assert!((adapter.get("layers.1.proj.ffn_down").unwrap().alpha - 4.0).abs() < 1e-6);

    // 2. Every loaded delta must match 1:1 with `MOSSImageTransformer`'s `MossDiTBlock` `Linear::name()`.
    let loader = WeightLoader::manifest();
    let dit = MOSSImageTransformer::load(cfg.clone(), &loader).unwrap();
    let mut matched = 0usize;
    for block_idx in 0..dit.blocks.len() {
        let block = dit.blocks.get(block_idx).unwrap();
        for lin in [
            &block.proj_q,
            &block.proj_k,
            &block.proj_v,
            &block.proj_o,
            &block.ffn_up_gate,
            &block.ffn_down,
        ] {
            for (target_name, target_out) in lin.lora_targets() {
                let delta = adapter.get(target_name).unwrap_or_else(|| {
                    panic!("missing LoRA delta for MossDiTBlock linear {target_name:?}")
                });
                assert_eq!(delta.in_features, lin.in_features);
                assert_eq!(delta.out_features, target_out);
                matched += 1;
            }
        }
    }
    assert_eq!(matched, cfg.num_layers * 6);

    // 3. Control LoRA layout (`thedeoxen/moss-image-*-controlnet`: `"transformer"` with tensors
    //    AND `"model"` with 0 tensors) still prefers `"transformer"` over empty `"model"`.
    let tf_only = Component {
        name: "transformer".into(),
        class: ClassRef::new("", "", ""),
        config: Config::default(),
        tensors: vec![edit_ck.header().component("model").unwrap().tensors[0].clone()],
        assets: BTreeMap::new(),
        ..Default::default()
    };
    let empty_model = Component {
        name: "model".into(),
        class: ClassRef::new("", "", ""),
        config: Config::default(),
        tensors: vec![],
        assets: BTreeMap::new(),
        ..Default::default()
    };
    let ctrl_hdr = Header::new(
        vec![chunk_obj],
        None,
        vec![empty_model, tf_only],
        Metadata::new(),
    )
    .unwrap();
    let ctrl_ref = store.put_bytes(&ctrl_hdr.to_cbor().unwrap()).unwrap();
    let ctrl_ck = store.checkpoint_by_digest(&ctrl_ref.sha256).unwrap();
    assert_eq!(
        crate::resolve_moss_lora_component(&ctrl_ck).unwrap().name,
        "transformer"
    );
}

#[test]
fn generate_step_yield_gate_preserves_bit_identical_output_and_cancels_cleanly() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use strassen::model::{NoopCallbacks, RunCallbacks};
    use strassen::yield_gate::{StepYieldGate, YieldWaitOutcome};

    let cfg = tiny_config(vec![1]);
    let text_dim = cfg.text_dim;
    let engine = Engine::cpu(SmArch::Sm89);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
    let transformer = MOSSImageTransformer::load(cfg, &loader).unwrap();
    let mut pipe = MossImagePipeline::new(Arc::clone(&engine), transformer, false);
    let dl_ctx = StepCtx::with_engine(Arc::clone(&engine), 4096).unwrap();
    let pe_bytes = f32_to_bf16_bytes(&vec![0.1_f32; 16 * text_dim]);
    let pe = dl_ctx.from_host_bf16(&pe_bytes, [16, text_dim]).unwrap();
    let mut req = MossImageGenerateRequest::text_to_image(32, 32, 3);
    req.prompt_embeds = Some(pe);

    // 1. Baseline unpreempted run.
    let mut noop = NoopCallbacks::new();
    let base_out = pipe.generate(&req, &mut noop).unwrap();
    let base_latents = base_out
        .latents
        .as_ref()
        .expect("generate returns latents")
        .to_host_bytes(&dl_ctx)
        .unwrap();

    struct YieldTriggerCallbacks {
        gate: Arc<StepYieldGate>,
        cancel: Arc<AtomicBool>,
        cancel_while_yielded: bool,
        steps_seen: Arc<AtomicUsize>,
        waiter: Option<std::thread::JoinHandle<YieldWaitOutcome>>,
    }

    impl RunCallbacks for YieldTriggerCallbacks {
        fn on_progress(&mut self, step: usize, _total_steps: usize, _sigma: f64) {
            self.steps_seen.fetch_add(1, Ordering::Relaxed);
            if step == 1 {
                let handle = self.gate.request_yield();
                let gate = Arc::clone(&self.gate);
                let cancel = Arc::clone(&self.cancel);
                let do_cancel = self.cancel_while_yielded;
                self.waiter = Some(std::thread::spawn(move || {
                    let outcome = handle.wait_until_yielded();
                    if do_cancel {
                        cancel.store(true, Ordering::Release);
                        gate.cancel();
                    }
                    handle.release_yield();
                    outcome
                }));
            }
        }

        fn cancel_token(&self) -> Arc<AtomicBool> {
            Arc::clone(&self.cancel)
        }

        fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
            Some(Arc::clone(&self.gate))
        }
    }

    // 2. Preempted run between step 0 and step 1 must produce bit-identical latents.
    let gate = StepYieldGate::new_arc();
    let steps_seen = Arc::new(AtomicUsize::new(0));
    let mut cb_yield = YieldTriggerCallbacks {
        gate: Arc::clone(&gate),
        cancel: Arc::new(AtomicBool::new(false)),
        cancel_while_yielded: false,
        steps_seen: Arc::clone(&steps_seen),
        waiter: None,
    };
    let yield_out = pipe.generate(&req, &mut cb_yield).unwrap();
    let outcome = cb_yield
        .waiter
        .take()
        .expect("step 1 must spawn yield waiter")
        .join()
        .unwrap();
    assert_eq!(
        outcome,
        YieldWaitOutcome::Yielded {
            step_idx: 0,
            freed_vram_bytes: 0,
        }
    );
    assert_eq!(steps_seen.load(Ordering::Relaxed), 3);
    assert_eq!(gate.stats().yield_count, 1);
    assert_eq!(
        yield_out
            .latents
            .as_ref()
            .expect("generate returns latents")
            .to_host_bytes(&dl_ctx)
            .unwrap(),
        base_latents
    );

    // 3. Cancellation while yielded returns `Error::Cancelled` without running steps 2..3.
    let cancel_gate = StepYieldGate::new_arc();
    let cancel_steps = Arc::new(AtomicUsize::new(0));
    let mut cb_cancel = YieldTriggerCallbacks {
        gate: Arc::clone(&cancel_gate),
        cancel: Arc::new(AtomicBool::new(false)),
        cancel_while_yielded: true,
        steps_seen: Arc::clone(&cancel_steps),
        waiter: None,
    };
    let res = pipe.generate(&req, &mut cb_cancel);
    assert!(matches!(res, Err(strassen::Error::Cancelled)));
    let cancel_outcome = cb_cancel
        .waiter
        .take()
        .expect("step 1 must spawn cancel waiter")
        .join()
        .unwrap();
    assert_eq!(
        cancel_outcome,
        YieldWaitOutcome::Yielded {
            step_idx: 0,
            freed_vram_bytes: 0,
        }
    );
    assert_eq!(cancel_steps.load(Ordering::Relaxed), 1);
}
