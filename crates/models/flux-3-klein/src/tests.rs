use std::collections::BTreeMap;
use std::sync::Arc;
use std::thread;

use cozy_plugin_spec::{ImageFormat, MediaKind, ModelOutput, ResolvedStagedMedia, SchemaError, StagedInputs};
use serde_json::json;
use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
use strassen::author::{AuthorError, decode_f32_slice, encode_f32_slice};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ElementwiseOp, ExecBackend, ExecError, HardwareBudget, LiveBackendConfig,
    NodeId, OomStepDownRunner, OpKind, ResidencyMode, VMM_PAGE_GRANULARITY_BYTES, WeightEncoding,
    compile_plan_ladder, verify_schedule,
};
use strassen::models::{BlockGroupKind, DenoiseGeometry, DitArchitecture};
use strassen::nn::{RopeLayout, RopeTable};
use strassen::weights::WeightLoader;
use strassen::{
    DType, Error, QuantLane, SmArch, StepYieldGate, YieldWaitOutcome,
    inspect_header_with_architecture,
};
use strassen_components::vae::{
    SHARED_FLUX2_VAE_RESOURCE_KEY, SharedFlux2VaeHandle, VaeConfig, VaeDecoder, VaeEncoder,
};
use strassen_model::{
    ErasedModelPlugin, LocalRunHarness, ModelError, ModelPlugin, ModelSession, PrepareMeta,
    compare_against_oracle,
};
use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfTensor};

use crate::config::{
    FLUX3_BASE_DEFAULT_GUIDANCE, FLUX3_BASE_DEFAULT_STEPS, FLUX3_DEFAULT_ALPHA,
    FLUX3_MAX_TEXT_TOKENS, FLUX3_PAD_MULTIPLE, FLUX3_TEXT_LAYERS, FLUX3_TEXT_MAX_LAYER,
    FLUX3_TURBO_DEFAULT_STEPS, Flux3AlphaSchedule, Flux3KleinConfig, Flux3KleinModel,
    Flux3KleinRegime, alpha_shift_schedule, flux3_klein_tensor_lane,
    looks_like_flux3_klein_component, padded_text_token_len, parse_family_manifest_json,
    resolve_sampling_plan, truncate_schedule_for_denoise, verify_manifest_bijection,
};
use crate::layout::{
    canvas_box, detect_layout_table, is_finished_layout_caption, prepare_multi_reference_rgb,
    prepare_single_reference_rgb, reconcile_layout_table, reference_canvas,
    resolve_flux3_klein_canvas_dimensions, resolve_flux3_klein_size,
};
use crate::model::{
    compute_nd_rope_tables_f32, derive_manifest_from_author_forward, encode_rope_tables_f32,
    image_position_ids, joint_position_ids, populate_synthetic_klein_weights,
    record_flux3_cached_step_graph, record_flux3_conditions_graph, record_flux3_klein_graph,
    reference_position_ids, synthetic_tensor_values, text_position_ids, timestep_sinusoidal_bf16,
    timestep_sinusoidal_bytes,
};
use crate::plugin::{Flux3KleinPlugin, Flux3KleinSession, flux3_klein_text_encode_request};

const FAMILY_JSON: &str = include_str!("../../../tensorfs-tools/families/flux-3-klein.json");
const MIB: u64 = 1024 * 1024;

fn tiny_config(flow_map: bool) -> Flux3KleinConfig {
    Flux3KleinConfig {
        dim: 32,
        num_heads: 4,
        head_dim: 8,
        mlp_ratio: 2.0,
        in_channels: 16,
        cond_in_channels: 16,
        out_channels: 16,
        joint_attention_dim: 24,
        timestep_channels: 16,
        num_mode_blocks: 2,
        num_single_blocks: 2,
        eps: 1e-6,
        rope_theta: 10_000.0,
        axes_dims_rope: [2, 2, 2, 2],
        flow_map,
    }
}

fn component_from_config(cfg: &Flux3KleinConfig, reverse_tensors: bool) -> Component {
    let model = Flux3KleinModel::new(cfg.clone()).expect("valid config");
    let mut tensors: Vec<TfTensor> = model
        .expected_tensors()
        .into_iter()
        .map(|exp| {
            let len = Dtype::BF16.byte_len(&exp.shape).unwrap();
            TfTensor {
                key: exp.key,
                dtype: Dtype::BF16,
                shape: exp.shape,
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: len,
                }),
            }
        })
        .collect();
    if reverse_tensors {
        tensors.reverse();
    }
    Component {
        name: "transformer".into(),
        class: ClassRef::new("diffusers", "0.37.0", "Flux3Transformer2DModel"),
        config: Config::new(),
        tensors,
        assets: BTreeMap::new(),
        config_file: None,
    }
}

// ============================================================================
// 1. Single-Recording 359/359 & 357/357 Bijection + Record-Time Binding Check
// ============================================================================

#[test]
fn flux3_klein_manifest_bijection_359_and_357_matches_tensorfs_family_100_percent() {
    let canonical_distilled = parse_family_manifest_json(FAMILY_JSON, true).expect("parse 359");
    assert_eq!(canonical_distilled.len(), 359);

    let distilled = Flux3KleinModel::distilled();
    assert_eq!(distilled.family(), "flux3-klein");
    assert_eq!(distilled.variant_name(), "flux-3-klein-distilled");
    assert_eq!(distilled.component_name(), "transformer");

    let exp_distilled = distilled.expected_tensors();
    assert_eq!(exp_distilled.len(), 359);
    assert!(
        exp_distilled.iter().all(|t| !t.key.ends_with(".bias")),
        "FLUX.3 Klein transformer is strictly zero-bias"
    );
    verify_manifest_bijection(&distilled, &canonical_distilled)
        .expect("exact 359/359 bijection for flow_map=true");

    let groups_distilled = distilled.block_groups();
    assert_eq!(groups_distilled.len(), 1 + 43);
    assert_eq!(groups_distilled[0].kind, BlockGroupKind::PinnedShared);
    assert_eq!(groups_distilled[0].tensor_keys.len(), 15);
    assert!(
        groups_distilled[1..]
            .iter()
            .all(|g| g.kind == BlockGroupKind::StreamedBlock && g.tensor_keys.len() == 8)
    );
    let total_grouped_359: usize = groups_distilled.iter().map(|g| g.tensor_keys.len()).sum();
    assert_eq!(total_grouped_359, 359);

    // flow_map = false -> exact 357/357 bijection (omitting optional target_timestep_embedder.*)
    let canonical_base = parse_family_manifest_json(FAMILY_JSON, false).expect("parse 357");
    assert_eq!(canonical_base.len(), 357);

    let base = Flux3KleinModel::base();
    assert_eq!(base.variant_name(), "flux-3-klein-base");
    let exp_base = base.expected_tensors();
    assert_eq!(exp_base.len(), 357);
    assert!(
        exp_base
            .iter()
            .all(|t| !t.key.starts_with("target_timestep_embedder."))
    );
    verify_manifest_bijection(&base, &canonical_base)
        .expect("exact 357/357 bijection for flow_map=false");

    let groups_base = base.block_groups();
    assert_eq!(groups_base.len(), 1 + 43);
    assert_eq!(groups_base[0].tensor_keys.len(), 13);
    let total_grouped_357: usize = groups_base.iter().map(|g| g.tensor_keys.len()).sum();
    assert_eq!(total_grouped_357, 357);
}

#[test]
fn single_projection_shape_mismatch_refuses_at_record_time_before_launch() {
    let cfg = tiny_config(true);
    let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let mut resolver =
        populate_synthetic_klein_weights(&cfg, 7, DType::F32, &mut backend).unwrap();
    // Corrupt one projection shape (`single_transformer_blocks.0.attn.to_q.weight`): [32, 16] != [32, 32].
    resolver
        .insert_shaped(
            "model",
            "single_transformer_blocks.0.attn.to_q.weight",
            vec![cfg.dim, cfg.dim / 2],
            WeightEncoding::F32,
        )
        .unwrap();

    let err = record_flux3_klein_graph(&cfg, 4, 2, 0, DType::F32, &resolver)
        .expect_err("corrupted projection shape must refuse during Net::record");
    assert!(matches!(
        err,
        AuthorError::WeightShapeMismatch {
            ref key,
            ref expected,
            ref actual,
            ..
        } if key == "single_transformer_blocks.0.attn.to_q.weight"
            && expected == &[cfg.dim, cfg.dim]
            && actual == &[cfg.dim, cfg.dim / 2]
    ));
}

/// BF16 graphs round once where the deleted v1 path did: AdaLN is fused into every consumer
/// (`fused_adaln_layernorm`: F32 LN and `1 + scale`) and `x + gate * y` is F32 with one cast back.
#[test]
fn bf16_adaln_and_gated_residual_round_once_like_v1() {
    for ref_tokens in [0usize, 2] {
        let cfg = tiny_config(true);
        let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
        let resolver = populate_synthetic_klein_weights(&cfg, 7, DType::Bf16, &mut backend).unwrap();
        let graph = record_flux3_klein_graph(&cfg, 4, 2, ref_tokens, DType::Bf16, &resolver).unwrap();
        let out_dtype = |n: &strassen::exec::OpNode| graph.value_desc(n.outputs[0]).unwrap().dtype;

        let mut modulated = 0usize;
        let mut bf16_casts = 0usize;
        for node in &graph.nodes {
            match &node.op {
                OpKind::LayerNorm { .. } => panic!("unfused LayerNorm {} rounds AdaLN to BF16", node.name),
                OpKind::ModulateLinear { .. } => modulated += 1,
                OpKind::Elementwise(ElementwiseOp::Mul) => {
                    assert_eq!(out_dtype(node), DType::F32, "{} multiplies in BF16", node.name);
                }
                OpKind::Cast { target: DType::Bf16 } => bf16_casts += 1,
                _ => {}
            }
        }
        assert_eq!(modulated, 4 * graph.blocks.len() + 1, "q/k/v/linear_in per block + proj_out head");
        assert_eq!(bf16_casts, graph.blocks.len(), "one rounding per gated residual");

        let head = graph.nodes.iter().find(|n| n.outputs.contains(&graph.outputs[0])).unwrap();
        assert!(matches!(&head.op, OpKind::ModulateLinear { weight, .. } if weight.key == "proj_out.weight"));
    }
}

#[test]
fn from_component_and_detector_classify_base_distilled_and_custom_in_any_order() {
    let custom = tiny_config(true);
    for expected in [Flux3KleinConfig::distilled(), Flux3KleinConfig::base(), custom] {
        for reversed in [false, true] {
            let comp = component_from_config(&expected, reversed);
            assert!(looks_like_flux3_klein_component(&comp));
            let inferred = Flux3KleinConfig::from_component(&comp).expect("infer config");
            assert_eq!(inferred, expected, "mismatch reversed={reversed}");
        }
    }

    let empty_comp = Component {
        name: "transformer".into(),
        class: ClassRef::new("diffusers", "0.37.0", "Flux2Transformer2DModel"),
        config: Config::new(),
        tensors: Vec::new(),
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert!(!looks_like_flux3_klein_component(&empty_comp));
}

#[test]
fn quantize_policy_and_inspect_plan_work_across_all_lanes() {
    use tensorfs::format::{Encoding, Header, Metadata, ObjectRef, Part, Value};

    assert_eq!(
        flux3_klein_tensor_lane(QuantLane::Nvfp4, "x_embedders.image.weight"),
        QuantLane::Bf16
    );
    assert_eq!(
        flux3_klein_tensor_lane(QuantLane::Nvfp4, "timestep_embedder.linear_1.weight"),
        QuantLane::Bf16
    );
    assert_eq!(
        flux3_klein_tensor_lane(QuantLane::Nvfp4, "target_timestep_embedder.linear_2.weight"),
        QuantLane::Bf16
    );
    assert_eq!(
        flux3_klein_tensor_lane(QuantLane::Nvfp4, "proj_out.weight"),
        QuantLane::Bf16
    );
    assert_eq!(
        flux3_klein_tensor_lane(QuantLane::Nvfp4, "mode_blocks.image.0.attn.norm_q.weight"),
        QuantLane::Bf16
    );
    assert_eq!(
        flux3_klein_tensor_lane(QuantLane::Nvfp4, "context_embedder.weight"),
        QuantLane::Int8ConvRot
    );
    assert_eq!(
        flux3_klein_tensor_lane(
            QuantLane::W4A8ConvRot,
            "early_stream_modulations.image.linear.weight"
        ),
        QuantLane::Int8ConvRot
    );
    assert_eq!(
        flux3_klein_tensor_lane(QuantLane::SvdqNvfp4, "norm_out.linear.weight"),
        QuantLane::Int8ConvRot
    );
    assert_eq!(
        flux3_klein_tensor_lane(QuantLane::Nvfp4, "mode_blocks.image.0.attn.to_q.weight"),
        QuantLane::Nvfp4
    );
    assert_eq!(
        flux3_klein_tensor_lane(
            QuantLane::W4A8ConvRot,
            "single_transformer_blocks.12.ff.linear_in.weight"
        ),
        QuantLane::W4A8ConvRot
    );

    fn align_chunk(offset: u64) -> u64 {
        let align = tensorfs::format::ALIGN;
        (offset + align - 1) & !(align - 1)
    }
    let model = Flux3KleinModel::distilled();
    let mut cursor = 0u64;
    let mut tensors = Vec::new();
    for exp in model.expected_tensors() {
        let eff = flux3_klein_tensor_lane(QuantLane::Int8ConvRot, &exp.key);
        let tensor = if eff == QuantLane::Int8ConvRot {
            let rows = exp.shape[0];
            cursor = align_chunk(cursor);
            let w_len = Dtype::I8.byte_len(&exp.shape).unwrap();
            let w_part = Part {
                role: "weight".into(),
                dtype: Dtype::I8,
                shape: exp.shape.clone(),
                chunk: 0,
                offset: cursor,
                length: w_len,
            };
            cursor = align_chunk(cursor + w_len);
            let s_len = Dtype::F32.byte_len(&[rows]).unwrap();
            let s_part = Part {
                role: "scale".into(),
                dtype: Dtype::F32,
                shape: vec![rows],
                chunk: 0,
                offset: cursor,
                length: s_len,
            };
            cursor += s_len;
            let mut params = Metadata::new();
            params.insert("rotation".into(), Value::Str("kron_regular_h4".into()));
            params.insert("rotation_size".into(), Value::Int(256));
            TfTensor {
                key: exp.key,
                dtype: Dtype::BF16,
                shape: exp.shape,
                body: Body::Encoded {
                    encoding: Encoding {
                        scheme: "int8.convrot".into(),
                        params,
                    },
                    parts: vec![w_part, s_part],
                },
            }
        } else {
            cursor = align_chunk(cursor);
            let len = Dtype::BF16.byte_len(&exp.shape).unwrap();
            let loc = Location {
                chunk: 0,
                offset: cursor,
                length: len,
            };
            cursor += len;
            TfTensor {
                key: exp.key,
                dtype: Dtype::BF16,
                shape: exp.shape,
                body: Body::Data(loc),
            }
        };
        tensors.push(tensor);
    }
    cursor = align_chunk(cursor);
    let comp = Component {
        name: "transformer".into(),
        class: ClassRef::new("diffusers", "0.37.0", "Flux3Transformer2DModel"),
        config: Config::new(),
        tensors,
        assets: BTreeMap::new(),
        config_file: None,
    };
    let header = Header::new(
        vec![ObjectRef {
            sha256: "a".repeat(64),
            length: cursor,
        }],
        None,
        vec![comp],
        Metadata::new(),
    )
    .expect("valid header");
    let geom = DenoiseGeometry::image_1024();
    let report = inspect_header_with_architecture(
        &header,
        &model,
        24 * 1024 * 1024 * 1024,
        geom,
        16,
        true,
        SmArch::Sm89,
    )
    .expect("inspect FLUX.3 Klein plan");
    assert_eq!(report.family, "flux3-klein");
    assert_eq!(report.total_tensors, 359);
    assert_eq!(report.block_count, 43);
    assert!(report.max_block_bytes > 0);
    assert!(report.recommended_lookahead_depth >= 1);
}

// ============================================================================
// 2. D8 4081 -> 4096 Padding, 4D RoPE Packing Parity & Alpha Schedule
// ============================================================================

#[test]
fn klein_4081_to_4096_padding_and_text_encode_request_semantics() {
    assert_eq!(FLUX3_PAD_MULTIPLE, 80);
    assert_eq!(FLUX3_MAX_TEXT_TOKENS, 4096);
    assert_eq!(padded_text_token_len(0), 80);
    assert_eq!(padded_text_token_len(1), 80);
    assert_eq!(padded_text_token_len(80), 80);
    assert_eq!(padded_text_token_len(81), 160);
    assert_eq!(padded_text_token_len(4080), 4080);
    // Exact D8 clamp: 4081 would round up to 4160, clamped to 4096!
    assert_eq!(padded_text_token_len(4081), 4096);
    assert_eq!(padded_text_token_len(4095), 4096);
    assert_eq!(padded_text_token_len(4096), 4096);
    assert_eq!(padded_text_token_len(5000), 4096);

    let req = flux3_klein_text_encode_request("alpine sunrise", Some(20_480));
    assert_eq!(req.max_tokens, 4096);
    assert_eq!(req.pad_multiple, Some(80));
    assert_eq!(req.max_layer, Some(FLUX3_TEXT_MAX_LAYER));
    assert_eq!(
        req.layer_indices,
        FLUX3_TEXT_LAYERS.iter().map(|&l| l as i32).collect::<Vec<_>>()
    );
    assert_eq!(req.expected_hidden_dim, Some(20_480));
    assert!(req.hf_hidden_state_index);
    assert!(req.concat_layers);
    assert!(!req.add_special_tokens);
    assert!(req.parse_special);
}

#[test]
fn rope_4d_position_ids_and_tables_match_bfl_half_step_and_multi_ref_packing() {
    let img = image_position_ids(2, 3);
    assert_eq!(
        img,
        vec![
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.5, 0.0, 0.0],
            [0.0, 0.5, 0.5, 0.0],
            [0.0, 0.5, 1.0, 0.0],
        ]
    );

    let ref0 = reference_position_ids(2, 2, 0);
    assert_eq!(
        ref0,
        vec![
            [0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 0.5, -1.0],
            [0.0, 0.5, 0.0, -1.0],
            [0.0, 0.5, 0.5, -1.0],
        ]
    );
    let ref1 = reference_position_ids(1, 2, 1);
    assert_eq!(ref1, vec![[0.0, 0.0, 0.0, -2.0], [0.0, 0.0, 0.5, -2.0]]);

    let txt = text_position_ids(3);
    assert_eq!(
        txt,
        vec![
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 2.0],
        ]
    );

    // Joint layout is strictly [image, text, ref_0, ref_1]
    let joint = joint_position_ids(1, 2, 2, &[(1, 1), (1, 1)]);
    assert_eq!(
        joint,
        vec![
            vec![0.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.5, 0.0],
            vec![0.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0],
            vec![0.0, 0.0, 0.0, -1.0],
            vec![0.0, 0.0, 0.0, -2.0],
        ]
    );

    // Verify pure-Rust `compute_nd_rope_tables_f32` matches `RopeTable::from_nd_axes` bit-for-bit.
    let axes = [2, 2, 2, 2];
    let (cos_ours, sin_ours) = compute_nd_rope_tables_f32(&joint, &axes, 10_000.0).unwrap();
    let ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 1024 * 1024).unwrap();
    let ref_rope =
        RopeTable::from_nd_axes(&ctx, &joint, &axes, 10_000.0, RopeLayout::Interleaved).unwrap();
    assert_eq!(cos_ours, ctx.to_host_f32(ref_rope.cos()).unwrap());
    assert_eq!(sin_ours, ctx.to_host_f32(ref_rope.sin()).unwrap());
}

#[test]
fn sampling_plans_match_base_and_distilled_endpoints() {
    let base_plan = resolve_sampling_plan(&Flux3KleinConfig::base(), None, None);
    assert_eq!(base_plan.regime, Flux3KleinRegime::Base);
    assert_eq!(base_plan.steps, FLUX3_BASE_DEFAULT_STEPS);
    assert_eq!(base_plan.guidance, Some(FLUX3_BASE_DEFAULT_GUIDANCE));
    assert!(base_plan.use_cfg);
    assert!(base_plan.use_condition_cache);
    assert!(!base_plan.use_flow_map);
    assert!(base_plan.warnings.is_empty());

    let turbo_plan = resolve_sampling_plan(&Flux3KleinConfig::distilled(), None, Some(4.0));
    assert_eq!(turbo_plan.regime, Flux3KleinRegime::Distilled);
    assert_eq!(turbo_plan.steps, FLUX3_TURBO_DEFAULT_STEPS);
    assert_eq!(turbo_plan.guidance, None);
    assert!(!turbo_plan.use_cfg);
    assert!(!turbo_plan.use_condition_cache);
    assert!(turbo_plan.use_flow_map);
    assert_eq!(turbo_plan.warnings.len(), 1);

    let full_sched = Flux3AlphaSchedule::new(FLUX3_DEFAULT_ALPHA).sigmas(16);
    assert_eq!(full_sched, Flux3AlphaSchedule::default().sigmas(16));
    assert_eq!(full_sched, alpha_shift_schedule(16, FLUX3_DEFAULT_ALPHA));
    assert_eq!(full_sched.len(), 17);
    assert_eq!(full_sched[0], 1.0);
    assert_eq!(*full_sched.last().unwrap(), 0.0);
    let expected_head = [
        1.0_f64,
        0.995_850_622_406_639,
        0.991_150_442_477_876_1,
        0.985_781_990_521_327,
        0.979_591_836_734_693_9,
    ];
    for (i, &want) in expected_head.iter().enumerate() {
        assert!((full_sched[i] - want).abs() < 1e-12);
    }
    assert!((full_sched[14] - 0.695_652_173_913_043_5).abs() < 1e-12);
    assert!((full_sched[15] - 0.516_129_032_258_064_5).abs() < 1e-12);

    let trunc = truncate_schedule_for_denoise(&full_sched, 0.6).expect("truncate");
    assert_eq!(trunc[0], 0.6);
    assert_eq!(*trunc.last().unwrap(), 0.0);
    assert!(trunc.windows(2).all(|w| w[0] > w[1]));
}

// ============================================================================
// 3. Independent Pure-Rust Eager Reference vs `strassen::author` + `LiveExecBackend`
//    (Exact Numerical Parity for Base, Distilled, 0-Ref, Multi-Ref, & Cached Conditions)
// ============================================================================

fn ref_linear(x: &[f32], w: &[f32], rows: usize, in_f: usize, out_f: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * out_f];
    for r in 0..rows {
        for c in 0..out_f {
            let mut acc = 0.0_f32;
            for k in 0..in_f {
                acc += x[r * in_f + k] * w[c * in_f + k];
            }
            out[r * out_f + c] = acc;
        }
    }
    out
}

fn ref_silu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v / (1.0_f32 + (-v).exp())).collect()
}

fn ref_ln_modulate(x: &[f32], shift: &[f32], scale: &[f32], seq: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; seq * d];
    for s in 0..seq {
        let base = s * d;
        let mean: f32 = x[base..base + d].iter().sum::<f32>() / (d as f32);
        let var: f32 = x[base..base + d].iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
        let inv_std = 1.0_f32 / (var + eps).sqrt();
        for c in 0..d {
            let ln = (x[base + c] - mean) * inv_std;
            out[base + c] = ln * (1.0_f32 + scale[c]) + shift[c];
        }
    }
    out
}

fn ref_head_rmsnorm_rope(
    x: &[f32],
    w: &[f32],
    cos: &[f32],
    sin: &[f32],
    seq: usize,
    heads: usize,
    hd: usize,
    eps: f32,
) -> Vec<f32> {
    let half = hd / 2;
    let mut out = vec![0.0_f32; seq * heads * hd];
    let mut normed = vec![0.0_f32; hd];
    for s in 0..seq {
        for h in 0..heads {
            let base = (s * heads + h) * hd;
            let sq: f32 = x[base..base + hd].iter().map(|&v| v * v).sum();
            let inv = 1.0_f32 / (sq / (hd as f32) + eps).sqrt();
            for d in 0..hd {
                normed[d] = x[base + d] * inv * w[d];
            }
            for i in 0..half {
                let cv = cos[s * half + i];
                let sv = sin[s * half + i];
                out[base + 2 * i] = normed[2 * i] * cv - normed[2 * i + 1] * sv;
                out[base + 2 * i + 1] = normed[2 * i] * sv + normed[2 * i + 1] * cv;
            }
        }
    }
    out
}

fn ref_sdpa(q: &[f32], k: &[f32], v: &[f32], seq: usize, heads: usize, hd: usize) -> Vec<f32> {
    let scale = 1.0_f32 / (hd as f32).sqrt();
    let mut out = vec![0.0_f32; seq * heads * hd];
    let mut scores = vec![0.0_f32; seq];
    for h in 0..heads {
        for qi in 0..seq {
            let qb = (qi * heads + h) * hd;
            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..seq {
                let kb = (ki * heads + h) * hd;
                let dot: f32 = (0..hd).map(|d| q[qb + d] * k[kb + d]).sum();
                scores[ki] = dot * scale;
                max_s = max_s.max(scores[ki]);
            }
            let mut sum_e = 0.0_f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            for d in 0..hd {
                let mut acc = 0.0_f32;
                for ki in 0..seq {
                    acc += (scores[ki] / sum_e) * v[(ki * heads + h) * hd + d];
                }
                out[qb + d] = acc;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn ref_klein_block(
    w: &BTreeMap<String, Vec<f32>>,
    prefix: &str,
    x: &[f32],
    segments: &[(usize, usize, &[f32])],
    cos: &[f32],
    sin: &[f32],
    cfg: &Flux3KleinConfig,
) -> Vec<f32> {
    let d = cfg.dim;
    let ff = cfg.ff_inner_dim();
    let seq = x.len() / d;
    let mut normed = vec![0.0_f32; seq * d];
    for &(off, len, mod_row) in segments {
        if len == 0 {
            continue;
        }
        let n_seg = ref_ln_modulate(
            &x[off * d..(off + len) * d],
            &mod_row[0..d],
            &mod_row[d..2 * d],
            len,
            d,
            cfg.eps,
        );
        normed[off * d..(off + len) * d].copy_from_slice(&n_seg);
    }

    let q_raw = ref_linear(&normed, &w[&format!("{prefix}.attn.to_q.weight")], seq, d, d);
    let k_raw = ref_linear(&normed, &w[&format!("{prefix}.attn.to_k.weight")], seq, d, d);
    let v = ref_linear(&normed, &w[&format!("{prefix}.attn.to_v.weight")], seq, d, d);
    let q = ref_head_rmsnorm_rope(
        &q_raw,
        &w[&format!("{prefix}.attn.norm_q.weight")],
        cos,
        sin,
        seq,
        cfg.num_heads,
        cfg.head_dim,
        cfg.eps,
    );
    let k = ref_head_rmsnorm_rope(
        &k_raw,
        &w[&format!("{prefix}.attn.norm_k.weight")],
        cos,
        sin,
        seq,
        cfg.num_heads,
        cfg.head_dim,
        cfg.eps,
    );
    let attn = ref_sdpa(&q, &k, &v, seq, cfg.num_heads, cfg.head_dim);
    let attn_out = ref_linear(&attn, &w[&format!("{prefix}.attn.to_out.0.weight")], seq, d, d);

    let h_ff = ref_linear(&normed, &w[&format!("{prefix}.ff.linear_in.weight")], seq, d, 2 * ff);
    let mut act = vec![0.0_f32; seq * ff];
    for s in 0..seq {
        for i in 0..ff {
            let g = h_ff[s * 2 * ff + i];
            let u = h_ff[s * 2 * ff + ff + i];
            act[s * ff + i] = (g / (1.0_f32 + (-g).exp())) * u;
        }
    }
    let ff_out = ref_linear(&act, &w[&format!("{prefix}.ff.linear_out.weight")], seq, ff, d);

    let mut out = x.to_vec();
    for &(off, len, mod_row) in segments {
        let gate = &mod_row[2 * d..3 * d];
        for s in off..(off + len) {
            for c in 0..d {
                out[s * d + c] += gate[c] * (attn_out[s * d + c] + ff_out[s * d + c]);
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn ref_klein_forward(
    w: &BTreeMap<String, Vec<f32>>,
    cfg: &Flux3KleinConfig,
    latent: &[f32],
    text: &[f32],
    t_sin: &[f32],
    t_zero_sin: &[f32],
    t_target_sin: Option<&[f32]>,
    ref_latents: Option<&[f32]>,
    cos_joint: &[f32],
    sin_joint: &[f32],
) -> Vec<f32> {
    let d = cfg.dim;
    let td = cfg.timestep_channels;
    let half = cfg.head_dim / 2;
    let img_tokens = latent.len() / cfg.in_channels;
    let txt_tokens = text.len() / cfg.joint_attention_dim;
    let ref_tokens = ref_latents.map_or(0, |r| r.len() / cfg.cond_in_channels);

    let embed_t = |t: &[f32]| -> Vec<f32> {
        let h1 = ref_silu(&ref_linear(t, &w["timestep_embedder.linear_1.weight"], 1, td, d));
        let mut emb = ref_linear(&h1, &w["timestep_embedder.linear_2.weight"], 1, d, d);
        if let Some(tt) = t_target_sin {
            let th1 = ref_silu(&ref_linear(
                tt,
                &w["target_timestep_embedder.linear_1.weight"],
                1,
                td,
                d,
            ));
            let te = ref_linear(&th1, &w["target_timestep_embedder.linear_2.weight"], 1, d, d);
            for (a, b) in emb.iter_mut().zip(te.iter()) {
                *a += *b;
            }
        }
        ref_silu(&emb)
    };

    let img_act = embed_t(t_sin);
    let cond_act = embed_t(t_zero_sin);
    let early_mod_img = ref_linear(&img_act, &w["early_stream_modulations.image.linear.weight"], 1, d, 3 * d);
    let single_mod_img = ref_linear(&img_act, &w["single_stream_modulations.image.linear.weight"], 1, d, 3 * d);
    let mod_final = ref_linear(&img_act, &w["norm_out.linear.weight"], 1, d, 2 * d);
    let early_mod_txt = ref_linear(&cond_act, &w["early_stream_modulations.txt.linear.weight"], 1, d, 3 * d);
    let single_mod_txt = ref_linear(&cond_act, &w["single_stream_modulations.txt.linear.weight"], 1, d, 3 * d);

    let mut img_h = ref_linear(latent, &w["x_embedders.image.weight"], img_tokens, cfg.in_channels, d);
    let mut txt_h = ref_linear(text, &w["context_embedder.weight"], txt_tokens, cfg.joint_attention_dim, d);

    for i in 0..cfg.num_mode_blocks {
        img_h = ref_klein_block(
            w,
            &format!("mode_blocks.image.{i}"),
            &img_h,
            &[(0, img_tokens, &early_mod_img)],
            &cos_joint[0..img_tokens * half],
            &sin_joint[0..img_tokens * half],
            cfg,
        );
    }

    let ref_bundle = if let Some(ref_lat) = ref_latents {
        let early_mod_ref = ref_linear(
            &cond_act,
            &w["early_stream_modulations.image_cond.linear.weight"],
            1,
            d,
            3 * d,
        );
        let single_mod_ref = ref_linear(
            &cond_act,
            &w["single_stream_modulations.image_cond.linear.weight"],
            1,
            d,
            3 * d,
        );
        let mut ref_h = ref_linear(
            ref_lat,
            &w["x_embedders.image_cond.weight"],
            ref_tokens,
            cfg.cond_in_channels,
            d,
        );
        let ref_start = (img_tokens + txt_tokens) * half;
        let ref_end = ref_start + ref_tokens * half;
        for i in 0..cfg.num_mode_blocks {
            ref_h = ref_klein_block(
                w,
                &format!("mode_blocks.image_cond.{i}"),
                &ref_h,
                &[(0, ref_tokens, &early_mod_ref)],
                &cos_joint[ref_start..ref_end],
                &sin_joint[ref_start..ref_end],
                cfg,
            );
        }
        Some((ref_h, single_mod_ref))
    } else {
        None
    };

    let txt_start = img_tokens * half;
    let txt_end = txt_start + txt_tokens * half;
    for i in 0..cfg.num_mode_blocks {
        txt_h = ref_klein_block(
            w,
            &format!("txt_mode_blocks.{i}"),
            &txt_h,
            &[(0, txt_tokens, &early_mod_txt)],
            &cos_joint[txt_start..txt_end],
            &sin_joint[txt_start..txt_end],
            cfg,
        );
    }

    let mut joint = Vec::with_capacity((img_tokens + txt_tokens + ref_tokens) * d);
    joint.extend_from_slice(&img_h);
    joint.extend_from_slice(&txt_h);
    if let Some((ref rh, _)) = ref_bundle {
        joint.extend_from_slice(rh);
    }

    for i in 0..cfg.num_single_blocks {
        if let Some((_, ref single_mod_ref)) = ref_bundle {
            joint = ref_klein_block(
                w,
                &format!("single_transformer_blocks.{i}"),
                &joint,
                &[
                    (0, img_tokens, &single_mod_img),
                    (img_tokens, txt_tokens, &single_mod_txt),
                    (img_tokens + txt_tokens, ref_tokens, single_mod_ref),
                ],
                cos_joint,
                sin_joint,
                cfg,
            );
        } else {
            joint = ref_klein_block(
                w,
                &format!("single_transformer_blocks.{i}"),
                &joint,
                &[
                    (0, img_tokens, &single_mod_img),
                    (img_tokens, txt_tokens, &single_mod_txt),
                ],
                cos_joint,
                sin_joint,
                cfg,
            );
        }
    }

    // Diffusers `AdaLayerNormContinuous`: (scale, shift).
    let final_mod = ref_ln_modulate(
        &joint[0..img_tokens * d],
        &mod_final[d..2 * d],
        &mod_final[0..d],
        img_tokens,
        d,
        cfg.eps,
    );
    ref_linear(&final_mod, &w["proj_out.weight"], img_tokens, d, cfg.out_channels)
}

fn synthetic_f32_weight_map(cfg: &Flux3KleinConfig, seed: u64) -> BTreeMap<String, Vec<f32>> {
    let (tensors, _) = derive_manifest_from_author_forward(cfg).unwrap();
    tensors
        .iter()
        .enumerate()
        .map(|(t_idx, exp)| {
            let numel: usize = exp.shape.iter().map(|&d| d as usize).product();
            (exp.key.clone(), synthetic_tensor_values(&exp.key, t_idx, numel, seed))
        })
        .collect()
}

#[test]
fn author_forward_matches_independent_eager_reference_base_distilled_and_multi_ref() {
    for flow_map in [true, false] {
        for ref_grids in [&[][..], &[(1u32, 2u32), (1u32, 1u32)][..]] {
            let cfg = tiny_config(flow_map);
            let (rows, cols) = (2u32, 2u32);
            let img_tokens = (rows * cols) as usize;
            let txt_tokens = 3usize;
            let ref_tokens: usize = ref_grids.iter().map(|&(r, c)| (r * c) as usize).sum();

            let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
            let resolver =
                populate_synthetic_klein_weights(&cfg, 19, DType::F32, &mut backend).unwrap();
            let ref_weights = synthetic_f32_weight_map(&cfg, 19);

            let latent: Vec<f32> = (0..img_tokens * cfg.in_channels)
                .map(|i| ((i as f32) * 0.13).sin() * 0.5)
                .collect();
            let text: Vec<f32> = (0..txt_tokens * cfg.joint_attention_dim)
                .map(|i| ((i as f32) * 0.07).cos() * 0.4)
                .collect();
            let ref_lat: Option<Vec<f32>> = (ref_tokens > 0).then(|| {
                (0..ref_tokens * cfg.cond_in_channels)
                    .map(|i| ((i as f32) * 0.19).sin() * 0.3)
                    .collect()
            });

            let positions = joint_position_ids(rows, cols, txt_tokens, ref_grids);
            let (cos_f32, sin_f32) =
                compute_nd_rope_tables_f32(&positions, &cfg.axes_dims_rope, cfg.rope_theta).unwrap();
            let (cos_bytes, sin_bytes) =
                encode_rope_tables_f32(&positions, &cfg.axes_dims_rope, cfg.rope_theta).unwrap();

            let t_sin_bytes =
                timestep_sinusoidal_bytes(0.75, cfg.timestep_channels, DType::F32).unwrap();
            let t_zero_bytes =
                timestep_sinusoidal_bytes(0.0, cfg.timestep_channels, DType::F32).unwrap();
            let t_target_bytes = flow_map
                .then(|| timestep_sinusoidal_bytes(0.5, cfg.timestep_channels, DType::F32).unwrap());

            let t_sin_f32 = decode_f32_slice(&t_sin_bytes, DType::F32).unwrap();
            let t_zero_f32 = decode_f32_slice(&t_zero_bytes, DType::F32).unwrap();
            let t_target_f32 = t_target_bytes
                .as_ref()
                .map(|b| decode_f32_slice(b, DType::F32).unwrap());

            let expected = ref_klein_forward(
                &ref_weights,
                &cfg,
                &latent,
                &text,
                &t_sin_f32,
                &t_zero_f32,
                t_target_f32.as_deref(),
                ref_lat.as_deref(),
                &cos_f32,
                &sin_f32,
            );

            let graph = record_flux3_klein_graph(
                &cfg,
                img_tokens,
                txt_tokens,
                ref_tokens,
                DType::F32,
                &resolver,
            )
            .unwrap();
            let budget = HardwareBudget {
                usable_vram_bytes: 256 * MIB,
                vram_cap_bytes: None,
                pcie_h2d_gbps: 25.0,
                steps: 1,
                block_compute_ms_hint: 5.0,
            };
            let ladder = compile_plan_ladder(&graph, backend.target(), &budget).unwrap();
            verify_schedule(&graph, ladder.primary().unwrap()).unwrap();

            let mut ordered = vec![
                encode_f32_slice(&latent, DType::F32).unwrap(),
                encode_f32_slice(&text, DType::F32).unwrap(),
                t_sin_bytes.clone(),
                t_zero_bytes.clone(),
                cos_bytes.clone(),
                sin_bytes.clone(),
            ];
            if let Some(tt) = t_target_bytes {
                ordered.push(tt);
            }
            if let Some(ref rl) = ref_lat {
                ordered.push(encode_f32_slice(rl, DType::F32).unwrap());
            }
            let mut inputs = BTreeMap::new();
            for (&vid, b) in graph.inputs.iter().zip(ordered) {
                inputs.insert(vid, b);
            }
            let (out, receipt) =
                OomStepDownRunner::run(&graph, &ladder, &mut backend, &inputs).unwrap();
            assert_eq!(out.allocations_during_run, 0);
            assert_eq!(receipt.winning_mode, ResidencyMode::FullResident);
            let actual = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::F32).unwrap();

            let max_err = actual
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-4,
                "flow_map={flow_map} ref_tokens={ref_tokens}: author forward diverged from eager ref (max_err={max_err})"
            );

            // For Base (`flow_map = false`), cached-condition split must match full forward bit-for-bit!
            if !flow_map {
                let half_bytes = (cfg.head_dim / 2) * 4;
                let txt_start = img_tokens * half_bytes;
                let txt_end = (img_tokens + txt_tokens) * half_bytes;
                let ref_end = (img_tokens + txt_tokens + ref_tokens) * half_bytes;

                let cond_g = record_flux3_conditions_graph(
                    &cfg,
                    txt_tokens,
                    ref_tokens,
                    DType::F32,
                    &resolver,
                )
                .unwrap();
                let cond_l = compile_plan_ladder(&cond_g, backend.target(), &budget).unwrap();
                let mut cond_ord = vec![
                    t_zero_bytes,
                    encode_f32_slice(&text, DType::F32).unwrap(),
                    cos_bytes[txt_start..txt_end].to_vec(),
                    sin_bytes[txt_start..txt_end].to_vec(),
                ];
                if let Some(ref rl) = ref_lat {
                    cond_ord.push(encode_f32_slice(rl, DType::F32).unwrap());
                    cond_ord.push(cos_bytes[txt_end..ref_end].to_vec());
                    cond_ord.push(sin_bytes[txt_end..ref_end].to_vec());
                }
                let mut cond_in = BTreeMap::new();
                for (&vid, b) in cond_g.inputs.iter().zip(cond_ord) {
                    cond_in.insert(vid, b);
                }
                let (cond_out, _) =
                    OomStepDownRunner::run(&cond_g, &cond_l, &mut backend, &cond_in).unwrap();
                assert_eq!(cond_out.allocations_during_run, 0);

                let step_g = record_flux3_cached_step_graph(
                    &cfg,
                    img_tokens,
                    txt_tokens,
                    ref_tokens,
                    DType::F32,
                    &resolver,
                )
                .unwrap();
                let step_l = compile_plan_ladder(&step_g, backend.target(), &budget).unwrap();
                let mut step_ord = vec![
                    encode_f32_slice(&latent, DType::F32).unwrap(),
                    t_sin_bytes,
                    cond_out.outputs[&cond_g.outputs[0]].clone(),
                    cond_out.outputs[&cond_g.outputs[1]].clone(),
                    cos_bytes,
                    sin_bytes,
                ];
                if ref_tokens > 0 {
                    step_ord.push(cond_out.outputs[&cond_g.outputs[2]].clone());
                    step_ord.push(cond_out.outputs[&cond_g.outputs[3]].clone());
                }
                let mut step_in = BTreeMap::new();
                for (&vid, b) in step_g.inputs.iter().zip(step_ord) {
                    step_in.insert(vid, b);
                }
                let (step_out, _) =
                    OomStepDownRunner::run(&step_g, &step_l, &mut backend, &step_in).unwrap();
                assert_eq!(step_out.allocations_during_run, 0);
                assert_eq!(
                    step_out.outputs[&step_g.outputs[0]],
                    out.outputs[&graph.outputs[0]],
                    "Base cached-condition split must be bit-identical to full single-recording forward"
                );
            }
        }
    }
}

// ============================================================================
// 4. Residency Regimes, Zero Unplanned Allocations, & OOM Step-Down Parity
// ============================================================================

#[test]
fn author_residency_ladder_zero_allocs_and_oom_stepdown_bit_identical() {
    // 2 mode blocks (2 img + 2 txt) + 2 single blocks = 6 streamed blocks + pinned shared.
    let cfg = tiny_config(true);
    let (img_tokens, txt_tokens) = (4usize, 2usize);
    let positions = joint_position_ids(2, 2, txt_tokens, &[]);
    let (cos_bytes, sin_bytes) =
        encode_rope_tables_f32(&positions, &cfg.axes_dims_rope, cfg.rope_theta).unwrap();
    let latent_bytes = encode_f32_slice(&vec![0.15_f32; img_tokens * cfg.in_channels], DType::Bf16).unwrap();
    let text_bytes =
        encode_f32_slice(&vec![0.05_f32; txt_tokens * cfg.joint_attention_dim], DType::Bf16).unwrap();
    let t_sin = timestep_sinusoidal_bf16(0.8, cfg.timestep_channels).unwrap();
    let t_zero = timestep_sinusoidal_bf16(0.0, cfg.timestep_channels).unwrap();
    let t_target = timestep_sinusoidal_bf16(0.6, cfg.timestep_channels).unwrap();

    let mut backend_full = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let resolver =
        populate_synthetic_klein_weights(&cfg, 31, DType::Bf16, &mut backend_full).unwrap();
    let graph = record_flux3_klein_graph(&cfg, img_tokens, txt_tokens, 0, DType::Bf16, &resolver).unwrap();
    assert_eq!(graph.blocks.len(), 2 * cfg.num_mode_blocks + cfg.num_single_blocks);

    let mut inputs = BTreeMap::new();
    for (&vid, b) in graph.inputs.iter().zip([
        latent_bytes,
        text_bytes,
        t_sin,
        t_zero,
        cos_bytes,
        sin_bytes,
        t_target,
    ]) {
        inputs.insert(vid, b);
    }

    // 1. Generous budget -> FullResident; warm 2nd call moves 0 B for pinned weights!
    let open_budget = HardwareBudget {
        usable_vram_bytes: 256 * MIB,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 4,
        block_compute_ms_hint: 5.0,
    };
    let ladder = compile_plan_ladder(&graph, backend_full.target(), &open_budget).unwrap();
    let (out_full, receipt_full) =
        OomStepDownRunner::run(&graph, &ladder, &mut backend_full, &inputs).unwrap();
    assert_eq!(receipt_full.winning_mode, ResidencyMode::FullResident);
    assert_eq!(out_full.allocations_during_run, 0);
    assert!(backend_full.stats().pinned_bytes_uploaded_total > 0);
    let pinned_after_cold = backend_full.stats().pinned_bytes_uploaded_total;

    let (out_warm, _) =
        OomStepDownRunner::run(&graph, &ladder, &mut backend_full, &inputs).unwrap();
    assert_eq!(out_warm.outputs, out_full.outputs);
    assert_eq!(out_warm.allocations_during_run, 0);
    assert_eq!(backend_full.stats().pinned_bytes_uploaded_last_run, 0);
    assert_eq!(backend_full.stats().pinned_bytes_uploaded_total, pinned_after_cold);
    assert!(backend_full.stats().warm_prepare_hits >= 1);

    // 2. Tight injected OOM cap -> FullResident OOMs, drains cleanly, steps down to
    //    PartialResidentPin / streaming, 0 unplanned allocs, and matches FullResident bit-for-bit!
    //    6 blocks * 2 MiB + arena(2 MiB) + pinned(2 MiB) = 16 MiB FullResident; cap at 12 MiB!
    let mut backend_oom = CudaExecBackend::with_config(
        Engine::cpu(SmArch::Sm120),
        LiveBackendConfig {
            enable_cuda_graphs: false,
            oom_limit_bytes: Some(6 * VMM_PAGE_GRANULARITY_BYTES), // 12 MiB
        },
    );
    let _ = populate_synthetic_klein_weights(&cfg, 31, DType::Bf16, &mut backend_oom).unwrap();
    let (out_oom, receipt_oom) =
        OomStepDownRunner::run(&graph, &ladder, &mut backend_oom, &inputs).unwrap();
    assert!(
        receipt_oom.step_downs >= 1,
        "expected OOM step-down from FullResident, got {receipt_oom:?}"
    );
    assert_ne!(receipt_oom.winning_mode, ResidencyMode::FullResident);
    assert!(backend_oom.stats().drain_count >= 1);
    assert_eq!(out_oom.allocations_during_run, 0);
    assert_eq!(
        out_oom.outputs, out_full.outputs,
        "OOM step-down residency change must preserve bit-identical outputs"
    );

    // 3. Negative control: an injected unplanned allocation after Ready MUST fail loudly!
    let mut backend_bad = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let _ = populate_synthetic_klein_weights(&cfg, 31, DType::Bf16, &mut backend_bad).unwrap();
    backend_bad.inject_unplanned_alloc_at_node = Some(NodeId(0));
    let err = OomStepDownRunner::run(&graph, &ladder, &mut backend_bad, &inputs)
        .expect_err("unplanned allocation after Ready must fail loudly");
    assert!(matches!(err, ExecError::UnplannedAllocation { count: 1 }));
}

// ============================================================================
// 5. Layout-Table Reconciler, Reference Prep & Negative Config Tests
// ============================================================================

#[test]
fn reference_prep_and_layout_table_reconciler_match_python_package() {
    let (fit, canvas) = reference_canvas(500, 300).unwrap();
    assert_eq!(fit, (500, 300));
    assert_eq!(canvas, (512, 304));

    let small_rgb = vec![42u8; 50 * 40 * 3];
    let prep = prepare_single_reference_rgb(&small_rgb, 50, 40).unwrap();
    assert_eq!((prep.width, prep.height), (64, 64));
    assert_eq!(prep.rgb8.len(), 64 * 64 * 3);
    assert_eq!(prep.crop_box, Some((7, 12, 57, 52)));

    let (multi_rgb, mw, mh) = prepare_multi_reference_rgb(&vec![99u8; 50 * 40 * 3], 50, 40).unwrap();
    assert_eq!((mw, mh), (48, 32));
    assert_eq!(multi_rgb.len(), 48 * 32 * 3);

    assert_eq!(canvas_box([0.1, 0.2, 0.5, 0.8]), [200, 100, 800, 500]);
    assert_eq!(canvas_box([0.0005, 0.0015, 0.5, 0.5]), [2, 0, 500, 500]);

    let finished = r#"A red <obj_1> on a table [{"id":"obj_1","bbox":[100,200,400,500],"desc":"red cup"}]"#;
    assert!(is_finished_layout_caption(finished));
    let detected = detect_layout_table(finished).expect("detect layout");
    assert_eq!(detected.0, "A red <obj_1> on a table");
    assert_eq!(detected.1.len(), 1);

    let locked: Vec<serde_json::Map<String, serde_json::Value>> = serde_json::from_str(
        r#"[{"id":"obj_1","bbox":[100,200,400,500],"desc":"original"}]"#,
    )
    .unwrap();
    let upsampler_out = r#"A glossy <item_a> beside <obj_2> [{"id":"item_a","bbox":[102,202,400,500],"desc":"ceramic mug"},{"id":"obj_2","bbox":[500,600,800,900],"desc":"wooden spoon"},{"id":"uncited","bbox":[10,10,50,50],"desc":"drop me"}]"#;
    let reconciled = reconcile_layout_table(upsampler_out, &locked);
    assert!(reconciled.contains("<obj_1>"));
    assert!(!reconciled.contains("<item_a>"));
    assert!(reconciled.contains("<obj_2>"));
    let (_, rows) = detect_layout_table(&reconciled).expect("valid reconciled table");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["id"], "obj_1");
    assert_eq!(rows[0]["bbox"], serde_json::json!([100, 200, 400, 500]));
    assert_eq!(rows[0]["desc"], "ceramic mug");
    assert_eq!(rows[1]["id"], "obj_2");

    let locked_no_desc: Vec<serde_json::Map<String, serde_json::Value>> =
        serde_json::from_str(r#"[{"id":"obj_1","bbox":[100,200,400,500]}]"#).unwrap();
    let rec_empty = reconcile_layout_table("A <obj_1> []", &locked_no_desc);
    let (_, rows_empty) = detect_layout_table(&rec_empty).expect("valid empty-desc table");
    assert_eq!(rows_empty[0].get("desc"), Some(&serde_json::json!("")));
}

#[test]
fn invalid_configs_and_shapes_fail_with_error_config() {
    let mut bad = Flux3KleinConfig::distilled();
    bad.dim = 0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Flux3KleinConfig::distilled();
    bad.num_heads = 0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Flux3KleinConfig::distilled();
    bad.dim = 3072;
    bad.num_heads = 16;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Flux3KleinConfig::distilled();
    bad.mlp_ratio = 0.0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Flux3KleinConfig::distilled();
    bad.in_channels = 0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Flux3KleinConfig::distilled();
    bad.cond_in_channels = 0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Flux3KleinConfig::distilled();
    bad.joint_attention_dim = 0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Flux3KleinConfig::distilled();
    bad.timestep_channels = 15;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Flux3KleinConfig::distilled();
    bad.num_mode_blocks = 0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Flux3KleinConfig::distilled();
    bad.num_single_blocks = 0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Flux3KleinConfig::distilled();
    bad.axes_dims_rope = [16, 16, 16, 16];
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Flux3KleinConfig::distilled();
    bad.eps = -1e-6;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    assert!(matches!(Flux3KleinModel::new(bad.clone()), Err(Error::Config(_))));
    assert!(matches!(
        derive_manifest_from_author_forward(&bad),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        timestep_sinusoidal_bf16(f32::NAN, 16),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        timestep_sinusoidal_bf16(0.5, 15),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        truncate_schedule_for_denoise(&[1.0, 0.0], 0.0),
        Err(Error::Config(_))
    ));
    assert!(matches!(reference_canvas(0, 128), Err(Error::Config(_))));
}

// ============================================================================
// 6. End-to-End `Flux3KleinPlugin` Execution, Cold-Boot Stages, Taps,
//    Warm Plan Persistence, Adapter Hot-Swap, Cancellation & Yield Gate
// ============================================================================

struct TinyMockTextEncoder {
    hidden_dim: usize,
}

impl strassen_model::TextEncoderService for TinyMockTextEncoder {
    fn encode(
        &self,
        req: &strassen_model::TextEncodeRequest,
    ) -> strassen_model::Result<strassen_model::TextEncodeOutput> {
        let seq = 2usize;
        let vals: Vec<f32> = (0..seq * self.hidden_dim)
            .map(|i| {
                let phase = ((i + req.prompt.len()) as f32) * 0.03;
                phase.sin() * 0.25
            })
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

fn build_tiny_flux2_vae(latent_channels: u64) -> crate::Flux2Vae {
    let mut cfg = VaeConfig::flux2();
    cfg.latent_channels = latent_channels;
    cfg.block_out_channels = vec![8, 8, 8, 8];
    cfg.decoder_block_out_channels = None;
    cfg.layers_per_block = 1;
    cfg.norm_num_groups = 4;
    cfg.patch_size = 2;
    cfg.has_batch_norm = false;
    let loader = WeightLoader::synthetic(QuantLane::Bf16, 99);
    let enc = VaeEncoder::load(cfg.clone(), &loader).expect("tiny encoder");
    let dec = VaeDecoder::load(cfg.clone(), &loader).expect("tiny decoder");
    crate::Flux2Vae::new(cfg, Some(enc), Some(dec), None, None).expect("tiny Flux2Vae")
}

#[test]
fn model_plugin_executes_author_dit_vae_stages_taps_lora_cancel_and_yield_gate_end_to_end() {
    for flow_map in [true, false] {
        let cfg = tiny_config(flow_map);
        let engine = Engine::cpu(SmArch::Sm120);
        let vae = Arc::new(build_tiny_flux2_vae(4));
        let session =
            Flux3KleinSession::synthetic(Arc::clone(&engine), cfg.clone(), 42, DType::Bf16, false)
                .unwrap();

        let plugin = Flux3KleinPlugin::new().with_graphs(false);
        assert_eq!(plugin.spec().id, "_/flux.3-klein");

        let gate = StepYieldGate::new_arc();
        let handle = gate.request_yield();
        let waiter = thread::spawn(move || {
            let outcome = handle.wait_until_yielded();
            handle.release_yield();
            outcome
        });

        let mut harness = LocalRunHarness::new()
            .with_engine(Arc::clone(&engine))
            .with_text_encoder(TinyMockTextEncoder {
                hidden_dim: cfg.joint_attention_dim,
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

        let ep = if flow_map { "generate_turbo" } else { "generate" };
        let payload = if flow_map {
            json!({
                "prompt": "a tiny crystal teapot on velvet",
                "aspect_ratio": "1:1",
                "megapixels": 0.00390625,
                "steps": 2,
                "seed": 7
            })
        } else {
            json!({
                "prompt": "a tiny crystal teapot on velvet",
                "negative_prompt": "blurry",
                "aspect_ratio": "1:1",
                "megapixels": 0.00390625,
                "steps": 2,
                "guidance": 3.5,
                "seed": 7
            })
        };

        let (output, report, emitted_len) = {
            let mut ctx = harness.ctx().unwrap();
            let out = plugin
                .run_wire(&mut ctx, ep, payload.clone())
                .expect("Flux3KleinPlugin end-to-end execution must succeed");
            let report = ctx.oracle_report(plugin.spec().id, "f32", 7);
            let emitted_len = ctx.emitted_images().len();
            assert_eq!(emitted_len, 1);
            assert!(!ctx.emitted_images()[0].bytes.is_empty());
            (out, report, emitted_len)
        };

        // Explicit cold-boot stage attribution BEFORE denoising!
        assert_eq!(
            harness.sink.stages,
            vec!["loading text encoder", "encoding prompt", "denoising", "decoding"],
            "flow_map={flow_map} must emit explicit TE stages before denoising"
        );

        let outcome = waiter.join().unwrap();
        assert!(matches!(outcome, YieldWaitOutcome::Yielded { step_idx: 0, .. }));
        assert_eq!(emitted_len, 1);
        match output {
            ModelOutput::Image(img) => {
                assert_eq!(img.width, 64);
                assert_eq!(img.height, 64);
                assert_eq!(img.seed, Some(7));
                assert_eq!(img.format, ImageFormat::Webp);
                assert!(img.byte_len > 0);
                assert!(img.sha256.is_some());
            }
            other => panic!("expected ModelOutput::Image, got {other:?}"),
        }

        let tap_names: Vec<&str> = report.taps.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            tap_names,
            vec!["text.hidden", "v.step0", "latent.final", "image"],
            "flow_map={flow_map} must capture all 4 oracle boundaries"
        );
        assert!(report.decoded_rgb.is_some());
        assert!(report.output_digest.is_some());

        // Second warm invocation on the SAME session hits cached plans with 0 B pinned movement
        // and reproduces bit-identical oracle taps!
        let (report_warm, warm_plans, warm_pinned_last) = {
            let mut ctx = harness.ctx().unwrap();
            let _ = plugin.run_wire(&mut ctx, ep, payload.clone()).unwrap();
            let rep = ctx.oracle_report(plugin.spec().id, "f32", 7);
            let sess = ctx.session_as_mut::<Flux3KleinSession>().unwrap();
            (
                rep,
                sess.cached_plan_count(),
                sess.backend().stats().pinned_bytes_uploaded_last_run,
            )
        };
        assert!(warm_plans >= 1, "warm session must persist compiled plans");
        assert_eq!(
            warm_pinned_last, 0,
            "warm second run must move 0 B for pinned prefix weights"
        );
        let cmp = compare_against_oracle(&report, &report_warm, 0.9999, 60.0)
            .expect("warm re-run must match oracle bit-for-bit");
        assert!(cmp.passed);

        // Adapter replacement (`set_loras`) must invalidate cached weights/conditions and alter output!
        let lora_delta = LoraLayerDelta::new(
            "proj_out",
            cfg.dim,
            cfg.out_channels,
            2,
            4.0,
            vec![0.5_f32; 2 * cfg.dim],
            vec![0.5_f32; cfg.out_channels * 2],
            None,
            LoraFormat::DiffusersLora,
        )
        .unwrap();
        let lora_set = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "test-lora",
            LoraFormat::DiffusersLora,
            1.0,
            vec![lora_delta],
        )));
        let report_lora = {
            let mut ctx = harness.ctx().unwrap();
            ctx.session_as_mut::<Flux3KleinSession>()
                .unwrap()
                .set_loras(lora_set)
                .unwrap();
            let _ = plugin.run_wire(&mut ctx, ep, payload.clone()).unwrap();
            ctx.oracle_report(plugin.spec().id, "f32", 7)
        };
        assert_ne!(
            report_lora.taps[1].sketch, report.taps[1].sketch,
            "replacing LoRA adapter must measurably change step-0 velocity output"
        );

        // Cooperative cancellation must abort cleanly.
        {
            harness
                .cancel
                .store(true, std::sync::atomic::Ordering::Release);
            let mut ctx = harness.ctx().unwrap();
            let cancel_err = plugin.run_wire(&mut ctx, ep, payload).unwrap_err();
            assert!(matches!(cancel_err, ModelError::Cancelled));
            harness
                .cancel
                .store(false, std::sync::atomic::Ordering::Release);
        }

        // Retired field `keep_unchanged` and unknown keys must fail closed.
        {
            let mut ctx = harness.ctx().unwrap();
            let retired_err = plugin
                .run_wire(&mut ctx, ep, json!({"prompt": "hi", "keep_unchanged": true}))
                .unwrap_err();
            assert!(matches!(
                retired_err,
                ModelError::Schema(SchemaError::RetiredField { ref field, .. }) if field == "keep_unchanged"
            ));
            let unknown_err = plugin
                .run_wire(&mut ctx, ep, json!({"prompt": "hi", "rogue_knob": 99}))
                .unwrap_err();
            assert!(matches!(
                unknown_err,
                ModelError::Schema(SchemaError::UnknownField { ref field, .. }) if field == "rogue_knob"
            ));
        }
    }
}

#[test]
fn plugin_prepare_covers_all_entrypoints_boxes_regions_edit_promotion_and_aspect_rules() {
    let plugin = Flux3KleinPlugin::new();
    let meta = PrepareMeta {
        application: String::new(),
        variant_name: "flux-3-klein-4b".into(),
        block_count: 43,
        residency_mode: None,
        single_image_output: false,
        encode_only: false,
    };

    let p_base = plugin.prepare_wire("generate", json!({}), &meta).unwrap();
    assert!(!p_base.turbo);
    assert_eq!(p_base.features["steps"], json!(50));
    assert_eq!(p_base.features["guidance_scale"], json!(4.0));
    assert_eq!(p_base.features["width"], json!(2048));
    assert_eq!(p_base.features["height"], json!(2048));
    assert!(p_base.text_pre_encode.is_some());

    let p_turbo = plugin
        .prepare_wire("generate_turbo", json!({"megapixels": 1}), &meta)
        .unwrap();
    assert!(p_turbo.turbo);
    assert_eq!(p_turbo.features["steps"], json!(16));
    assert_eq!(p_turbo.features["width"], json!(1024));
    assert_eq!(p_turbo.features["height"], json!(1024));

    let p_img = plugin
        .prepare_wire("image", json!({"prompt": "alpine lake", "megapixels": 2}), &meta)
        .unwrap();
    assert!(p_img.turbo);

    let mut p_up = plugin
        .prepare_wire("upscale", json!({"image": "lowres.png", "denoise": 0.75}), &meta)
        .unwrap();
    assert!(p_up.turbo);
    assert_eq!(p_up.features["upscale"], json!(true));
    assert_eq!(p_up.features["denoise"], json!(0.75));
    assert!(
        ModelPlugin::resolve_staged_prepared(&plugin, &mut p_up, &StagedInputs::new()).is_err()
    );
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("lowres.png");
    std::fs::write(&p, b"placeholder").unwrap();
    let staged = StagedInputs::new().with(ResolvedStagedMedia::from_path(
        "lowres.png",
        MediaKind::Image,
        p,
    ));
    ModelPlugin::resolve_staged_prepared(&plugin, &mut p_up, &staged).unwrap();

    let raw_path_err = plugin
        .prepare_wire(
            "generate_turbo",
            json!({
                "prompt": {
                    "text": "Place <mug> on the table",
                    "references": [{"key": "mug", "type": "image", "file": {"path": "/tmp/mug.png"}}]
                }
            }),
            &meta,
        )
        .unwrap_err();
    assert!(!raw_path_err.to_string().is_empty());

    let p_boxes = plugin
        .prepare_wire(
            "generate_turbo",
            json!({
                "prompt": {
                    "text": "Place <ref_image_0> on the table",
                    "references": [{"key": "mug", "type": "image", "file": "mug"}]
                },
                "boxes": {"mug": [0.1, 0.3, 0.4, 0.8]},
                "regions": [{"box": [0.5, 0.1, 0.9, 0.3], "prompt": "neon sign", "text": "CAFE"}],
                "prompt_drafting": false
            }),
            &meta,
        )
        .unwrap();
    assert_eq!(p_boxes.features["prompt_drafting"], json!(false));
    let pre_prompt = &p_boxes.text_pre_encode.as_ref().unwrap().prompt;
    assert!(pre_prompt.contains("\"from\":\"ref_image_0\""));
    assert!(pre_prompt.contains("\"tgt_bbox\":[300,100,800,400]"));
    assert!(pre_prompt.contains("neon sign \\\"CAFE\\\""));

    let eleven: Vec<serde_json::Value> = (0..11).map(|i| json!(format!("img-{i}.png"))).collect();
    assert!(plugin.prepare_wire("generate", json!({"references": eleven}), &meta).is_err());
    assert!(
        plugin
            .prepare_wire("generate", json!({"boxes": {"ghost": [0.1, 0.1, 0.5, 0.5]}}), &meta)
            .is_err()
    );
    assert!(
        plugin
            .prepare_wire(
                "generate",
                json!({"regions": [{"box": [0.5, 0.2, 0.5, 0.8], "prompt": "flat"}]}),
                &meta,
            )
            .is_err()
    );
    assert!(plugin.prepare_wire("generate", json!({"prompt_drafting": "yes"}), &meta).is_err());

    assert_eq!(
        resolve_flux3_klein_canvas_dimensions(1024, 1024, false, false, false, None, Some((1920, 1080))).unwrap(),
        (1024, 1024)
    );
    assert_eq!(
        resolve_flux3_klein_canvas_dimensions(2048, 2048, false, false, true, None, Some((1280, 720))).unwrap(),
        (2720, 1536)
    );
    assert_eq!(resolve_flux3_klein_size(1, 1, 4.0).unwrap(), (2048, 2048));
}
