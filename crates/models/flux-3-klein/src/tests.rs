use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use strassen_components::vae::autoencoder_kl::{VaeConfig, VaeDecoder, VaeEncoder, VaeVariant};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::kernels::{QuantLane, SmArch};
use strassen::model::{
    GenerateRequest, NoopCallbacks, Pipeline, ReferenceMedia, ReferenceRole, RunCallbacks,
    TaskKind,
};
use strassen::models::{BlockGroupKind, DenoiseGeometry, DitArchitecture, ModelFamily};
use strassen::nn::{RopeLayout, RopeTable};
use strassen::scheduler::{FLUX3_DEFAULT_ALPHA, Flux3AlphaSchedule};
use strassen::v1::graph::StepGraph;
use strassen::v1::tensor::{DType, Tensor};
use strassen::v1::weights::WeightLoader;
use strassen::{Error, inspect_header_with_architecture};
use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfTensor};

use crate::config::{
    FLUX3_BASE_DEFAULT_GUIDANCE, FLUX3_BASE_DEFAULT_STEPS, FLUX3_PATCH_PX,
    FLUX3_TURBO_DEFAULT_STEPS, Flux3KleinConfig, Flux3KleinModel, Flux3KleinRegime,
    flux3_klein_tensor_lane, looks_like_flux3_klein_component, parse_family_manifest_json,
    resolve_sampling_plan, truncate_schedule_for_denoise, verify_manifest_bijection,
};
use crate::layout::{
    canvas_box, detect_layout_table, is_finished_layout_caption, prepare_multi_reference_rgb,
    prepare_single_reference_rgb, reconcile_layout_table, reference_canvas,
};
use crate::model::{
    Flux3KleinPipeline, Flux3KleinStepState, Flux3ParallelBlock, Flux3Transformer2DModel,
    ModeModSegment, deterministic_bf16_vec, flux3_geometry_hash, image_position_ids,
    joint_position_ids, reference_position_ids, text_position_ids, timestep_sinusoidal_bf16,
};
use crate::Flux2Vae;

const FAMILY_JSON: &str = include_str!("../../../tensorfs/families/flux-3-klein.json");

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
// 1. Exact 359/359 (flow_map=true) and 357/357 (flow_map=false) Bijection
// ============================================================================

#[test]
fn flux3_klein_manifest_bijection_359_and_357_matches_tensorfs_family_100_percent() {
    // flow_map = true -> exact 359/359 bijection
    let canonical_distilled = parse_family_manifest_json(FAMILY_JSON, true).expect("parse 359");
    assert_eq!(canonical_distilled.len(), 359);

    let distilled = Flux3KleinModel::distilled();
    assert_eq!(distilled.family(), ModelFamily::Flux3Klein);
    assert_eq!(distilled.variant_name(), "flux-3-klein-distilled");
    assert_eq!(distilled.component_name(), "transformer");
    assert_eq!(distilled.class_names(), &["Flux3Transformer2DModel"]);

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

    // Negative detector check: empty component is not FLUX.3 Klein.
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

    // Offline header inspection via DitArchitecture
    fn align_chunk(offset: u64) -> u64 {
        let align = tensorfs::format::layout::ALIGN;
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
            params.insert("block".into(), Value::Int(128));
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
    let report = inspect_header_with_architecture(
        &header,
        &model,
        24 * 1024 * 1024 * 1024,
        DenoiseGeometry::image_1024(),
        16,
        true,
        SmArch::Sm89,
    )
    .expect("inspect FLUX.3 Klein plan");
    assert_eq!(report.family, ModelFamily::Flux3Klein);
    assert_eq!(report.total_tensors, 359);
    assert_eq!(report.block_count, 43);
    assert_eq!(report.timesteps, Flux3AlphaSchedule::default().sigmas(16));
    assert_eq!(report.verification.blocks_launched, 43);
    assert!(report.verification.peak_total_vram_bytes <= report.verification.capacity_bytes);
}

// ============================================================================
// 2. Exact 4D RoPE IDs (t, h, w, l) & Sampling Plan
// ============================================================================

#[test]
fn rope_4d_position_ids_match_bfl_half_step_and_negative_ref_layers() {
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
    let trunc = truncate_schedule_for_denoise(&full_sched, 0.6).expect("truncate");
    assert_eq!(trunc[0], 0.6);
    assert_eq!(*trunc.last().unwrap(), 0.0);
    assert!(trunc.windows(2).all(|w| w[0] > w[1]));
}

// ============================================================================
// 3. Synthetic Forward Tests: Condition Caching, flow_map, StepGraph, Pipeline
// ============================================================================

#[test]
fn condition_caching_matches_uncached_bit_identically_and_skips_early_cond_blocks() {
    let cfg = tiny_config(false);
    let engine = Engine::cpu(SmArch::Sm89);
    let loader_a = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
    let loader_b = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
    let mut cached_model = Flux3Transformer2DModel::load(cfg.clone(), &loader_a).unwrap();
    let mut uncached_model = Flux3Transformer2DModel::load(cfg.clone(), &loader_b).unwrap();

    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
    let positions = joint_position_ids(2, 2, 3, &[(1, 2)]);
    let rope = RopeTable::from_nd_axes(
        &ctx,
        &positions,
        &cfg.axes_dims_rope,
        cfg.rope_theta,
        RopeLayout::Interleaved,
    )
    .unwrap();

    let mut state_cached =
        Flux3KleinStepState::allocate_full(&ctx, &cfg, 4, 2, 1, 3, None, rope.clone(), None)
            .unwrap();
    let mut state_uncached =
        Flux3KleinStepState::allocate_full(&ctx, &cfg, 4, 2, 1, 3, None, rope, None).unwrap();

    let init_x = deterministic_bf16_vec(100, 4 * cfg.in_channels, 0.3);
    let txt = deterministic_bf16_vec(101, 3 * cfg.joint_attention_dim, 0.2);
    let refs = deterministic_bf16_vec(102, 2 * cfg.cond_in_channels, 0.2);

    state_cached.set_latent_from_bf16(&ctx, &init_x).unwrap();
    state_uncached.set_latent_from_bf16(&ctx, &init_x).unwrap();
    ctx.upload_bf16_into(&mut state_cached.text_embeds, &txt).unwrap();
    ctx.upload_bf16_into(&mut state_uncached.text_embeds, &txt).unwrap();
    ctx.upload_bf16_into(state_cached.ref_latents.as_mut().unwrap(), &refs)
        .unwrap();
    ctx.upload_bf16_into(state_uncached.ref_latents.as_mut().unwrap(), &refs)
        .unwrap();

    let sigmas = Flux3AlphaSchedule::default().sigmas(3);
    for (step_idx, win) in sigmas.windows(2).enumerate() {
        cached_model
            .denoise_step(
                &mut ctx,
                &mut state_cached,
                None,
                win[0] as f32,
                win[1] as f32,
                true,
                step_idx,
                3,
            )
            .unwrap();
        uncached_model
            .denoise_step(
                &mut ctx,
                &mut state_uncached,
                None,
                win[0] as f32,
                win[1] as f32,
                false,
                step_idx,
                3,
            )
            .unwrap();

        let pred_c = ctx.to_host_bytes(&state_cached.pred_out).unwrap();
        let pred_u = ctx.to_host_bytes(&state_uncached.pred_out).unwrap();
        assert_eq!(
            pred_c, pred_u,
            "step {step_idx}: cached condition forward must be bit-identical to uncached forward"
        );
    }

    let lat_c = ctx.to_host_f32(&state_cached.latent_x_f32).unwrap();
    let lat_u = ctx.to_host_f32(&state_uncached.latent_x_f32).unwrap();
    assert_eq!(lat_c, lat_u);
    assert!(lat_c.iter().all(|v| v.is_finite()));

    // Verify condition blocks ran ONCE for cached_model vs 3x for uncached_model!
    assert_eq!(
        cached_model.txt_mode_blocks.total_runs(),
        cfg.num_mode_blocks as u64
    );
    assert_eq!(
        cached_model.mode_blocks_image_cond.total_runs(),
        cfg.num_mode_blocks as u64
    );
    assert_eq!(
        uncached_model.txt_mode_blocks.total_runs(),
        (3 * cfg.num_mode_blocks) as u64
    );
    assert_eq!(
        uncached_model.mode_blocks_image_cond.total_runs(),
        (3 * cfg.num_mode_blocks) as u64
    );
    assert_eq!(
        cached_model.mode_blocks_image.total_runs(),
        (3 * cfg.num_mode_blocks) as u64
    );
    assert_eq!(
        cached_model.single_transformer_blocks.total_runs(),
        (3 * cfg.num_single_blocks) as u64
    );
}

#[test]
fn flow_map_target_timestep_embedder_diverges_when_then_changes() {
    let cfg = tiny_config(true);
    let engine = Engine::cpu(SmArch::Sm89);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 77);
    let mut model = Flux3Transformer2DModel::load(cfg.clone(), &loader).unwrap();

    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
    let positions = joint_position_ids(2, 2, 3, &[(1, 1)]);
    let rope = RopeTable::from_nd_axes(
        &ctx,
        &positions,
        &cfg.axes_dims_rope,
        cfg.rope_theta,
        RopeLayout::Interleaved,
    )
    .unwrap();
    let mut state =
        Flux3KleinStepState::allocate_full(&ctx, &cfg, 4, 1, 1, 3, None, rope, None).unwrap();

    let init_x = deterministic_bf16_vec(200, 4 * cfg.in_channels, 0.4);
    let txt = deterministic_bf16_vec(201, 3 * cfg.joint_attention_dim, 0.25);
    let refs = deterministic_bf16_vec(202, cfg.cond_in_channels, 0.25);
    state.set_latent_from_bf16(&ctx, &init_x).unwrap();
    ctx.upload_bf16_into(&mut state.text_embeds, &txt).unwrap();
    ctx.upload_bf16_into(state.ref_latents.as_mut().unwrap(), &refs)
        .unwrap();

    // Missing `then` on flow_map=true must fail loudly with Error::Config.
    let err = model
        .forward_velocity(&mut ctx, &mut state, None, 0.9, None, false, false, 0, 16)
        .expect_err("flow_map=true without target timestep must return Error::Config");
    assert!(matches!(err, Error::Config(_)));

    // Same t_now=0.9, different `then` (0.8 vs 0.1) -> predictions MUST diverge.
    model
        .forward_velocity(&mut ctx, &mut state, None, 0.9, Some(0.8), false, false, 0, 16)
        .unwrap();
    let out_then_08 = ctx.to_host_f32(&state.pred_out).unwrap();

    model
        .forward_velocity(&mut ctx, &mut state, None, 0.9, Some(0.1), false, false, 0, 16)
        .unwrap();
    let out_then_01 = ctx.to_host_f32(&state.pred_out).unwrap();

    assert!(out_then_08.iter().all(|v| v.is_finite()));
    assert!(out_then_01.iter().all(|v| v.is_finite()));
    let max_diff = out_then_08
        .iter()
        .zip(out_then_01.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 1e-4,
        "expected flow_map output to diverge when target timestep `then` changes, got max_diff={max_diff}"
    );
}

#[test]
fn step_graph_steady_state_replay_and_geometry_invalidation() {
    let cfg = tiny_config(true);
    let engine = Engine::cpu(SmArch::Sm89);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 99);
    let mut model = Flux3Transformer2DModel::load(cfg.clone(), &loader).unwrap();
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();

    let pos_a = joint_position_ids(2, 2, 3, &[(1, 2)]);
    let rope_a = RopeTable::from_nd_axes(
        &ctx,
        &pos_a,
        &cfg.axes_dims_rope,
        cfg.rope_theta,
        RopeLayout::Interleaved,
    )
    .unwrap();
    let mut state_a =
        Flux3KleinStepState::allocate_full(&ctx, &cfg, 4, 2, 1, 3, None, rope_a, None).unwrap();
    state_a
        .set_latent_from_bf16(&ctx, &deterministic_bf16_vec(1, 4 * cfg.in_channels, 0.2))
        .unwrap();
    ctx.upload_bf16_into(
        &mut state_a.text_embeds,
        &deterministic_bf16_vec(2, 3 * cfg.joint_attention_dim, 0.2),
    )
    .unwrap();
    ctx.upload_bf16_into(
        state_a.ref_latents.as_mut().unwrap(),
        &deterministic_bf16_vec(3, 2 * cfg.cond_in_channels, 0.2),
    )
    .unwrap();

    let mut graph = StepGraph::new(true);
    let blocks_per_step = cfg.total_blocks() as u64; // all 4 groups run when flow_map=true with refs

    // Step 0 -> Warmup
    model
        .forward_velocity(&mut ctx, &mut state_a, Some(&mut graph), 1.0, Some(0.7), false, false, 0, 3)
        .unwrap();
    assert_eq!(graph.stats().warmups, blocks_per_step);
    assert_eq!(graph.stats().captures, 0);
    assert_eq!(graph.stats().replays, 0);

    // Step 1 -> Capture
    model
        .forward_velocity(&mut ctx, &mut state_a, Some(&mut graph), 0.7, Some(0.3), false, false, 1, 3)
        .unwrap();
    assert_eq!(graph.stats().captures, blocks_per_step);
    assert_eq!(graph.stats().replays, 0);

    // Step 2 -> Steady-state Replay
    model
        .forward_velocity(&mut ctx, &mut state_a, Some(&mut graph), 0.3, Some(0.0), false, false, 2, 3)
        .unwrap();
    assert_eq!(graph.stats().replays, blocks_per_step);
    assert_eq!(graph.stats().invalidations, 0);

    // Change geometry: 2 reference images (same total ref_tokens=2, different ref_count=2!) -> must invalidate!
    let pos_b = joint_position_ids(2, 2, 3, &[(1, 1), (1, 1)]);
    let rope_b = RopeTable::from_nd_axes(
        &ctx,
        &pos_b,
        &cfg.axes_dims_rope,
        cfg.rope_theta,
        RopeLayout::Interleaved,
    )
    .unwrap();
    let mut state_b =
        Flux3KleinStepState::allocate_full(&ctx, &cfg, 4, 2, 2, 3, None, rope_b, None).unwrap();
    state_b
        .set_latent_from_bf16(&ctx, &deterministic_bf16_vec(4, 4 * cfg.in_channels, 0.2))
        .unwrap();
    ctx.upload_bf16_into(
        &mut state_b.text_embeds,
        &deterministic_bf16_vec(5, 3 * cfg.joint_attention_dim, 0.2),
    )
    .unwrap();
    ctx.upload_bf16_into(
        state_b.ref_latents.as_mut().unwrap(),
        &deterministic_bf16_vec(6, 2 * cfg.cond_in_channels, 0.2),
    )
    .unwrap();

    model
        .forward_velocity(&mut ctx, &mut state_b, Some(&mut graph), 1.0, Some(0.5), false, false, 0, 2)
        .unwrap();
    assert_eq!(graph.stats().invalidations, blocks_per_step);

    // Direct geometry_hash sensitivity check for flow_map, ref_count, cached_cond_tokens, and use_uncond_text.
    let h0 = flux3_geometry_hash(4, 3, 2, 1, 32, false, true, 5, false, false);
    let h_flow = flux3_geometry_hash(4, 3, 2, 1, 32, true, true, 5, false, false);
    let h_refc = flux3_geometry_hash(4, 3, 2, 2, 32, false, true, 5, false, false);
    let h_cache = flux3_geometry_hash(4, 3, 2, 1, 32, false, false, 0, false, false);
    let h_uncond = flux3_geometry_hash(4, 3, 2, 1, 32, false, false, 0, true, true);
    let h_cond = flux3_geometry_hash(4, 3, 2, 1, 32, false, false, 0, true, false);
    assert_ne!(h0, h_flow);
    assert_ne!(h0, h_refc);
    assert_ne!(h0, h_cache);
    assert_ne!(h_uncond, h_cond);
}

#[test]
fn step_graph_cfg_unequal_and_uncached_replays_without_thrashing_or_stale_rope() {
    let cfg = tiny_config(false);
    let engine = Engine::cpu(SmArch::Sm89);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();

    // Case A: unequal txt_tokens (3) != uncond_txt_tokens (2), both cached and uncached CFG!
    for use_condition_cache in [true, false] {
        let mut model = Flux3Transformer2DModel::load(
            cfg.clone(),
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 701),
        )
        .unwrap();
        let rope_c = RopeTable::from_nd_axes(
            &ctx,
            &joint_position_ids(2, 2, 3, &[(1, 1)]),
            &cfg.axes_dims_rope,
            cfg.rope_theta,
            RopeLayout::Interleaved,
        )
        .unwrap();
        let rope_u = RopeTable::from_nd_axes(
            &ctx,
            &joint_position_ids(2, 2, 2, &[(1, 1)]),
            &cfg.axes_dims_rope,
            cfg.rope_theta,
            RopeLayout::Interleaved,
        )
        .unwrap();
        let mut st = Flux3KleinStepState::allocate_full(
            &ctx,
            &cfg,
            4,
            1,
            1,
            3,
            Some(2),
            rope_c,
            Some(rope_u),
        )
        .unwrap();
        assert!(!st.cfg_joint_shares_va());
        st.set_latent_from_bf16(&ctx, &deterministic_bf16_vec(710, 4 * cfg.in_channels, 0.2))
            .unwrap();
        ctx.upload_bf16_into(
            &mut st.text_embeds,
            &deterministic_bf16_vec(711, 3 * cfg.joint_attention_dim, 0.2),
        )
        .unwrap();
        ctx.upload_bf16_into(
            st.text_embeds_uncond.as_mut().unwrap(),
            &deterministic_bf16_vec(712, 2 * cfg.joint_attention_dim, 0.2),
        )
        .unwrap();
        ctx.upload_bf16_into(
            st.ref_latents.as_mut().unwrap(),
            &deterministic_bf16_vec(713, cfg.cond_in_channels, 0.2),
        )
        .unwrap();

        let mut graph = StepGraph::new(true);
        let sigmas = Flux3AlphaSchedule::default().sigmas(3);
        let expected_blocks = if use_condition_cache {
            (cfg.num_mode_blocks + cfg.num_single_blocks) as u64
        } else {
            // image_cond + cond txt_mode_blocks (uncond txt runs eagerly) + image + cond single
            cfg.total_blocks() as u64
        };
        for (step_idx, win) in sigmas.windows(2).enumerate() {
            model
                .denoise_step_cfg(
                    &mut ctx,
                    &mut st,
                    Some(&mut graph),
                    win[0] as f32,
                    win[1] as f32,
                    4.0,
                    use_condition_cache,
                    step_idx,
                    3,
                )
                .unwrap();
        }
        assert_eq!(
            graph.stats().invalidations,
            0,
            "unequal CFG (cache={use_condition_cache}) must not thrash StepGraph"
        );
        assert_eq!(graph.stats().warmups, expected_blocks);
        assert_eq!(graph.stats().captures, expected_blocks);
        assert_eq!(graph.stats().replays, expected_blocks);
    }

    // Case B: equal txt_tokens == uncond_txt_tokens with SEPARATELY allocated rope_joint_uncond
    // must NOT alias cond RoPE VA and must run uncond pass eagerly (zero invalidations, zero stale RoPE).
    let mut model_b = Flux3Transformer2DModel::load(
        cfg.clone(),
        &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 702),
    )
    .unwrap();
    let pos_eq = joint_position_ids(2, 2, 3, &[]);
    let rope_c = RopeTable::from_nd_axes(
        &ctx,
        &pos_eq,
        &cfg.axes_dims_rope,
        cfg.rope_theta,
        RopeLayout::Interleaved,
    )
    .unwrap();
    let rope_u_distinct = RopeTable::from_nd_axes(
        &ctx,
        &pos_eq,
        &cfg.axes_dims_rope,
        cfg.rope_theta,
        RopeLayout::Interleaved,
    )
    .unwrap();
    let mut st_b = Flux3KleinStepState::allocate_full(
        &ctx,
        &cfg,
        4,
        0,
        0,
        3,
        Some(3),
        rope_c.clone(),
        Some(rope_u_distinct),
    )
    .unwrap();
    assert!(!st_b.rope_joint_uncond_aliases_cond);
    assert!(!st_b.cfg_joint_shares_va());
    st_b.set_latent_from_bf16(&ctx, &deterministic_bf16_vec(720, 4 * cfg.in_channels, 0.2))
        .unwrap();
    ctx.upload_bf16_into(
        &mut st_b.text_embeds,
        &deterministic_bf16_vec(721, 3 * cfg.joint_attention_dim, 0.2),
    )
    .unwrap();
    ctx.upload_bf16_into(
        st_b.text_embeds_uncond.as_mut().unwrap(),
        &deterministic_bf16_vec(722, 3 * cfg.joint_attention_dim, 0.2),
    )
    .unwrap();
    let mut graph_b = StepGraph::new(true);
    let sigmas = Flux3AlphaSchedule::default().sigmas(3);
    for (step_idx, win) in sigmas.windows(2).enumerate() {
        model_b
            .denoise_step_cfg(
                &mut ctx,
                &mut st_b,
                Some(&mut graph_b),
                win[0] as f32,
                win[1] as f32,
                4.0,
                true,
                step_idx,
                3,
            )
            .unwrap();
    }
    assert_eq!(graph_b.stats().invalidations, 0);
    assert_eq!(
        graph_b.stats().replays,
        (cfg.num_mode_blocks + cfg.num_single_blocks) as u64
    );

    // Case C: equal txt_tokens == uncond_txt_tokens with ALIASED rope_joint_uncond shares single-block graph cleanly.
    let mut st_c =
        Flux3KleinStepState::allocate_full(&ctx, &cfg, 4, 0, 0, 3, Some(3), rope_c, None).unwrap();
    assert!(st_c.rope_joint_uncond_aliases_cond);
    assert!(st_c.cfg_joint_shares_va());
    st_c.set_latent_from_bf16(&ctx, &deterministic_bf16_vec(730, 4 * cfg.in_channels, 0.2))
        .unwrap();
    ctx.upload_bf16_into(
        &mut st_c.text_embeds,
        &deterministic_bf16_vec(731, 3 * cfg.joint_attention_dim, 0.2),
    )
    .unwrap();
    ctx.upload_bf16_into(
        st_c.text_embeds_uncond.as_mut().unwrap(),
        &deterministic_bf16_vec(732, 3 * cfg.joint_attention_dim, 0.2),
    )
    .unwrap();
    let mut graph_c = StepGraph::new(true);
    for (step_idx, win) in sigmas.windows(2).enumerate() {
        model_b
            .denoise_step_cfg(
                &mut ctx,
                &mut st_c,
                Some(&mut graph_c),
                win[0] as f32,
                win[1] as f32,
                4.0,
                true,
                step_idx,
                3,
            )
            .unwrap();
    }
    assert_eq!(graph_c.stats().invalidations, 0);
    // 3 steps: image blocks replay once (step 2); single blocks run 2x/step -> warmup(s0p1), capture(s0p2), replay 4x!
    assert_eq!(
        graph_c.stats().replays,
        (cfg.num_mode_blocks + 4 * cfg.num_single_blocks) as u64
    );
}

#[test]
fn pipeline_euler_distilled_and_base_cfg_and_shared_autoencoder_kl_flux2() {
    struct Recorder {
        events: Vec<(usize, usize, f64)>,
        cancel: Arc<AtomicBool>,
    }
    impl RunCallbacks for Recorder {
        fn on_progress(&mut self, step: usize, total: usize, sigma: f64) {
            self.events.push((step, total, sigma));
        }

        fn cancel_token(&self) -> Arc<AtomicBool> {
            Arc::clone(&self.cancel)
        }
    }

    // 1. Distilled flow-map pipeline + Flux3AlphaSchedule progress verification
    let cfg_flow = tiny_config(true);
    let engine = Engine::cpu(SmArch::Sm89);
    let tf_flow = Flux3Transformer2DModel::load(
        cfg_flow.clone(),
        &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 11),
    )
    .unwrap();
    let mut pipe_flow = Flux3KleinPipeline::new(Arc::clone(&engine), tf_flow, false);
    assert_eq!(pipe_flow.family(), ModelFamily::Flux3Klein);

    let prompt = Tensor::from_host_bf16(
        &deterministic_bf16_vec(12, 4 * cfg_flow.joint_attention_dim, 0.2),
        [4, cfg_flow.joint_attention_dim],
    )
    .unwrap();
    let req = GenerateRequest::text_to_image(32, 32, 3)
        .with_guidance(1.0)
        .with_seed(123)
        .with_prompt("tiny flow map")
        .with_prompt_embeds(prompt.clone());
    let mut rec = Recorder {
        events: Vec::new(),
        cancel: Arc::new(AtomicBool::new(false)),
    };
    let out = pipe_flow.generate(&req, &mut rec).unwrap();
    assert_eq!(rec.events.len(), 3);
    let expected_sigmas = Flux3AlphaSchedule::default().sigmas(3);
    for (i, &(step, total, sigma)) in rec.events.iter().enumerate() {
        assert_eq!(step, i + 1);
        assert_eq!(total, 3);
        assert!((sigma - expected_sigmas[i]).abs() < 1e-12);
    }
    let lat = out.latents.expect("latents present");
    assert_eq!(lat.shape(), &[4, cfg_flow.out_channels]);

    // 2. Base CFG 4.0 pipeline with unequal uncond vs cond text length + reference latent
    let cfg_base = tiny_config(false);
    let tf_base = Flux3Transformer2DModel::load(
        cfg_base.clone(),
        &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 22),
    )
    .unwrap();
    let mut pipe_base = Flux3KleinPipeline::new(Arc::clone(&engine), tf_base, false);
    let neg_prompt = Tensor::from_host_bf16(
        &deterministic_bf16_vec(23, 2 * cfg_base.joint_attention_dim, 0.2),
        [2, cfg_base.joint_attention_dim],
    )
    .unwrap();
    let ref_lat_bytes = deterministic_bf16_vec(24, 2 * cfg_base.cond_in_channels, 0.2);
    let mut req_cfg = GenerateRequest::text_to_image(32, 32, 2)
        .with_task(TaskKind::ImageEdit)
        .with_prompt("base cfg edit")
        .with_guidance(4.0)
        .with_seed(456)
        .with_prompt_embeds(prompt);
    req_cfg.neg_prompt_embeds = Some(neg_prompt);
    req_cfg.references.push(ReferenceMedia::image(
        ReferenceRole::Subject,
        ref_lat_bytes,
        32,
        16,
    ));
    let mut noop = NoopCallbacks::default();
    let out_cfg = pipe_base.generate(&req_cfg, &mut noop).unwrap();
    assert_eq!(out_cfg.latents.unwrap().shape(), &[4, cfg_base.out_channels]);

    // 3. Shared AutoencoderKLFlux2 (Flux2Vae) encode + decode -> valid PNG bytes
    let tiny_vae_cfg = VaeConfig {
        variant: VaeVariant::Flux2,
        in_channels: 3,
        out_channels: 3,
        latent_channels: 4, // packed_latent_channels = 4 * 4 = 16 == tiny_config.in_channels!
        block_out_channels: vec![8],
        decoder_block_out_channels: None,
        layers_per_block: 1,
        norm_num_groups: 4,
        norm_eps: 1e-6,
        scaling_factor: 1.0,
        shift_factor: 0.0,
        has_quant_conv: true,
        has_post_quant_conv: true,
        has_batch_norm: true,
        batch_norm_eps: 1e-4,
        patch_size: 2,
    };
    let enc_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 301);
    let dec_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 302);
    let encoder = VaeEncoder::load(tiny_vae_cfg.clone(), &enc_loader).unwrap();
    let decoder = VaeDecoder::load(tiny_vae_cfg.clone(), &dec_loader).unwrap();
    let vae = Flux2Vae::new(
        tiny_vae_cfg,
        Some(encoder),
        Some(decoder),
        Some(vec![0.0_f32; 16]),
        Some(vec![1.0_f32; 16]),
    )
    .unwrap();
    assert_eq!(vae.patch_px(), 2);

    let tf_vae = Flux3Transformer2DModel::load(
        cfg_flow.clone(),
        &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 33),
    )
    .unwrap();
    let mut pipe_vae = Flux3KleinPipeline::new(Arc::clone(&engine), tf_vae, false).with_vae(vae);
    let rgb_ref = vec![128u8; 4 * 4 * 3];
    let mut req_png = GenerateRequest::text_to_image(4, 4, 1)
        .with_task(TaskKind::ImageEdit)
        .with_prompt("with vae")
        .with_guidance(1.0)
        .with_seed(789)
        .with_prompt_embeds(
            Tensor::from_host_bf16(
                &deterministic_bf16_vec(34, 2 * cfg_flow.joint_attention_dim, 0.2),
                [2, cfg_flow.joint_attention_dim],
            )
            .unwrap(),
        );
    req_png
        .references
        .push(ReferenceMedia::image(ReferenceRole::Subject, rgb_ref, 4, 4));
    let (out_png, png_bytes) = pipe_vae.generate_png(&req_png, &mut noop).unwrap();
    assert_eq!(out_png.images.len(), 1);
    assert_eq!(out_png.images[0].shape(), &[4, 4, 3]);
    assert_eq!(out_png.images[0].dtype(), DType::U8);
    assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    // 4. Upscale endpoint with StartFrame + denoise truncation (< 1.0)
    let mut start_media = ReferenceMedia::image(ReferenceRole::StartFrame, vec![96u8; 4 * 4 * 3], 4, 4);
    start_media.weight = 0.6;
    let mut req_up = GenerateRequest::text_to_image(4, 4, 4)
        .with_task(TaskKind::Upscale)
        .with_guidance(1.0)
        .with_seed(999)
        .with_prompt_embeds(
            Tensor::from_host_bf16(
                &deterministic_bf16_vec(35, 2 * cfg_flow.joint_attention_dim, 0.2),
                [2, cfg_flow.joint_attention_dim],
            )
            .unwrap(),
        );
    req_up.references.push(start_media);
    let mut rec_up = Recorder {
        events: Vec::new(),
        cancel: Arc::new(AtomicBool::new(false)),
    };
    let out_up = pipe_vae.generate(&req_up, &mut rec_up).unwrap();
    assert!(!rec_up.events.is_empty());
    assert!((rec_up.events[0].2 - f64::from(0.6_f32)).abs() < 1e-12);
    assert_eq!(out_up.images.len(), 1);
}

#[test]
fn base_cfg_condition_caching_matches_uncached_bit_identically() {
    let cfg = tiny_config(false);
    let engine = Engine::cpu(SmArch::Sm89);
    let mut cached_model = Flux3Transformer2DModel::load(
        cfg.clone(),
        &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 404),
    )
    .unwrap();
    let mut uncached_model = Flux3Transformer2DModel::load(
        cfg.clone(),
        &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 404),
    )
    .unwrap();

    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
    let rope_c = RopeTable::from_nd_axes(
        &ctx,
        &joint_position_ids(2, 2, 3, &[(1, 1)]),
        &cfg.axes_dims_rope,
        cfg.rope_theta,
        RopeLayout::Interleaved,
    )
    .unwrap();
    let rope_u = RopeTable::from_nd_axes(
        &ctx,
        &joint_position_ids(2, 2, 2, &[(1, 1)]),
        &cfg.axes_dims_rope,
        cfg.rope_theta,
        RopeLayout::Interleaved,
    )
    .unwrap();

    let mut st_c = Flux3KleinStepState::allocate_full(
        &ctx,
        &cfg,
        4,
        1,
        1,
        3,
        Some(2),
        rope_c.clone(),
        Some(rope_u.clone()),
    )
    .unwrap();
    let mut st_u = Flux3KleinStepState::allocate_full(
        &ctx,
        &cfg,
        4,
        1,
        1,
        3,
        Some(2),
        rope_c,
        Some(rope_u),
    )
    .unwrap();

    let init_x = deterministic_bf16_vec(500, 4 * cfg.in_channels, 0.3);
    let txt_c = deterministic_bf16_vec(501, 3 * cfg.joint_attention_dim, 0.2);
    let txt_u = deterministic_bf16_vec(502, 2 * cfg.joint_attention_dim, 0.2);
    let refs = deterministic_bf16_vec(503, cfg.cond_in_channels, 0.2);
    for st in [&mut st_c, &mut st_u] {
        st.set_latent_from_bf16(&ctx, &init_x).unwrap();
        ctx.upload_bf16_into(&mut st.text_embeds, &txt_c).unwrap();
        ctx.upload_bf16_into(st.text_embeds_uncond.as_mut().unwrap(), &txt_u)
            .unwrap();
        ctx.upload_bf16_into(st.ref_latents.as_mut().unwrap(), &refs)
            .unwrap();
    }

    let sigmas = Flux3AlphaSchedule::default().sigmas(3);
    for (step_idx, win) in sigmas.windows(2).enumerate() {
        cached_model
            .denoise_step_cfg(
                &mut ctx,
                &mut st_c,
                None,
                win[0] as f32,
                win[1] as f32,
                4.0,
                true,
                step_idx,
                3,
            )
            .unwrap();
        uncached_model
            .denoise_step_cfg(
                &mut ctx,
                &mut st_u,
                None,
                win[0] as f32,
                win[1] as f32,
                4.0,
                false,
                step_idx,
                3,
            )
            .unwrap();
    }

    assert_eq!(
        ctx.to_host_f32(&st_c.latent_x_f32).unwrap(),
        ctx.to_host_f32(&st_u.latent_x_f32).unwrap()
    );
    // 2 text streams (cond + uncond) cached ONCE on step 0, vs 3 steps uncached
    assert_eq!(
        cached_model.txt_mode_blocks.total_runs(),
        (2 * cfg.num_mode_blocks) as u64
    );
    assert_eq!(
        uncached_model.txt_mode_blocks.total_runs(),
        (6 * cfg.num_mode_blocks) as u64
    );
    assert_eq!(
        cached_model.mode_blocks_image_cond.total_runs(),
        cfg.num_mode_blocks as u64
    );
    // Image early blocks run ONCE per CFG step (shared across uncond & cond!)
    assert_eq!(
        cached_model.mode_blocks_image.total_runs(),
        (3 * cfg.num_mode_blocks) as u64
    );
}

// ============================================================================
// 4. Layout-Table Reconciler & Reference Prep
// ============================================================================

#[test]
fn reference_prep_and_layout_table_reconciler_match_python_package() {
    // Lone reference canvas (never upscaled, 16-px grid, <= 4 MiP)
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

    // Layout box conversion & detection (including round_ties_even matching Python round())
    assert_eq!(canvas_box([0.1, 0.2, 0.5, 0.8]), [200, 100, 800, 500]);
    assert_eq!(canvas_box([0.0005, 0.0015, 0.5, 0.5]), [2, 0, 500, 500]);

    let finished = r#"A red <obj_1> on a table [{"id":"obj_1","bbox":[100,200,400,500],"desc":"red cup"}]"#;
    assert!(is_finished_layout_caption(finished));
    let detected = detect_layout_table(finished).expect("detect layout");
    assert_eq!(detected.0, "A red <obj_1> on a table");
    assert_eq!(detected.1.len(), 1);

    // Reconcile: upsampler renamed locked box `obj_1` -> `item_a` (IoU >= 0.9) and added `obj_2`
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

    // Reconcile when locked row omits `desc` and upsampler provides none -> emits `"desc": ""`
    let locked_no_desc: Vec<serde_json::Map<String, serde_json::Value>> =
        serde_json::from_str(r#"[{"id":"obj_1","bbox":[100,200,400,500]}]"#).unwrap();
    let rec_empty = reconcile_layout_table("A <obj_1> []", &locked_no_desc);
    let (_, rows_empty) = detect_layout_table(&rec_empty).expect("valid empty-desc table");
    assert_eq!(rows_empty[0].get("desc"), Some(&serde_json::json!("")));
}

// ============================================================================
// 5. Negative Error::Config Tests (Zero Dims / Invalid Shapes)
// ============================================================================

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
    bad.num_heads = 16; // 16 * 128 != 3072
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
    bad.timestep_channels = 15; // odd
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Flux3KleinConfig::distilled();
    bad.num_mode_blocks = 0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Flux3KleinConfig::distilled();
    bad.num_single_blocks = 0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Flux3KleinConfig::distilled();
    bad.axes_dims_rope = [16, 16, 16, 16]; // sum 64 != head_dim 128
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Flux3KleinConfig::distilled();
    bad.eps = -1e-6;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    assert!(matches!(
        Flux3KleinModel::new(bad.clone()),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        Flux3Transformer2DModel::load(bad, &WeightLoader::manifest()),
        Err(Error::Config(_))
    ));

    // Invalid step state & block & pipeline shapes
    let cfg = tiny_config(false);
    let engine = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 1024 * 1024).unwrap();
    let rope = RopeTable::from_nd_axes(
        &ctx,
        &joint_position_ids(1, 2, 2, &[]),
        &cfg.axes_dims_rope,
        cfg.rope_theta,
        RopeLayout::Interleaved,
    )
    .unwrap();
    assert!(matches!(
        Flux3KleinStepState::allocate(&ctx, &cfg, 0, 2, rope.clone()),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        Flux3KleinStepState::allocate(&ctx, &cfg, 3, 2, rope.clone()), // 3+2 != rope.len()=4
        Err(Error::Config(_))
    ));
    assert!(matches!(
        Flux3KleinStepState::allocate_full(&ctx, &cfg, 2, 2, 0, 2, None, rope.clone(), None),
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
    assert!(matches!(
        reference_canvas(0, 128),
        Err(Error::Config(_))
    ));

    // Block segment coverage & hidden width checks
    let block_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 55);
    let block = Flux3ParallelBlock::load(&cfg, &block_loader).unwrap();
    let mut bad_hidden = ctx.alloc_persistent([4, cfg.dim - 2], DType::Bf16).unwrap();
    let mod_row = ctx.alloc_persistent([1, 3 * cfg.dim], DType::Bf16).unwrap();
    assert!(matches!(
        block.forward(
            &ctx,
            &mut bad_hidden,
            &[ModeModSegment { offset: 0, len: 4, mod_row: &mod_row }],
            &rope,
            0,
            0,
            1
        ),
        Err(Error::Config(_))
    ));
    let mut ok_hidden = ctx.alloc_persistent([4, cfg.dim], DType::Bf16).unwrap();
    assert!(matches!(
        block.forward(
            &ctx,
            &mut ok_hidden,
            &[ModeModSegment { offset: 0, len: 3, mod_row: &mod_row }], // 3 != 4
            &rope,
            0,
            0,
            1
        ),
        Err(Error::Config(_))
    ));
    // Overlapping segments whose lengths sum to seq (2 + 2 == 4, but offset 1 != cursor 2)
    assert!(matches!(
        block.forward(
            &ctx,
            &mut ok_hidden,
            &[
                ModeModSegment { offset: 0, len: 2, mod_row: &mod_row },
                ModeModSegment { offset: 1, len: 2, mod_row: &mod_row },
            ],
            &rope,
            0,
            0,
            1
        ),
        Err(Error::Config(_))
    ));
    // Non-zero starting offset
    assert!(matches!(
        block.forward(
            &ctx,
            &mut ok_hidden,
            &[ModeModSegment { offset: 1, len: 4, mod_row: &mod_row }],
            &rope,
            0,
            0,
            1
        ),
        Err(Error::Config(_))
    ));

    // Pipeline invalid width (not divisible by patch_px), non-finite guidance, and invalid prompt_embeds width
    let tf = Flux3Transformer2DModel::load(
        cfg.clone(),
        &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 66),
    )
    .unwrap();
    let mut pipe = Flux3KleinPipeline::new(Arc::clone(&engine), tf, false);
    let mut noop = NoopCallbacks::default();
    let bad_req = GenerateRequest::text_to_image(FLUX3_PATCH_PX - 1, 32, 1);
    assert!(matches!(
        pipe.generate(&bad_req, &mut noop),
        Err(Error::Config(_))
    ));

    let bad_nan_guidance = GenerateRequest::text_to_image(32, 32, 1).with_guidance(f32::NAN);
    assert!(matches!(
        pipe.generate(&bad_nan_guidance, &mut noop),
        Err(Error::Config(_))
    ));

    let bad_inf_guidance = GenerateRequest::text_to_image(32, 32, 1).with_guidance(f32::INFINITY);
    assert!(matches!(
        pipe.generate(&bad_inf_guidance, &mut noop),
        Err(Error::Config(_))
    ));

    let bad_pe_req = GenerateRequest::text_to_image(32, 32, 1)
        .with_prompt_embeds(Tensor::from_host_bf16(&[0u8; 2 * 10 * 2], [2, 10]).unwrap());
    assert!(matches!(
        pipe.generate(&bad_pe_req, &mut noop),
        Err(Error::Config(_))
    ));
}
