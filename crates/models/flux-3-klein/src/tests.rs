use std::collections::BTreeMap;

use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::models::{BlockGroupKind, DenoiseGeometry, DitArchitecture};
use strassen::nn::{RopeLayout, RopeTable};
use strassen::weights::WeightLoader;
use strassen::{Error, QuantLane, SmArch, inspect_header_with_architecture};
use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfTensor};

use crate::config::{
    FLUX3_BASE_DEFAULT_GUIDANCE, FLUX3_BASE_DEFAULT_STEPS, FLUX3_DEFAULT_ALPHA,
    FLUX3_TURBO_DEFAULT_STEPS, Flux3AlphaSchedule, Flux3KleinConfig, Flux3KleinModel,
    Flux3KleinRegime, alpha_shift_schedule, flux3_klein_tensor_lane,
    looks_like_flux3_klein_component, parse_family_manifest_json, resolve_sampling_plan,
    truncate_schedule_for_denoise, verify_manifest_bijection,
};
use crate::layout::{
    canvas_box, detect_layout_table, is_finished_layout_caption, prepare_multi_reference_rgb,
    prepare_single_reference_rgb, reconcile_layout_table, reference_canvas,
};
use crate::model::{
    Flux3StepLayout, Flux3Transformer2DModel, image_position_ids, joint_position_ids,
    reference_position_ids, text_position_ids, timestep_sinusoidal_bf16,
};
use strassen_model::SlotPool;

const FAMILY_JSON: &str = include_str!("../../../tensorfs-tools/families/flux-3-klein.json");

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
    assert_eq!(distilled.family(), "flux3-klein");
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
    let tape = <crate::Flux3KleinPlugin as strassen_model::ModelPlugin>::build_dry_run_tape(
        &crate::Flux3KleinPlugin::new(),
        SmArch::Sm89,
        1,
        0,
        &geom,
        &strassen_model::WeightSlots::new(),
    )
    .expect("flux3-klein dry-run tape");
    let activation_bytes = strassen::plan::DevicePrepPlan::prepare(
        &tape,
        &strassen::plan::OfflineUnknownResolver,
        1,
    )
    .working_activation_bytes();
    assert!(activation_bytes > 0);
    let report = inspect_header_with_architecture(
        &header,
        &model,
        24 * 1024 * 1024 * 1024,
        geom,
        activation_bytes,
        16,
        true,
        SmArch::Sm89,
    )
    .expect("inspect FLUX.3 Klein plan");
    assert_eq!(report.family, "flux3-klein");
    assert_eq!(report.total_tensors, 359);
    assert_eq!(report.block_count, 43);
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
// 3. Structural GraphKey Sensitivity (`strassen::toolkit::graph_cache`)
// ============================================================================

#[test]
fn flux3_structural_graph_key_distinguishes_flow_map_refs_cache_lora_and_cfg() {
    let cfg = tiny_config(false);
    let ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 1024 * 1024).unwrap();
    let rope = RopeTable::from_nd_axes(
        &ctx,
        &joint_position_ids(2, 2, 3, &[(1, 2)]),
        &cfg.axes_dims_rope,
        cfg.rope_theta,
        RopeLayout::Interleaved,
    )
    .unwrap();
    let mut slots = SlotPool::new();
    let layout = Flux3StepLayout::prepare(
        &ctx,
        &mut slots,
        &cfg,
        4,
        2,
        1,
        3,
        Some(3),
        rope,
        None,
        0,
        11,
        1,
    )
    .unwrap();
    let mut layout_lora = Flux3StepLayout::prepare(
        &ctx,
        &mut slots,
        &cfg,
        4,
        2,
        1,
        3,
        Some(3),
        layout.rope_joint.clone(),
        None,
        1,
        11,
        1,
    )
    .unwrap();
    let h0 = layout.build_graph_key(&slots, false, true, false).fingerprint();
    let h_flow = layout.build_graph_key(&slots, true, true, false).fingerprint();
    let h_uncached = layout
        .build_graph_key(&slots, false, false, false)
        .fingerprint();
    let h_uncond = layout
        .build_graph_key(&slots, false, false, true)
        .fingerprint();
    let h_lora = layout_lora
        .build_graph_key(&slots, false, true, false)
        .fingerprint();
    layout_lora.ref_count = 2;
    let h_refc = layout_lora
        .build_graph_key(&slots, false, true, false)
        .fingerprint();
    assert_ne!(h0, h_flow);
    assert_ne!(h0, h_uncached);
    assert_ne!(h_uncached, h_uncond);
    assert_ne!(h0, h_lora);
    assert_ne!(h_lora, h_refc);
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

    // Invalid step layout & utility shapes
    let cfg = tiny_config(false);
    let ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 1024 * 1024).unwrap();
    let rope = RopeTable::from_nd_axes(
        &ctx,
        &joint_position_ids(1, 2, 2, &[]),
        &cfg.axes_dims_rope,
        cfg.rope_theta,
        RopeLayout::Interleaved,
    )
    .unwrap();
    let mut slots = SlotPool::new();
    assert!(matches!(
        Flux3StepLayout::prepare(&ctx, &mut slots, &cfg, 0, 0, 0, 2, None, rope.clone(), None, 0, 0, 1),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        Flux3StepLayout::prepare(&ctx, &mut slots, &cfg, 3, 0, 0, 2, None, rope.clone(), None, 0, 0, 1),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        Flux3StepLayout::prepare(&ctx, &mut slots, &cfg, 2, 2, 0, 2, None, rope, None, 0, 0, 1),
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
}

// ============================================================================
// 6. ModelPlugin End-to-End Execution, Taps, Preemption & Schema Enforcement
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
    use strassen_components::vae::{VaeConfig, VaeDecoder, VaeEncoder};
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
fn model_plugin_executes_real_dit_vae_denoise_loop_taps_and_yield_gate_end_to_end() {
    use std::sync::Arc;
    use std::thread;

    use cozy_plugin_spec::{ImageFormat, ModelOutput, SchemaError};
    use serde_json::json;
    use strassen::{StepYieldGate, YieldWaitOutcome};
    use strassen_components::vae::{SHARED_FLUX2_VAE_RESOURCE_KEY, SharedFlux2VaeHandle};
    use strassen_model::{ErasedModelPlugin, LocalRunHarness, ModelError, ModelPlugin, compare_against_oracle};

    use crate::{Flux3KleinPlugin, Flux3KleinSession};

    for flow_map in [true, false] {
        let cfg = tiny_config(flow_map);
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic(QuantLane::Bf16, 42);
        let transformer = Flux3Transformer2DModel::load(cfg.clone(), &loader).expect("load tiny DiT");
        // tiny_config has in_channels=16 => packed 2x2 patchify of latent_channels=4 -> 16 channels, patch_px=16
        let vae = Arc::new(build_tiny_flux2_vae(4));
        let session = Flux3KleinSession::new(Arc::clone(&engine), transformer, false);

        let plugin = Flux3KleinPlugin::new().with_graphs(false);
        assert_eq!(plugin.spec().id, "_/flux.3-klein");

        // Preempt between step 0 and step 1 via StepYieldGate.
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

        // Verify all 4 required parity oracle taps were captured cleanly.
        let tap_names: Vec<&str> = report.taps.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            tap_names,
            vec!["text.hidden", "v.step0", "latent.final", "image"],
            "flow_map={flow_map} must capture all 4 oracle boundaries"
        );
        assert!(report.decoded_rgb.is_some());
        assert!(report.output_digest.is_some());

        // Second warm invocation on the same session must produce identical oracle taps (100% deterministic).
        let report_warm = {
            let mut ctx = harness.ctx().unwrap();
            let _ = plugin.run_wire(&mut ctx, ep, payload).unwrap();
            ctx.oracle_report(plugin.spec().id, "f32", 7)
        };
        let cmp = compare_against_oracle(&report, &report_warm, 0.9999, 60.0)
            .expect("warm re-run must match oracle bit-for-bit");
        assert!(cmp.passed);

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
    use cozy_plugin_spec::{MediaKind, ResolvedStagedMedia, StagedInputs};
    use serde_json::json;
    use strassen_model::{ErasedModelPlugin, PrepareMeta};

    use crate::{
        Flux3KleinPlugin, resolve_flux3_klein_canvas_dimensions, resolve_flux3_klein_size,
    };

    let plugin = Flux3KleinPlugin::new();
    let meta = PrepareMeta {
        application: String::new(),
        variant_name: "flux-3-klein-4b".into(),
        block_count: 43,
        residency_mode: None,
        single_image_output: false,
        encode_only: false,
    };

    // 1. Default generate (Base) vs generate_turbo vs image vs upscale.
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
    // Unstaged file fails closed during resolve_staged_prepared.
    assert!(
        plugin
            .resolve_staged_prepared(&mut p_up, &StagedInputs::new())
            .is_err()
    );
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("lowres.png");
    std::fs::write(&p, b"placeholder").unwrap();
    let staged = StagedInputs::new().with(ResolvedStagedMedia::from_path(
        "lowres.png",
        MediaKind::Image,
        p,
    ));
    plugin.resolve_staged_prepared(&mut p_up, &staged).unwrap();

    // 2. Edit target promotion + boxes/regions + raw path rejection (cr-359).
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

    // 3. Rejects > 10 references, unknown box keys, degenerate boxes, and non-bool prompt_drafting.
    let eleven: Vec<serde_json::Value> = (0..11).map(|i| json!(format!("img-{i}.png"))).collect();
    assert!(
        plugin
            .prepare_wire("generate", json!({"references": eleven}), &meta)
            .is_err()
    );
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
    assert!(
        plugin
            .prepare_wire("generate", json!({"prompt_drafting": "yes"}), &meta)
            .is_err()
    );

    // 4. Canvas dimension inheritance rules (Owner decisions 2026-12-17 & 2026-12-18).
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

#[test]
fn flux3_klein_dry_run_tape_passes_live_step_verifier_and_catches_unbudgeted_alloc() {
    use strassen::plan::{DevicePrepPlan, MapWorkspaceResolver, OfflineUnknownResolver, StepVerifier};
    use strassen::{DType, DenoiseGeometry, Engine, QuantLane, SmArch, StepCtx, WeightLoader};
    use strassen_model::{ModelPlugin, SlotPool, WeightSlots};

    // 1. Canonical plugin dry_run_step produces a real non-empty tape with sdpa: tags & peak > 0.
    let plugin = crate::Flux3KleinPlugin::new();
    let canonical_tape = plugin
        .build_dry_run_tape(SmArch::Sm89, 1, 0, &DenoiseGeometry::image_1024(), &WeightSlots::new())
        .expect("Flux3KleinPlugin::build_dry_run_tape");
    assert!(!canonical_tape.ops.is_empty());
    assert!(canonical_tape.ops.iter().any(|o| o.vendor_plan_tag.as_deref().is_some_and(|t| t.starts_with("sdpa:"))));
    let canonical_plan = DevicePrepPlan::prepare(&canonical_tape, &OfflineUnknownResolver, 1);
    assert!(canonical_plan.activation_peak_bytes > 0);

    // 2. Real anti-cheat StepVerifier proof on tiny_config: Engine::dry_run -> DevicePrepPlan ->
    //    real Engine::cpu forward_velocity MUST pass; extra unbudgeted alloc MUST fail!
    let cfg = tiny_config(true);
    let geom = DenoiseGeometry::image(64, 64).with_text_tokens(8);
    let mut weights = WeightSlots::new();
    weights.insert_resource("transformer_config", std::sync::Arc::new(cfg.clone()));
    let tape = plugin
        .build_dry_run_tape(SmArch::Sm89, 1, 0, &geom, &weights)
        .expect("tiny Flux3 dry-run tape");
    let plan = DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1);
    assert!(plan.activation_peak_bytes > 0 && !tape.ops.is_empty());

    let cpu_eng = Engine::cpu(SmArch::Sm89);
    let mut cpu_ctx = StepCtx::with_engine(std::sync::Arc::clone(&cpu_eng), 32 * 1024 * 1024).unwrap();
    let img_tokens = geom.latent_tokens(crate::FLUX3_PATCH_PX).max(1);
    let txt_tokens = geom.text_tokens as usize;
    let rope = strassen::nn::RopeTable::from_1d(
        &cpu_ctx,
        img_tokens + txt_tokens,
        cfg.head_dim,
        cfg.rope_theta,
        strassen::nn::RopeLayout::Interleaved,
    )
    .unwrap();
    let mut slots = SlotPool::new();
    let mut layout = Flux3StepLayout::prepare(
        &cpu_ctx,
        &mut slots,
        &cfg,
        img_tokens,
        0,
        0,
        txt_tokens,
        None,
        rope,
        None,
        0,
        0,
        0,
    )
    .unwrap();
    let cpu_wl = WeightLoader::synthetic_on(cpu_eng, QuantLane::Bf16, 0).with_vram_budget(u64::MAX, 0);
    let mut dit = Flux3Transformer2DModel::load(cfg.clone(), &cpu_wl).unwrap();

    cpu_ctx.attach_step_verifier(StepVerifier::strict(&tape, &plan));
    dit.forward_velocity(&mut cpu_ctx, &slots, &mut layout, None, 1.0, Some(0.75), false, false, 0, 4)
        .expect("real CPU forward_velocity");
    let report = cpu_ctx
        .finish_step_verification()
        .expect("real FLUX.3 Klein CPU step must pass StepVerifier against dry-run tape");
    assert_eq!(report.observed_op_fingerprint, report.expected_op_fingerprint);
    assert!(report.observed_op_count > 10);
    assert!(report.observed_bytes <= report.planned_bytes);

    // 3. Anti-cheat negative proof: injecting an unbudgeted allocation (> planned peak) MUST fail loudly!
    let overshoot_elems = (plan.max_rank_peak_bytes() as usize / 2) + 1024 * 1024;
    cpu_ctx.attach_step_verifier(StepVerifier::strict(&tape, &plan));
    dit.forward_velocity(&mut cpu_ctx, &slots, &mut layout, None, 1.0, Some(0.75), false, false, 0, 4)
        .unwrap();
    cpu_ctx
        .scope(|s| s.alloc([overshoot_elems], DType::Bf16).map(|_| ()))
        .unwrap();
    let err = cpu_ctx
        .finish_step_verification()
        .expect_err("extra unbudgeted allocation must fail StepVerifier");
    assert!(err.observed_bytes > err.planned_bytes);

    // 4. Anti-cheat structural proof: injecting an extra unbudgeted op MUST fail loudly!
    cpu_ctx.attach_step_verifier(StepVerifier::strict(&tape, &plan));
    dit.forward_velocity(&mut cpu_ctx, &slots, &mut layout, None, 1.0, Some(0.75), false, false, 0, 4)
        .unwrap();
    let extra_in = cpu_ctx.alloc_persistent([1, 4], DType::Bf16).unwrap();
    let _ = strassen::nn::silu(&cpu_ctx, &extra_in).unwrap();
    let op_err = cpu_ctx
        .finish_step_verification()
        .expect_err("extra unbudgeted op must fail StepVerifier");
    assert!(op_err.op_mismatch.is_some());
}
