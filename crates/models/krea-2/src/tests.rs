//! Unit test suite for `krea-2`:
//! - Exact 430/430 transformer & 194/194 shared `AutoencoderKLQwenImage` manifest bijection
//!   against `crates/tensorfs-tools/families/krea-2.json`.
//! - Component detection, `Krea2ShiftSchedule` defaults, 3D RoPE position IDs, builtin adapters,
//!   latent pack/unpack round-trip, Krea CFG formula parity, scratch-storage branch bias segments,
//!   and negative `Error::Config` validation.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use strassen::Error;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::models::{BlockGroupKind, DenoiseGeometry, DitArchitecture};
use strassen::tensor::{DType, StorageRef};
use strassen::weights::WeightLoader;
use strassen::{QuantLane, SmArch};
use strassen_components::vae::qwen_image::{QwenImage21Vae, QwenImageVaeVariant};
use tensorfs::format::{
    Body, ClassRef, Component, Config, Dtype as TfDtype, Location, Tensor as TfTensor,
};

use crate::model::build_branch_bias_segments;
use crate::{
    KREA2_EXPECTED_TRANSFORMER_TENSORS, KREA2_EXPECTED_VAE_TENSORS, KREA2_PIXEL_STRIDE,
    KREA2_TURBO_DEFAULT_GUIDANCE, KREA2_TURBO_DEFAULT_STEPS,
    Krea2BuiltinAdapter, Krea2Config, Krea2GenerateParams, Krea2ImgInOverride, Krea2Model,
    Krea2RefSpec, krea_cfg_combine, krea_cfg_combine_tensor, krea2_position_ids,
    krea2_position_ids_with_specs,
    krea2_tensor_lane, krea2_vae_config, looks_like_krea2_component, pack_krea2_latents,
    sinusoidal_timestep_emb_f32, unpack_krea2_latents, verify_manifest_bijection,
};

fn family_json_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tensorfs-tools/families/krea-2.json")
}

fn load_family_component_keys(component_name: &str) -> Vec<(String, Vec<u64>)> {
    let raw = std::fs::read_to_string(family_json_path())
        .expect("crates/tensorfs-tools/families/krea-2.json must exist in workspace");
    let json: serde_json::Value = serde_json::from_str(&raw).expect("parse krea-2.json");
    let keys = json["components"][component_name]["keys"]
        .as_array()
        .unwrap_or_else(|| panic!("missing components.{component_name}.keys"));
    keys.iter()
        .map(|pair| {
            let arr = pair.as_array().expect("key/shape pair");
            let k = arr[0].as_str().expect("key string").to_owned();
            let shape: Vec<u64> = arr[1]
                .as_array()
                .expect("shape array")
                .iter()
                .map(|d| d.as_u64().expect("dim u64"))
                .collect();
            (k, shape)
        })
        .collect()
}

#[test]
fn manifest_exact_430_bijection_against_tensorfs_family_json() {
    let family_keys = load_family_component_keys("transformer");
    assert_eq!(
        family_keys.len(),
        KREA2_EXPECTED_TRANSFORMER_TENSORS,
        "krea-2.json transformer should contain exactly 430 tensors"
    );

    let model = Krea2Model::raw();
    let manifest = model.manifest();
    let expected = model.expected_tensors();
    assert_eq!(expected.len(), KREA2_EXPECTED_TRANSFORMER_TENSORS);

    verify_manifest_bijection(&expected, &family_keys)
        .expect("430/430 Krea2Transformer2DModel manifest bijection must match krea-2.json");

    // Verify exact pinned vs streamed block decomposition:
    // 66 pinned shared tensors + 28 streamed blocks * 13 tensors = 430.
    let groups = model.block_groups();
    assert_eq!(groups.len(), 29);
    assert_eq!(groups[0].kind, BlockGroupKind::PinnedShared);
    assert_eq!(groups[0].tensor_keys.len(), 66);
    for (idx, g) in groups[1..].iter().enumerate() {
        assert_eq!(g.kind, BlockGroupKind::StreamedBlock);
        assert_eq!(g.name, format!("transformer_blocks.{idx}"));
        assert_eq!(g.tensor_keys.len(), 13);
    }

    // Verify exact quantizable linear count: 28 blocks * 8 block linears = 224.
    let quantizable_count = manifest.weights.iter().filter(|w| w.quantizable).count();
    assert_eq!(quantizable_count, 28 * 8);
    for w in &manifest.weights {
        let lane = krea2_tensor_lane(QuantLane::Int8ConvRot, &w.key);
        assert_eq!(
            lane == QuantLane::Int8ConvRot,
            w.quantizable,
            "krea2_tensor_lane disagreement on {}",
            w.key
        );
    }

    // Verify canonical depth `img_in.modules_to_save` manifest shape `[6144, 128]` + bias `[6144]`.
    let ov_loader = WeightLoader::manifest();
    let _ov = Krea2ImgInOverride::load(
        Krea2BuiltinAdapter::Depth,
        Krea2BuiltinAdapter::Depth.default_widened_in_channels(model.config.in_channels),
        model.config.dim,
        &ov_loader,
    )
    .expect("canonical depth override manifest");
    let ov_manifest = ov_loader.finish_manifest();
    assert_eq!(ov_manifest.weights.len(), 2);
    assert_eq!(ov_manifest.weights[0].key, "img_in.modules_to_save.weight");
    assert_eq!(ov_manifest.weights[0].shape.as_slice(), &[6144, 128]);
    assert_eq!(ov_manifest.weights[1].key, "img_in.modules_to_save.bias");
    assert_eq!(ov_manifest.weights[1].shape.as_slice(), &[6144]);
}

#[test]
fn shared_194_tensor_qwen_image_vae_bijection_against_krea2_family_json() {
    let family_vae_keys = load_family_component_keys("vae");
    assert_eq!(
        family_vae_keys.len(),
        KREA2_EXPECTED_VAE_TENSORS,
        "krea-2.json vae should contain exactly 194 tensors"
    );

    let vae_cfg = krea2_vae_config();
    assert_eq!(vae_cfg.variant, QwenImageVaeVariant::QwenImageRgb);
    assert_eq!(vae_cfg.spatial_scale_factor(), 8);
    assert_eq!(vae_cfg.z_dim, 16);
    assert_eq!(vae_cfg.in_channels, 3);
    assert_eq!(vae_cfg.out_channels, 3);

    let expected_vae = QwenImage21Vae::expected_tensors(vae_cfg).expect("VAE expected tensors");
    assert_eq!(expected_vae.len(), KREA2_EXPECTED_VAE_TENSORS);
    verify_manifest_bijection(&expected_vae, &family_vae_keys)
        .expect("194/194 AutoencoderKLQwenImage VAE bijection must match krea-2.json");
}

#[test]
fn dit_architecture_component_detection_and_schedule_defaults() {
    let family_keys = load_family_component_keys("transformer");
    let comp = Component {
        name: "transformer".into(),
        class: ClassRef::new("diffusers", "0.42.1", "Krea2Transformer2DModel"),
        config: serde_json::from_str(
            r#"{"in_channels": 64, "num_layers": 28, "rope_theta": 1000.0}"#,
        )
        .expect("parse config map"),
        tensors: family_keys
            .iter()
            .map(|(k, shape)| TfTensor {
                key: k.clone(),
                shape: shape.clone(),
                dtype: TfDtype::BF16,
                body: Body::Data(Location::default()),
            })
            .collect(),
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert!(looks_like_krea2_component(&comp));
    let inferred = Krea2Model::from_component(&comp).expect("infer Krea2Model from component");
    assert_eq!(inferred.family(), "krea2");
    assert_eq!(inferred.variant_name(), "krea-2-raw");
    assert_eq!(inferred.component_name(), "transformer");
    assert_eq!(inferred.class_names(), &["Krea2Transformer2DModel"]);
    assert_eq!(inferred.config.dim, 6144);
    assert_eq!(inferred.config.num_heads, 48);
    assert_eq!(inferred.config.num_kv_heads, 12);
    assert_eq!(inferred.config.head_dim, 128);
    assert_eq!(inferred.config.intermediate, 16384);
    assert_eq!(inferred.config.num_layers, 28);
    assert_eq!(inferred.config.axes_dims_rope, [32, 48, 48]);
    assert_eq!(inferred.config.text_num_layers, 12);
    assert_eq!(inferred.config.text_dim, 2560);

    let geom = DenoiseGeometry::image_1024();
    let spec = inferred.block_graph_spec(0, &geom, QuantLane::Int8ConvRot);
    assert_eq!(spec.block_index, 0);
    assert_eq!(spec.name, "transformer_blocks.0");
    assert!(spec.region_bytes > 0);
    let tape = <crate::Krea2Plugin as strassen_model::ModelPlugin>::build_dry_run_tape(
        &crate::Krea2Plugin::new(),
        SmArch::Sm89,
        1,
        0,
        &geom,
        &strassen_model::WeightSlots::new(),
    )
    .expect("krea2 dry-run tape");
    let act_bytes = strassen::plan::DevicePrepPlan::prepare(
        &tape,
        &strassen::plan::OfflineUnknownResolver,
        1,
    )
    .working_activation_bytes();
    assert!(act_bytes > 0);
    assert!(inferred.pinned_bf16_bytes() > 0);

    // Non-Krea component must not match `looks_like_krea2_component`.
    let other_comp = Component {
        name: "transformer".into(),
        class: ClassRef::new("diffusers", "0.42.1", "Flux2Transformer2DModel"),
        config: Config::new(),
        tensors: vec![],
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert!(!looks_like_krea2_component(&other_comp));
}

#[test]
fn krea2_position_ids_and_builtin_adapters() {
    // 1. Legacy after-ref position IDs: combined seq = 3 (text) + 4 (target) + 4 (ref) = 11.
    let pos_ids = krea2_position_ids(3, 2, 2, &[(2, 2)]).expect("pos_ids");
    assert_eq!(pos_ids.len(), 11);
    assert_eq!(pos_ids[0], vec![0.0, 0.0, 0.0]);
    assert_eq!(pos_ids[3], vec![0.0, 0.0, 0.0]);
    assert_eq!(pos_ids[6], vec![0.0, 1.0, 1.0]);
    assert_eq!(pos_ids[7], vec![1.0, 0.0, 0.0]);
    assert_eq!(pos_ids[10], vec![1.0, 1.0, 1.0]);

    // 2. Exact RoPE position ID order `[text | before0 | before1 | target]` with fractional/beside origins.
    let text_len = 3usize;
    let (grid_h, grid_w) = (2usize, 2usize);
    let img_tokens = grid_h * grid_w;
    let ref0 = Krea2RefSpec::before(1, 2, 1.0, 0.5, 0.0, 1.0); // 2 tokens (scene, aligned)
    let ref1 = Krea2RefSpec::before(2, 1, 2.0, 0.0, grid_w as f32, 2.0); // 2 tokens (person, beside, boost=2)
    let specs = vec![ref0, ref1];
    let spec_pos_ids = krea2_position_ids_with_specs(text_len, grid_h, grid_w, &specs).unwrap();
    assert_eq!(spec_pos_ids.len(), text_len + 2 + 2 + img_tokens);
    // ref0 starts at `text_len`: (frame=1.0, row=0.5, col=0.0), (1.0, 0.5, 1.0)
    assert_eq!(spec_pos_ids[text_len], vec![1.0, 0.5, 0.0]);
    assert_eq!(spec_pos_ids[text_len + 1], vec![1.0, 0.5, 1.0]);
    // ref1 starts at `text_len + 2`: (frame=2.0, row=0.0, col=2.0), (2.0, 1.0, 2.0) (beside!)
    assert_eq!(spec_pos_ids[text_len + 2], vec![2.0, 0.0, 2.0]);
    assert_eq!(spec_pos_ids[text_len + 3], vec![2.0, 1.0, 2.0]);
    // target starts at `text_len + 4`: (frame=0.0, row=0.0, col=0.0)
    assert_eq!(spec_pos_ids[text_len + 4], vec![0.0, 0.0, 0.0]);

    // 3. All 5 built-in adapters have distinct mode IDs and expected widened channels.
    let mut mode_ids = BTreeSet::new();
    for ad in Krea2BuiltinAdapter::ALL {
        assert!(mode_ids.insert(ad.mode_id()));
        assert!(!ad.as_str().is_empty());
        if ad == Krea2BuiltinAdapter::Edit {
            assert!(!ad.supports_img_in_modules_to_save());
            assert_eq!(ad.default_widened_in_channels(64), 64);
        } else {
            assert!(ad.supports_img_in_modules_to_save());
            assert_eq!(ad.default_widened_in_channels(64), 128);
        }
    }
}

#[test]
fn krea2_latent_pack_unpack_cfg_combine_and_turbo_defaults() {
    let ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 4 * 1024 * 1024).expect("ctx");

    // 1. 2x2 pack/unpack exact round-trip.
    let nchw_vals: Vec<f32> = (0..4 * 4 * 4).map(|i| (i as f32) * 0.125 - 2.0).collect();
    let z_nchw = ctx
        .from_host_f32_as_bf16(&nchw_vals, [1, 4, 4, 4])
        .expect("z_nchw");
    let packed = pack_krea2_latents(&ctx, &z_nchw, 2).expect("pack");
    assert_eq!(packed.shape(), &[1, 4, 16]);
    let unpacked = unpack_krea2_latents(&ctx, &packed, 2, 2, 2).expect("unpack");
    assert_eq!(unpacked.shape(), &[1, 4, 4, 4]);
    let rt_vals = unpacked.to_host_f32(&ctx).expect("rt_vals");
    for (orig, rt) in z_nchw
        .to_host_f32(&ctx)
        .unwrap()
        .iter()
        .zip(rt_vals.iter())
    {
        assert!((orig - rt).abs() < 1e-6, "pack/unpack round-trip mismatch");
    }

    // 2. `krea_cfg_combine_tensor` exact parity with `krea_cfg_combine`.
    let vc_vals = vec![1.0f32, -0.5, 2.0, 0.25];
    let vu_vals = vec![0.25f32, 0.5, -1.0, 0.25];
    let vc = ctx.from_host_f32(&vc_vals, [1, 1, 4]).expect("vc");
    let vu = ctx.from_host_f32(&vu_vals, [1, 1, 4]).expect("vu");
    let g0 = krea_cfg_combine_tensor(&ctx, &vc, &vu, 0.0).expect("g=0");
    assert_eq!(g0.to_host_f32(&ctx).unwrap(), vc_vals);

    let g35 = krea_cfg_combine_tensor(&ctx, &vc, &vu, 3.5).expect("g=3.5");
    let mut want = vec![0.0f32; 4];
    krea_cfg_combine(&vc_vals, &vu_vals, 3.5, &mut want);
    for (got, w) in g35.to_host_f32(&ctx).unwrap().iter().zip(want.iter()) {
        assert!(
            (got - w).abs() < 1e-6,
            "Krea CFG mismatch: got {got}, want {w}"
        );
    }

    // 3. Turbo regime defaults (8 steps, guidance 0.0, distilled).
    let turbo_params = Krea2GenerateParams::turbo(1024, 1024);
    assert_eq!(turbo_params.steps, KREA2_TURBO_DEFAULT_STEPS);
    assert_eq!(turbo_params.guidance, KREA2_TURBO_DEFAULT_GUIDANCE);
    assert!(turbo_params.distilled);
}

#[test]
fn negative_error_config_validation_for_zero_dims_and_invalid_guidance() {
    // 1. Zero / invalid Krea2Config dimensions.
    let mut bad = Krea2Config::tiny_test();
    bad.dim = 0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Krea2Config::tiny_test();
    bad.num_heads = 0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Krea2Config::tiny_test();
    bad.num_kv_heads = 0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Krea2Config::tiny_test();
    bad.num_heads = 5;
    bad.num_kv_heads = 2; // not divisible
    bad.dim = 5 * bad.head_dim;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Krea2Config::tiny_test();
    bad.dim = 100; // != num_heads * head_dim
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Krea2Config::tiny_test();
    bad.axes_dims_rope = [4, 4, 4]; // sum 12 != head_dim 16
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Krea2Config::tiny_test();
    bad.num_layers = 0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Krea2Config::tiny_test();
    bad.in_channels = 0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Krea2Config::tiny_test();
    bad.text_num_layers = 0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Krea2Config::tiny_test();
    bad.rope_theta = 0.0;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Krea2Config::tiny_test();
    bad.eps = -1e-5;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    // 2. Invalid guidance (`-0.1`, `25.0`, `NaN`, `Inf`) and invalid canvas / steps.
    assert!(matches!(
        Krea2GenerateParams::raw(1024, 1024)
            .with_guidance(-0.1)
            .validate(KREA2_PIXEL_STRIDE),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        Krea2GenerateParams::raw(1024, 1024)
            .with_guidance(25.0)
            .validate(KREA2_PIXEL_STRIDE),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        Krea2GenerateParams::raw(1024, 1024)
            .with_guidance(f32::NAN)
            .validate(KREA2_PIXEL_STRIDE),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        Krea2GenerateParams::raw(1024, 1024)
            .with_guidance(f32::INFINITY)
            .validate(KREA2_PIXEL_STRIDE),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        Krea2GenerateParams::raw(0, 1024).validate(KREA2_PIXEL_STRIDE),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        Krea2GenerateParams::raw(1030, 1024).validate(KREA2_PIXEL_STRIDE),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        Krea2GenerateParams::raw(1024, 1024)
            .with_steps(0)
            .validate(KREA2_PIXEL_STRIDE),
        Err(Error::Config(_))
    ));

    // 3. Invalid guidance directly on `krea_cfg_combine_tensor`.
    let ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 4 * 1024 * 1024).expect("ctx");
    let v = ctx.from_host_f32(&[1.0, 2.0], [1, 2]).expect("v");
    assert!(matches!(
        krea_cfg_combine_tensor(&ctx, &v, &v, -1.0),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        krea_cfg_combine_tensor(&ctx, &v, &v, f32::NAN),
        Err(Error::Config(_))
    ));

    // 4. Non-finite timestep refused.
    assert!(matches!(
        sinusoidal_timestep_emb_f32(&[f32::NAN], 16),
        Err(Error::Config(_))
    ));

    // 5. Zero batch/channels refused by pack/unpack.
    let zero_b = ctx.alloc([0, 4, 4, 4], DType::Bf16).expect("zero_b");
    assert!(matches!(
        pack_krea2_latents(&ctx, &zero_b, 2),
        Err(Error::Config(_))
    ));
    let zero_c = ctx.alloc([1, 0, 4, 4], DType::Bf16).expect("zero_c");
    assert!(matches!(
        pack_krea2_latents(&ctx, &zero_c, 2),
        Err(Error::Config(_))
    ));
    let zero_b_packed = ctx.alloc([0, 4, 16], DType::Bf16).expect("zero_b_packed");
    assert!(matches!(
        unpack_krea2_latents(&ctx, &zero_b_packed, 2, 2, 2),
        Err(Error::Config(_))
    ));
}

#[test]
fn krea2_branch_bias_segments_use_deterministic_scratch_storage_for_step_graph_safety() {
    let mut ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 4 * 1024 * 1024).unwrap();
    let specs = vec![
        Krea2RefSpec::before(2, 2, 1.0, 0.0, 0.0, 2.0),
        Krea2RefSpec::after(2, 2, 2.0),
    ];

    let collect_offsets = |ctx: &mut StepCtx| -> Vec<usize> {
        ctx.begin_step();
        let segs = build_branch_bias_segments(ctx, 3, 4, &specs, true).unwrap();
        assert_eq!(segs.len(), 3);
        assert!(segs[0].bias_1d.is_none());
        let mut offsets = Vec::new();
        for (idx, seg) in segs.iter().enumerate().skip(1) {
            let t = seg
                .bias_1d
                .as_ref()
                .unwrap_or_else(|| panic!("segment {idx} expected bias_1d"));
            match t.storage() {
                StorageRef::Scratch { byte_offset, .. } => offsets.push(*byte_offset),
                other => panic!(
                    "segment {idx} bias_1d MUST use StorageRef::Scratch for CUDA StepGraph safety, got {other:?}"
                ),
            }
        }
        offsets
    };

    let step1_offsets = collect_offsets(&mut ctx);
    let step2_offsets = collect_offsets(&mut ctx);
    assert_eq!(step1_offsets.len(), 2);
    assert_eq!(
        step1_offsets, step2_offsets,
        "scratch byte offsets must be identical across steps so captured CUDA StepGraphs replay safely"
    );
}

#[test]
fn krea2_shift_schedule_matches_python_reference() {
    let raw_52 = crate::Krea2ShiftSchedule::raw(4096).sigmas(52);
    let raw_fn = crate::krea2_schedule(52, 4096, false);
    assert_eq!(raw_52, raw_fn);
    assert_eq!(raw_52.len(), 53);
    let exp_raw_head = [
        1.0,
        0.992_139_935,
        0.984_095_573,
        0.975_860_238,
        0.967_426_956,
    ];
    for (i, &want) in exp_raw_head.iter().enumerate() {
        assert!((raw_52[i] - want).abs() < 1e-6);
    }
    assert!((raw_52[50] - 0.090_082_69).abs() < 1e-6);
    assert!((raw_52[51] - 0.046_283_74).abs() < 1e-6);
    assert_eq!(raw_52[52], 0.0);

    let turbo_8 = crate::Krea2ShiftSchedule::turbo().sigmas(8);
    let turbo_fn = crate::krea2_schedule(8, 16384, true);
    assert_eq!(turbo_8, turbo_fn);
    let exp_turbo_8 = [
        1.0,
        0.956_723_69,
        0.904_530_76,
        0.840_348_78,
        0.759_510_93,
        0.654_566_76,
        0.512_844_15,
        0.310_901_08,
        0.0,
    ];
    assert_eq!(turbo_8.len(), exp_turbo_8.len());
    for (i, &want) in exp_turbo_8.iter().enumerate() {
        assert!((turbo_8[i] - want).abs() < 1e-6);
    }
}
