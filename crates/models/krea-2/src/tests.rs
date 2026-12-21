//! Unit & integration test suite for `krea-2` on `strassen::author` + `CudaExecBackend`:
//! - Exact 430/430 transformer & 194/194 shared `AutoencoderKLQwenImage` manifest bijection
//!   against `crates/tensorfs-tools/families/krea-2.json`.
//! - Record-time projection shape-mismatch refusal (`AuthorError::WeightShapeMismatch`).
//! - Component detection, `Krea2ShiftSchedule` exact parity, 3D RoPE position IDs & tables,
//!   builtin adapters, 2x2 latent pack/unpack round-trip, Krea CFG formula, negative `Error::Config`.
//! - Independent pure-Rust eager reference vs `strassen::author` + `CudaExecBackend` across Base,
//!   Split TextFusion+Step, Identity Edit `before` ref (`boost = 2.0`), arbitrary non-integer boost
//!   (`boost = 1.5`), isolated `after` ref + `t = 0.0`, and `img_in.modules_to_save` override.
//! - Residency ladder (`FullResident` -> warm 0 B pinned movement -> OOM step-down bit-identical +
//!   unplanned allocation negative control).
//! - End-to-end `Krea2Plugin` execution (Raw CFG & Turbo): cold-boot stages, oracle taps, warm
//!   plan persistence, `set_loras` invalidation, cancellation, and `StepYieldGate` yield.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

use cozy_plugin_spec::{ImageFormat, ModelOutput, SchemaError};
use serde_json::json;
use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
use strassen::author::{AuthorError, decode_f32_slice, encode_f32_slice};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, HardwareBudget, LiveBackendConfig, NodeId,
    OomStepDownRunner, ResidencyMode, VMM_PAGE_GRANULARITY_BYTES, WeightEncoding,
    compile_plan_ladder, verify_schedule,
};
use strassen::models::{BlockGroupKind, DitArchitecture};
use strassen::nn::{RopeLayout, RopeTable};
use strassen::weights::WeightLoader;
use strassen::{DType, Error, QuantLane, SmArch, StepYieldGate, YieldWaitOutcome};
use strassen_components::vae::qwen_image::{
    QwenImage21Vae, QwenImage21VaeConfig, QwenImageVaeVariant,
};
use strassen_model::{
    ErasedModelPlugin, LocalRunHarness, ModelError, ModelPlugin, ModelSession,
    compare_against_oracle,
};
use tensorfs::format::{
    Body, ClassRef, Component, Config, Dtype as TfDtype, Location, Tensor as TfTensor,
};

use crate::model::synthetic_tensor_values;
use crate::{
    KREA2_EXPECTED_TRANSFORMER_TENSORS, KREA2_EXPECTED_VAE_TENSORS, KREA2_PIXEL_STRIDE,
    KREA2_TURBO_DEFAULT_GUIDANCE, KREA2_TURBO_DEFAULT_STEPS, Krea2BuiltinAdapter, Krea2Config,
    Krea2GenerateParams, Krea2Model, Krea2Plugin, Krea2RefSpec, Krea2Session, Krea2StepSpec,
    compute_krea2_rope_tables_f32, derive_manifest_from_author_forward,
    encode_krea2_rope_tables_f32, krea_cfg_combine, krea2_position_ids,
    krea2_position_ids_with_specs, krea2_tensor_lane, krea2_vae_config,
    looks_like_krea2_component, pack_krea2_latents_f32, populate_synthetic_krea2_weights,
    record_krea2_full_graph, record_krea2_step_graph, record_krea2_text_fusion_graph,
    sinusoidal_timestep_bytes, sinusoidal_timestep_emb_f32, unpack_krea2_latents_f32,
    verify_manifest_bijection,
};

const MIB: u64 = 1024 * 1024;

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

// ============================================================================
// 1. Single-Recording 430/430 Transformer & 194/194 VAE Bijection + Binding
// ============================================================================

#[test]
fn manifest_exact_430_bijection_against_tensorfs_family_json() {
    let family_keys = load_family_component_keys("transformer");
    assert_eq!(
        family_keys.len(),
        KREA2_EXPECTED_TRANSFORMER_TENSORS,
        "krea-2.json transformer should contain exactly 430 tensors"
    );

    let model = Krea2Model::raw();
    let expected = model.expected_tensors();
    assert_eq!(expected.len(), KREA2_EXPECTED_TRANSFORMER_TENSORS);

    verify_manifest_bijection(&expected, &family_keys)
        .expect("430/430 Krea2Transformer2DModel manifest bijection must match krea-2.json");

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

    // 28 blocks * 8 block linears = 224 quantizable tensors.
    let quantizable_count = expected.iter().filter(|w| w.quantizable).count();
    assert_eq!(quantizable_count, 28 * 8);
    for w in &expected {
        let lane = krea2_tensor_lane(QuantLane::Int8ConvRot, &w.key);
        assert_eq!(
            lane == QuantLane::Int8ConvRot,
            w.quantizable,
            "krea2_tensor_lane disagreement on {}",
            w.key
        );
    }

    // Canonical depth `img_in.modules_to_save` widened shape `[6144, 128]`.
    assert_eq!(
        Krea2BuiltinAdapter::Depth.default_widened_in_channels(model.config.in_channels),
        128
    );
    assert!(model.estimated_block_bytes(QuantLane::Int8ConvRot) > 0);
}

#[test]
fn single_projection_shape_mismatch_refuses_at_record_time_before_launch() {
    let cfg = Krea2Config::tiny_test();
    let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let mut resolver = populate_synthetic_krea2_weights(&cfg, 7, DType::F32, &mut backend).unwrap();
    resolver
        .insert_shaped(
            "model",
            "transformer_blocks.0.attn.to_q.weight",
            vec![cfg.dim, cfg.dim / 2],
            WeightEncoding::F32,
        )
        .unwrap();

    let spec = Krea2StepSpec::base(4, 2);
    let err = record_krea2_step_graph(&cfg, &spec, DType::F32, &resolver)
        .expect_err("corrupted projection shape must refuse during Net::record");
    assert!(matches!(
        err,
        AuthorError::WeightShapeMismatch {
            ref key,
            ref expected,
            ref actual,
            ..
        } if key == "transformer_blocks.0.attn.to_q.weight"
            && expected == &[cfg.dim, cfg.dim]
            && actual == &[cfg.dim, cfg.dim / 2]
    ));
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
    assert_eq!(inferred.config.dim, 6144);
    assert_eq!(inferred.config.num_heads, 48);
    assert_eq!(inferred.config.num_kv_heads, 12);
    assert_eq!(inferred.config.head_dim, 128);
    assert_eq!(inferred.config.intermediate, 16384);
    assert_eq!(inferred.config.num_layers, 28);
    assert_eq!(inferred.config.axes_dims_rope, [32, 48, 48]);
    assert_eq!(inferred.config.text_num_layers, 12);
    assert_eq!(inferred.config.text_dim, 2560);
    assert!(inferred.pinned_bf16_bytes() > 0);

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
fn krea2_position_ids_rope_tables_and_builtin_adapters() {
    let pos_ids = krea2_position_ids(3, 2, 2, &[(2, 2)]).expect("pos_ids");
    assert_eq!(pos_ids.len(), 11);
    assert_eq!(pos_ids[0], vec![0.0, 0.0, 0.0]);
    assert_eq!(pos_ids[3], vec![0.0, 0.0, 0.0]);
    assert_eq!(pos_ids[6], vec![0.0, 1.0, 1.0]);
    assert_eq!(pos_ids[7], vec![1.0, 0.0, 0.0]);
    assert_eq!(pos_ids[10], vec![1.0, 1.0, 1.0]);

    let text_len = 3usize;
    let (grid_h, grid_w) = (2usize, 2usize);
    let img_tokens = grid_h * grid_w;
    let ref0 = Krea2RefSpec::before(1, 2, 1.0, 0.5, 0.0, 1.0);
    let ref1 = Krea2RefSpec::before(2, 1, 2.0, 0.0, grid_w as f32, 2.0);
    let specs = vec![ref0, ref1];
    let spec_pos_ids = krea2_position_ids_with_specs(text_len, grid_h, grid_w, &specs).unwrap();
    assert_eq!(spec_pos_ids.len(), text_len + 2 + 2 + img_tokens);
    assert_eq!(spec_pos_ids[text_len], vec![1.0, 0.5, 0.0]);
    assert_eq!(spec_pos_ids[text_len + 1], vec![1.0, 0.5, 1.0]);
    assert_eq!(spec_pos_ids[text_len + 2], vec![2.0, 0.0, 2.0]);
    assert_eq!(spec_pos_ids[text_len + 3], vec![2.0, 1.0, 2.0]);
    assert_eq!(spec_pos_ids[text_len + 4], vec![0.0, 0.0, 0.0]);

    // Pure-Rust 3D RoPE table matches `RopeTable::from_nd_axes` bit-for-bit.
    let axes = [4, 6, 6];
    let (cos_ours, sin_ours) = compute_krea2_rope_tables_f32(&spec_pos_ids, &axes, 1000.0).unwrap();
    let ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 1024 * 1024).unwrap();
    let ref_rope =
        RopeTable::from_nd_axes(&ctx, &spec_pos_ids, &axes, 1000.0, RopeLayout::Interleaved).unwrap();
    assert_eq!(cos_ours, ctx.to_host_f32(ref_rope.cos()).unwrap());
    assert_eq!(sin_ours, ctx.to_host_f32(ref_rope.sin()).unwrap());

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
    let nchw_vals: Vec<f32> = (0..4 * 4 * 4).map(|i| (i as f32) * 0.125 - 2.0).collect();
    let packed = pack_krea2_latents_f32(&nchw_vals, 1, 4, 4, 4, 2).expect("pack");
    assert_eq!(packed.len(), 4 * 16);
    let unpacked = unpack_krea2_latents_f32(&packed, 1, 2, 2, 4, 2).expect("unpack");
    assert_eq!(unpacked, nchw_vals, "2x2 pack/unpack must be an exact identity");

    let vc_vals = vec![1.0f32, -0.5, 2.0, 0.25];
    let vu_vals = vec![0.25f32, 0.5, -1.0, 0.25];
    let mut g0 = vec![0.0f32; 4];
    krea_cfg_combine(&vc_vals, &vu_vals, 0.0, &mut g0);
    assert_eq!(g0, vc_vals);

    let mut g35 = vec![0.0f32; 4];
    krea_cfg_combine(&vc_vals, &vu_vals, 3.5, &mut g35);
    let expected = [
        1.0 + 3.5 * 0.75,
        -0.5 + 3.5 * -1.0,
        2.0 + 3.5 * 3.0,
        0.25,
    ];
    for (got, want) in g35.iter().zip(expected.iter()) {
        assert!((got - want).abs() < 1e-6);
    }

    let turbo_params = Krea2GenerateParams::turbo(1024, 1024);
    assert_eq!(turbo_params.steps, KREA2_TURBO_DEFAULT_STEPS);
    assert_eq!(turbo_params.guidance, KREA2_TURBO_DEFAULT_GUIDANCE);
    assert!(turbo_params.distilled);
}

#[test]
fn negative_error_config_validation_for_zero_dims_and_invalid_guidance() {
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
    bad.num_kv_heads = 2;
    bad.dim = 5 * bad.head_dim;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Krea2Config::tiny_test();
    bad.dim = 100;
    assert!(matches!(bad.validate(), Err(Error::Config(_))));

    let mut bad = Krea2Config::tiny_test();
    bad.axes_dims_rope = [4, 4, 4];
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

    assert!(matches!(
        Krea2GenerateParams::raw(1024, 1024).with_guidance(-0.1).validate(KREA2_PIXEL_STRIDE),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        Krea2GenerateParams::raw(1024, 1024).with_guidance(25.0).validate(KREA2_PIXEL_STRIDE),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        Krea2GenerateParams::raw(1024, 1024).with_guidance(f32::NAN).validate(KREA2_PIXEL_STRIDE),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        Krea2GenerateParams::raw(1024, 1024).with_guidance(f32::INFINITY).validate(KREA2_PIXEL_STRIDE),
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
        Krea2GenerateParams::raw(1024, 1024).with_steps(0).validate(KREA2_PIXEL_STRIDE),
        Err(Error::Config(_))
    ));

    assert!(matches!(sinusoidal_timestep_emb_f32(&[f32::NAN], 16), Err(Error::Config(_))));
    assert!(matches!(pack_krea2_latents_f32(&[], 0, 4, 4, 4, 2), Err(Error::Config(_))));
    assert!(matches!(pack_krea2_latents_f32(&[], 1, 0, 4, 4, 2), Err(Error::Config(_))));
    assert!(matches!(unpack_krea2_latents_f32(&[], 0, 2, 2, 4, 2), Err(Error::Config(_))));
}

#[test]
fn krea2_shift_schedule_matches_python_reference() {
    let raw_52 = crate::Krea2ShiftSchedule::raw(4096).sigmas(52);
    let raw_fn = crate::krea2_schedule(52, 4096, false);
    assert_eq!(raw_52, raw_fn);
    assert_eq!(raw_52.len(), 53);
    let exp_raw_head = [1.0, 0.992_139_935, 0.984_095_573, 0.975_860_238, 0.967_426_956];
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
        1.0, 0.956_723_69, 0.904_530_76, 0.840_348_78, 0.759_510_93, 0.654_566_76, 0.512_844_15,
        0.310_901_08, 0.0,
    ];
    assert_eq!(turbo_8.len(), exp_turbo_8.len());
    for (i, &want) in exp_turbo_8.iter().enumerate() {
        assert!((turbo_8[i] - want).abs() < 1e-6);
    }
}

// ============================================================================
// 2. Independent Pure-Rust Eager Reference vs `strassen::author` + `CudaExecBackend`
//    (Base, Split TextFusion+Step, Identity Edit Boost=2, Non-Int Boost=1.5,
//     Isolated After-Ref + Zero-Timestep, and `img_in.modules_to_save` Override)
// ============================================================================

fn ref_linear(x: &[f32], w: &[f32], b: Option<&[f32]>, rows: usize, in_f: usize, out_f: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * out_f];
    for r in 0..rows {
        for c in 0..out_f {
            let mut acc = b.map_or(0.0, |bv| bv[c]);
            for k in 0..in_f {
                acc += x[r * in_f + k] * w[c * in_f + k];
            }
            out[r * out_f + c] = acc;
        }
    }
    out
}

fn ref_gelu_tanh(x: &[f32]) -> Vec<f32> {
    let c = (2.0_f32 / std::f32::consts::PI).sqrt();
    x.iter()
        .map(|&a| 0.5_f32 * a * (1.0_f32 + (c * (a + 0.044_715_f32 * a * a * a)).tanh()))
        .collect()
}

fn ref_zc_rmsnorm(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let base = r * dim;
        let sq: f32 = x[base..base + dim].iter().map(|&v| v * v).sum();
        let inv = 1.0_f32 / (sq / (dim as f32) + eps).sqrt();
        for c in 0..dim {
            out[base + c] = x[base + c] * inv * (1.0_f32 + w[c]);
        }
    }
    out
}

fn ref_apply_rope(x: &[f32], cos: &[f32], sin: &[f32], seq: usize, heads: usize, hd: usize) -> Vec<f32> {
    let half = hd / 2;
    let mut out = vec![0.0_f32; seq * heads * hd];
    for s in 0..seq {
        for h in 0..heads {
            let base = (s * heads + h) * hd;
            for i in 0..half {
                let cv = cos[s * half + i];
                let sv = sin[s * half + i];
                out[base + 2 * i] = x[base + 2 * i] * cv - x[base + 2 * i + 1] * sv;
                out[base + 2 * i + 1] = x[base + 2 * i] * sv + x[base + 2 * i + 1] * cv;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn ref_krea2_attn(
    w: &BTreeMap<String, Vec<f32>>,
    prefix: &str,
    x: &[f32],
    batch: usize,
    seq: usize,
    dim: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    eps: f32,
    rope: Option<(&[f32], &[f32])>,
    spec: Option<&Krea2StepSpec>,
) -> Vec<f32> {
    let kv_dim = kv_heads * hd;
    let rows = batch * seq;
    let q_lin = ref_linear(x, &w[&format!("{prefix}.to_q.weight")], None, rows, dim, dim);
    let k_lin = ref_linear(x, &w[&format!("{prefix}.to_k.weight")], None, rows, dim, kv_dim);
    let v_lin = ref_linear(x, &w[&format!("{prefix}.to_v.weight")], None, rows, dim, kv_dim);
    let gate = ref_linear(x, &w[&format!("{prefix}.to_gate.weight")], None, rows, dim, dim);

    let mut q = ref_zc_rmsnorm(&q_lin, &w[&format!("{prefix}.norm_q.weight")], rows * heads, hd, eps);
    let mut k = ref_zc_rmsnorm(&k_lin, &w[&format!("{prefix}.norm_k.weight")], rows * kv_heads, hd, eps);
    if let Some((cos, sin)) = rope {
        assert_eq!(batch, 1);
        q = ref_apply_rope(&q, cos, sin, seq, heads, hd);
        k = ref_apply_rope(&k, cos, sin, seq, kv_heads, hd);
    }

    let scale = 1.0_f32 / (hd as f32).sqrt();
    let heads_per_kv = heads / kv_heads;
    let mut attn = vec![0.0_f32; rows * dim];
    let mut scores = vec![0.0_f32; seq];
    for bi in 0..batch {
        for h in 0..heads {
            let kvh = h / heads_per_kv;
            for qi in 0..seq {
                let qb = ((bi * seq + qi) * heads + h) * hd;
                let mut max_s = f32::NEG_INFINITY;
                for ki in 0..seq {
                    let mut bias = 0.0_f32;
                    if let Some(sp) = spec {
                        if sp.isolate_after_refs && qi >= sp.target_end() && ki < sp.target_end() {
                            bias = f32::NEG_INFINITY;
                        } else if qi >= sp.target_start() && qi < sp.target_end() {
                            for &(ks, ke, bits) in &sp.target_boosts {
                                if ki >= ks && ki < ke {
                                    bias += f32::from_bits(bits).ln();
                                }
                            }
                        }
                    }
                    if bias.is_infinite() {
                        scores[ki] = f32::NEG_INFINITY;
                        continue;
                    }
                    let kb = ((bi * seq + ki) * kv_heads + kvh) * hd;
                    let dot: f32 = (0..hd).map(|d| q[qb + d] * k[kb + d]).sum();
                    scores[ki] = dot * scale + bias;
                    max_s = max_s.max(scores[ki]);
                }
                let mut sum_e = 0.0_f32;
                for s in &mut scores {
                    if s.is_finite() {
                        *s = (*s - max_s).exp();
                        sum_e += *s;
                    } else {
                        *s = 0.0;
                    }
                }
                for d in 0..hd {
                    let mut acc = 0.0_f32;
                    for ki in 0..seq {
                        let vb = ((bi * seq + ki) * kv_heads + kvh) * hd;
                        acc += (scores[ki] / sum_e) * v_lin[vb + d];
                    }
                    attn[qb + d] = acc;
                }
            }
        }
    }
    let gated: Vec<f32> = attn
        .iter()
        .zip(gate.iter())
        .map(|(&a, &g)| a * (1.0_f32 / (1.0_f32 + (-g).exp())))
        .collect();
    ref_linear(&gated, &w[&format!("{prefix}.to_out.0.weight")], None, rows, dim, dim)
}

fn ref_krea2_ff(w: &BTreeMap<String, Vec<f32>>, prefix: &str, x: &[f32], rows: usize, dim: usize, inter: usize) -> Vec<f32> {
    let g = ref_linear(x, &w[&format!("{prefix}.gate.weight")], None, rows, dim, inter);
    let u = ref_linear(x, &w[&format!("{prefix}.up.weight")], None, rows, dim, inter);
    let act: Vec<f32> = g.iter().zip(u.iter()).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
    ref_linear(&act, &w[&format!("{prefix}.down.weight")], None, rows, inter, dim)
}

#[allow(clippy::too_many_arguments)]
fn ref_krea2_full_forward(
    w: &BTreeMap<String, Vec<f32>>,
    cfg: &Krea2Config,
    spec: &Krea2StepSpec,
    latent: &[f32],
    enc_text: &[f32],
    t_sin: &[f32],
    t_zero_sin: Option<&[f32]>,
    channel_control: Option<&[f32]>,
    ref_latents: Option<&[f32]>,
    cos: &[f32],
    sin: &[f32],
) -> Vec<f32> {
    let d = cfg.dim;
    let td = cfg.text_dim;
    let tl = cfg.text_num_layers;
    let t_seq = spec.text_tokens;

    // 1. TextFusion
    let mut lw = enc_text.to_vec();
    for i in 0..cfg.num_layerwise_text_blocks {
        let p = format!("text_fusion.layerwise_blocks.{i}");
        let n1 = ref_zc_rmsnorm(&lw, &w[&format!("{p}.norm1.weight")], t_seq * tl, td, cfg.eps);
        let a = ref_krea2_attn(
            w, &format!("{p}.attn"), &n1, t_seq, tl, td, cfg.text_num_heads, cfg.text_num_kv_heads, cfg.text_head_dim(), cfg.eps, None, None,
        );
        for (dst, &av) in lw.iter_mut().zip(a.iter()) { *dst += av; }
        let n2 = ref_zc_rmsnorm(&lw, &w[&format!("{p}.norm2.weight")], t_seq * tl, td, cfg.eps);
        let f = ref_krea2_ff(w, &format!("{p}.ff"), &n2, t_seq * tl, td, cfg.text_intermediate);
        for (dst, &fv) in lw.iter_mut().zip(f.iter()) { *dst += fv; }
    }
    let proj_w = &w["text_fusion.projector.weight"];
    let mut refined = vec![0.0_f32; t_seq * td];
    for s in 0..t_seq {
        for c in 0..td {
            let mut acc = 0.0_f32;
            for l in 0..tl {
                acc += lw[(s * tl + l) * td + c] * proj_w[l];
            }
            refined[s * td + c] = acc;
        }
    }
    for i in 0..cfg.num_refiner_text_blocks {
        let p = format!("text_fusion.refiner_blocks.{i}");
        let n1 = ref_zc_rmsnorm(&refined, &w[&format!("{p}.norm1.weight")], t_seq, td, cfg.eps);
        let a = ref_krea2_attn(
            w, &format!("{p}.attn"), &n1, 1, t_seq, td, cfg.text_num_heads, cfg.text_num_kv_heads, cfg.text_head_dim(), cfg.eps, None, None,
        );
        for (dst, &av) in refined.iter_mut().zip(a.iter()) { *dst += av; }
        let n2 = ref_zc_rmsnorm(&refined, &w[&format!("{p}.norm2.weight")], t_seq, td, cfg.eps);
        let f = ref_krea2_ff(w, &format!("{p}.ff"), &n2, t_seq, td, cfg.text_intermediate);
        for (dst, &fv) in refined.iter_mut().zip(f.iter()) { *dst += fv; }
    }
    let tn = ref_zc_rmsnorm(&refined, &w["txt_in.norm.weight"], t_seq, td, cfg.eps);
    let th1 = ref_gelu_tanh(&ref_linear(&tn, &w["txt_in.linear_1.weight"], Some(&w["txt_in.linear_1.bias"]), t_seq, td, d));
    let fused_text = ref_linear(&th1, &w["txt_in.linear_2.weight"], Some(&w["txt_in.linear_2.bias"]), t_seq, d, d);

    // 2. Timestep embed
    let embed_t = |ts: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let h1 = ref_gelu_tanh(&ref_linear(ts, &w["time_embed.linear_1.weight"], Some(&w["time_embed.linear_1.bias"]), 1, cfg.timestep_embed_dim, d));
        let temb = ref_linear(&h1, &w["time_embed.linear_2.weight"], Some(&w["time_embed.linear_2.bias"]), 1, d, d);
        let tmod = ref_linear(&ref_gelu_tanh(&temb), &w["time_mod_proj.weight"], Some(&w["time_mod_proj.bias"]), 1, d, 6 * d);
        (temb, tmod)
    };
    let (temb, temb_mod) = embed_t(t_sin);
    let temb_mod_zero = t_zero_sin.map(|t0| embed_t(t0).1);

    // 3. Image & ref projections
    let img_proj = if let Some(ov_c) = spec.control_in_channels {
        let combined: Vec<f32> = if let Some(ctrl) = channel_control {
            let mut v = Vec::with_capacity(spec.img_tokens * ov_c);
            for t in 0..spec.img_tokens {
                v.extend_from_slice(&latent[t * cfg.in_channels..(t + 1) * cfg.in_channels]);
                v.extend_from_slice(&ctrl[t * spec.channel_control_channels..(t + 1) * spec.channel_control_channels]);
            }
            v
        } else {
            latent.to_vec()
        };
        ref_linear(&combined, &w["img_in.modules_to_save.weight"], Some(&w["img_in.modules_to_save.bias"]), spec.img_tokens, ov_c, d)
    } else {
        ref_linear(latent, &w["img_in.weight"], Some(&w["img_in.bias"]), spec.img_tokens, cfg.in_channels, d)
    };
    let ref_proj = ref_latents.map(|rl| {
        ref_linear(rl, &w["img_in.weight"], Some(&w["img_in.bias"]), spec.total_ref_tokens(), cfg.in_channels, d)
    });

    let mut hidden = Vec::with_capacity(spec.total_seq_len() * d);
    hidden.extend_from_slice(&fused_text);
    if let Some(ref rp) = ref_proj && spec.before_ref_tokens > 0 {
        hidden.extend_from_slice(&rp[..spec.before_ref_tokens * d]);
    }
    hidden.extend_from_slice(&img_proj);
    if let Some(ref rp) = ref_proj && spec.after_ref_tokens > 0 {
        hidden.extend_from_slice(&rp[spec.before_ref_tokens * d..]);
    }

    // 4. DiT blocks
    let total_seq = spec.total_seq_len();
    for i in 0..cfg.num_layers {
        let p = format!("transformer_blocks.{i}");
        let table = &w[&format!("{p}.scale_shift_table")];
        let m: Vec<f32> = temb_mod.iter().zip(table.iter()).map(|(a, b)| a + b).collect();
        let zm: Option<Vec<f32>> = temb_mod_zero
            .as_ref()
            .map(|tz| tz.iter().zip(table.iter()).map(|(a, b)| a + b).collect());

        let mod_row = |n: &[f32], sc_off: usize, sh_off: usize| -> Vec<f32> {
            let mut out = vec![0.0_f32; total_seq * d];
            for s in 0..total_seq {
                let row = if let Some(ref z) = zm && s >= spec.target_end() { z } else { &m };
                for c in 0..d {
                    out[s * d + c] = n[s * d + c] * (1.0 + row[sc_off * d + c]) + row[sh_off * d + c];
                }
            }
            out
        };

        let n1 = ref_zc_rmsnorm(&hidden, &w[&format!("{p}.norm1.weight")], total_seq, d, cfg.eps);
        let h1 = mod_row(&n1, 0, 1);
        let a = ref_krea2_attn(
            w, &format!("{p}.attn"), &h1, 1, total_seq, d, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cfg.eps, Some((cos, sin)), Some(spec),
        );
        for s in 0..total_seq {
            let row = if let Some(ref z) = zm && s >= spec.target_end() { z } else { &m };
            for c in 0..d {
                hidden[s * d + c] += a[s * d + c] * row[2 * d + c];
            }
        }

        let n2 = ref_zc_rmsnorm(&hidden, &w[&format!("{p}.norm2.weight")], total_seq, d, cfg.eps);
        let h2 = mod_row(&n2, 3, 4);
        let f = ref_krea2_ff(w, &format!("{p}.ff"), &h2, total_seq, d, cfg.intermediate);
        for s in 0..total_seq {
            let row = if let Some(ref z) = zm && s >= spec.target_end() { z } else { &m };
            for c in 0..d {
                hidden[s * d + c] += f[s * d + c] * row[5 * d + c];
            }
        }
    }

    // 5. Final layer
    let img_h = &hidden[spec.target_start() * d..spec.target_end() * d];
    let fl_t = &w["final_layer.scale_shift_table"];
    let fl_n = ref_zc_rmsnorm(img_h, &w["final_layer.norm.weight"], spec.img_tokens, d, cfg.eps);
    let mut fl_mod = vec![0.0_f32; spec.img_tokens * d];
    for s in 0..spec.img_tokens {
        for c in 0..d {
            let sc = temb[c] + fl_t[c];
            let sh = temb[c] + fl_t[d + c];
            fl_mod[s * d + c] = fl_n[s * d + c] * (1.0 + sc) + sh;
        }
    }
    ref_linear(&fl_mod, &w["final_layer.linear.weight"], Some(&w["final_layer.linear.bias"]), spec.img_tokens, d, cfg.out_channels)
}

fn synthetic_f32_weight_map(cfg: &Krea2Config, seed: u64) -> BTreeMap<String, Vec<f32>> {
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
fn author_forward_matches_independent_eager_reference_across_all_krea2_modes() {
    let cfg = Krea2Config::tiny_test();
    let (grid_h, grid_w) = (2usize, 2usize);
    let img_tokens = grid_h * grid_w;
    let txt_tokens = 3usize;

    let modes: &[(&str, Vec<Krea2RefSpec>, bool, bool, bool)] = &[
        ("base_t2i", vec![], false, false, false),
        (
            "identity_edit_boost2",
            vec![Krea2RefSpec::before(1, 2, 1.0, 0.5, 0.0, 2.0)],
            false,
            false,
            false,
        ),
        (
            "non_integer_boost15",
            vec![Krea2RefSpec::before(1, 2, 1.0, 0.0, 0.0, 1.5)],
            false,
            false,
            false,
        ),
        (
            "isolated_after_zero_t",
            vec![Krea2RefSpec::after(1, 2, 1.0)],
            true,
            true,
            false,
        ),
        ("depth_channel_control_override", vec![], false, false, true),
    ];

    for (label, ref_specs, isolate_after, zero_t, use_override) in modes {
        let mut spec = Krea2StepSpec::from_ref_specs(
            img_tokens, txt_tokens, ref_specs, *isolate_after, *zero_t,
        )
        .unwrap();

        let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
        let mut resolver = populate_synthetic_krea2_weights(&cfg, 23, DType::F32, &mut backend).unwrap();
        let mut ref_w = synthetic_f32_weight_map(&cfg, 23);

        let channel_ctrl: Option<Vec<f32>> = if *use_override {
            let ctrl_c = cfg.in_channels;
            let ov_c = cfg.in_channels + ctrl_c;
            spec.control_in_channels = Some(ov_c);
            spec.channel_control_channels = ctrl_c;
            let ov_w: Vec<f32> = (0..cfg.dim * ov_c).map(|i| ((i as f32) * 0.03).sin() * 0.01).collect();
            let ov_b: Vec<f32> = (0..cfg.dim).map(|i| ((i as f32) * 0.05).cos() * 0.01).collect();
            resolver.insert_shaped("override", "img_in.modules_to_save.weight", vec![cfg.dim, ov_c], WeightEncoding::F32).unwrap();
            resolver.insert_shaped("override", "img_in.modules_to_save.bias", vec![cfg.dim], WeightEncoding::F32).unwrap();
            backend.insert_weight_bytes("override", "img_in.modules_to_save.weight", encode_f32_slice(&ov_w, DType::F32).unwrap());
            backend.insert_weight_bytes("override", "img_in.modules_to_save.bias", encode_f32_slice(&ov_b, DType::F32).unwrap());
            ref_w.insert("img_in.modules_to_save.weight".into(), ov_w);
            ref_w.insert("img_in.modules_to_save.bias".into(), ov_b);
            Some((0..img_tokens * ctrl_c).map(|i| ((i as f32) * 0.17).cos() * 0.3).collect())
        } else {
            None
        };

        let latent: Vec<f32> = (0..img_tokens * cfg.in_channels)
            .map(|i| ((i as f32) * 0.13).sin() * 0.5)
            .collect();
        let enc_text: Vec<f32> = (0..txt_tokens * cfg.text_num_layers * cfg.text_dim)
            .map(|i| ((i as f32) * 0.07).cos() * 0.4)
            .collect();
        let ref_lat: Option<Vec<f32>> = (spec.total_ref_tokens() > 0).then(|| {
            (0..spec.total_ref_tokens() * cfg.in_channels)
                .map(|i| ((i as f32) * 0.19).sin() * 0.35)
                .collect()
        });

        let positions = krea2_position_ids_with_specs(txt_tokens, grid_h, grid_w, ref_specs).unwrap();
        let (cos_f32, sin_f32) =
            compute_krea2_rope_tables_f32(&positions, &cfg.axes_dims_rope, cfg.rope_theta).unwrap();
        let (cos_bytes, sin_bytes) =
            encode_krea2_rope_tables_f32(&positions, &cfg.axes_dims_rope, cfg.rope_theta).unwrap();
        let t_sin_bytes = sinusoidal_timestep_bytes(0.75, cfg.timestep_embed_dim, DType::F32).unwrap();
        let t_sin_f32 = decode_f32_slice(&t_sin_bytes, DType::F32).unwrap();
        let t_zero_bytes = spec
            .after_refs_zero_timestep
            .then(|| sinusoidal_timestep_bytes(0.0, cfg.timestep_embed_dim, DType::F32).unwrap());
        let t_zero_f32 = t_zero_bytes.as_ref().map(|b| decode_f32_slice(b, DType::F32).unwrap());

        let expected = ref_krea2_full_forward(
            &ref_w, &cfg, &spec, &latent, &enc_text, &t_sin_f32, t_zero_f32.as_deref(),
            channel_ctrl.as_deref(), ref_lat.as_deref(), &cos_f32, &sin_f32,
        );

        let budget = HardwareBudget {
            usable_vram_bytes: 256 * MIB,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 5.0,
        };

        let full_g = record_krea2_full_graph(&cfg, &spec, DType::F32, &resolver).unwrap();
        let full_l = compile_plan_ladder(&full_g, backend.target(), &budget).unwrap();
        verify_schedule(&full_g, full_l.primary().unwrap()).unwrap();

        let mut ord = vec![
            encode_f32_slice(&latent, DType::F32).unwrap(),
            encode_f32_slice(&enc_text, DType::F32).unwrap(),
            t_sin_bytes.clone(),
            cos_bytes.clone(),
            sin_bytes.clone(),
        ];
        if let Some(ref tz) = t_zero_bytes { ord.push(tz.clone()); }
        if let Some(ref cc) = channel_ctrl { ord.push(encode_f32_slice(cc, DType::F32).unwrap()); }
        if let Some(ref rl) = ref_lat { ord.push(encode_f32_slice(rl, DType::F32).unwrap()); }
        if spec.needs_target_row_bias_input() {
            ord.push(encode_f32_slice(&spec.build_target_row_bias_f32(), DType::F32).unwrap());
        }
        let mut ins = BTreeMap::new();
        for (&vid, b) in full_g.inputs.iter().zip(ord) { ins.insert(vid, b); }

        let (out, receipt) = OomStepDownRunner::run(&full_g, &full_l, &mut backend, &ins).unwrap();
        assert_eq!(out.allocations_during_run, 0);
        assert_eq!(receipt.winning_mode, ResidencyMode::FullResident);
        let actual = decode_f32_slice(&out.outputs[&full_g.outputs[0]], DType::F32).unwrap();
        let max_err = actual
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-4,
            "mode={label}: author forward diverged from independent eager reference (max_err={max_err})"
        );

        // Split `text_fusion` + `step` MUST be bit-identical to `krea2_full_forward`!
        let tf_g = record_krea2_text_fusion_graph(&cfg, txt_tokens, DType::F32, &resolver).unwrap();
        let tf_l = compile_plan_ladder(&tf_g, backend.target(), &budget).unwrap();
        let mut tf_in = BTreeMap::new();
        tf_in.insert(tf_g.inputs[0], encode_f32_slice(&enc_text, DType::F32).unwrap());
        let (tf_out, _) = OomStepDownRunner::run(&tf_g, &tf_l, &mut backend, &tf_in).unwrap();
        assert_eq!(tf_out.allocations_during_run, 0);

        let st_g = record_krea2_step_graph(&cfg, &spec, DType::F32, &resolver).unwrap();
        let st_l = compile_plan_ladder(&st_g, backend.target(), &budget).unwrap();
        let mut st_ord = vec![
            encode_f32_slice(&latent, DType::F32).unwrap(),
            tf_out.outputs[&tf_g.outputs[0]].clone(),
            t_sin_bytes,
            cos_bytes,
            sin_bytes,
        ];
        if let Some(tz) = t_zero_bytes { st_ord.push(tz); }
        if let Some(ref cc) = channel_ctrl { st_ord.push(encode_f32_slice(cc, DType::F32).unwrap()); }
        if let Some(ref rl) = ref_lat { st_ord.push(encode_f32_slice(rl, DType::F32).unwrap()); }
        if spec.needs_target_row_bias_input() {
            st_ord.push(encode_f32_slice(&spec.build_target_row_bias_f32(), DType::F32).unwrap());
        }
        let mut st_in = BTreeMap::new();
        for (&vid, b) in st_g.inputs.iter().zip(st_ord) { st_in.insert(vid, b); }
        let (st_out, _) = OomStepDownRunner::run(&st_g, &st_l, &mut backend, &st_in).unwrap();
        assert_eq!(st_out.allocations_during_run, 0);
        assert_eq!(
            st_out.outputs[&st_g.outputs[0]],
            out.outputs[&full_g.outputs[0]],
            "mode={label}: split text_fusion + step must be bit-identical to full forward"
        );
    }
}

// ============================================================================
// 3. Residency Ladder, Warm 0 B Pinned Movement & OOM Step-Down Parity
// ============================================================================

#[test]
fn author_residency_ladder_zero_allocs_and_oom_stepdown_bit_identical() {
    let mut cfg = Krea2Config::tiny_test();
    cfg.num_layers = 4; // 4 blocks * 2 MiB + arena(2 MiB) + pinned(2 MiB) = 12 MiB FullResident
    let spec = Krea2StepSpec::base(4, 2);
    let positions = krea2_position_ids(2, 2, 2, &[]).unwrap();
    let (cos_b, sin_b) =
        encode_krea2_rope_tables_f32(&positions, &cfg.axes_dims_rope, cfg.rope_theta).unwrap();
    let lat_b = encode_f32_slice(&vec![0.15_f32; 4 * cfg.in_channels], DType::Bf16).unwrap();
    let fused_b = encode_f32_slice(&vec![0.05_f32; 2 * cfg.dim], DType::Bf16).unwrap();
    let t_sin = sinusoidal_timestep_bytes(0.8, cfg.timestep_embed_dim, DType::Bf16).unwrap();

    let mut backend_full = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let resolver = populate_synthetic_krea2_weights(&cfg, 31, DType::Bf16, &mut backend_full).unwrap();
    let graph = record_krea2_step_graph(&cfg, &spec, DType::Bf16, &resolver).unwrap();
    assert_eq!(graph.blocks.len(), 4);

    let mut inputs = BTreeMap::new();
    for (&vid, b) in graph.inputs.iter().zip([lat_b, fused_b, t_sin, cos_b, sin_b]) {
        inputs.insert(vid, b);
    }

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
    let pinned_after_cold = backend_full.stats().pinned_bytes_uploaded_total;
    assert!(pinned_after_cold > 0);

    let (out_warm, _) =
        OomStepDownRunner::run(&graph, &ladder, &mut backend_full, &inputs).unwrap();
    assert_eq!(out_warm.outputs, out_full.outputs);
    assert_eq!(out_warm.allocations_during_run, 0);
    assert_eq!(backend_full.stats().pinned_bytes_uploaded_last_run, 0);
    assert_eq!(backend_full.stats().pinned_bytes_uploaded_total, pinned_after_cold);
    assert!(backend_full.stats().warm_prepare_hits >= 1);

    // Tight injected OOM cap (10 MiB < 12 MiB FullResident) steps down cleanly & bit-identically!
    let mut backend_oom = CudaExecBackend::with_config(
        Engine::cpu(SmArch::Sm120),
        LiveBackendConfig {
            enable_cuda_graphs: false,
            oom_limit_bytes: Some(5 * VMM_PAGE_GRANULARITY_BYTES),
        },
    );
    let _ = populate_synthetic_krea2_weights(&cfg, 31, DType::Bf16, &mut backend_oom).unwrap();
    let (out_oom, receipt_oom) =
        OomStepDownRunner::run(&graph, &ladder, &mut backend_oom, &inputs).unwrap();
    assert!(receipt_oom.step_downs >= 1);
    assert_ne!(receipt_oom.winning_mode, ResidencyMode::FullResident);
    assert!(backend_oom.stats().drain_count >= 1);
    assert_eq!(out_oom.allocations_during_run, 0);
    assert_eq!(out_oom.outputs, out_full.outputs);

    // Negative control: unplanned allocation after Ready MUST fail loudly!
    let mut backend_bad = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let _ = populate_synthetic_krea2_weights(&cfg, 31, DType::Bf16, &mut backend_bad).unwrap();
    backend_bad.inject_unplanned_alloc_at_node = Some(NodeId(0));
    let err = OomStepDownRunner::run(&graph, &ladder, &mut backend_bad, &inputs)
        .expect_err("unplanned allocation after Ready must fail loudly");
    assert!(matches!(err, ExecError::UnplannedAllocation { count: 1 }));
}

// ============================================================================
// 4. End-to-End `Krea2Plugin` Execution (Raw CFG & Turbo): Stages, Taps,
//    Warm Cache, LoRA Hot-Swap, Cancellation & Yield Gate
// ============================================================================

struct TinyMockKrea2TextEncoder {
    hidden_dim: usize,
}

impl strassen_model::TextEncoderService for TinyMockKrea2TextEncoder {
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

fn build_tiny_krea2_vae(z_dim: usize) -> QwenImage21Vae {
    // 6 stages -> spatial_scale_factor = 32, pixel_stride = 64 -> 256x256 image = 4x4 tokens!
    let cfg = QwenImage21VaeConfig {
        variant: QwenImageVaeVariant::QwenImageRgb,
        in_channels: 3,
        out_channels: 3,
        z_dim,
        base_dim: 4,
        decoder_base_dim: 4,
        dim_mult: vec![1, 1, 1, 1, 1, 1],
        num_res_blocks: 1,
        temperal_downsample: vec![false; 5],
        is_residual: false,
        conv_weights_2d: false,
        patch_size: None,
        norm_eps: 1e-6,
        latents_mean: vec![0.0; z_dim],
        latents_std: vec![1.0; z_dim],
    };
    let loader = WeightLoader::synthetic(QuantLane::Bf16, 77);
    QwenImage21Vae::load(cfg, &loader).expect("tiny Krea2Vae")
}

#[test]
fn model_plugin_executes_author_dit_vae_stages_taps_lora_cancel_and_yield_gate_end_to_end() {
    for turbo in [true, false] {
        let cfg = Krea2Config::tiny_test();
        let engine = Engine::cpu(SmArch::Sm120);
        let vae = Arc::new(build_tiny_krea2_vae(cfg.vae_channels()));
        let session = Krea2Session::synthetic(Arc::clone(&engine), cfg.clone(), 42, DType::Bf16, false)
            .unwrap()
            .with_vae(vae);

        let plugin = Krea2Plugin::new().with_graphs(false);
        assert_eq!(plugin.spec().id, "_/krea-2");

        let gate = StepYieldGate::new_arc();
        let handle = gate.request_yield();
        let waiter = thread::spawn(move || {
            let outcome = handle.wait_until_yielded();
            handle.release_yield();
            outcome
        });

        let mut harness = LocalRunHarness::new()
            .with_engine(Arc::clone(&engine))
            .with_text_encoder(TinyMockKrea2TextEncoder {
                hidden_dim: cfg.text_num_layers * cfg.text_dim,
            })
            .with_yield_gate(Arc::clone(&gate))
            .with_session(Box::new(session))
            .with_taps_enabled();

        let ep = if turbo { "generate_turbo" } else { "generate" };
        let payload = if turbo {
            json!({
                "prompt": "a tiny brass compass on slate",
                "aspect_ratio": "1:1",
                "megapixels": 0.0625,
                "steps": 2,
                "seed": 7
            })
        } else {
            json!({
                "prompt": "a tiny brass compass on slate",
                "negative_prompt": "blurry",
                "aspect_ratio": "1:1",
                "megapixels": 0.0625,
                "steps": 2,
                "guidance": 3.5,
                "seed": 7
            })
        };

        let (output, report) = {
            let mut ctx = harness.ctx().unwrap();
            let out = plugin.run_wire(&mut ctx, ep, payload.clone()).unwrap();
            let rep = ctx.oracle_report(plugin.spec().id, "f32", 7);
            assert_eq!(ctx.emitted_images().len(), 1);
            (out, rep)
        };

        assert_eq!(
            harness.sink.stages,
            vec!["loading text encoder", "encoding prompt", "denoising", "decoding"],
            "turbo={turbo} must emit explicit TE stages before denoising"
        );
        let outcome = waiter.join().unwrap();
        assert!(matches!(outcome, YieldWaitOutcome::Yielded { step_idx: 0, .. }));

        match output {
            ModelOutput::Image(img) => {
                assert_eq!(img.width, 256);
                assert_eq!(img.height, 256);
                assert_eq!(img.seed, Some(7));
                assert_eq!(img.format, ImageFormat::Webp);
                assert!(img.byte_len > 0);
            }
            other => panic!("expected ModelOutput::Image, got {other:?}"),
        }

        let tap_names: Vec<&str> = report.taps.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(tap_names, vec!["text.hidden", "v.step0", "latent.final", "image"]);

        // Warm 2nd run reuses cached plans with 0 B pinned weight movement & bit-identical oracle.
        let (report_warm, warm_plans, warm_pinned_last) = {
            let mut ctx = harness.ctx().unwrap();
            let _ = plugin.run_wire(&mut ctx, ep, payload.clone()).unwrap();
            let rep = ctx.oracle_report(plugin.spec().id, "f32", 7);
            let sess = ctx.session_as_mut::<Krea2Session>().unwrap();
            (rep, sess.cached_plan_count(), sess.backend().stats().pinned_bytes_uploaded_last_run)
        };
        assert!(warm_plans >= 2);
        assert_eq!(warm_pinned_last, 0);
        assert!(compare_against_oracle(&report, &report_warm, 0.9999, 60.0).unwrap().passed);

        // Runtime LoRA replacement invalidates cache and measurably alters step-0 velocity.
        let lora_delta = LoraLayerDelta::new(
            "final_layer.linear",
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
            ctx.session_as_mut::<Krea2Session>().unwrap().set_loras(lora_set).unwrap();
            let _ = plugin.run_wire(&mut ctx, ep, payload.clone()).unwrap();
            ctx.oracle_report(plugin.spec().id, "f32", 7)
        };
        assert_ne!(report_lora.taps[1].sketch, report.taps[1].sketch);

        // Cooperative cancellation aborts cleanly.
        {
            harness.cancel.store(true, std::sync::atomic::Ordering::Release);
            let mut ctx = harness.ctx().unwrap();
            assert!(matches!(plugin.run_wire(&mut ctx, ep, payload), Err(ModelError::Cancelled)));
            harness.cancel.store(false, std::sync::atomic::Ordering::Release);
        }

        // Retired `keep_unchanged` and unknown keys fail closed.
        {
            let mut ctx = harness.ctx().unwrap();
            let retired = plugin.run_wire(&mut ctx, ep, json!({"prompt": "hi", "keep_unchanged": true})).unwrap_err();
            assert!(matches!(retired, ModelError::Schema(SchemaError::RetiredField { ref field, .. }) if field == "keep_unchanged"));
            let unknown = plugin.run_wire(&mut ctx, ep, json!({"prompt": "hi", "rogue_knob": 1})).unwrap_err();
            assert!(matches!(unknown, ModelError::Schema(SchemaError::UnknownField { ref field, .. }) if field == "rogue_knob"));
        }
    }
}
