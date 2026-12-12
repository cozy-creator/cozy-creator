//! Comprehensive unit test suite for `krea-2`:
//! - Exact 430/430 transformer & 194/194 shared `AutoencoderKLQwenImage` manifest bijection
//!   against `crates/tensorfs/families/krea-2.json`.
//! - `TextFusion`, zero-centered RMSNorm `(1 + w)`, exact 6-param `(prescale, preshift, pregate,
//!   postscale, postshift, postgate)` modulation order, GQA 4Q:1KV, `sigmoid_mul` output gate,
//!   3D interleaved RoPE, `RowBias`, `depth` `img_in.modules_to_save [dim, 2*in_channels]` override,
//!   `edit` reference tokens, `LoraSet`, `StepGraph` warmup/capture/replay + invalidation,
//!   `Krea2Pipeline` Krea CFG + `Krea2ShiftSchedule` + shared VAE decode.
//! - Negative `Error::Config` tests for zero dims, mismatched channels, and invalid guidance.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use strassen_components::vae::qwen_image::{QwenImage21Vae, QwenImage21VaeConfig, QwenImageVaeVariant};
use strassen::kernels::{QuantLane, SmArch};
use strassen::models::{BlockGroupKind, DenoiseGeometry, DitArchitecture, ModelFamily};
use strassen::v1::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
use strassen::v1::ctx::StepCtx;
use strassen::v1::engine::Engine;
use strassen::v1::graph::StepGraph;
use strassen::v1::scheduler::{Krea2ShiftSchedule, krea_cfg_combine};
use strassen_components::fixture::f32_to_bf16_bytes;
use strassen::v1::tensor::DType;
use strassen::v1::weights::WeightLoader;
use strassen::Error;
use tensorfs::format::{Body, ClassRef, Component, Config, Dtype as TfDtype, Location, Tensor as TfTensor};

use crate::{
    KREA2_EXPECTED_TRANSFORMER_TENSORS, KREA2_EXPECTED_VAE_TENSORS, KREA2_PIXEL_STRIDE,
    KREA2_RAW_DEFAULT_GUIDANCE, KREA2_RAW_DEFAULT_STEPS, KREA2_TURBO_DEFAULT_GUIDANCE,
    KREA2_TURBO_DEFAULT_STEPS, Krea2BuiltinAdapter, Krea2Config, Krea2ForwardConditioning,
    Krea2GenerateParams, Krea2ImgInOverride, Krea2Model, Krea2Pipeline, Krea2RowBias,
    Krea2Transformer2DModel, Krea2Variant, RowBiasRange, build_krea2_rope,
    krea_cfg_combine_tensor, krea2_position_ids, krea2_tensor_lane, krea2_vae_config,
    looks_like_krea2_component, pack_krea2_latents, sinusoidal_timestep_emb_f32,
    unpack_krea2_latents, verify_manifest_bijection,
};

fn family_json_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tensorfs/families/krea-2.json")
}

fn load_family_component_keys(component_name: &str) -> Vec<(String, Vec<u64>)> {
    let raw = std::fs::read_to_string(family_json_path())
        .expect("crates/tensorfs/families/krea-2.json must exist in workspace");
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

fn tiny_cpu_engine() -> Arc<Engine> {
    Engine::cpu(SmArch::Sm89)
}

fn build_tiny_model(engine: &Arc<Engine>, seed: u64) -> Krea2Transformer2DModel {
    let cfg = Krea2Config::tiny_test();
    let loader = WeightLoader::synthetic_on(Arc::clone(engine), QuantLane::Bf16, seed);
    Krea2Transformer2DModel::load(&cfg, &loader).expect("load synthetic tiny Krea2")
}

fn build_tiny_depth_override(
    engine: &Arc<Engine>,
    cfg: &Krea2Config,
    seed: u64,
) -> strassen::v1::weights::PinnedModule<Krea2ImgInOverride> {
    let loader = WeightLoader::synthetic_on(Arc::clone(engine), QuantLane::Bf16, seed);
    Krea2ImgInOverride::load(
        Krea2BuiltinAdapter::Depth,
        cfg.in_channels * 2,
        cfg.dim,
        &loader,
    )
    .expect("load tiny depth img_in.modules_to_save")
}

fn make_tiny_inputs(
    ctx: &StepCtx,
    cfg: &Krea2Config,
    batch: usize,
    text_seq: usize,
    grid_h: usize,
    grid_w: usize,
    seed_offset: f32,
) -> (strassen::v1::tensor::Tensor, strassen::v1::tensor::Tensor) {
    let img_seq = grid_h * grid_w;
    let lat_vals: Vec<f32> = (0..batch * img_seq * cfg.in_channels)
        .map(|i| (((i as f32) * 0.13 + seed_offset).sin()) * 0.5)
        .collect();
    let txt_vals: Vec<f32> = (0..batch * text_seq * cfg.text_num_layers * cfg.text_dim)
        .map(|i| (((i as f32) * 0.07 + seed_offset).cos()) * 0.25)
        .collect();
    let latents = ctx
        .from_host_f32_as_bf16(&lat_vals, [batch, img_seq, cfg.in_channels])
        .expect("upload latents");
    let text = ctx
        .from_host_f32_as_bf16(&txt_vals, [batch, text_seq, cfg.text_num_layers, cfg.text_dim])
        .expect("upload text");
    (latents, text)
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
    assert_eq!(inferred.family(), ModelFamily::Krea2);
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
    let raw_sched = inferred.default_schedule(&geom, KREA2_RAW_DEFAULT_STEPS, false);
    assert_eq!(raw_sched.len(), KREA2_RAW_DEFAULT_STEPS + 1);
    assert_eq!(
        raw_sched,
        Krea2ShiftSchedule::raw(geom.latent_tokens(KREA2_PIXEL_STRIDE))
            .sigmas(KREA2_RAW_DEFAULT_STEPS)
    );

    let turbo_sched = inferred.default_schedule(&geom, KREA2_TURBO_DEFAULT_STEPS, true);
    assert_eq!(turbo_sched.len(), KREA2_TURBO_DEFAULT_STEPS + 1);
    assert_eq!(
        turbo_sched,
        Krea2ShiftSchedule::turbo().sigmas(KREA2_TURBO_DEFAULT_STEPS)
    );

    let spec = inferred.block_graph_spec(0, &geom, QuantLane::Int8ConvRot);
    assert_eq!(spec.block_index, 0);
    assert_eq!(spec.name, "transformer_blocks.0");
    assert!(spec.region_bytes > 0);
    assert!(inferred.estimate_activation_bytes(&geom) > 0);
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
fn text_fusion_and_txt_in_forward_with_optional_row_bias() {
    let engine = tiny_cpu_engine();
    let model = build_tiny_model(&engine, 42);
    let cfg = &model.config;
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).expect("ctx");

    let (_, text) = make_tiny_inputs(&ctx, cfg, 1, 5, 2, 2, 0.3);
    let fused = model
        .fuse_text(&ctx, &text, None)
        .expect("fuse_text without row_bias");
    assert_eq!(fused.shape(), &[1, 5, cfg.dim]);
    let vals = fused.to_host_f32(&ctx).expect("read fused");
    assert!(vals.iter().all(|v| v.is_finite()));
    assert!(vals.iter().any(|&v| v.abs() > 1e-4));

    // Adding a non-trivial text RowBias (masking out trailing padding tokens) changes output.
    let text_bias = Krea2RowBias::from_key_valid_mask(&ctx, &[true, true, true, false, false], 0)
        .expect("text key mask bias");
    let fused_masked = model
        .fuse_text(&ctx, &text, Some(&text_bias))
        .expect("fuse_text with row_bias");
    let masked_vals = fused_masked.to_host_f32(&ctx).expect("read fused_masked");
    assert!(masked_vals.iter().all(|v| v.is_finite()));
    let max_diff = vals
        .iter()
        .zip(masked_vals.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-4,
        "text_row_bias should alter refiner_blocks attention (max_diff={max_diff})"
    );
}

#[test]
fn zero_centered_rmsnorm_six_param_modulation_order_and_sigmoid_gate_semantics() {
    // Build a minimal 1-block model with explicit deterministic weights to prove:
    // 1. Zero-centered RMSNorm (`weight = 0` -> effective multiplier `1 + 0 = 1.0`, NOT 0!).
    // 2. Exact 6-param modulation order: row 0 = prescale (multiplicative), row 1 = preshift
    //    (additive), row 2 = pregate (attention residual multiplier).
    // 3. Elementwise `sigmoid(to_gate(h1))` output gate (`to_gate = 0` -> factor `0.5`).
    let engine = tiny_cpu_engine();
    let cfg = Krea2Config {
        variant: Krea2Variant::Custom,
        dim: 32,
        num_heads: 4,
        num_kv_heads: 1, // GQA 4Q:1KV
        head_dim: 8,
        intermediate: 32,
        num_layers: 1,
        in_channels: 4,
        out_channels: 4,
        patch_size: 2,
        timestep_embed_dim: 8,
        text_num_layers: 2,
        text_dim: 8,
        text_num_heads: 2,
        text_num_kv_heads: 2,
        text_intermediate: 8,
        num_layerwise_text_blocks: 1,
        num_refiner_text_blocks: 1,
        axes_dims_rope: [2, 2, 4],
        rope_theta: 1000.0,
        eps: 1e-5,
        text_select_layers: vec![2, 5],
    };
    let manifest_loader = WeightLoader::manifest();
    Krea2Transformer2DModel::load(&cfg, &manifest_loader).expect("manifest load");
    let manifest = manifest_loader.finish_manifest();

    let build_model_with_table =
        |table_rows: [[f32; 32]; 6], norm1_w: f32, gate_bias_scale: f32| -> Krea2Transformer2DModel {
            let mut map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
            for w in &manifest.weights {
                let n = w.shape.numel().expect("numel");
                let mut vals = vec![0.0f32; n];
                match w.key.as_str() {
                    "transformer_blocks.0.scale_shift_table" => {
                        for r in 0..6 {
                            for c in 0..32 {
                                vals[r * 32 + c] = table_rows[r][c];
                            }
                        }
                    }
                    "transformer_blocks.0.norm1.weight" => {
                        vals.fill(norm1_w);
                    }
                    "transformer_blocks.0.attn.to_q.weight"
                    | "transformer_blocks.0.attn.to_out.0.weight" => {
                        // Identity `[32, 32]`.
                        for i in 0..32 {
                            vals[i * 32 + i] = 1.0;
                        }
                    }
                    "transformer_blocks.0.attn.to_k.weight"
                    | "transformer_blocks.0.attn.to_v.weight" => {
                        // `[8, 32]`: project first 8 channels identically into the single KV head.
                        for i in 0..8 {
                            vals[i * 32 + i] = 1.0;
                        }
                    }
                    "transformer_blocks.0.attn.to_gate.weight" => {
                        for i in 0..32 {
                            vals[i * 32 + i] = gate_bias_scale;
                        }
                    }
                    _ => {}
                }
                map.insert(w.key.clone(), f32_to_bf16_bytes(&vals));
            }
            let loader = WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), map, 1);
            Krea2Transformer2DModel::load(&cfg, &loader).expect("load custom block")
        };

    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).expect("ctx");
    let rope = build_krea2_rope(&ctx, &cfg, 1, 1, 1, &[]).expect("rope");
    let temb_mod = ctx
        .from_host_f32_as_bf16(&vec![0.0f32; 6 * 32], [1, 1, 6 * 32])
        .expect("zero temb_mod");
    // Input `[1, 2, 32]` with uniform values `2.0` on token 0 and `2.0` on token 1 so
    // `RMSNorm(x) = [1.0, ..., 1.0]`.
    let x_init: Vec<f32> = vec![2.0f32; 2 * 32];

    // Case A: `norm1.weight = 0.0`, `prescale = 0`, `preshift = 0`, `pregate = 1`, `to_gate = 0`
    // -> `norm1(x) = (1 + 0) * 1.0 = 1.0` (proves zero-centered RMSNorm, NOT 0.0!).
    // -> `V = 1.0` (first 8 channels), `sigmoid(0) = 0.5`, `pregate = 1.0`
    // -> `delta = 1.0 * 0.5 * 1.0 = 0.5`, so output = `2.0 + 0.5 = 2.5` on every head's value!
    let mut table_a = [[0.0f32; 32]; 6];
    table_a[2].fill(1.0); // row 2 = pregate = 1.0
    let mut m_a = build_model_with_table(table_a, 0.0, 0.0);
    let mut h_a = ctx
        .from_host_f32_as_bf16(&x_init, [1, 2, 32])
        .expect("h_a");
    m_a.blocks
        .for_each(&mut ctx, None, |c, _, blk| {
            blk.forward_in_place(c, &mut h_a, &temb_mod, &rope, None, 0, 0, 1)
        })
        .expect("block A");
    let out_a = h_a.to_host_f32(&ctx).expect("read out_a");
    assert!(
        (out_a[0] - 2.5).abs() < 0.03,
        "zero-centered norm + sigmoid(0)=0.5 + pregate=1 expected ~2.5, got {}",
        out_a[0]
    );

    // Case B: Increase `norm1.weight = 1.0` -> `(1 + 1) = 2.0`, so `V = 2.0`, `delta = 0.5 * 2.0 = 1.0` -> `3.0`.
    let mut m_b = build_model_with_table(table_a, 1.0, 0.0);
    let mut h_b = ctx
        .from_host_f32_as_bf16(&x_init, [1, 2, 32])
        .expect("h_b");
    m_b.blocks
        .for_each(&mut ctx, None, |c, _, blk| {
            blk.forward_in_place(c, &mut h_b, &temb_mod, &rope, None, 0, 0, 1)
        })
        .expect("block B");
    let out_b = h_b.to_host_f32(&ctx).expect("read out_b");
    assert!(
        (out_b[0] - 3.0).abs() < 0.04,
        "zero-centered norm (1+w=2) expected ~3.0, got {}",
        out_b[0]
    );

    // Case C: Set row 0 (`prescale = 2.0`, so `1 + prescale = 3.0`) vs row 1 (`preshift = 0.5`).
    // With `norm1(x) = 1.0`, `(1 + 2.0) * 1.0 + 0.5 = 3.5` -> `delta = 0.5 * 3.5 = 1.75` -> `3.75`.
    // If shift & scale were swapped, `(1 + 0.5) * 1.0 + 2.0 = 3.5` would tie — so use `norm1.weight = 1.0`
    // where `norm1(x) = 2.0`:
    //   Correct (row0=prescale, row1=preshift): `(1 + 2.0) * 2.0 + 0.5 = 6.5` -> `2.0 + 0.5*6.5 = 5.25`!
    //   Swapped (row0=preshift, row1=prescale): `(1 + 0.5) * 2.0 + 2.0 = 5.0` -> `2.0 + 0.5*5.0 = 4.50`!
    let mut table_c = [[0.0f32; 32]; 6];
    table_c[0].fill(2.0); // row 0 = prescale
    table_c[1].fill(0.5); // row 1 = preshift
    table_c[2].fill(1.0); // row 2 = pregate
    let mut m_c = build_model_with_table(table_c, 1.0, 0.0);
    let mut h_c = ctx
        .from_host_f32_as_bf16(&x_init, [1, 2, 32])
        .expect("h_c");
    m_c.blocks
        .for_each(&mut ctx, None, |c, _, blk| {
            blk.forward_in_place(c, &mut h_c, &temb_mod, &rope, None, 0, 0, 1)
        })
        .expect("block C");
    let out_c = h_c.to_host_f32(&ctx).expect("read out_c");
    assert!(
        (out_c[0] - 5.25).abs() < 0.06,
        "exact scale-before-shift order expected ~5.25 (swapped would be 4.50), got {}",
        out_c[0]
    );

    // Case D: Verify `sigmoid(to_gate(h1))` with large positive gate (`to_gate = 10 * I`, `h1 = 1` -> `sigmoid(10) ~ 1.0`)
    // doubles delta from `0.5` to `1.0` -> `2.0 + 1.0 = 3.0`!
    let mut m_d = build_model_with_table(table_a, 0.0, 10.0);
    let mut h_d = ctx
        .from_host_f32_as_bf16(&x_init, [1, 2, 32])
        .expect("h_d");
    m_d.blocks
        .for_each(&mut ctx, None, |c, _, blk| {
            blk.forward_in_place(c, &mut h_d, &temb_mod, &rope, None, 0, 0, 1)
        })
        .expect("block D");
    let out_d = h_d.to_host_f32(&ctx).expect("read out_d");
    assert!(
        (out_d[0] - 3.0).abs() < 0.04,
        "sigmoid(10) ~ 1.0 gate expected ~3.0 vs 2.5 at gate=0, got {}",
        out_d[0]
    );
}

#[test]
fn depth_img_in_modules_to_save_edit_refs_row_bias_and_lora_integration() {
    let engine = tiny_cpu_engine();
    let mut model = build_tiny_model(&engine, 101);
    let cfg = model.config.clone();
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).expect("ctx");

    let (latents, text) = make_tiny_inputs(&ctx, &cfg, 1, 3, 2, 2, 0.2);

    // 1. Base forward.
    let base_out = model
        .forward(
            &mut ctx,
            &latents,
            &text,
            &[0.75],
            2,
            2,
            &Krea2ForwardConditioning::base(),
            None,
        )
        .expect("base forward");
    assert_eq!(base_out.shape(), &[1, 4, cfg.out_channels]);
    let base_vals = base_out.to_host_f32(&ctx).expect("base vals");
    assert!(base_vals.iter().all(|v| v.is_finite()));

    // 2. Depth control mode with `img_in.modules_to_save [dim, 2 * in_channels]` channel-concat override.
    let depth_ctrl_vals: Vec<f32> = (0..4 * cfg.in_channels)
        .map(|i| ((i as f32) * 0.31).sin() * 0.4)
        .collect();
    let depth_ctrl = ctx
        .from_host_f32_as_bf16(&depth_ctrl_vals, [1, 4, cfg.in_channels])
        .expect("depth_ctrl");

    // Passing `channel_control` WITHOUT an attached override must fail loudly with `Error::Config`.
    let missing_ov = model.forward(
        &mut ctx,
        &latents,
        &text,
        &[0.75],
        2,
        2,
        &Krea2ForwardConditioning::base()
            .with_builtin(Krea2BuiltinAdapter::Depth)
            .with_channel_control(&depth_ctrl),
        None,
    );
    assert!(matches!(missing_ov, Err(Error::Config(_))));

    // Attach `img_in.modules_to_save` and verify depth channel-concat forward succeeds.
    let depth_ov = build_tiny_depth_override(&engine, &cfg, 777);
    model
        .set_img_in_override(Some(depth_ov))
        .expect("attach depth override");
    let depth_out = model
        .forward(
            &mut ctx,
            &latents,
            &text,
            &[0.75],
            2,
            2,
            &Krea2ForwardConditioning::base()
                .with_builtin(Krea2BuiltinAdapter::Depth)
                .with_channel_control(&depth_ctrl),
            None,
        )
        .expect("depth forward with img_in.modules_to_save");
    assert_eq!(depth_out.shape(), &[1, 4, cfg.out_channels]);
    let depth_vals = depth_out.to_host_f32(&ctx).expect("depth vals");
    assert!(depth_vals.iter().all(|v| v.is_finite()));
    let diff_depth = base_vals
        .iter()
        .zip(depth_vals.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff_depth > 1e-4, "depth override should change output");

    // Also verify pre-concatenated 2*in_channels latent input works seamlessly when override is attached.
    let pre_concat = strassen::v1::nn::cat(&ctx, &[&latents, &depth_ctrl], -1).expect("cat");
    let depth_pre_out = model
        .forward(
            &mut ctx,
            &pre_concat,
            &text,
            &[0.75],
            2,
            2,
            &Krea2ForwardConditioning::base().with_builtin(Krea2BuiltinAdapter::Depth),
            None,
        )
        .expect("pre-concatenated depth forward");
    let depth_pre_vals = depth_pre_out.to_host_f32(&ctx).expect("depth_pre_vals");
    for (a, b) in depth_vals.iter().zip(depth_pre_vals.iter()) {
        assert!((a - b).abs() < 1e-5, "pre-concat must match channel_control");
    }

    // 3. Edit mode with sequence-concatenated reference latents (`t_coord = 1`) + `RowBias`.
    let ref_vals: Vec<f32> = (0..4 * cfg.in_channels)
        .map(|i| ((i as f32) * 0.19).cos() * 0.35)
        .collect();
    let ref_latents = ctx
        .from_host_f32_as_bf16(&ref_vals, [1, 4, cfg.in_channels])
        .expect("ref_latents");
    // Combined seq = 3 (text) + 4 (target) + 4 (ref) = 11.
    let pos_ids = krea2_position_ids(3, 2, 2, &[(2, 2)]).expect("pos_ids");
    assert_eq!(pos_ids.len(), 11);
    assert_eq!(pos_ids[0], vec![0.0, 0.0, 0.0]);
    assert_eq!(pos_ids[3], vec![0.0, 0.0, 0.0]);
    assert_eq!(pos_ids[6], vec![0.0, 1.0, 1.0]);
    assert_eq!(pos_ids[7], vec![1.0, 0.0, 0.0]);
    assert_eq!(pos_ids[10], vec![1.0, 1.0, 1.0]);

    let row_bias = Krea2RowBias::from_ranges(
        &ctx,
        11,
        11,
        &[RowBiasRange {
            q_start: 3,
            q_end: 7,
            k_start: 7,
            k_end: 11,
            bias: 0.75,
        }],
    )
    .expect("row_bias");
    let edit_out = model
        .forward(
            &mut ctx,
            &latents,
            &text,
            &[0.75],
            2,
            2,
            &Krea2ForwardConditioning::base()
                .with_builtin(Krea2BuiltinAdapter::Edit)
                .with_ref_latents(&ref_latents, vec![(2, 2)])
                .with_row_bias(&row_bias),
            None,
        )
        .expect("edit forward with ref_latents and RowBias");
    assert_eq!(edit_out.shape(), &[1, 4, cfg.out_channels]);
    let edit_vals = edit_out.to_host_f32(&ctx).expect("edit vals");
    assert!(edit_vals.iter().all(|v| v.is_finite()));

    // 4. Runtime `LoraSet` integration on `transformer_blocks.0.attn.to_q`.
    let rank = 2usize;
    let d = cfg.dim;
    let down = vec![0.25f32; rank * d];
    let up = vec![0.25f32; d * rank];
    let delta = LoraLayerDelta::new(
        "transformer_blocks.0.attn.to_q",
        d,
        d,
        rank,
        1.0,
        down,
        up,
        None,
        LoraFormat::DiffusersLora,
    )
    .expect("lora delta");
    let adapter =
        LoraAdapter::from_layers("krea2-test-lora", LoraFormat::DiffusersLora, 1.0, vec![delta]);
    let lora_set = Arc::new(LoraSet::empty().with_adapter(adapter));
    let mut ctx_lora = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024)
        .expect("ctx_lora")
        .with_loras(lora_set);
    let (latents_l, text_l) = make_tiny_inputs(&ctx_lora, &cfg, 1, 3, 2, 2, 0.2);
    let lora_out = model
        .forward(
            &mut ctx_lora,
            &latents_l,
            &text_l,
            &[0.75],
            2,
            2,
            &Krea2ForwardConditioning::base(),
            None,
        )
        .expect("lora forward");
    let lora_vals = lora_out.to_host_f32(&ctx_lora).expect("lora vals");
    let lora_diff = base_vals
        .iter()
        .zip(lora_vals.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        lora_diff > 1e-4,
        "LoraSet must measurably alter Krea2Transformer2DModel output (diff={lora_diff})"
    );
}

#[test]
fn step_graph_steady_state_replay_and_conditioning_invalidation() {
    let engine = tiny_cpu_engine();
    let mut model = build_tiny_model(&engine, 202);
    let cfg = model.config.clone();
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).expect("ctx");

    let (latents_tmp, text_tmp) = make_tiny_inputs(&ctx, &cfg, 1, 3, 2, 2, 0.5);
    let mut latents = ctx
        .alloc_persistent(latents_tmp.dim_vec(), DType::Bf16)
        .expect("persist latents");
    strassen::v1::nn::copy_into(&ctx, &latents_tmp, &mut latents).expect("copy latents");

    let fused_tmp = model.fuse_text(&ctx, &text_tmp, None).expect("fuse_text");
    let mut fused = ctx
        .alloc_persistent(fused_tmp.dim_vec(), DType::Bf16)
        .expect("persist fused");
    strassen::v1::nn::copy_into(&ctx, &fused_tmp, &mut fused).expect("copy fused");

    let rope_tmp = build_krea2_rope(&ctx, &cfg, 3, 2, 2, &[]).expect("rope");
    let mut cos_p = ctx
        .alloc_persistent(rope_tmp.cos().dim_vec(), DType::F32)
        .expect("cos_p");
    let mut sin_p = ctx
        .alloc_persistent(rope_tmp.sin().dim_vec(), DType::F32)
        .expect("sin_p");
    strassen::v1::nn::copy_into(&ctx, rope_tmp.cos(), &mut cos_p).expect("copy cos");
    strassen::v1::nn::copy_into(&ctx, rope_tmp.sin(), &mut sin_p).expect("copy sin");
    let rope = strassen::v1::nn::RopeTable::from_cos_sin(
        cos_p,
        sin_p,
        rope_tmp.rotary_dim(),
        rope_tmp.layout(),
    )
    .expect("persist rope");

    let mut out_buf = ctx
        .alloc_persistent([1, 4, cfg.out_channels], DType::Bf16)
        .expect("out_buf");
    let mut graph = StepGraph::new(true);
    let base_cond = Krea2ForwardConditioning::base();

    // Step 0 -> Warmup, Step 1 -> Captured, Step 2 & 3 -> Replayed (2 blocks * 2 replays = 4).
    for step in 0..4 {
        ctx.begin_step();
        model
            .forward_with_fused_text_into(
                &mut ctx,
                &latents,
                &fused,
                &[1.0 - 0.2 * (step as f32)],
                &rope,
                &base_cond,
                Some(&mut graph),
                &mut out_buf,
            )
            .expect("graphed step");
    }
    let stats = graph.stats();
    assert_eq!(stats.warmups, cfg.num_layers as u64);
    assert_eq!(stats.captures, cfg.num_layers as u64);
    assert_eq!(stats.replays, (cfg.num_layers * 2) as u64);
    assert_eq!(stats.invalidations, 0);

    // Switching mode (e.g. Base -> Builtin(Pose)) MUST invalidate all captured blocks!
    let pose_cond = Krea2ForwardConditioning::base().with_builtin(Krea2BuiltinAdapter::Pose);
    ctx.begin_step();
    model
        .forward_with_fused_text_into(
            &mut ctx,
            &latents,
            &fused,
            &[0.5],
            &rope,
            &pose_cond,
            Some(&mut graph),
            &mut out_buf,
        )
        .expect("mode switch step");
    assert_eq!(graph.stats().invalidations, cfg.num_layers as u64);

    // Capturing Pose mode, then attaching a runtime `LoraSet` MUST invalidate again!
    ctx.begin_step();
    model
        .forward_with_fused_text_into(
            &mut ctx,
            &latents,
            &fused,
            &[0.4],
            &rope,
            &pose_cond,
            Some(&mut graph),
            &mut out_buf,
        )
        .expect("pose capture step");

    let rank = 2usize;
    let d = cfg.dim;
    let delta = LoraLayerDelta::new(
        "transformer_blocks.0.attn.to_q",
        d,
        d,
        rank,
        1.0,
        vec![0.1; rank * d],
        vec![0.1; d * rank],
        None,
        LoraFormat::DiffusersLora,
    )
    .expect("lora delta");
    let adapter =
        LoraAdapter::from_layers("krea2-pose-lora", LoraFormat::DiffusersLora, 0.8, vec![delta]);
    let mut ctx_lora = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024)
        .expect("ctx_lora")
        .with_loras(Arc::new(LoraSet::empty().with_adapter(adapter)));
    let (lat_l, txt_l) = make_tiny_inputs(&ctx_lora, &cfg, 1, 3, 2, 2, 0.5);
    let fused_l = model.fuse_text(&ctx_lora, &txt_l, None).expect("fused_l");
    let rope_l = build_krea2_rope(&ctx_lora, &cfg, 3, 2, 2, &[]).expect("rope_l");
    let mut out_l = ctx_lora
        .alloc_persistent([1, 4, cfg.out_channels], DType::Bf16)
        .expect("out_l");
    model
        .forward_with_fused_text_into(
            &mut ctx_lora,
            &lat_l,
            &fused_l,
            &[0.3],
            &rope_l,
            &pose_cond,
            Some(&mut graph),
            &mut out_l,
        )
        .expect("lora invalidation step");
    assert_eq!(graph.stats().invalidations, (cfg.num_layers * 2) as u64);

    // Also verify all 5 built-in adapters have distinct mode IDs and expected widened channels.
    let mut mode_ids = std::collections::BTreeSet::new();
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
fn batched_forward_and_gqa_4q_1kv_exact_parity_with_expanded_kv() {
    let engine = tiny_cpu_engine();
    let mut model = build_tiny_model(&engine, 606);
    let cfg = model.config.clone();
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).expect("ctx");

    // Verify batch = 2 forward exercises the `B > 1` modulation & final-layer broadcast paths.
    let (latents_b2, text_b2) = make_tiny_inputs(&ctx, &cfg, 2, 3, 2, 2, 0.4);
    let out_b2 = model
        .forward(
            &mut ctx,
            &latents_b2,
            &text_b2,
            &[0.9, 0.3],
            2,
            2,
            &Krea2ForwardConditioning::base(),
            None,
        )
        .expect("batch=2 forward");
    assert_eq!(out_b2.shape(), &[2, 4, cfg.out_channels]);
    let b2_vals = out_b2.to_host_f32(&ctx).expect("b2_vals");
    assert!(b2_vals.iter().all(|v| v.is_finite()));
    let half = b2_vals.len() / 2;
    let max_batch_diff = b2_vals[..half]
        .iter()
        .zip(b2_vals[half..].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_batch_diff > 1e-4,
        "distinct batch inputs/timesteps should yield distinct batch outputs"
    );

    // Verify GQA 4Q:1KV matches explicit 4Q:4KV with 4x repeated KV projection weights.
    let cfg_gqa = Krea2Config::tiny_test(); // 4Q / 1KV
    let mut cfg_mha = cfg_gqa.clone();
    cfg_mha.num_kv_heads = cfg_gqa.num_heads; // 4Q / 4KV

    let m_gqa_loader = WeightLoader::manifest();
    Krea2Transformer2DModel::load(&cfg_gqa, &m_gqa_loader).expect("gqa manifest");
    let gqa_manifest = m_gqa_loader.finish_manifest();

    let mut gqa_map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut mha_map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for (idx, w) in gqa_manifest.weights.iter().enumerate() {
        let n = w.shape.numel().expect("numel");
        let vals: Vec<f32> = (0..n)
            .map(|i| (((i + idx * 17) as f32) * 0.037).sin() * 0.15)
            .collect();
        let bytes = f32_to_bf16_bytes(&vals);
        if w.key.starts_with("transformer_blocks.")
            && (w.key.ends_with(".attn.to_k.weight") || w.key.ends_with(".attn.to_v.weight"))
        {
            // Repeat the single KV head's rows 4 times for exact MHA equivalence.
            let mut rep_vals = Vec::with_capacity(vals.len() * 4);
            for _ in 0..4 {
                rep_vals.extend_from_slice(&vals);
            }
            mha_map.insert(w.key.clone(), f32_to_bf16_bytes(&rep_vals));
        } else {
            mha_map.insert(w.key.clone(), bytes.clone());
        }
        gqa_map.insert(w.key.clone(), bytes);
    }

    let mut m_gqa = Krea2Transformer2DModel::load(
        &cfg_gqa,
        &WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), gqa_map, 1),
    )
    .expect("load gqa");
    let mut m_mha = Krea2Transformer2DModel::load(
        &cfg_mha,
        &WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), mha_map, 1),
    )
    .expect("load mha");

    let (lat_1, txt_1) = make_tiny_inputs(&ctx, &cfg_gqa, 1, 3, 2, 2, 0.7);
    let y_gqa = m_gqa
        .forward(
            &mut ctx,
            &lat_1,
            &txt_1,
            &[0.6],
            2,
            2,
            &Krea2ForwardConditioning::base(),
            None,
        )
        .expect("gqa forward")
        .to_host_f32(&ctx)
        .expect("y_gqa");
    let y_mha = m_mha
        .forward(
            &mut ctx,
            &lat_1,
            &txt_1,
            &[0.6],
            2,
            2,
            &Krea2ForwardConditioning::base(),
            None,
        )
        .expect("mha forward")
        .to_host_f32(&ctx)
        .expect("y_mha");
    let max_err = y_gqa
        .iter()
        .zip(y_mha.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-5,
        "GQA 4Q:1KV must match 4x-expanded MHA exactly (max_err={max_err})"
    );
}

#[test]
fn pipeline_krea_cfg_denoise_and_shared_vae_decode_hookup() {
    let engine = tiny_cpu_engine();
    let cfg = Krea2Config::tiny_test();
    let transformer = build_tiny_model(&engine, 303);

    // Tiny `AutoencoderKLQwenImage` (non-residual RGB 8x-style with 2 stages = 2x scale, z_dim = 4
    // so `4 * patch_size(2)^2 = 16 == cfg.in_channels`)!
    let tiny_vae_cfg = QwenImage21VaeConfig {
        variant: QwenImageVaeVariant::Custom,
        in_channels: 3,
        out_channels: 3,
        z_dim: cfg.vae_channels(), // 4
        base_dim: 8,
        decoder_base_dim: 8,
        dim_mult: vec![1, 2], // spatial_scale_factor = 2 => pixel_stride = 2 * 2 = 4
        num_res_blocks: 1,
        temperal_downsample: vec![false],
        is_residual: false,
        conv_weights_2d: false,
        patch_size: None,
        norm_eps: 1e-24,
        latents_mean: vec![0.0; cfg.vae_channels()],
        latents_std: vec![1.0; cfg.vae_channels()],
    };
    let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 404);
    let vae = QwenImage21Vae::load(tiny_vae_cfg, &vae_loader).expect("load tiny shared VAE");

    // Verify 2x2 pack/unpack exact round-trip before running pipeline.
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).expect("ctx");
    let nchw_vals: Vec<f32> = (0..4 * 4 * 4).map(|i| (i as f32) * 0.125 - 2.0).collect();
    let z_nchw = ctx
        .from_host_f32_as_bf16(&nchw_vals, [1, 4, 4, 4])
        .expect("z_nchw");
    let packed = pack_krea2_latents(&ctx, &z_nchw, 2).expect("pack");
    assert_eq!(packed.shape(), &[1, 4, 16]);
    let unpacked = unpack_krea2_latents(&ctx, &packed, 2, 2, 2).expect("unpack");
    assert_eq!(unpacked.shape(), &[1, 4, 4, 4]);
    let rt_vals = unpacked.to_host_f32(&ctx).expect("rt_vals");
    for (orig, rt) in z_nchw.to_host_f32(&ctx).unwrap().iter().zip(rt_vals.iter()) {
        assert!((orig - rt).abs() < 1e-6, "pack/unpack round-trip mismatch");
    }

    // Verify `krea_cfg_combine_tensor` exact parity with `strassen::v1::scheduler::krea_cfg_combine`.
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
        assert!((got - w).abs() < 1e-6, "Krea CFG mismatch: got {got}, want {w}");
    }

    // Run full `Krea2Pipeline::generate` (3 steps with Krea CFG = 3.5 + shared VAE decode).
    let mut pipe = Krea2Pipeline::new(transformer, Some(vae)).with_graphs_enabled(false);
    assert_eq!(pipe.pixel_stride(), 4); // vae_scale(2) * patch(2)
    let (latents, pos_text) = make_tiny_inputs(&ctx, &cfg, 1, 3, 2, 2, 0.1);
    let (_, neg_text) = make_tiny_inputs(&ctx, &cfg, 1, 2, 2, 2, 1.7);
    let params = Krea2GenerateParams::raw(8, 8)
        .with_steps(3)
        .with_guidance(KREA2_RAW_DEFAULT_GUIDANCE);
    let mut seen_steps = Vec::new();
    let gen_out = pipe
        .generate(
            &mut ctx,
            &latents,
            &pos_text,
            Some(&neg_text),
            &params,
            &Krea2ForwardConditioning::base(),
            None,
            |step, total, sigma| seen_steps.push((step, total, sigma)),
        )
        .expect("end-to-end Krea2Pipeline::generate");
    assert_eq!(seen_steps.len(), 3);
    assert_eq!(gen_out.denoise.sigmas.len(), 4);
    assert_eq!(gen_out.denoise.latents.shape(), &[1, 4, cfg.out_channels]);
    let img = gen_out.image.expect("VAE decoded image");
    assert_eq!(img.width, 8);
    assert_eq!(img.height, 8);
    assert_eq!(img.data.len(), 8 * 8 * 3);

    // Also test Turbo regime defaults (8 steps, guidance 0.0, no negative branch).
    let turbo_params = Krea2GenerateParams::turbo(1024, 1024);
    assert_eq!(turbo_params.steps, KREA2_TURBO_DEFAULT_STEPS);
    assert_eq!(turbo_params.guidance, KREA2_TURBO_DEFAULT_GUIDANCE);
    assert!(turbo_params.distilled);
}

#[test]
fn negative_error_config_validation_for_zero_dims_mismatched_channels_and_invalid_guidance() {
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

    // 2. Mismatched latent channels in forward.
    let engine = tiny_cpu_engine();
    let mut model = build_tiny_model(&engine, 505);
    let cfg = model.config.clone();
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).expect("ctx");
    let (_, text) = make_tiny_inputs(&ctx, &cfg, 1, 2, 2, 2, 0.0);
    let wrong_c = ctx
        .from_host_f32_as_bf16(&vec![0.0f32; 4 * (cfg.in_channels + 4)], [1, 4, cfg.in_channels + 4])
        .expect("wrong_c");
    let err = model.forward(
        &mut ctx,
        &wrong_c,
        &text,
        &[0.5],
        2,
        2,
        &Krea2ForwardConditioning::base(),
        None,
    );
    assert!(matches!(err, Err(Error::Config(_))));

    // 3. Invalid guidance (`-1.0`, `25.0`, `NaN`, `Inf`) and invalid canvas / steps.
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

    // Invalid guidance directly on `krea_cfg_combine_tensor`.
    let v = ctx.from_host_f32(&[1.0, 2.0], [1, 2]).expect("v");
    assert!(matches!(
        krea_cfg_combine_tensor(&ctx, &v, &v, -1.0),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        krea_cfg_combine_tensor(&ctx, &v, &v, f32::NAN),
        Err(Error::Config(_))
    ));

    // Non-finite timestep refused.
    assert!(matches!(
        sinusoidal_timestep_emb_f32(&[f32::NAN], 16),
        Err(Error::Config(_))
    ));

    // CFG > 0 without negative text refused.
    let mut pipe = Krea2Pipeline::new(model, None);
    let (latents, pos_text) = make_tiny_inputs(&ctx, &cfg, 1, 2, 2, 2, 0.0);
    let res = pipe.denoise(
        &mut ctx,
        &latents,
        &pos_text,
        None,
        &Krea2GenerateParams::raw(32, 32).with_steps(2).with_guidance(3.5),
        &Krea2ForwardConditioning::base(),
        |_, _, _| {},
    );
    assert!(matches!(res, Err(Error::Config(_))));

    // Zero batch/channels refused by pack/unpack.
    let zero_b = ctx.alloc([0, 4, 4, 4], DType::Bf16).expect("zero_b");
    assert!(matches!(pack_krea2_latents(&ctx, &zero_b, 2), Err(Error::Config(_))));
    let zero_c = ctx.alloc([1, 0, 4, 4], DType::Bf16).expect("zero_c");
    assert!(matches!(pack_krea2_latents(&ctx, &zero_c, 2), Err(Error::Config(_))));
    let zero_b_packed = ctx.alloc([0, 4, 16], DType::Bf16).expect("zero_b_packed");
    assert!(matches!(
        unpack_krea2_latents(&ctx, &zero_b_packed, 2, 2, 2),
        Err(Error::Config(_))
    ));
}

#[test]
fn regression_cfg_single_step_graph_no_slot_collision_and_cpu_no_block_skip() {
    let engine = tiny_cpu_engine();
    let cfg = Krea2Config::tiny_test();

    // 1. Single-pass CFG (`forward_cfg_with_fused_text_into`) shares ONE StepGraph with zero
    //    slot collisions and zero invalidations across 4 steps, even when pos_len != neg_len.
    let mut model = build_tiny_model(&engine, 808);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).expect("ctx");
    let (lat_tmp, pos_tmp) = make_tiny_inputs(&ctx, &cfg, 1, 3, 2, 2, 0.2);
    let (_, neg_tmp) = make_tiny_inputs(&ctx, &cfg, 1, 2, 2, 2, 1.3);

    let mut latents = ctx.alloc_persistent(lat_tmp.dim_vec(), DType::Bf16).unwrap();
    strassen::v1::nn::copy_into(&ctx, &lat_tmp, &mut latents).unwrap();
    let fp_tmp = model.fuse_text(&ctx, &pos_tmp, None).unwrap();
    let mut fused_pos = ctx.alloc_persistent(fp_tmp.dim_vec(), DType::Bf16).unwrap();
    strassen::v1::nn::copy_into(&ctx, &fp_tmp, &mut fused_pos).unwrap();
    let fn_tmp = model.fuse_text(&ctx, &neg_tmp, None).unwrap();
    let mut fused_neg = ctx.alloc_persistent(fn_tmp.dim_vec(), DType::Bf16).unwrap();
    strassen::v1::nn::copy_into(&ctx, &fn_tmp, &mut fused_neg).unwrap();

    let persist_r = |c: &StepCtx, seq_t: usize| {
        let r = build_krea2_rope(c, &cfg, seq_t, 2, 2, &[]).unwrap();
        let mut cp = c.alloc_persistent(r.cos().dim_vec(), DType::F32).unwrap();
        let mut sp = c.alloc_persistent(r.sin().dim_vec(), DType::F32).unwrap();
        strassen::v1::nn::copy_into(c, r.cos(), &mut cp).unwrap();
        strassen::v1::nn::copy_into(c, r.sin(), &mut sp).unwrap();
        strassen::v1::nn::RopeTable::from_cos_sin(cp, sp, r.rotary_dim(), r.layout()).unwrap()
    };
    let rope_pos = persist_r(&ctx, 3);
    let rope_neg = persist_r(&ctx, 2);

    let mut v_cond = ctx.alloc_persistent([1, 4, cfg.out_channels], DType::Bf16).unwrap();
    let mut v_uncond = ctx.alloc_persistent([1, 4, cfg.out_channels], DType::Bf16).unwrap();
    let mut cfg_graph = StepGraph::new(true);
    let cond = Krea2ForwardConditioning::base();

    for step in 0..4 {
        ctx.begin_step();
        model
            .forward_cfg_with_fused_text_into(
                &mut ctx,
                &latents,
                &fused_pos,
                Some(&fused_neg),
                &[1.0 - 0.2 * (step as f32)],
                &rope_pos,
                Some(&rope_neg),
                &cond,
                Some(&mut cfg_graph),
                &mut v_cond,
                Some(&mut v_uncond),
            )
            .expect("single-graph CFG step");
    }
    let stats = cfg_graph.stats();
    assert_eq!(stats.warmups, cfg.num_layers as u64);
    assert_eq!(stats.captures, cfg.num_layers as u64);
    assert_eq!(stats.replays, (cfg.num_layers * 2) as u64);
    assert_eq!(stats.invalidations, 0);

    // 2. On CPU, `Krea2Pipeline::denoise` with default `graphs_enabled = true` MUST NOT silently
    //    skip blocks on Step 2+ (must be bit-identical to `with_graphs_enabled(false)`), and
    //    consecutive `denoise()` calls across fresh arenas must both succeed identically.
    let mut pipe_default = Krea2Pipeline::new(build_tiny_model(&engine, 808), None);
    let mut pipe_eager =
        Krea2Pipeline::new(build_tiny_model(&engine, 808), None).with_graphs_enabled(false);
    let params = Krea2GenerateParams::raw(32, 32)
        .with_steps(4)
        .with_guidance(3.5);

    let mut ctx_a = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
    let (lat_a, pos_a) = make_tiny_inputs(&ctx_a, &cfg, 1, 3, 2, 2, 0.2);
    let (_, neg_a) = make_tiny_inputs(&ctx_a, &cfg, 1, 2, 2, 2, 1.3);
    let out_default_1 = pipe_default
        .denoise(
            &mut ctx_a,
            &lat_a,
            &pos_a,
            Some(&neg_a),
            &params,
            &Krea2ForwardConditioning::base(),
            |_, _, _| {},
        )
        .expect("default denoise #1");

    let mut ctx_b = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
    let (lat_b, pos_b) = make_tiny_inputs(&ctx_b, &cfg, 1, 3, 2, 2, 0.2);
    let (_, neg_b) = make_tiny_inputs(&ctx_b, &cfg, 1, 2, 2, 2, 1.3);
    let out_eager = pipe_eager
        .denoise(
            &mut ctx_b,
            &lat_b,
            &pos_b,
            Some(&neg_b),
            &params,
            &Krea2ForwardConditioning::base(),
            |_, _, _| {},
        )
        .expect("eager denoise");

    // Second consecutive call on `pipe_default` with a brand-new StepCtx arena must succeed
    // cleanly and produce identical latents (proving per-call StepGraph scoping).
    let mut ctx_c = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
    let (lat_c, pos_c) = make_tiny_inputs(&ctx_c, &cfg, 1, 3, 2, 2, 0.2);
    let (_, neg_c) = make_tiny_inputs(&ctx_c, &cfg, 1, 2, 2, 2, 1.3);
    let out_default_2 = pipe_default
        .denoise(
            &mut ctx_c,
            &lat_c,
            &pos_c,
            Some(&neg_c),
            &params,
            &Krea2ForwardConditioning::base(),
            |_, _, _| {},
        )
        .expect("default denoise #2");

    let v1 = out_default_1.latents.to_host_f32(&ctx_a).unwrap();
    let v_eager = out_eager.latents.to_host_f32(&ctx_b).unwrap();
    let v2 = out_default_2.latents.to_host_f32(&ctx_c).unwrap();
    assert_eq!(v1, v_eager, "CPU denoise must never skip blocks on Step 2+");
    assert_eq!(v1, v2, "consecutive denoise calls must be deterministic & safe");
    assert_eq!(pipe_default.last_graph_stats().replays, 0);
}

#[test]
fn regression_denoise_persists_scratch_depth_edit_and_row_bias_conditioning() {
    let engine = tiny_cpu_engine();
    let cfg = Krea2Config::tiny_test();
    let mut transformer = build_tiny_model(&engine, 909);
    let depth_ov = build_tiny_depth_override(&engine, &cfg, 910);
    transformer.set_img_in_override(Some(depth_ov)).unwrap();
    let mut pipe = Krea2Pipeline::new(transformer, None);
    let params = Krea2GenerateParams::raw(32, 32)
        .with_steps(3)
        .with_guidance(3.5);

    // 1. Scratch-backed `channel_control` (depth) + `row_bias` + `neg_row_bias` +
    //    `text_row_bias` + `neg_text_row_bias` across mismatched CFG text lengths (pos=3, neg=2).
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
    let (latents, pos_text) = make_tiny_inputs(&ctx, &cfg, 1, 3, 2, 2, 0.1);
    let (_, neg_text) = make_tiny_inputs(&ctx, &cfg, 1, 2, 2, 2, 0.9);
    let depth_ctrl_vals: Vec<f32> = (0..4 * cfg.in_channels)
        .map(|i| ((i as f32) * 0.21).sin() * 0.3)
        .collect();
    // Explicitly scratch-allocated (NOT persistent) — `denoise()` must persist them before `begin_step()`.
    let depth_ctrl = ctx
        .from_host_f32_as_bf16(&depth_ctrl_vals, [1, 4, cfg.in_channels])
        .unwrap();
    let pos_bias = Krea2RowBias::from_key_valid_mask(&ctx, &[true, true, false], 4).unwrap();
    let neg_bias = Krea2RowBias::from_key_valid_mask(&ctx, &[true, true], 4).unwrap();
    let pos_txt_bias = Krea2RowBias::from_key_valid_mask(&ctx, &[true, true, false], 0).unwrap();
    let neg_txt_bias = Krea2RowBias::from_key_valid_mask(&ctx, &[true, true], 0).unwrap();

    // Missing `neg_text_row_bias` under mismatched pos/neg text lengths must return `Error::Config`.
    let missing_neg_tb = pipe.denoise(
        &mut ctx,
        &latents,
        &pos_text,
        Some(&neg_text),
        &params,
        &Krea2ForwardConditioning::base()
            .with_builtin(Krea2BuiltinAdapter::Depth)
            .with_channel_control(&depth_ctrl)
            .with_text_row_bias(&pos_txt_bias),
        |_, _, _| {},
    );
    assert!(matches!(missing_neg_tb, Err(Error::Config(_))));

    // Missing `neg_row_bias` under mismatched pos/neg text lengths must return `Error::Config`.
    let missing_neg_rb = pipe.denoise(
        &mut ctx,
        &latents,
        &pos_text,
        Some(&neg_text),
        &params,
        &Krea2ForwardConditioning::base()
            .with_builtin(Krea2BuiltinAdapter::Depth)
            .with_channel_control(&depth_ctrl)
            .with_row_bias(&pos_bias),
        |_, _, _| {},
    );
    assert!(matches!(missing_neg_rb, Err(Error::Config(_))));

    // Providing both `row_bias`/`neg_row_bias` and `text_row_bias`/`neg_text_row_bias` succeeds across all 3 steps!
    let depth_out = pipe
        .denoise(
            &mut ctx,
            &latents,
            &pos_text,
            Some(&neg_text),
            &params,
            &Krea2ForwardConditioning::base()
                .with_builtin(Krea2BuiltinAdapter::Depth)
                .with_channel_control(&depth_ctrl)
                .with_row_bias(&pos_bias)
                .with_neg_row_bias(&neg_bias)
                .with_text_row_bias(&pos_txt_bias)
                .with_neg_text_row_bias(&neg_txt_bias),
            |_, _, _| {},
        )
        .expect("multi-step depth denoise with scratch-backed conditioning");
    assert!(
        depth_out
            .latents
            .to_host_f32(&ctx)
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );

    // 2. Scratch-backed `ref_latents` (`edit` mode) + `row_bias` across 3 steps.
    let mut ctx_edit = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
    let (lat_e, pos_e) = make_tiny_inputs(&ctx_edit, &cfg, 1, 3, 2, 2, 0.3);
    let ref_e = ctx_edit
        .from_host_f32_as_bf16(&vec![0.15f32; 4 * cfg.in_channels], [1, 4, cfg.in_channels])
        .unwrap();
    let edit_bias = Krea2RowBias::from_ranges(
        &ctx_edit,
        11,
        11,
        &[RowBiasRange {
            q_start: 3,
            q_end: 7,
            k_start: 7,
            k_end: 11,
            bias: 0.5,
        }],
    )
    .unwrap();
    let edit_out = pipe
        .denoise(
            &mut ctx_edit,
            &lat_e,
            &pos_e,
            None,
            &Krea2GenerateParams::turbo(32, 32).with_steps(3),
            &Krea2ForwardConditioning::base()
                .with_builtin(Krea2BuiltinAdapter::Edit)
                .with_ref_latents(&ref_e, vec![(2, 2)])
                .with_row_bias(&edit_bias),
            |_, _, _| {},
        )
        .expect("multi-step edit denoise with scratch-backed ref_latents and row_bias");
    assert!(
        edit_out
            .latents
            .to_host_f32(&ctx_edit)
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );

    // 3. Validate `ref_latents` / `ref_grid_shapes` consistency and `geometry_hash` sensitivity
    //    to `row_bias` dims and `arena_id`.
    let mut m_check = build_tiny_model(&engine, 911);
    let mut ctx1 = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
    let ctx2 = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
    let (l1, t1) = make_tiny_inputs(&ctx1, &cfg, 1, 3, 2, 2, 0.0);
    let r1 = ctx1
        .from_host_f32_as_bf16(&vec![0.1f32; 4 * cfg.in_channels], [1, 4, cfg.in_channels])
        .unwrap();

    // Non-empty `ref_grid_shapes` when `ref_latents` is None -> Error::Config.
    let mut stray_grid = Krea2ForwardConditioning::base();
    stray_grid.ref_grid_shapes = vec![(2, 2)];
    assert!(matches!(
        m_check.forward(&mut ctx1, &l1, &t1, &[0.5], 2, 2, &stray_grid, None),
        Err(Error::Config(_))
    ));
    // Mismatched `ref_grid_shapes` sum (3 != 4) -> Error::Config.
    assert!(matches!(
        m_check.forward(
            &mut ctx1,
            &l1,
            &t1,
            &[0.5],
            2,
            2,
            &Krea2ForwardConditioning::base().with_ref_latents(&r1, vec![(1, 3)]),
            None
        ),
        Err(Error::Config(_))
    ));
    // Empty `ref_grid_shapes` when `ref_latents` is Some -> Error::Config.
    assert!(matches!(
        m_check.forward(
            &mut ctx1,
            &l1,
            &t1,
            &[0.5],
            2,
            2,
            &Krea2ForwardConditioning::base().with_ref_latents(&r1, vec![]),
            None
        ),
        Err(Error::Config(_))
    ));

    // Geometry hash MUST change when `arena_id` changes OR when `row_bias` shape changes.
    let rb_1d = Krea2RowBias::from_key_valid_mask(&ctx1, &[true, true, true], 4).unwrap();
    let rb_2d = Krea2RowBias::from_ranges(&ctx1, 7, 7, &[]).unwrap();
    let h_arena1 = m_check.compute_geometry_hash(
        &ctx1,
        1,
        3,
        0,
        4,
        0,
        cfg.in_channels,
        &Krea2ForwardConditioning::base(),
        None,
    );
    let h_arena2 = m_check.compute_geometry_hash(
        &ctx2,
        1,
        3,
        0,
        4,
        0,
        cfg.in_channels,
        &Krea2ForwardConditioning::base(),
        None,
    );
    assert_ne!(h_arena1, h_arena2, "geometry_hash must include scratch arena_id");
    let h_rb1 = m_check.compute_geometry_hash(
        &ctx1,
        1,
        3,
        0,
        4,
        0,
        cfg.in_channels,
        &Krea2ForwardConditioning::base().with_row_bias(&rb_1d),
        None,
    );
    let h_rb2 = m_check.compute_geometry_hash(
        &ctx1,
        1,
        3,
        0,
        4,
        0,
        cfg.in_channels,
        &Krea2ForwardConditioning::base().with_row_bias(&rb_2d),
        None,
    );
    assert_ne!(h_rb1, h_rb2, "geometry_hash must include row_bias shape");
}

#[test]
fn krea2_generate_post_denoise_vae_row_strip_matches_untiled_qwen_rgb() {
    use strassen_components::vae::qwen_image::{QWEN2_VAE_RMS_NORM_EPS, RowStripConfig};

    let cfg = Krea2Config::tiny_test();
    let engine = Engine::cpu(SmArch::Sm120);
    let tf = Krea2Transformer2DModel::load(
        &cfg,
        &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 404),
    )
    .unwrap();
    // Non-residual 5D Conv3d RGB VAE matching canonical Krea 2 (`AutoencoderKLQwenImage`),
    // compact 2-stage (2x scale) so `patch_size = 2 * scale 2 = 4` pixel stride.
    let vae_cfg = QwenImage21VaeConfig {
        variant: QwenImageVaeVariant::QwenImageRgb,
        in_channels: 3,
        out_channels: 3,
        z_dim: cfg.in_channels / (cfg.patch_size * cfg.patch_size),
        base_dim: 8,
        decoder_base_dim: 8,
        dim_mult: vec![1, 2],
        num_res_blocks: 1,
        temperal_downsample: vec![false],
        is_residual: false,
        conv_weights_2d: false,
        patch_size: None,
        norm_eps: QWEN2_VAE_RMS_NORM_EPS,
        latents_mean: vec![0.0; cfg.in_channels / (cfg.patch_size * cfg.patch_size)],
        latents_std: vec![1.0; cfg.in_channels / (cfg.patch_size * cfg.patch_size)],
    };
    let vae = QwenImage21Vae::load(
        vae_cfg,
        &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 505),
    )
    .unwrap();
    let mut pipe = Krea2Pipeline::new(tf, Some(vae));
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();

    let stride = pipe.pixel_stride();
    let w = stride * 2;
    let h = stride * 2;
    let init = ctx.from_host_f32_as_bf16(&vec![0.1f32; 4 * cfg.in_channels], [1, 4, cfg.in_channels]).unwrap();
    let pos = ctx
        .from_host_f32_as_bf16(&vec![0.05f32; 3 * cfg.text_num_layers * cfg.text_dim], [1, 3, cfg.text_num_layers, cfg.text_dim])
        .unwrap();
    let params = Krea2GenerateParams::turbo(w, h).with_steps(2);

    let out_untiled = pipe
        .generate(&mut ctx, &init, &pos, None, &params, &Krea2ForwardConditioning::base(), None, |_, _, _| {})
        .unwrap();
    let strip_cfg = RowStripConfig::default();
    let out_striped = pipe
        .generate(&mut ctx, &init, &pos, None, &params, &Krea2ForwardConditioning::base(), Some(&strip_cfg), |_, _, _| {})
        .unwrap();

    let img_a = out_untiled.image.expect("untiled decoded image");
    let img_b = out_striped.image.expect("row-striped decoded image");
    assert_eq!((img_a.width, img_a.height), (w, h));
    assert_eq!((img_b.width, img_b.height), (w, h));
    assert_eq!(img_a.data, img_b.data, "row-strip decode must match untiled decode bit-for-bit on QwenImageRgb");
}

#[test]
fn warm_step_graph_cache_hit_and_geometry_change_invalidation() {
    let engine = tiny_cpu_engine();
    let tf = build_tiny_model(&engine, 808);
    let cfg = tf.config.clone();
    let mut pipe = Krea2Pipeline::new(tf, None);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).expect("ctx");
    let stride = pipe.pixel_stride();
    let w = stride * 2;
    let h = stride * 2;
    let params = Krea2GenerateParams::turbo(w, h).with_steps(2);

    let (lat_a, txt_a) = make_tiny_inputs(&ctx, &cfg, 1, 4, 2, 2, 0.1);
    let (lat_b, txt_b) = make_tiny_inputs(&ctx, &cfg, 1, 4, 2, 2, 2.5);
    let (lat_a_p, txt_a_p) = (
        strassen_components::rope::persist_tensor(&ctx, &lat_a).unwrap(),
        strassen_components::rope::persist_tensor(&ctx, &txt_a).unwrap(),
    );
    let (lat_b_p, txt_b_p) = (
        strassen_components::rope::persist_tensor(&ctx, &lat_b).unwrap(),
        strassen_components::rope::persist_tensor(&ctx, &txt_b).unwrap(),
    );

    assert!(!pipe.has_cached_graph());
    assert_eq!(pipe.graph_cache_hits(), 0);
    assert_eq!(pipe.graph_cache_misses(), 0);

    // 1. Cold call populates warm cache (miss #1).
    let out_a = pipe
        .denoise(
            &mut ctx,
            &lat_a_p,
            &txt_a_p,
            None,
            &params,
            &Krea2ForwardConditioning::base(),
            |_, _, _| {},
        )
        .expect("cold denoise");
    assert!(pipe.has_cached_graph());
    assert_eq!(pipe.graph_cache_hits(), 0);
    assert_eq!(pipe.graph_cache_misses(), 1);
    let vals_a = out_a.latents.to_host_f32(&ctx).unwrap();

    // 2. Warm call with matching geometry (same ctx, same resolution, same text_len, different inputs)
    //    MUST hit warm cache and produce distinct output without aliasing `out_a.latents`!
    let out_b = pipe
        .denoise(
            &mut ctx,
            &lat_b_p,
            &txt_b_p,
            None,
            &params,
            &Krea2ForwardConditioning::base(),
            |_, _, _| {},
        )
        .expect("warm denoise");
    assert_eq!(pipe.graph_cache_hits(), 1);
    assert_eq!(pipe.graph_cache_misses(), 1);
    let vals_b = out_b.latents.to_host_f32(&ctx).unwrap();
    let vals_a_after = out_a.latents.to_host_f32(&ctx).unwrap();
    assert_eq!(vals_a, vals_a_after, "warm cache reuse must never overwrite prior output tensor");
    let diff_ab = vals_a
        .iter()
        .zip(vals_b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(diff_ab > 1e-4, "distinct warm inputs must produce distinct outputs");

    // 3. Re-running `lat_a_p, txt_a_p` on the warm cache must match cold `vals_a` bit-for-bit!
    let out_a2 = pipe
        .denoise(
            &mut ctx,
            &lat_a_p,
            &txt_a_p,
            None,
            &params,
            &Krea2ForwardConditioning::base(),
            |_, _, _| {},
        )
        .expect("warm repeat denoise");
    assert_eq!(pipe.graph_cache_hits(), 2);
    assert_eq!(pipe.graph_cache_misses(), 1);
    assert_eq!(out_a2.latents.to_host_f32(&ctx).unwrap(), vals_a);

    // 4. Changing text_len (4 -> 6) MUST invalidate and rebuild (miss #2).
    let (_, txt_6) = make_tiny_inputs(&ctx, &cfg, 1, 6, 2, 2, 0.4);
    let txt_6_p = strassen_components::rope::persist_tensor(&ctx, &txt_6).unwrap();
    let _ = pipe
        .denoise(
            &mut ctx,
            &lat_a_p,
            &txt_6_p,
            None,
            &params,
            &Krea2ForwardConditioning::base(),
            |_, _, _| {},
        )
        .expect("changed text_len denoise");
    assert_eq!(pipe.graph_cache_hits(), 2);
    assert_eq!(pipe.graph_cache_misses(), 2);

    // 5. Enabling CFG (guidance 0.0 -> 2.0) MUST invalidate and rebuild (miss #3).
    let params_cfg = Krea2GenerateParams::raw(w, h).with_steps(2).with_guidance(2.0);
    let _ = pipe
        .denoise(
            &mut ctx,
            &lat_a_p,
            &txt_6_p,
            Some(&txt_a_p),
            &params_cfg,
            &Krea2ForwardConditioning::base(),
            |_, _, _| {},
        )
        .expect("cfg denoise");
    assert_eq!(pipe.graph_cache_hits(), 2);
    assert_eq!(pipe.graph_cache_misses(), 3);

    // 6. Changing resolution (2x2 -> 2x3) MUST invalidate and rebuild (miss #4).
    let (lat_2x3, _) = make_tiny_inputs(&ctx, &cfg, 1, 6, 2, 3, 0.2);
    let lat_2x3_p = strassen_components::rope::persist_tensor(&ctx, &lat_2x3).unwrap();
    let params_2x3 = Krea2GenerateParams::raw(stride * 3, stride * 2)
        .with_steps(2)
        .with_guidance(2.0);
    let _ = pipe
        .denoise(
            &mut ctx,
            &lat_2x3_p,
            &txt_6_p,
            Some(&txt_a_p),
            &params_2x3,
            &Krea2ForwardConditioning::base(),
            |_, _, _| {},
        )
        .expect("resized denoise");
    assert_eq!(pipe.graph_cache_hits(), 2);
    assert_eq!(pipe.graph_cache_misses(), 4);

    // 7. Using a different StepCtx (different arena_id) MUST invalidate (miss #5).
    let mut ctx2 = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).expect("ctx2");
    let _ = pipe
        .denoise(
            &mut ctx2,
            &lat_2x3_p,
            &txt_6_p,
            Some(&txt_a_p),
            &params_2x3,
            &Krea2ForwardConditioning::base(),
            |_, _, _| {},
        )
        .expect("different ctx denoise");
    assert_eq!(pipe.graph_cache_hits(), 2);
    assert_eq!(pipe.graph_cache_misses(), 5);
}

#[test]
fn krea2_swiglu_split_prologue_matches_unfused_exact() {
    let engine = tiny_cpu_engine();
    let tf = build_tiny_model(&engine, 909);
    let cfg = tf.config.clone();
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();

    let x_vals: Vec<f32> = (0..4 * cfg.dim)
        .map(|i| ((i as f32) * 0.19).sin() * 0.5)
        .collect();
    let x = ctx.from_host_f32_as_bf16(&x_vals, [1, 4, cfg.dim]).unwrap();

    let ff = &tf.blocks.get(0).unwrap().ff;
    let fused = ff.forward(&ctx, &x).unwrap().to_host_f32(&ctx).unwrap();

    let gate = ff.gate.forward(&ctx, &x).unwrap();
    let up = ff.up.forward(&ctx, &x).unwrap();
    let act = strassen::v1::nn::swiglu_split(&ctx, &gate, &up).unwrap();
    let unfused = ff.down.forward(&ctx, &act).unwrap().to_host_f32(&ctx).unwrap();

    assert_eq!(fused, unfused);
}

#[test]
fn krea2_identity_edit_before_refs_rope_origins_and_boost_matches_dense_row_bias() {
    use crate::{
        Krea2RefSpec, Krea2RowBias, RowBiasRange, build_krea2_rope_with_specs,
        krea2_position_ids_with_specs,
    };

    let engine = tiny_cpu_engine();
    let mut tf = build_tiny_model(&engine, 910);
    let cfg = tf.config.clone();
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();

    let text_len = 3usize;
    let (grid_h, grid_w) = (2usize, 2usize);
    let img_tokens = grid_h * grid_w;
    let ref0 = Krea2RefSpec::before(1, 2, 1.0, 0.5, 0.0, 1.0); // 2 tokens (scene, aligned)
    let ref1 = Krea2RefSpec::before(2, 1, 2.0, 0.0, grid_w as f32, 2.0); // 2 tokens (person, beside, boost=2)
    let specs = vec![ref0, ref1];

    // 1. Verify exact RoPE position ID order `[text | before0 | before1 | target]` with fractional/beside origins.
    let pos_ids = krea2_position_ids_with_specs(text_len, grid_h, grid_w, &specs).unwrap();
    let expected_total = text_len + 2 + 2 + img_tokens;
    assert_eq!(pos_ids.len(), expected_total);
    // ref0 starts at `text_len`: (frame=1.0, row=0.5, col=0.0), (1.0, 0.5, 1.0)
    assert_eq!(pos_ids[text_len], vec![1.0, 0.5, 0.0]);
    assert_eq!(pos_ids[text_len + 1], vec![1.0, 0.5, 1.0]);
    // ref1 starts at `text_len + 2`: (frame=2.0, row=0.0, col=2.0), (2.0, 1.0, 2.0) (beside!)
    assert_eq!(pos_ids[text_len + 2], vec![2.0, 0.0, 2.0]);
    assert_eq!(pos_ids[text_len + 3], vec![2.0, 1.0, 2.0]);
    // target starts at `text_len + 4`: (frame=0.0, row=0.0, col=0.0)
    assert_eq!(pos_ids[text_len + 4], vec![0.0, 0.0, 0.0]);

    let (lat, txt) = make_tiny_inputs(&ctx, &cfg, 1, text_len, grid_h, grid_w, 0.35);
    let ref_vals: Vec<f32> = (0..4 * cfg.in_channels)
        .map(|i| ((i as f32) * 0.13 + 0.4).sin() * 0.5)
        .collect();
    let ref_lat = ctx
        .from_host_f32_as_bf16(&ref_vals, [1, 4, cfg.in_channels])
        .unwrap();

    let fused = tf.fuse_text(&ctx, &txt, None).unwrap();
    let rope = build_krea2_rope_with_specs(&ctx, &cfg, text_len, grid_h, grid_w, &specs).unwrap();

    // 2. Forward with segmented 1D `boost = 2.0` on ref1.
    let cond_boost = Krea2ForwardConditioning::base()
        .with_builtin(Krea2BuiltinAdapter::Edit)
        .with_ref_latents(&ref_lat, vec![])
        .with_ref_specs(specs.clone());
    let out_segmented = tf
        .forward_with_fused_text(&mut ctx, &lat, &fused, &[0.6], &rope, &cond_boost, None)
        .unwrap()
        .to_host_f32(&ctx)
        .unwrap();

    // 3. Equivalent explicit dense `[S, S]` RowBias with `boost = 1.0` in specs must match segmented 1D bias!
    let total_seq = text_len + 4 + img_tokens;
    let target_start = text_len + 4;
    let dense_bias = Krea2RowBias::from_ranges(
        &ctx,
        total_seq,
        total_seq,
        &[RowBiasRange {
            q_start: target_start,
            q_end: target_start + img_tokens,
            k_start: text_len + 2,
            k_end: text_len + 4,
            bias: 2.0f32.ln(),
        }],
    )
    .unwrap();
    let specs_unboosted = vec![ref0, Krea2RefSpec::before(2, 1, 2.0, 0.0, grid_w as f32, 1.0)];
    let cond_dense = Krea2ForwardConditioning::base()
        .with_builtin(Krea2BuiltinAdapter::Edit)
        .with_ref_latents(&ref_lat, vec![])
        .with_ref_specs(specs_unboosted.clone())
        .with_row_bias(&dense_bias);
    let out_dense = tf
        .forward_with_fused_text(&mut ctx, &lat, &fused, &[0.6], &rope, &cond_dense, None)
        .unwrap()
        .to_host_f32(&ctx)
        .unwrap();

    let max_err = out_segmented
        .iter()
        .zip(out_dense.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-4,
        "segmented 1D ref_boost=2.0 must match dense [S, S] RowBias (max_err={max_err})"
    );

    // 4. Unboosted (`boost = 1.0`, no row_bias) must differ from boosted (`boost = 2.0`).
    let cond_plain = Krea2ForwardConditioning::base()
        .with_builtin(Krea2BuiltinAdapter::Edit)
        .with_ref_latents(&ref_lat, vec![])
        .with_ref_specs(specs_unboosted);
    let out_plain = tf
        .forward_with_fused_text(&mut ctx, &lat, &fused, &[0.6], &rope, &cond_plain, None)
        .unwrap()
        .to_host_f32(&ctx)
        .unwrap();
    let diff_boost = out_segmented
        .iter()
        .zip(out_plain.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_boost > 1e-5,
        "ref_boost=2.0 must change attention output vs boost=1.0 (diff={diff_boost})"
    );
}

#[test]
fn krea2_after_refs_zero_timestep_and_isolation_matches_dense_mask() {
    use crate::{Krea2RefSpec, Krea2RowBias, RowBiasRange, build_krea2_rope_with_specs};

    let engine = tiny_cpu_engine();
    let mut tf = build_tiny_model(&engine, 911);
    let cfg = tf.config.clone();
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();

    let text_len = 3usize;
    let (grid_h, grid_w) = (2usize, 2usize);
    let img_tokens = grid_h * grid_w;
    let after_spec = Krea2RefSpec::after(2, 2, 1.0);
    let specs = vec![after_spec];

    let (lat, txt) = make_tiny_inputs(&ctx, &cfg, 1, text_len, grid_h, grid_w, 0.25);
    let ref_vals: Vec<f32> = (0..img_tokens * cfg.in_channels)
        .map(|i| ((i as f32) * 0.21 - 0.3).cos() * 0.5)
        .collect();
    let ref_lat = ctx
        .from_host_f32_as_bf16(&ref_vals, [1, img_tokens, cfg.in_channels])
        .unwrap();
    let fused = tf.fuse_text(&ctx, &txt, None).unwrap();
    let rope = build_krea2_rope_with_specs(&ctx, &cfg, text_len, grid_h, grid_w, &specs).unwrap();

    // 1. Segmented `-inf` isolation with `t = 0.0` split modulation.
    let cond_iso = Krea2ForwardConditioning::base()
        .with_builtin(Krea2BuiltinAdapter::Pose)
        .with_ref_latents(&ref_lat, vec![])
        .with_ref_specs(specs.clone())
        .with_isolated_after_refs(true, true);
    let out_iso = tf
        .forward_with_fused_text(&mut ctx, &lat, &fused, &[0.7], &rope, &cond_iso, None)
        .unwrap()
        .to_host_f32(&ctx)
        .unwrap();

    // 2. Equivalent explicit dense `-inf` mask (with same `t = 0.0` split modulation) must match!
    let total_seq = text_len + img_tokens + img_tokens;
    let target_end = text_len + img_tokens;
    let dense_iso = Krea2RowBias::from_ranges(
        &ctx,
        total_seq,
        total_seq,
        &[RowBiasRange {
            q_start: target_end,
            q_end: total_seq,
            k_start: 0,
            k_end: target_end,
            bias: f32::NEG_INFINITY,
        }],
    )
    .unwrap();
    let cond_dense = Krea2ForwardConditioning::base()
        .with_builtin(Krea2BuiltinAdapter::Pose)
        .with_ref_latents(&ref_lat, vec![])
        .with_ref_specs(specs.clone())
        .with_isolated_after_refs(false, true)
        .with_row_bias(&dense_iso);
    let out_dense = tf
        .forward_with_fused_text(&mut ctx, &lat, &fused, &[0.7], &rope, &cond_dense, None)
        .unwrap()
        .to_host_f32(&ctx)
        .unwrap();

    let max_err = out_iso
        .iter()
        .zip(out_dense.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-4,
        "segmented after-ref isolation must match dense -inf mask (max_err={max_err})"
    );

    // 3. Disabling `after_refs_zero_timestep` must produce a distinct output at t=0.7.
    let cond_noisy_after = Krea2ForwardConditioning::base()
        .with_builtin(Krea2BuiltinAdapter::Pose)
        .with_ref_latents(&ref_lat, vec![])
        .with_ref_specs(specs)
        .with_isolated_after_refs(true, false);
    let out_noisy_after = tf
        .forward_with_fused_text(&mut ctx, &lat, &fused, &[0.7], &rope, &cond_noisy_after, None)
        .unwrap()
        .to_host_f32(&ctx)
        .unwrap();
    let diff_t0 = out_iso
        .iter()
        .zip(out_noisy_after.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_t0 > 1e-5,
        "after_refs_zero_timestep=true must differ from false at t=0.7 (diff={diff_t0})"
    );
}

#[test]
fn krea2_pipeline_warm_cache_invalidates_on_ref_spec_change() {
    use crate::Krea2RefSpec;

    let engine = tiny_cpu_engine();
    let tf = build_tiny_model(&engine, 912);
    let cfg = tf.config.clone();
    let mut pipe = Krea2Pipeline::new(tf, None);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();

    let stride = pipe.pixel_stride();
    let params = Krea2GenerateParams::turbo(stride * 2, stride * 2).with_steps(2);
    let (lat, txt) = make_tiny_inputs(&ctx, &cfg, 1, 3, 2, 2, 0.2);
    let lat_p = strassen_components::rope::persist_tensor(&ctx, &lat).unwrap();
    let txt_p = strassen_components::rope::persist_tensor(&ctx, &txt).unwrap();
    let ref_vals: Vec<f32> = (0..4 * cfg.in_channels)
        .map(|i| ((i as f32) * 0.17).sin() * 0.4)
        .collect();
    let ref_lat = strassen_components::rope::persist_tensor(
        &ctx,
        &ctx.from_host_f32_as_bf16(&ref_vals, [1, 4, cfg.in_channels])
            .unwrap(),
    )
    .unwrap();

    let cond1 = Krea2ForwardConditioning::base()
        .with_ref_latents(&ref_lat, vec![])
        .with_ref_specs(vec![Krea2RefSpec::before(2, 2, 1.0, 0.0, 0.0, 1.0)]);
    let _ = pipe
        .denoise(&mut ctx, &lat_p, &txt_p, None, &params, &cond1, |_, _, _| {})
        .unwrap();
    assert_eq!(pipe.graph_cache_misses(), 1);
    assert_eq!(pipe.graph_cache_hits(), 0);

    // Repeat identical spec -> warm hit.
    let _ = pipe
        .denoise(&mut ctx, &lat_p, &txt_p, None, &params, &cond1, |_, _, _| {})
        .unwrap();
    assert_eq!(pipe.graph_cache_hits(), 1);

    // Change boost (1.0 -> 2.0) -> MUST invalidate!
    let cond2 = Krea2ForwardConditioning::base()
        .with_ref_latents(&ref_lat, vec![])
        .with_ref_specs(vec![Krea2RefSpec::before(2, 2, 1.0, 0.0, 0.0, 2.0)]);
    let _ = pipe
        .denoise(&mut ctx, &lat_p, &txt_p, None, &params, &cond2, |_, _, _| {})
        .unwrap();
    assert_eq!(pipe.graph_cache_misses(), 2);

    // Change RoPE origin_col (0.0 -> 2.0 beside) -> MUST invalidate and rebuild RoPE!
    let cond3 = Krea2ForwardConditioning::base()
        .with_ref_latents(&ref_lat, vec![])
        .with_ref_specs(vec![Krea2RefSpec::before(2, 2, 1.0, 0.0, 2.0, 2.0)]);
    let _ = pipe
        .denoise(&mut ctx, &lat_p, &txt_p, None, &params, &cond3, |_, _, _| {})
        .unwrap();
    assert_eq!(pipe.graph_cache_misses(), 3);
}

#[test]
fn krea2_branch_bias_segments_use_deterministic_scratch_storage_for_step_graph_safety() {
    use crate::Krea2RefSpec;
    use crate::model::build_branch_bias_segments;
    use strassen::v1::tensor::StorageRef;

    let engine = tiny_cpu_engine();
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();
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
