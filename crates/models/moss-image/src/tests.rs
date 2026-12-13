use std::collections::BTreeMap;
use std::sync::Arc;

use strassen_components::vae::autoencoder_kl::{VaeConfig, VaeDecoder, VaeEncoder, VaeVariant};
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::kernels::{QuantLane, SmArch};
use strassen::model::{
    GenerateRequest, NoopCallbacks, Pipeline, ReferenceMedia, ReferenceRole, TaskKind,
};
use strassen::models::{DenoiseGeometry, DitArchitecture, ModelFamily};
use strassen::nn::{self, AttnSpec, LinearPrologue};
use strassen::scheduler::MossSnappedSchedule;
use strassen_components::fixture::{bf16_bytes_to_f32, f32_to_bf16_bytes};
use strassen::v1::graph::StepGraph;
use strassen::v1::tensor::{DType, Tensor};
use strassen::v1::weights::WeightLoader;
use tensorfs::format::{
    Body, ClassRef, Component, Dtype as TfsDtype, Location, Tensor as TfsTensor,
};

use crate::config::{
    MossImageConfig, MossImageModel, looks_like_moss_image_component, moss_tensor_lane,
};
use crate::model::{
    MOSSImageTransformer, MossEndpoint, MossForwardMode, MossImagePipeline, MossRefKvCache,
    MossStepState, MossVae, build_moss_rope_table, deterministic_bf16_vec, moss_cfg_geometry_hash,
    moss_image_positions, moss_joint_positions, moss_reference_positions, moss_step_geometry_hash,
    moss_text_positions, moss_timestep_sinusoidal_bf16, moss_vae_config,
    prepare_moss_reference_rgb,
};
use crate::{
    LayoutRegion, MOSS_EDIT_DEFAULT_GUIDANCE, MOSS_EDIT_DEFAULT_STEPS, MOSS_MAX_REFERENCES,
    MOSS_MAX_TEXT_TOKENS, compile_layout_prompt, load_moss_composed_view_loras,
    load_moss_lora_from_checkpoint, load_moss_loras_from_checkpoint, pixel_box,
    resolve_moss_edit_dimensions, rewrite_moss_prompt_mentions,
};

const MOSS_FAMILY_JSON: &str = include_str!("../../../tensorfs/families/moss.json");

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
    assert_eq!(model.family(), ModelFamily::MossImage);
    assert_eq!(model.variant_name(), "moss-image-sft");
    assert_eq!(model.component_name(), "transformer");
    assert_eq!(model.class_names(), &["MOSSImageTransformer"]);
    let geom = DenoiseGeometry::image_1024();
    assert_eq!(
        model.default_schedule(&geom, 50, false),
        MossSnappedSchedule::default().sigmas(50)
    );
    let spec = model.block_graph_spec(22, &geom, QuantLane::Int8ConvRot);
    assert_eq!(spec.name, "layers.22");
    assert!(
        spec.ops.iter().any(|op| matches!(
            op,
            strassen::kernels::BlockKernelOp::QkRmsNormRope {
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
    assert_eq!(vae_cfg.effective_decoder_block_out_channels(), &[96, 192, 384, 384]);

    let root: serde_json::Value = serde_json::from_str(MOSS_FAMILY_JSON).expect("parse moss.json");
    let vae_keys = root["components"]["vae"]["keys"].as_array().expect("vae keys");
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
// 3. SiTU Activation (`up` FIRST, `gate` SECOND) & TextProjection Verification
// ============================================================================

#[test]
fn situ_up_first_gate_second_matches_exact_formula_in_dit_and_text_blocks() {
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

    // End-to-end TextProjection (`text_embedder.proj` + 2 `TextBlock`s) forward sanity check.
    let cfg = tiny_config(vec![2]);
    let w_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
    let transformer = MOSSImageTransformer::load(cfg.clone(), &w_loader).expect("load tiny model");
    let raw_txt = ctx
        .from_host_bf16(&deterministic_bf16_vec(100, 5 * cfg.text_dim, 0.2), [5, cfg.text_dim])
        .expect("raw txt");
    let mut txt_out = ctx
        .alloc_persistent([5, cfg.dim], DType::Bf16)
        .expect("txt out");
    transformer
        .encode_text_into(&ctx, &raw_txt, &mut txt_out)
        .expect("encode_text_into");
    let txt_vals = ctx.to_host_f32(&txt_out).expect("read txt_out");
    assert!(txt_vals.iter().all(|v| v.is_finite()));
    assert!(txt_vals.iter().any(|v| v.abs() > 1e-4));
}

// ============================================================================
// 4. `UNCOND_SKIP` Execution & `StepGraph` `geometry_hash` Tests
// ============================================================================

#[test]
fn uncond_skip_skips_configured_block_and_changes_geometry_hash() {
    let cfg = tiny_config(vec![1]);
    let engine = Engine::cpu(SmArch::Sm89);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).expect("ctx");

    // 1. Verify `geometry_hash` distinguishes `is_uncond`, `uncond_skip_layers`, `ref_kv_len`, and `mode`.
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

    // 2. Build deterministic host weights so we can mutate ONLY block 1 (`layers.1.proj.o.weight`)
    // and prove unconditional pass with `uncond_skip_layers = [1]` is bit-identical before & after!
    let manifest = MossImageModel::new(cfg.clone())
        .expect("model")
        .weight_manifest();
    let mut base_weights = BTreeMap::new();
    for (idx, w) in manifest.weights.iter().enumerate() {
        let elems: usize = w.shape.as_slice().iter().product();
        let bytes = if w.key.contains("norm") {
            f32_to_bf16_bytes(&vec![1.0_f32; elems])
        } else {
            deterministic_bf16_vec(1000 + idx as u64, elems, 0.15)
        };
        base_weights.insert(w.key.clone(), bytes);
    }

    let mut mutated_weights = base_weights.clone();
    let block1_o_elems = cfg.dim * cfg.dim;
    mutated_weights.insert(
        "layers.1.proj.o.weight".to_owned(),
        deterministic_bf16_vec(999_999, block1_o_elems, 0.5),
    );

    let run_both = |weights: BTreeMap<String, Vec<u8>>,
                    run_cfg: MossImageConfig,
                    ctx: &mut StepCtx|
     -> (Vec<f32>, Vec<f32>) {
        let loader =
            WeightLoader::from_host_bytes_map_on_engine(Arc::clone(ctx.engine()), weights, 0);
        let mut model = MOSSImageTransformer::load(run_cfg.clone(), &loader).expect("load");
        let rows = 2;
        let cols = 2;
        let img_tokens = rows * cols;
        let txt_tokens = 3;
        let pos = moss_joint_positions(rows, cols, txt_tokens);
        let rope_c = build_moss_rope_table(ctx, &run_cfg, &pos).expect("rope c");
        let rope_u = build_moss_rope_table(ctx, &run_cfg, &pos).expect("rope u");
        let mut state = MossStepState::allocate(
            ctx,
            &run_cfg,
            img_tokens,
            txt_tokens,
            rope_c,
            Some(txt_tokens),
            Some(rope_u),
        )
        .expect("state");

        ctx.begin_step();
        let lat_bytes = deterministic_bf16_vec(7, img_tokens * run_cfg.latent_channels, 0.3);
        ctx.upload_bf16_into(&mut state.latent_x, &lat_bytes)
            .expect("upload x");
        let txt_bytes = deterministic_bf16_vec(8, txt_tokens * run_cfg.text_dim, 0.2);
        let raw_txt = ctx
            .from_host_bf16(&txt_bytes, [txt_tokens, run_cfg.text_dim])
            .expect("raw txt");
        model
            .encode_text_into(ctx, &raw_txt, &mut state.text_hidden_cond)
            .expect("encode cond");
        model
            .encode_text_into(
                ctx,
                &raw_txt,
                state.text_hidden_uncond.as_mut().expect("uncond"),
            )
            .expect("encode uncond");

        // Exercise StepGraph invalidation when alternating cond -> uncond on one graph!
        let mut shared_graph = StepGraph::new(true);
        model
            .forward_velocity(ctx, &mut state, Some(&mut shared_graph), 500.0, false, None, 0, 2)
            .expect("cond pass");
        let stats_after_cond = shared_graph.stats();
        assert_eq!(stats_after_cond.warmups, run_cfg.num_layers as u64);

        model
            .forward_velocity(ctx, &mut state, Some(&mut shared_graph), 500.0, true, None, 0, 2)
            .expect("uncond pass");
        let stats_after_uncond = shared_graph.stats();
        // Because `geometry_hash` changed (cond -> uncond), all `num_layers` slots invalidated!
        assert_eq!(
            stats_after_uncond.invalidations,
            run_cfg.num_layers as u64,
            "switching cond -> uncond MUST invalidate StepGraph slots via geometry_hash"
        );

        let v_cond = bf16_bytes_to_f32(&ctx.to_host_bytes(&state.pred_out).expect("pred_out"));
        let v_uncond = bf16_bytes_to_f32(
            &ctx.to_host_bytes(state.pred_uncond.as_ref().expect("pred_uncond"))
                .expect("pred_uncond"),
        );
        (v_cond, v_uncond)
    };

    let (cond_base, uncond_base) = run_both(base_weights.clone(), cfg.clone(), &mut ctx);
    let (cond_mut, uncond_mut) = run_both(mutated_weights, cfg.clone(), &mut ctx);

    // 1. With `uncond_skip_layers = [1]`, cond and uncond differ on identical inputs.
    assert!(
        max_abs_diff(&cond_base, &uncond_base) > 1e-3,
        "skipping block 1 on uncond must alter output vs cond"
    );
    // 2. Mutating ONLY block 1 changes cond output, while uncond output is BIT-IDENTICAL!
    assert!(
        max_abs_diff(&cond_base, &cond_mut) > 1e-3,
        "mutating block 1 must change cond output"
    );
    assert_eq!(
        uncond_base, uncond_mut,
        "mutating skipped block 1 must NOT affect uncond output at all"
    );

    // 3. With `uncond_skip_layers = []`, cond and uncond on identical inputs match bit-for-bit.
    let (cond_noskip, uncond_noskip) = run_both(base_weights, tiny_config(vec![]), &mut ctx);
    assert_eq!(cond_noskip, uncond_noskip);
}

// ============================================================================
// 5. Reference KV Cache Precompute at `t = 0` Matches Joint Attention Mathematically
// ============================================================================

#[test]
fn ref_kv_cache_at_t0_matches_fresh_joint_attention_across_steps() {
    let cfg = tiny_config(vec![]);
    let engine = Engine::cpu(SmArch::Sm89);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).expect("ctx");

    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 777);
    let mut model = MOSSImageTransformer::load(cfg.clone(), &loader).expect("load");

    let rows = 2;
    let cols = 2;
    let img_tokens = rows * cols;
    let txt_tokens = 3;
    let ref_grids = [(2usize, 1usize)];
    let ref_tokens = 2usize;

    let joint_pos = moss_joint_positions(rows, cols, txt_tokens);
    let rope_active = build_moss_rope_table(&ctx, &cfg, &joint_pos).expect("rope active");
    let ref_pos = moss_reference_positions(&ref_grids);
    let rope_ref = build_moss_rope_table(&ctx, &cfg, &ref_pos).expect("rope ref");

    let mut state = MossStepState::allocate(
        &ctx,
        &cfg,
        img_tokens,
        txt_tokens,
        rope_active.clone(),
        None,
        None,
    )
    .expect("state");

    ctx.begin_step();
    let lat_bytes = deterministic_bf16_vec(11, img_tokens * cfg.latent_channels, 0.25);
    let ref_bytes = deterministic_bf16_vec(22, ref_tokens * cfg.latent_channels, 0.25);
    let txt_bytes = deterministic_bf16_vec(33, txt_tokens * cfg.text_dim, 0.2);

    ctx.upload_bf16_into(&mut state.latent_x, &lat_bytes)
        .expect("upload x");
    let mut ref_lat = ctx
        .alloc_persistent([ref_tokens, cfg.latent_channels], DType::Bf16)
        .expect("ref lat");
    ctx.upload_bf16_into(&mut ref_lat, &ref_bytes)
        .expect("upload ref");
    let raw_txt = ctx
        .from_host_bf16(&txt_bytes, [txt_tokens, cfg.text_dim])
        .expect("raw txt");
    model
        .encode_text_into(&ctx, &raw_txt, &mut state.text_hidden_cond)
        .expect("encode text");

    // Precompute reference KV cache ONCE at `t = 0`.
    let cache = model
        .precompute_ref_kv(&mut ctx, &ref_lat, &rope_ref, None)
        .expect("precompute ref KV at t=0");
    assert_eq!(cache.num_layers(), cfg.num_layers);
    assert_eq!(cache.ref_tokens, ref_tokens);

    // Run cached forward across TWO distinct timesteps (`t = 800.0`, `t = 350.0`) reusing `cache`,
    // and compare each against explicit reference-isolated joint attention computed fresh!
    for (step_idx, timestep) in [(0usize, 800.0_f32), (1usize, 350.0_f32)] {
        model
            .forward_velocity(
                &mut ctx,
                &mut state,
                None,
                timestep,
                false,
                Some(&cache),
                step_idx,
                2,
            )
            .expect("cached forward");
        let v_cached = bf16_bytes_to_f32(&ctx.to_host_bytes(&state.pred_out).expect("pred"));

        // Baseline without ref KV must differ (proves ref KV genuinely contributes to attention).
        model
            .forward_velocity(&mut ctx, &mut state, None, timestep, false, None, step_idx, 2)
            .expect("no-ref forward");
        let v_no_ref = bf16_bytes_to_f32(&ctx.to_host_bytes(&state.pred_out).expect("pred"));
        assert!(
            max_abs_diff(&v_cached, &v_no_ref) > 1e-4,
            "ref KV cache must influence output at step {step_idx}"
        );

        // Explicit joint reference computation (computing ref at `t = 0` fresh per layer and
        // concatenating `[k_ref, k_active]` / `[v_ref, v_active]` directly without `MossRefKvCache`).
        ctx.begin_step();
        let mut t0_sin = ctx.alloc_persistent([1, cfg.freq_dim], DType::Bf16).unwrap();
        let mut tt_sin = ctx.alloc_persistent([1, cfg.freq_dim], DType::Bf16).unwrap();
        let mut mod_t0 = ctx.alloc_persistent([1, 6 * cfg.dim], DType::Bf16).unwrap();
        let mut mod_tt = ctx.alloc_persistent([1, 6 * cfg.dim], DType::Bf16).unwrap();
        let mut mod_head = ctx.alloc_persistent([1, 2 * cfg.dim], DType::Bf16).unwrap();
        ctx.upload_bf16_into(&mut t0_sin, &moss_timestep_sinusoidal_bf16(0.0, cfg.freq_dim))
            .unwrap();
        ctx.upload_bf16_into(
            &mut tt_sin,
            &moss_timestep_sinusoidal_bf16(timestep, cfg.freq_dim),
        )
        .unwrap();

        let mut h_ref = ctx
            .alloc_persistent([ref_tokens, cfg.dim], DType::Bf16)
            .unwrap();
        let mut h_act = ctx
            .alloc_persistent([img_tokens + txt_tokens, cfg.dim], DType::Bf16)
            .unwrap();

        model
            .pinned
            .with_pinned(&ctx, |p| {
                ctx.scope(|s| {
                    let t0_h = p.time_embedding_0.forward(s, &t0_sin)?;
                    let t0_e = p
                        .time_embedding_2
                        .forward_with_prologue(s, &t0_h, LinearPrologue::Silu)?;
                    p.shared_block_modulation
                        .forward_into(s, &t0_e, &mut mod_t0)?;

                    let tt_h = p.time_embedding_0.forward(s, &tt_sin)?;
                    let tt_e = p
                        .time_embedding_2
                        .forward_with_prologue(s, &tt_h, LinearPrologue::Silu)?;
                    p.shared_block_modulation
                        .forward_into(s, &tt_e, &mut mod_tt)?;
                    p.video_head_modulation
                        .forward_into(s, &tt_e, &mut mod_head)?;

                    p.video_embedder.forward_into(s, &ref_lat, &mut h_ref)?;
                    let mut img_dst = h_act.narrow(0, 0, img_tokens)?;
                    let mut txt_dst = h_act.narrow(0, img_tokens, txt_tokens)?;
                    p.video_embedder
                        .forward_into(s, &state.latent_x, &mut img_dst)?;
                    nn::copy_into(s, &state.text_hidden_cond, &mut txt_dst)
                })
            })
            .unwrap();

        let s_act = img_tokens + txt_tokens;
        let (h, hd, d) = (cfg.num_heads, cfg.head_dim, cfg.dim);
        for idx in 0..cfg.num_layers {
            let block = model.blocks.get(idx).expect("block");
            let m0 = mod_t0.chunk(6, 1).unwrap();
            let mt = mod_tt.chunk(6, 1).unwrap();

            ctx.scope(|s| {
                // Ref branch at t = 0
                let nr = block.norm1.forward_adaln(s, &h_ref, &m0[0], &m0[1])?;
                let mut qr = block.proj_q.forward(s, &nr)?.view([1, ref_tokens, h, hd])?;
                let mut kr = block.proj_k.forward(s, &nr)?.view([1, ref_tokens, h, hd])?;
                let vr = block.proj_v.forward(s, &nr)?.view([1, ref_tokens, h, hd])?;
                rope_ref.apply_qk_in_place(
                    s,
                    &mut qr,
                    &mut kr,
                    Some(&block.q_norm),
                    Some(&block.k_norm),
                )?;
                let ar = block
                    .attn
                    .forward(s, &qr, &kr, &vr, AttnSpec::new().with_layer(idx))?
                    .view([ref_tokens, d])?;
                let or = block.proj_o.forward(s, &ar)?;
                nn::gate_residual_in_place(s, &mut h_ref, &or, Some(&m0[2]))?;
                let nrf = block.norm2.forward_adaln(s, &h_ref, &m0[3], &m0[4])?;
                let ugr = block.ffn_up_gate.forward(s, &nrf)?;
                let mlpr = block
                    .ffn_down
                    .forward_with_prologue(s, &ugr, LinearPrologue::SiTU)?;
                nn::gate_residual_in_place(s, &mut h_ref, &mlpr, Some(&m0[5]))?;

                // Active branch at t attending jointly over `[k_ref, k_act]` and `[v_ref, v_act]`
                let na = block.norm1.forward_adaln(s, &h_act, &mt[0], &mt[1])?;
                let mut qa = block.proj_q.forward(s, &na)?.view([1, s_act, h, hd])?;
                let mut ka = block.proj_k.forward(s, &na)?.view([1, s_act, h, hd])?;
                let va = block.proj_v.forward(s, &na)?.view([1, s_act, h, hd])?;
                rope_active.apply_qk_in_place(
                    s,
                    &mut qa,
                    &mut ka,
                    Some(&block.q_norm),
                    Some(&block.k_norm),
                )?;
                let k_joint = Tensor::cat(s, &[&kr, &ka], 1)?;
                let v_joint = Tensor::cat(s, &[&vr, &va], 1)?;
                let aa = block
                    .attn
                    .forward(s, &qa, &k_joint, &v_joint, AttnSpec::new().with_layer(idx))?
                    .view([s_act, d])?;
                let oa = block.proj_o.forward(s, &aa)?;
                nn::gate_residual_in_place(s, &mut h_act, &oa, Some(&mt[2]))?;
                let naf = block.norm2.forward_adaln(s, &h_act, &mt[3], &mt[4])?;
                let uga = block.ffn_up_gate.forward(s, &naf)?;
                let mlpa = block
                    .ffn_down
                    .forward_with_prologue(s, &uga, LinearPrologue::SiTU)?;
                nn::gate_residual_in_place(s, &mut h_act, &mlpa, Some(&mt[5]))
            })
            .unwrap();
        }

        let mut v_joint_t = ctx
            .alloc_persistent([img_tokens, cfg.latent_channels], DType::Bf16)
            .unwrap();
        model
            .pinned
            .with_pinned(&ctx, |p| {
                ctx.scope(|s| {
                    let img_slice = h_act.narrow(0, 0, img_tokens)?;
                    let hs = mod_head.narrow(1, 0, d)?;
                    let hsc = mod_head.narrow(1, d, d)?;
                    let normed = p.final_norm_video.forward_adaln(s, &img_slice, &hs, &hsc)?;
                    p.final_linear_video
                        .forward_into(s, &normed, &mut v_joint_t)
                })
            })
            .unwrap();
        let v_joint = bf16_bytes_to_f32(&ctx.to_host_bytes(&v_joint_t).unwrap());

        let diff = max_abs_diff(&v_cached, &v_joint);
        assert!(
            diff < 1e-4,
            "ref KV cache at t=0 diverged from joint attention at step {step_idx} (t={timestep}): max_abs_diff={diff}"
        );
    }
}

// ============================================================================
// 6. MossImagePipeline Router, CFG (Distinct Prompt Lengths), & Shared Asymmetric VAE
// ============================================================================

#[test]
fn moss_pipeline_endpoint_router_and_end_to_end_with_asymmetric_vae() {
    // 1. Endpoint routing table (`text_to_image` / `edit` / `control` / `image_to_image` / `upscale`).
    let req_t2i = GenerateRequest::text_to_image(32, 32, 2);
    assert_eq!(
        MossImagePipeline::resolve_endpoint(&req_t2i),
        MossEndpoint::TextToImage
    );

    let mut req_edit = GenerateRequest::text_to_image(32, 32, 2).with_task(TaskKind::ImageEdit);
    req_edit
        .references
        .push(ReferenceMedia::image(ReferenceRole::Subject, vec![0; 16], 16, 16));
    assert_eq!(
        MossImagePipeline::resolve_endpoint(&req_edit),
        MossEndpoint::Edit
    );

    let mut req_ctrl = GenerateRequest::text_to_image(32, 32, 2).with_task(TaskKind::ImageEdit);
    req_ctrl
        .references
        .push(ReferenceMedia::image(ReferenceRole::Canny, vec![0; 16], 16, 16));
    assert_eq!(
        MossImagePipeline::resolve_endpoint(&req_ctrl),
        MossEndpoint::Control
    );

    let mut req_i2i = GenerateRequest::text_to_image(32, 32, 2).with_task(TaskKind::ImageEdit);
    req_i2i.references.push(
        ReferenceMedia::image(ReferenceRole::StartFrame, vec![0; 16], 16, 16).with_weight(0.6),
    );
    assert_eq!(
        MossImagePipeline::resolve_endpoint(&req_i2i),
        MossEndpoint::ImageToImage
    );

    let req_up = GenerateRequest::text_to_image(32, 32, 2).with_task(TaskKind::Upscale);
    assert_eq!(
        MossImagePipeline::resolve_endpoint(&req_up),
        MossEndpoint::Upscale
    );

    // 2. End-to-end synthetic pipeline with asymmetric AutoencoderKLFlux2 (`[8, 16]` encoder,
    // `[4, 8]` asymmetric decoder, `z=2`, `patch_size=2` -> `packed=8` matching `latent_channels=8`,
    // `patch_px = 2 * 2 = 4`), CFG with DIFFERENT cond/uncond token lengths (5 vs 3), and Edit ref!
    let cfg = tiny_config(vec![1]);
    let engine = Engine::cpu(SmArch::Sm89);
    let w_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 55);
    let transformer = MOSSImageTransformer::load(cfg.clone(), &w_loader).expect("load dit");

    let tiny_asym_vae_cfg = VaeConfig {
        variant: VaeVariant::Flux2,
        in_channels: 3,
        latent_channels: 2,
        out_channels: 3,
        block_out_channels: vec![8, 16],
        decoder_block_out_channels: Some(vec![4, 8]),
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
    let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 66);
    let enc = VaeEncoder::load(tiny_asym_vae_cfg.clone(), &vae_loader).expect("vae enc");
    let dec = VaeDecoder::load(tiny_asym_vae_cfg.clone(), &vae_loader).expect("vae dec");
    let vae = MossVae::new(
        tiny_asym_vae_cfg,
        Some(enc),
        Some(dec),
        Some(vec![0.0_f32; 8]),
        Some(vec![1.0_f32; 8]),
    )
    .expect("MossVae");

    let mut pipe = MossImagePipeline::new(Arc::clone(&engine), transformer, false).with_vae(vae);
    assert_eq!(pipe.family(), ModelFamily::MossImage);

    // Build CFG request with distinct cond (5) and uncond (3) text lengths + RGB8 Subject ref!
    let pos_emb = Tensor::from_host_bf16(
        &deterministic_bf16_vec(201, 5 * cfg.text_dim, 0.2),
        [5, cfg.text_dim],
    )
    .expect("pos emb");
    let neg_emb = Tensor::from_host_bf16(
        &deterministic_bf16_vec(202, 3 * cfg.text_dim, 0.2),
        [3, cfg.text_dim],
    )
    .expect("neg emb");
    let ref_rgb = vec![128u8; 8 * 8 * 3];
    let mut req = GenerateRequest::text_to_image(8, 8, 2)
        .with_task(TaskKind::ImageEdit)
        .with_guidance(3.0)
        .with_seed(1234)
        .with_prompt_embeds(pos_emb);
    req.neg_prompt_embeds = Some(neg_emb);
    req.references
        .push(ReferenceMedia::image(ReferenceRole::Subject, ref_rgb, 8, 8));

    let mut cb = NoopCallbacks::new();
    let (out, png) = pipe.generate_png(&req, &mut cb).expect("generate_png");
    assert!(out.latents.is_some());
    assert_eq!(out.images.len(), 1);
    assert_eq!(out.images[0].shape(), &[8, 8, 3]);
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

    // Also exercise `ImageToImage` with `StartFrame` (`denoise = 0.6`).
    let mut req_start = GenerateRequest::text_to_image(8, 8, 3)
        .with_task(TaskKind::ImageEdit)
        .with_guidance(1.0)
        .with_seed(99);
    req_start.references.push(
        ReferenceMedia::image(ReferenceRole::StartFrame, vec![96u8; 8 * 8 * 3], 8, 8)
            .with_weight(0.6),
    );
    let out_i2i = pipe.generate(&req_start, &mut cb).expect("img2img");
    assert_eq!(out_i2i.images.len(), 1);
    assert_eq!(out_i2i.images[0].shape(), &[8, 8, 3]);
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
// 7. Negative `Error::Config` Tests (Zero Dims / Invalid Shapes / Bad Bounds)
// ============================================================================

#[test]
fn negative_config_validation_rejects_zero_dims_and_invalid_shapes() {
    let assert_config_err = |res: strassen::Result<()>, label: &str| {
        match res {
            Err(strassen::Error::Config(_)) => {}
            other => panic!("{label}: expected Err(Error::Config), got {other:?}"),
        }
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

    // Runtime shape validation errors (`Error::Config`)
    let cfg = tiny_config(vec![1]);
    let engine = Engine::cpu(SmArch::Sm89);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).expect("ctx");
    ctx.begin_step();
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 9);
    let mut model = MOSSImageTransformer::load(cfg.clone(), &loader).expect("load");

    // Zero ref_tokens rejected.
    assert!(matches!(
        MossRefKvCache::allocate(&ctx, &cfg, 0),
        Err(strassen::Error::Config(_))
    ));

    // Wrong text_dim rejected.
    let bad_txt = ctx
        .from_host_bf16(&deterministic_bf16_vec(1, 3 * (cfg.text_dim + 2), 0.1), [3, cfg.text_dim + 2])
        .unwrap();
    let mut txt_out = ctx.alloc_persistent([3, cfg.dim], DType::Bf16).unwrap();
    assert!(matches!(
        model.encode_text_into(&ctx, &bad_txt, &mut txt_out),
        Err(strassen::Error::Config(_))
    ));

    // Wrong ref_latents channels rejected.
    let bad_ref = ctx
        .from_host_bf16(&deterministic_bf16_vec(2, 2 * (cfg.latent_channels + 4), 0.1), [2, cfg.latent_channels + 4])
        .unwrap();
    let ref_rope = build_moss_rope_table(&ctx, &cfg, &moss_reference_positions(&[(1, 2)])).unwrap();
    assert!(matches!(
        model.precompute_ref_kv(&mut ctx, &bad_ref, &ref_rope, None),
        Err(strassen::Error::Config(_))
    ));

    // Pipeline rejects width/height not divisible by patch_px & invalid layout boxes.
    let mut pipe = MossImagePipeline::new(Arc::clone(&engine), model, false);
    let bad_req = GenerateRequest::text_to_image(18, 16, 2);
    let mut cb = NoopCallbacks::new();
    assert!(matches!(
        pipe.generate(&bad_req, &mut cb),
        Err(strassen::Error::Config(_))
    ));
    assert!(matches!(
        pixel_box([0.5, 0.2, 0.4, 0.8], 1024, 1024),
        Err(strassen::Error::Config(_))
    ));
}

#[test]
fn encode_text_stages_host_context_and_validates_dtype_length_and_guidance() {
    let cfg = tiny_config(vec![1]);
    let engine = Engine::cpu(SmArch::Sm89);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).expect("ctx");
    ctx.begin_step();
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 404);
    let mut model = MOSSImageTransformer::load(cfg.clone(), &loader).expect("load");

    // 1. Host-backed `Tensor::from_host_bf16` staged inside `encode_text_into` must match
    // device/scratch-backed `ctx.from_host_bf16` bit-for-bit.
    let seq_txt = 4usize;
    let raw_bytes = deterministic_bf16_vec(505, seq_txt * cfg.text_dim, 0.2);
    let host_ctx_t = Tensor::from_host_bf16(&raw_bytes, [seq_txt, cfg.text_dim]).expect("host t");
    assert!(matches!(
        host_ctx_t.storage(),
        strassen::v1::tensor::StorageRef::Host(_)
    ));
    let dev_ctx_t = ctx
        .from_host_bf16(&raw_bytes, [seq_txt, cfg.text_dim])
        .expect("dev t");

    let mut out_from_host = ctx
        .alloc_persistent([seq_txt, cfg.dim], DType::Bf16)
        .expect("out host");
    let mut out_from_dev = ctx
        .alloc_persistent([seq_txt, cfg.dim], DType::Bf16)
        .expect("out dev");
    model
        .encode_text_into(&ctx, &host_ctx_t, &mut out_from_host)
        .expect("encode host context");
    model
        .encode_text_into(&ctx, &dev_ctx_t, &mut out_from_dev)
        .expect("encode dev context");
    assert_eq!(
        ctx.to_host_bytes(&out_from_host).unwrap(),
        ctx.to_host_bytes(&out_from_dev).unwrap(),
        "host-staged encode_text_into must match device-backed encode_text_into bit-for-bit"
    );

    // 2. Non-BF16 context and over-length context rejected in `encode_text_into`.
    let f32_ctx_t = ctx
        .from_host_f32(&vec![0.1_f32; seq_txt * cfg.text_dim], [seq_txt, cfg.text_dim])
        .expect("f32 t");
    assert!(matches!(
        model.encode_text_into(&ctx, &f32_ctx_t, &mut out_from_dev),
        Err(strassen::Error::Config(_))
    ));

    let too_long_len = MOSS_MAX_TEXT_TOKENS + 1;
    let too_long_host = Tensor::from_host_bf16(
        &vec![0u8; too_long_len * cfg.text_dim * 2],
        [too_long_len, cfg.text_dim],
    )
    .expect("too long host");
    let mut too_long_out = ctx
        .alloc_persistent([too_long_len, cfg.dim], DType::Bf16)
        .expect("too long out");
    assert!(matches!(
        model.encode_text_into(&ctx, &too_long_host, &mut too_long_out),
        Err(strassen::Error::Config(_))
    ));

    // 3. `forward_velocity(is_uncond = true)` on non-CFG state strictly returns `Err(Error::Config)`.
    let rope = build_moss_rope_table(&ctx, &cfg, &moss_joint_positions(1, 1, 2)).expect("rope");
    let mut non_cfg_state =
        MossStepState::allocate(&ctx, &cfg, 1, 2, rope, None, None).expect("non-cfg state");
    assert!(matches!(
        model.forward_velocity(&mut ctx, &mut non_cfg_state, None, 500.0, true, None, 0, 1),
        Err(strassen::Error::Config(_))
    ));

    // 4. `MossImagePipeline::generate` validates guidance, BF16 dtype, and max token length.
    let mut pipe = MossImagePipeline::new(Arc::clone(&engine), model, false);
    let mut cb = NoopCallbacks::new();

    for bad_guidance in [0.5_f32, 0.0, -2.0, f32::NAN, f32::INFINITY] {
        let req = GenerateRequest::text_to_image(16, 16, 2).with_guidance(bad_guidance);
        assert!(
            matches!(pipe.generate(&req, &mut cb), Err(strassen::Error::Config(_))),
            "expected Error::Config for guidance={bad_guidance}"
        );
    }

    // Non-BF16 prompt_embeds rejected.
    let f32_pe = Tensor::from_host_bytes(
        vec![0u8; 2 * cfg.text_dim * 4],
        [2, cfg.text_dim],
        DType::F32,
    )
    .expect("f32 pe");
    let req_f32_pe = GenerateRequest::text_to_image(16, 16, 2)
        .with_guidance(1.0)
        .with_prompt_embeds(f32_pe);
    assert!(matches!(
        pipe.generate(&req_f32_pe, &mut cb),
        Err(strassen::Error::Config(_))
    ));

    // Over-length prompt_embeds rejected.
    let req_long_pe = GenerateRequest::text_to_image(16, 16, 2)
        .with_guidance(1.0)
        .with_prompt_embeds(too_long_host.clone());
    assert!(matches!(
        pipe.generate(&req_long_pe, &mut cb),
        Err(strassen::Error::Config(_))
    ));

    // Non-BF16 neg_prompt_embeds rejected when CFG active (`guidance > 1.0`).
    let valid_pe = Tensor::from_host_bf16(&vec![0u8; 2 * cfg.text_dim * 2], [2, cfg.text_dim])
        .expect("valid pe");
    let f32_npe = Tensor::from_host_bytes(
        vec![0u8; 2 * cfg.text_dim * 4],
        [2, cfg.text_dim],
        DType::F32,
    )
    .expect("f32 npe");
    let mut req_f32_npe = GenerateRequest::text_to_image(16, 16, 2)
        .with_guidance(3.0)
        .with_prompt_embeds(valid_pe.clone());
    req_f32_npe.neg_prompt_embeds = Some(f32_npe);
    assert!(matches!(
        pipe.generate(&req_f32_npe, &mut cb),
        Err(strassen::Error::Config(_))
    ));

    // Over-length neg_prompt_embeds rejected when CFG active.
    let mut req_long_npe = GenerateRequest::text_to_image(16, 16, 2)
        .with_guidance(3.0)
        .with_prompt_embeds(valid_pe);
    req_long_npe.neg_prompt_embeds = Some(too_long_host);
    assert!(matches!(
        pipe.generate(&req_long_npe, &mut cb),
        Err(strassen::Error::Config(_))
    ));
}

#[test]
fn fused_denoise_step_cfg_uses_single_step_graph_and_matches_two_pass_cfg() {
    let cfg = tiny_config(vec![1]);
    let engine = Engine::cpu(SmArch::Sm89);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).expect("ctx");

    // 1. Verify `moss_cfg_geometry_hash` covers cond/uncond lengths, ref_kv_len, skip set, and mode.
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

    // 2. Compare single-pass fused `denoise_step_cfg` against separate two-pass `forward_velocity`
    // with distinct prompt lengths (`5` vs `3`), `uncond_skip_layers = [1]`, and `t = 0` ref KV cache.
    let loader_a = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 808);
    let mut model_fused = MOSSImageTransformer::load(cfg.clone(), &loader_a).expect("load fused");
    let loader_b = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 808);
    let mut model_split = MOSSImageTransformer::load(cfg.clone(), &loader_b).expect("load split");

    let (rows, cols) = (2usize, 2usize);
    let img_tokens = rows * cols;
    let (cond_txt, uncond_txt) = (5usize, 3usize);
    let ref_tokens = 2usize;

    let rope_c =
        build_moss_rope_table(&ctx, &cfg, &moss_joint_positions(rows, cols, cond_txt)).unwrap();
    let rope_u =
        build_moss_rope_table(&ctx, &cfg, &moss_joint_positions(rows, cols, uncond_txt)).unwrap();
    let rope_ref =
        build_moss_rope_table(&ctx, &cfg, &moss_reference_positions(&[(1, 2)])).unwrap();

    let mut state_fused = MossStepState::allocate(
        &ctx,
        &cfg,
        img_tokens,
        cond_txt,
        rope_c.clone(),
        Some(uncond_txt),
        Some(rope_u.clone()),
    )
    .unwrap();
    let mut state_split = MossStepState::allocate(
        &ctx,
        &cfg,
        img_tokens,
        cond_txt,
        rope_c,
        Some(uncond_txt),
        Some(rope_u),
    )
    .unwrap();

    ctx.begin_step();
    let init_lat = deterministic_bf16_vec(12, img_tokens * cfg.latent_channels, 0.25);
    let ref_bytes = deterministic_bf16_vec(13, ref_tokens * cfg.latent_channels, 0.25);
    let pos_bytes = deterministic_bf16_vec(14, cond_txt * cfg.text_dim, 0.2);
    let neg_bytes = deterministic_bf16_vec(15, uncond_txt * cfg.text_dim, 0.2);

    ctx.upload_bf16_into(&mut state_fused.latent_x, &init_lat)
        .unwrap();
    ctx.upload_bf16_into(&mut state_split.latent_x, &init_lat)
        .unwrap();

    let mut ref_lat = ctx
        .alloc_persistent([ref_tokens, cfg.latent_channels], DType::Bf16)
        .unwrap();
    ctx.upload_bf16_into(&mut ref_lat, &ref_bytes).unwrap();
    let ref_kv = model_fused
        .precompute_ref_kv(&mut ctx, &ref_lat, &rope_ref, None)
        .unwrap();

    let pos_t = Tensor::from_host_bf16(&pos_bytes, [cond_txt, cfg.text_dim]).unwrap();
    let neg_t = Tensor::from_host_bf16(&neg_bytes, [uncond_txt, cfg.text_dim]).unwrap();
    model_fused
        .encode_text_into(&ctx, &pos_t, &mut state_fused.text_hidden_cond)
        .unwrap();
    model_fused
        .encode_text_into(
            &ctx,
            &neg_t,
            state_fused.text_hidden_uncond.as_mut().unwrap(),
        )
        .unwrap();
    model_split
        .encode_text_into(&ctx, &pos_t, &mut state_split.text_hidden_cond)
        .unwrap();
    model_split
        .encode_text_into(
            &ctx,
            &neg_t,
            state_split.text_hidden_uncond.as_mut().unwrap(),
        )
        .unwrap();

    // 2a. Eager CPU bit-exact parity across 3 steps: single-pass fused `denoise_step_cfg`
    // matches separate two-pass `forward_velocity` + `cfg_blend` + `euler_step_in_place` bit-for-bit!
    let schedule = [(900.0_f32, -0.3_f32), (600.0, -0.3), (300.0, -0.3)];
    let runs_before = model_fused.blocks.total_runs();
    for (step_idx, &(timestep, dt)) in schedule.iter().enumerate() {
        model_fused
            .denoise_step_cfg(
                &mut ctx,
                &mut state_fused,
                None,
                timestep,
                3.0,
                dt,
                Some(&ref_kv),
                step_idx,
                schedule.len(),
            )
            .expect("fused denoise_step_cfg eager");

        // Reference two-pass CFG on `model_split` (uncond -> cond -> cfg_blend -> euler).
        model_split
            .forward_velocity(
                &mut ctx,
                &mut state_split,
                None,
                timestep,
                true,
                Some(&ref_kv),
                step_idx,
                schedule.len(),
            )
            .unwrap();
        model_split
            .forward_velocity(
                &mut ctx,
                &mut state_split,
                None,
                timestep,
                false,
                Some(&ref_kv),
                step_idx,
                schedule.len(),
            )
            .unwrap();
        ctx.scope(|s| {
            let uncond = state_split.pred_uncond.as_ref().unwrap();
            let guided = nn::cfg_blend(s, uncond, &state_split.pred_out, 3.0)?;
            nn::copy_into(s, &guided, &mut state_split.pred_out)?;
            nn::euler_step_in_place(s, &mut state_split.latent_x, &state_split.pred_out, dt)
        })
        .unwrap();
    }

    let n = cfg.num_layers as u64;
    // Each block streamed ONCE per CFG step (3 * num_layers, NOT 6 * num_layers).
    assert_eq!(model_fused.blocks.total_runs() - runs_before, 3 * n);
    assert_eq!(
        ctx.to_host_bytes(&state_fused.latent_x).unwrap(),
        ctx.to_host_bytes(&state_split.latent_x).unwrap(),
        "single-pass fused denoise_step_cfg must match two-pass CFG bit-for-bit"
    );

    // 2b. Single `StepGraph` lifecycle across 3 CFG steps: warmup -> capture -> replay, 0 invalidations!
    let mut graph = StepGraph::new(true);
    for (step_idx, &(timestep, dt)) in schedule.iter().enumerate() {
        model_fused
            .denoise_step_cfg(
                &mut ctx,
                &mut state_fused,
                Some(&mut graph),
                timestep,
                3.0,
                dt,
                Some(&ref_kv),
                step_idx,
                schedule.len(),
            )
            .expect("fused denoise_step_cfg with single StepGraph");
    }
    let stats = graph.stats();
    assert_eq!(stats.warmups, n);
    assert_eq!(stats.captures, n);
    assert_eq!(stats.replays, n);
    assert_eq!(stats.invalidations, 0);
}

#[test]
fn batched_b2_cfg_parity_equal_and_unequal_lengths_preserving_block22_uncond_skip() {
    let engine = Engine::cpu(SmArch::Sm90);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).expect("ctx");

    // 1. Equal-length (full B=2 batched SDPA + GEMMs) AND unequal-length (batched GEMMs + split SDPA),
    //    both with and without `ref_kv`, matching sequential two-pass `forward_velocity` within <1e-4!
    for &(cond_txt, uncond_txt, with_ref) in &[(4usize, 4usize, false), (4, 4, true), (5, 3, true)] {
        let cfg = tiny_config(vec![1]);
        let loader_b = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 303);
        let mut model_batched = MOSSImageTransformer::load(cfg.clone(), &loader_b).unwrap();
        let loader_s = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 303);
        let mut model_seq = MOSSImageTransformer::load(cfg.clone(), &loader_s).unwrap();

        let (rows, cols) = (2usize, 2usize);
        let img_tokens = rows * cols;
        let rope_c =
            build_moss_rope_table(&ctx, &cfg, &moss_joint_positions(rows, cols, cond_txt)).unwrap();
        let rope_u =
            build_moss_rope_table(&ctx, &cfg, &moss_joint_positions(rows, cols, uncond_txt))
                .unwrap();

        let mut st_batched = MossStepState::allocate(
            &ctx,
            &cfg,
            img_tokens,
            cond_txt,
            rope_c.clone(),
            Some(uncond_txt),
            Some(rope_u.clone()),
        )
        .unwrap();
        let mut st_seq = MossStepState::allocate(
            &ctx,
            &cfg,
            img_tokens,
            cond_txt,
            rope_c,
            Some(uncond_txt),
            Some(rope_u),
        )
        .unwrap();

        let lat_bytes = deterministic_bf16_vec(51, img_tokens * cfg.latent_channels, 0.35);
        let pos_bytes = deterministic_bf16_vec(52, cond_txt * cfg.text_dim, 0.25);
        let neg_bytes = deterministic_bf16_vec(53, uncond_txt * cfg.text_dim, 0.25);
        ctx.upload_bf16_into(&mut st_batched.latent_x, &lat_bytes)
            .unwrap();
        ctx.upload_bf16_into(&mut st_seq.latent_x, &lat_bytes)
            .unwrap();

        ctx.begin_step();
        let pos_t = ctx.from_host_bf16(&pos_bytes, [cond_txt, cfg.text_dim]).unwrap();
        let neg_t = ctx
            .from_host_bf16(&neg_bytes, [uncond_txt, cfg.text_dim])
            .unwrap();
        model_batched
            .encode_text_into(&ctx, &pos_t, &mut st_batched.text_hidden_cond)
            .unwrap();
        model_batched
            .encode_text_into(
                &ctx,
                &neg_t,
                st_batched.text_hidden_uncond.as_mut().unwrap(),
            )
            .unwrap();
        model_seq
            .encode_text_into(&ctx, &pos_t, &mut st_seq.text_hidden_cond)
            .unwrap();
        model_seq
            .encode_text_into(&ctx, &neg_t, st_seq.text_hidden_uncond.as_mut().unwrap())
            .unwrap();

        let ref_kv = if with_ref {
            let ref_grids = [(1usize, 2usize)];
            let ref_tokens = 2usize;
            let mut ref_lat = ctx
                .alloc_persistent([ref_tokens, cfg.latent_channels], DType::Bf16)
                .unwrap();
            ctx.upload_bf16_into(
                &mut ref_lat,
                &deterministic_bf16_vec(54, ref_tokens * cfg.latent_channels, 0.2),
            )
            .unwrap();
            let ref_rope =
                build_moss_rope_table(&ctx, &cfg, &moss_reference_positions(&ref_grids)).unwrap();
            Some(
                model_batched
                    .precompute_ref_kv(&mut ctx, &ref_lat, &ref_rope, None)
                    .unwrap(),
            )
        } else {
            None
        };

        let guidance = 3.5_f32;
        let timestep = 650.0_f32;
        let dt = -0.25_f32;
        model_batched
            .denoise_step_cfg(
                &mut ctx,
                &mut st_batched,
                None,
                timestep,
                guidance,
                dt,
                ref_kv.as_ref(),
                0,
                4,
            )
            .unwrap();

        model_seq
            .forward_velocity(
                &mut ctx,
                &mut st_seq,
                None,
                timestep,
                false,
                ref_kv.as_ref(),
                0,
                4,
            )
            .unwrap();
        model_seq
            .forward_velocity(
                &mut ctx,
                &mut st_seq,
                None,
                timestep,
                true,
                ref_kv.as_ref(),
                0,
                4,
            )
            .unwrap();
        ctx.scope(|s| {
            let u = st_seq.pred_uncond.as_ref().unwrap();
            let g = nn::cfg_blend(s, u, &st_seq.pred_out, guidance)?;
            nn::copy_into(s, &g, &mut st_seq.pred_out)?;
            nn::euler_step_in_place(s, &mut st_seq.latent_x, &st_seq.pred_out, dt)
        })
        .unwrap();

        let lat_b = bf16_bytes_to_f32(&ctx.to_host_bytes(&st_batched.latent_x).unwrap());
        let lat_s = bf16_bytes_to_f32(&ctx.to_host_bytes(&st_seq.latent_x).unwrap());
        let diff = max_abs_diff(&lat_b, &lat_s);
        assert!(
            diff < 1e-4,
            "B=2 batched CFG diverged from sequential cond/uncond (cond={cond_txt}, uncond={uncond_txt}, ref={with_ref}): max_abs_diff={diff}"
        );
    }

    // 2. Explicit canonical block 22 (`UNCOND_SKIP = [22]`) invariant under B=2 batched CFG:
    //    mutating ONLY `layers.22.proj.o.weight` MUST change `pred_out` (guided) while leaving
    //    `pred_uncond` BIT-FOR-BIT IDENTICAL!
    let mut cfg23 = tiny_config(vec![22]);
    cfg23.num_layers = 23;
    cfg23.dim = 16;
    cfg23.num_heads = 2;
    cfg23.head_dim = 8;
    cfg23.ffn_dim = 16;
    cfg23.text_embedder_layers = 1;
    cfg23.text_dim = 16;
    cfg23.freq_dim = 8;
    cfg23.latent_channels = 8;
    let manifest23 = MossImageModel::new(cfg23.clone()).unwrap().weight_manifest();
    let mut base_w = BTreeMap::new();
    for (idx, w) in manifest23.weights.iter().enumerate() {
        let elems: usize = w.shape.as_slice().iter().product();
        let bytes = if w.key.contains("norm") {
            f32_to_bf16_bytes(&vec![1.0_f32; elems])
        } else {
            deterministic_bf16_vec(2000 + idx as u64, elems, 0.12)
        };
        base_w.insert(w.key.clone(), bytes);
    }
    let mut mut_w = base_w.clone();
    mut_w.insert(
        "layers.22.proj.o.weight".to_owned(),
        deterministic_bf16_vec(777_777, cfg23.dim * cfg23.dim, 0.6),
    );

    let run_cfg23 = |weights: BTreeMap<String, Vec<u8>>, ctx: &mut StepCtx| -> (Vec<u8>, Vec<u8>) {
        let loader =
            WeightLoader::from_host_bytes_map_on_engine(Arc::clone(ctx.engine()), weights, 0);
        let mut m = MOSSImageTransformer::load(cfg23.clone(), &loader).unwrap();
        let pos = moss_joint_positions(1, 2, 2);
        let rope = build_moss_rope_table(ctx, &cfg23, &pos).unwrap();
        let mut st =
            MossStepState::allocate(ctx, &cfg23, 2, 2, rope.clone(), Some(2), Some(rope)).unwrap();
        ctx.upload_bf16_into(&mut st.latent_x, &deterministic_bf16_vec(1, 2 * 8, 0.3))
            .unwrap();
        ctx.begin_step();
        let tc = ctx
            .from_host_bf16(&deterministic_bf16_vec(2, 2 * 16, 0.2), [2, 16])
            .unwrap();
        let tu = ctx
            .from_host_bf16(&deterministic_bf16_vec(3, 2 * 16, 0.2), [2, 16])
            .unwrap();
        m.encode_text_into(ctx, &tc, &mut st.text_hidden_cond)
            .unwrap();
        m.encode_text_into(ctx, &tu, st.text_hidden_uncond.as_mut().unwrap())
            .unwrap();
        m.denoise_step_cfg(ctx, &mut st, None, 500.0, 3.0, -0.2, None, 0, 2)
            .unwrap();
        (
            ctx.to_host_bytes(&st.pred_out).unwrap(),
            ctx.to_host_bytes(st.pred_uncond.as_ref().unwrap()).unwrap(),
        )
    };

    let (guided_a, uncond_a) = run_cfg23(base_w, &mut ctx);
    let (guided_b, uncond_b) = run_cfg23(mut_w, &mut ctx);
    assert_eq!(
        uncond_a, uncond_b,
        "B=2 batched CFG MUST skip block 22 for uncond (pred_uncond must be bit-identical when layers.22 mutates)"
    );
    assert_ne!(
        guided_a, guided_b,
        "mutating block 22 MUST affect cond/guided velocity"
    );
}

#[test]
fn moss_pipeline_warm_step_graph_cache_hit_and_geometry_invalidation() {
    let cfg = tiny_config(vec![1]);
    let engine = Engine::cpu(SmArch::Sm90);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 88);
    let transformer = MOSSImageTransformer::load(cfg.clone(), &loader).unwrap();
    let mut pipe = MossImagePipeline::new(Arc::clone(&engine), transformer, true);

    assert!(!pipe.has_cached_graph());
    assert_eq!(pipe.graph_cache_hits(), 0);
    assert_eq!(pipe.graph_cache_misses(), 0);

    let make_req = |w: u32, h: u32, pos_len: usize, neg_len: Option<usize>, seed: u64| {
        let pos_emb = Tensor::from_host_bf16(
            &deterministic_bf16_vec(seed ^ 1, pos_len * cfg.text_dim, 0.2),
            [pos_len, cfg.text_dim],
        )
        .unwrap();
        let mut req = GenerateRequest::text_to_image(w, h, 2)
            .with_seed(seed)
            .with_prompt_embeds(pos_emb);
        if let Some(nl) = neg_len {
            req.guidance = 3.0;
            req.neg_prompt_embeds = Some(
                Tensor::from_host_bf16(
                    &deterministic_bf16_vec(seed ^ 2, nl * cfg.text_dim, 0.2),
                    [nl, cfg.text_dim],
                )
                .unwrap(),
            );
        } else {
            req.guidance = 1.0;
        }
        req
    };

    let mut cb = NoopCallbacks::new();

    // 1. Cold CFG request (32x32, pos=4, neg=4) -> miss #1.
    let req1 = make_req(32, 32, 4, Some(4), 10);
    let out1 = pipe.generate(&req1, &mut cb).unwrap();
    assert!(pipe.has_cached_graph());
    assert_eq!(pipe.graph_cache_hits(), 0);
    assert_eq!(pipe.graph_cache_misses(), 1);

    // 2. Warm CFG request with matching geometry (different seed/prompt!) -> hit #1!
    let req2 = make_req(32, 32, 4, Some(4), 20);
    let out2 = pipe.generate(&req2, &mut cb).unwrap();
    assert_eq!(pipe.graph_cache_hits(), 1);
    assert_eq!(pipe.graph_cache_misses(), 1);
    let lat1 = out1.latents.as_ref().unwrap().to_host_f32(&StepCtx::new(1024)).unwrap();
    let lat2 = out2.latents.as_ref().unwrap().to_host_f32(&StepCtx::new(1024)).unwrap();
    assert!(max_abs_diff(&lat1, &lat2) > 1e-4, "distinct warm seeds must produce distinct outputs");

    // 3. Re-running `req1` on warm cache must match cold `out1` bit-for-bit!
    let out1_repeat = pipe.generate(&req1, &mut cb).unwrap();
    assert_eq!(pipe.graph_cache_hits(), 2);
    assert_eq!(pipe.graph_cache_misses(), 1);
    let lat1_rep = out1_repeat
        .latents
        .as_ref()
        .unwrap()
        .to_host_f32(&StepCtx::new(1024))
        .unwrap();
    assert_eq!(lat1, lat1_rep);

    // 4. Changing prompt length (4 -> 6) MUST invalidate & rebuild (miss #2).
    let req3 = make_req(32, 32, 6, Some(4), 30);
    let _ = pipe.generate(&req3, &mut cb).unwrap();
    assert_eq!(pipe.graph_cache_hits(), 2);
    assert_eq!(pipe.graph_cache_misses(), 2);

    // 5. Changing resolution (32x32 -> 48x32) MUST invalidate & rebuild (miss #3).
    let req4 = make_req(48, 32, 6, Some(4), 40);
    let _ = pipe.generate(&req4, &mut cb).unwrap();
    assert_eq!(pipe.graph_cache_hits(), 2);
    assert_eq!(pipe.graph_cache_misses(), 3);

    // 6. Disabling CFG (Some(4) -> None) MUST invalidate & rebuild (miss #4).
    let req5 = make_req(48, 32, 6, None, 50);
    let _ = pipe.generate(&req5, &mut cb).unwrap();
    assert_eq!(pipe.graph_cache_hits(), 2);
    assert_eq!(pipe.graph_cache_misses(), 4);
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
fn rewrite_moss_prompt_mentions_matches_python_said_parity() {
    assert_eq!(MOSS_MAX_REFERENCES, 4);
    assert_eq!(MOSS_EDIT_DEFAULT_STEPS, 30);
    assert_eq!(MOSS_EDIT_DEFAULT_GUIDANCE, 4.0);

    // 0 references -> unchanged.
    assert_eq!(
        rewrite_moss_prompt_mentions("a red <lantern>", &[]),
        "a red <lantern>"
    );

    // 1 reference -> replace `<key>` with `key.replace('.', " ")`.
    assert_eq!(
        rewrite_moss_prompt_mentions("Put a party hat on <cat.1>", &["cat.1".into()]),
        "Put a party hat on cat 1"
    );
    assert_eq!(
        rewrite_moss_prompt_mentions(
            "Make <my.pet.fox> jump over <my.pet.fox>'s shadow",
            &["my.pet.fox".into()]
        ),
        "Make my pet fox jump over my pet fox's shadow"
    );
    assert_eq!(
        rewrite_moss_prompt_mentions("Keep <other> untouched for <fox>", &["fox".into()]),
        "Keep <other> untouched for fox"
    );

    // 2+ references -> replace `<key>` with 1-based `image {idx + 1}`.
    assert_eq!(
        rewrite_moss_prompt_mentions(
            "Place <cat.1> onto <sofa.2> in sunlight",
            &["cat.1".into(), "sofa.2".into()]
        ),
        "Place image 1 onto image 2 in sunlight"
    );
    assert_eq!(
        rewrite_moss_prompt_mentions(
            "Blend <a>, <b>, and <c> (leave <d>)",
            &["a".into(), "b".into(), "c".into()]
        ),
        "Blend image 1, image 2, and image 3 (leave <d>)"
    );
}

#[test]
fn resolve_moss_edit_dimensions_preserves_aspect_on_16px_grid() {
    // Owner decision (2026-12-13): MOSS-Image defaults to 2.0 MP.
    assert_eq!(resolve_moss_edit_dimensions(1024, 1024, None).unwrap(), (1456, 1456));
    assert_eq!(resolve_moss_edit_dimensions(1920, 1080, None).unwrap(), (1936, 1088));
    assert_eq!(resolve_moss_edit_dimensions(768, 1024, None).unwrap(), (1248, 1680));
    // Explicit 1.0 MP override still preserves aspect cleanly on 16px grid.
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
    assert!((q_delta.alpha - 12.0).abs() < 1e-6, "per-tensor .alpha must win");
    let k_delta = adapter.get("layers.1.proj.k").expect("layers.1.proj.k");
    assert!((k_delta.alpha - 6.0).abs() < 1e-6, "config lora_alpha must apply");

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
        strassen::weights::COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(),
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
    assert_eq!(composed_list[0].name, "composed:adapter_0:chinoll/moss-image-edit");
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
fn chinoll_moss_image_edit_model_component_loads_matches_all_dit_projections_and_changes_output() {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use strassen::v1::adapter::LoraSet;
    use strassen::v1::weights::WeightLoader;
    use strassen_components::fixture::f32_to_bf16_bytes;
    use tensorfs::format::{
        Body, ClassRef, Component, Config, Dtype as TfsDtype, Header, Location, Metadata,
        Tensor as TfsTensor,
    };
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
                (format!("{target}.lora_A.weight"), format!("{target}.lora_B.weight"))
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
            let alpha = if layer_idx == 0 && proj == "q" { 8.0 } else { 4.0 };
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
    let hdr = Header::new(vec![chunk_obj.clone()], None, vec![edit_comp], Metadata::new()).unwrap();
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
    let engine = Engine::cpu(SmArch::Sm120);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 99);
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

    // 3. Running `MossImagePipeline::generate` with a Subject reference + CFG must produce
    //    distinct latents when the `"model"`-component `edit_lora` is attached vs unattached.
    let ref_lat = deterministic_bf16_vec(701, 4 * cfg.latent_channels, 0.25);
    let pos_emb = Tensor::from_host_bf16(
        &deterministic_bf16_vec(702, 5 * cfg.text_dim, 0.1),
        [5, cfg.text_dim],
    )
    .unwrap();
    let neg_emb = Tensor::from_host_bf16(
        &deterministic_bf16_vec(703, 3 * cfg.text_dim, 0.1),
        [3, cfg.text_dim],
    )
    .unwrap();

    let mut req = GenerateRequest::text_to_image(32, 32, 2);
    req.task = TaskKind::ImageEdit;
    req.guidance = 4.0;
    req.seed = 42;
    req.prompt_embeds = Some(pos_emb);
    req.neg_prompt_embeds = Some(neg_emb);
    req.references = vec![ReferenceMedia::image(ReferenceRole::Subject, ref_lat, 32, 32)];

    let mut pipe_base = MossImagePipeline::new(Arc::clone(&engine), dit, false);
    let mut cb = NoopCallbacks::new();
    let out_base = pipe_base.generate(&req, &mut cb).unwrap();
    let lat_base = out_base.latents.unwrap().host_bytes().unwrap().to_vec();

    let mut lora_set = LoraSet::empty();
    lora_set.push(adapter);
    pipe_base.set_loras(Arc::new(lora_set));
    let out_edit = pipe_base.generate(&req, &mut cb).unwrap();
    let lat_edit = out_edit.latents.unwrap().host_bytes().unwrap().to_vec();

    assert_ne!(
        lat_base, lat_edit,
        "attaching chinoll/moss-image-edit 'model'-component LoRA must visibly alter edit-mode latents"
    );

    // 4. Control LoRA layout (`thedeoxen/moss-image-*-controlnet`: `"transformer"` with tensors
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
fn moss_dit_block_forward_cfg_batched_shared_qkv_matches_single_stream_forward() {
    let cfg = tiny_config(vec![]);
    let engine = Engine::cpu(SmArch::Sm120);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 123);
    let dit = MOSSImageTransformer::load(cfg.clone(), &loader).unwrap();
    let block = dit.blocks.get(0).unwrap();

    let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
    ctx.begin_step();

    let mod_bytes = deterministic_bf16_vec(101, 6 * cfg.dim, 0.15);
    let modulation = ctx.from_host_bf16(&mod_bytes, [1, 6 * cfg.dim]).unwrap();

    for (s_cond, s_uncond, same_seq_and_rope) in [(6usize, 6usize, true), (7usize, 5usize, false)] {
        let cond_bytes = deterministic_bf16_vec(201 + s_cond as u64, s_cond * cfg.dim, 0.25);
        let uncond_bytes = deterministic_bf16_vec(301 + s_uncond as u64, s_uncond * cfg.dim, 0.25);

        let pos_cond: Vec<[f32; 4]> = (0..s_cond)
            .map(|i| [0.0, i as f32, (i / 2) as f32, (i % 2) as f32])
            .collect();
        let pos_uncond: Vec<[f32; 4]> = if same_seq_and_rope {
            pos_cond.clone()
        } else {
            (0..s_uncond)
                .map(|i| [1.0, i as f32, (i / 2) as f32, (i % 2) as f32])
                .collect()
        };
        let rope_cond = build_moss_rope_table(&ctx, &cfg, &pos_cond).unwrap();
        let rope_uncond = build_moss_rope_table(&ctx, &cfg, &pos_uncond).unwrap();

        let mut h_cond = ctx.from_host_bf16(&cond_bytes, [s_cond, cfg.dim]).unwrap();
        let mut h_uncond = ctx.from_host_bf16(&uncond_bytes, [s_uncond, cfg.dim]).unwrap();
        block
            .forward(&ctx, &mut h_cond, &modulation, &rope_cond, None, 0, 0, 4)
            .unwrap();
        block
            .forward(&ctx, &mut h_uncond, &modulation, &rope_uncond, None, 0, 0, 4)
            .unwrap();
        let ref_cond = ctx.to_host_f32(&h_cond).unwrap();
        let ref_uncond = ctx.to_host_f32(&h_uncond).unwrap();

        let packed_cos = nn::cat(&ctx, &[rope_cond.cos(), rope_uncond.cos()], 0).unwrap();
        let packed_sin = nn::cat(&ctx, &[rope_cond.sin(), rope_uncond.sin()], 0).unwrap();
        let rope_cfg_packed = strassen::nn::RopeTable::from_cos_sin(
            packed_cos,
            packed_sin,
            rope_cond.rotary_dim(),
            rope_cond.layout(),
        )
        .unwrap();

        let mut packed_bytes = Vec::with_capacity(cond_bytes.len() + uncond_bytes.len());
        packed_bytes.extend_from_slice(&cond_bytes);
        packed_bytes.extend_from_slice(&uncond_bytes);
        let mut joint = ctx
            .from_host_bf16(&packed_bytes, [s_cond + s_uncond, cfg.dim])
            .unwrap();
        block
            .forward_cfg_batched(
                &ctx,
                &mut joint,
                s_cond,
                s_uncond,
                &modulation,
                &rope_cond,
                &rope_uncond,
                Some(&rope_cfg_packed),
                same_seq_and_rope,
                None,
                0,
                0,
                4,
            )
            .unwrap();
        let got_all = ctx.to_host_f32(&joint).unwrap();
        let (got_cond, got_uncond) = got_all.split_at(s_cond * cfg.dim);

        let max_diff_c = ref_cond
            .iter()
            .zip(got_cond.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_diff_u = ref_uncond
            .iter()
            .zip(got_uncond.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_c < 1e-3 && max_diff_u < 1e-3,
            "forward_cfg_batched (same_seq={same_seq_and_rope}) diverged from single-stream forward: max_diff_c={max_diff_c}, max_diff_u={max_diff_u}"
        );
    }
}

#[test]
fn moss_prepared_qkv_rope_cfg_packed_and_lora_match_unfused_reference_and_manifest() {
    use strassen::v1::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};

    // 1. Canonical 463-tensor MOSS-Image manifest count and key bijection preserved with separate
    //    Banded-swizzle `proj_q`/`proj_k`/`proj_v` (`N = 3072`).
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

    // 2. Verify shared-prep `proj_q`/`proj_k`/`proj_v` + precomputed `MossStepState::rope_cfg_packed`
    //    (s_cond != s_uncond) with active runtime LoRAs on `layers.0.proj.{q,k,v}` matches reference!
    let cfg = tiny_config(vec![]);
    let d = cfg.dim;
    let (h, hd) = (cfg.num_heads, cfg.head_dim);
    let engine = Engine::cpu(SmArch::Sm120);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 307);
    let dit = MOSSImageTransformer::load(cfg.clone(), &loader).unwrap();
    let block = dit.blocks.get(0).unwrap();

    // Load unfused separate `proj.q` / `proj.k` / `proj.v` with identical synthetic seed & prefix!
    let ref_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 307);
    let p0 = ref_loader.pp("layers.0.proj");
    let ref_q = p0.linear("q", d, d).unwrap();
    let ref_k = p0.linear("k", d, d).unwrap();
    let ref_v = p0.linear("v", d, d).unwrap();

    let mk_delta = |target: &str, seed_off: usize| {
        LoraLayerDelta::new(
            target,
            d,
            d,
            2,
            4.0,
            (0..(2 * d))
                .map(|i| (((i + seed_off) % 11) as f32 - 5.0) * 0.03)
                .collect(),
            (0..(d * 2))
                .map(|i| (((i + seed_off * 3) % 9) as f32 - 4.0) * 0.04)
                .collect(),
            None,
            LoraFormat::StandardLora,
        )
        .unwrap()
    };
    let adapter = LoraAdapter::from_layers(
        "moss_qkv_edit_lora",
        LoraFormat::StandardLora,
        1.0,
        vec![
            mk_delta("layers.0.proj.q", 1),
            mk_delta("layers.0.proj.k", 2),
            mk_delta("layers.0.proj.v", 3),
        ],
    );
    let loras = Arc::new(LoraSet::empty().with_adapter(adapter));

    let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024)
        .unwrap()
        .with_loras(loras);
    ctx.begin_step();

    // Unequal CFG prompt lengths: img=4, cond_txt=5 (s_cond=9) vs uncond_txt=2 (s_uncond=6).
    let (img_tokens, cond_txt, uncond_txt) = (4usize, 5usize, 2usize);
    let (s_cond, s_uncond) = (img_tokens + cond_txt, img_tokens + uncond_txt);
    let pos_cond = moss_joint_positions(2, 2, cond_txt);
    let pos_uncond = moss_joint_positions(2, 2, uncond_txt);
    let rope_cond = build_moss_rope_table(&ctx, &cfg, &pos_cond).unwrap();
    let rope_uncond = build_moss_rope_table(&ctx, &cfg, &pos_uncond).unwrap();

    let state = MossStepState::allocate(
        &ctx,
        &cfg,
        img_tokens,
        cond_txt,
        rope_cond.clone(),
        Some(uncond_txt),
        Some(rope_uncond.clone()),
    )
    .unwrap();
    assert!(state.has_cfg());
    let rope_cfg_packed = state.rope_cfg_packed.as_ref().expect("rope_cfg_packed");
    assert_eq!(rope_cfg_packed.seq_len(), s_cond + s_uncond);

    let mod_bytes = deterministic_bf16_vec(401, 6 * d, 0.15);
    let modulation = ctx.from_host_bf16(&mod_bytes, [1, 6 * d]).unwrap();
    let cond_bytes = deterministic_bf16_vec(402, s_cond * d, 0.25);
    let uncond_bytes = deterministic_bf16_vec(403, s_uncond * d, 0.25);

    let mut packed_bytes = Vec::with_capacity(cond_bytes.len() + uncond_bytes.len());
    packed_bytes.extend_from_slice(&cond_bytes);
    packed_bytes.extend_from_slice(&uncond_bytes);
    let mut joint_fused = ctx
        .from_host_bf16(&packed_bytes, [s_cond + s_uncond, d])
        .unwrap();
    block
        .forward_cfg_batched(
            &ctx,
            &mut joint_fused,
            s_cond,
            s_uncond,
            &modulation,
            &rope_cond,
            &rope_uncond,
            Some(rope_cfg_packed),
            false,
            None,
            0,
            0,
            4,
        )
        .unwrap();

    // Unfused reference over separate cond and uncond branches using separate proj.{q,k,v} + LoRA!
    let m = modulation.chunk(6, 1).unwrap();
    let run_unfused_branch = |bytes: &[u8], seq: usize, rope: &strassen::nn::RopeTable| -> Vec<f32> {
        let mut hidden = ctx.from_host_bf16(bytes, [seq, d]).unwrap();
        let norm_a = block.norm1.forward_adaln(&ctx, &hidden, &m[0], &m[1]).unwrap();
        let mut q = ref_q.forward(&ctx, &norm_a).unwrap().view([1, seq, h, hd]).unwrap();
        let mut k = ref_k.forward(&ctx, &norm_a).unwrap().view([1, seq, h, hd]).unwrap();
        let v = ref_v.forward(&ctx, &norm_a).unwrap().view([1, seq, h, hd]).unwrap();
        rope.apply_qk_in_place(&ctx, &mut q, &mut k, Some(&block.q_norm), Some(&block.k_norm))
            .unwrap();
        let attn_out = block
            .attn
            .forward(&ctx, &q, &k, &v, AttnSpec::new().with_total_steps(4))
            .unwrap()
            .view([seq, d])
            .unwrap();
        let o = block.proj_o.forward(&ctx, &attn_out).unwrap();
        nn::gate_residual_in_place(&ctx, &mut hidden, &o, Some(&m[2])).unwrap();
        let norm_f = block.norm2.forward_adaln(&ctx, &hidden, &m[3], &m[4]).unwrap();
        let ug = block.ffn_up_gate.forward(&ctx, &norm_f).unwrap();
        let mlp = block
            .ffn_down
            .forward_with_prologue(&ctx, &ug, LinearPrologue::SiTU)
            .unwrap();
        nn::gate_residual_in_place(&ctx, &mut hidden, &mlp, Some(&m[5])).unwrap();
        ctx.to_host_f32(&hidden).unwrap()
    };

    let ref_cond = run_unfused_branch(&cond_bytes, s_cond, &rope_cond);
    let ref_uncond = run_unfused_branch(&uncond_bytes, s_uncond, &rope_uncond);
    let got_all = ctx.to_host_f32(&joint_fused).unwrap();
    let (got_cond, got_uncond) = got_all.split_at(s_cond * d);

    assert_eq!(
        ref_cond, got_cond,
        "fused MOSS cond branch with rope_cfg_packed + LoRA must match unfused reference bit-for-bit"
    );
    assert_eq!(
        ref_uncond, got_uncond,
        "fused MOSS uncond branch with rope_cfg_packed + LoRA must match unfused reference bit-for-bit"
    );
}
