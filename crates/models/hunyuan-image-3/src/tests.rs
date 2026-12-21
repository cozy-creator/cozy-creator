use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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
    CudaExecBackend, HardwareBudget, LiveBackendConfig, OomStepDownRunner, TensorDesc,
    WeightByteSource, WeightEncoding,
};
use strassen::models::{BlockGroupKind, DitArchitecture};
use strassen::noise::Noise;
use strassen::tokenizer::Tokenizer;
use strassen::yield_gate::{StepYieldGate, YieldWaitOutcome};
use strassen::{DType, QuantLane, SmArch};
use strassen_model::{LocalRunHarness, ModelError, ModelPlugin};
use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfsTensor};

use crate::config::{
    HUNYUAN_BASE_KEY_COUNT, HUNYUAN_DISTIL_KEY_COUNT, HunyuanImage3Config, HunyuanImage3Model,
    ResolutionGroup, SIGLIP2_UNUSED_HEAD_KEYS, UNUSED_VISION_HEAD_KEYS,
    looks_like_hunyuan_image_3_component,
};
use crate::moe_transformer::{
    AttnSegment, HUNYUAN_ROPE_NTK_ALPHA, HUNYUAN_ROPE_NTK_BETA, RopeImageSlice, RoutingStats,
    build_2d_rope_positions, build_2d_rope_table_f32, build_2d_rope_table_scaled_f32,
    build_attn_segments, record_hunyuan_expert_graph, record_hunyuan_layer_dense_graph,
    record_hunyuan_qkv_rope_norm_graph, record_hunyuan_segmented_attention_graph,
    route_moe_topk_f32,
};
use crate::pipeline::{
    ConditionalSliceVocabProcessor, FlowMatchDiscreteSampler, HUNYUAN_HIRES_TILE_LATENT,
    HUNYUAN_HIRES_TILE_OVERLAP_LATENT, HunyuanGenerateOptions, HunyuanImage3Pipeline,
    HunyuanPictureInput, HunyuanWeightSource, SeededRng, StageTransitionProcessor,
    accumulate_tiled_velocity_f64, apply_lora_deltas_bytes, compute_hires_canvas_size,
    extract_chw_tile, extract_recaption, populate_synthetic_hunyuan_weights, sample_next_token,
};
use crate::plugin::HunyuanImage3Plugin;
use crate::siglip2::{
    na_flex_patch_grid, preprocess_siglip2_image, record_siglip2_vision_graph,
    resize_chw_bilinear_antialias, resize_siglip2_pos_embed,
};

/// Build a valid minimal HuggingFace `tokenizer.json` containing every Hunyuan-Image-3 special
/// token needed for end-to-end tiny-model tests (fits cleanly in `vocab_size = 256`).
fn build_tiny_hunyuan_tokenizer(num_ratios: usize) -> Tokenizer {
    let mut vocab = serde_json::Map::new();
    let mut added = Vec::new();
    let mut id: u32 = 0;

    let mut push_special = |tok: &str,
                            vocab: &mut serde_json::Map<String, serde_json::Value>,
                            added: &mut Vec<serde_json::Value>| {
        vocab.insert(tok.to_owned(), serde_json::json!(id));
        added.push(serde_json::json!({
            "id": id,
            "content": tok,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
        id += 1;
    };

    for tok in [
        "<pad>",
        "<|startoftext|>",
        "<|endoftext|>",
        "<boi>",
        "<eoi>",
        "<img>",
        "<cfg>",
        "<timestep>",
        "<timestep_r>",
        "<guidance>",
        "<joint_img_sep>",
        "<answer>",
        "</answer>",
        "<think>",
        "</think>",
        "<recaption>",
        "</recaption>",
        "<img_size_256>",
        "<img_size_1024>",
    ] {
        push_special(tok, &mut vocab, &mut added);
    }
    for r in 0..num_ratios {
        let tok = format!("<img_ratio_{r}>");
        push_special(&tok, &mut vocab, &mut added);
    }
    for tok in [
        " ", "\n", "User:", "Assistant:", "A", "red", "fox", "in", "snow", "图1", "cat", "dog",
    ] {
        if !vocab.contains_key(tok) {
            vocab.insert(tok.to_owned(), serde_json::json!(id));
            id += 1;
        }
    }
    for byte in 32u8..=126u8 {
        let s = (byte as char).to_string();
        if !vocab.contains_key(&s) {
            vocab.insert(s, serde_json::json!(id));
            id += 1;
        }
    }
    assert!((id as usize) <= 256, "tiny tokenizer vocab size {id} exceeds 256");

    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<pad>"
        }
    });
    Tokenizer::from_json_value(&json).expect("parse tiny tokenizer")
}

fn default_test_budget() -> HardwareBudget {
    HardwareBudget {
        usable_vram_bytes: 512 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 1.0,
    }
}

#[test]
fn manifest_completeness_matches_5169_distil_and_5161_base_keys() {
    let family_json: serde_json::Value =
        serde_json::from_str(include_str!("../../../tensorfs-tools/families/hunyuan-image-3.json"))
            .expect("parse crates/tensorfs-tools/families/hunyuan-image-3.json");
    let raw_keys = family_json["components"]["model"]["keys"]
        .as_array()
        .expect("model.keys array");
    assert_eq!(raw_keys.len(), HUNYUAN_DISTIL_KEY_COUNT);

    let mut ckpt_shapes: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for entry in raw_keys {
        let key = entry[0].as_str().unwrap().to_owned();
        let shape: Vec<u64> = entry[1]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        ckpt_shapes.insert(key, shape);
    }

    // 1. Distil manifest: 5,158 loaded keys + 11 unused vision_model.head.* = 5,169 exact keys!
    let distil_model = HunyuanImage3Model::distil();
    assert_eq!(distil_model.family(), "hunyuan-image-3");
    let distil_manifest = distil_model.full_manifest();
    assert_eq!(
        distil_manifest.weights.len() + SIGLIP2_UNUSED_HEAD_KEYS,
        HUNYUAN_DISTIL_KEY_COUNT
    );

    let unused_set: BTreeSet<&str> = UNUSED_VISION_HEAD_KEYS.iter().copied().collect();
    assert_eq!(unused_set.len(), SIGLIP2_UNUSED_HEAD_KEYS);
    for &u in &unused_set {
        assert!(
            ckpt_shapes.contains_key(u),
            "unused key {u} must exist in hunyuan-image-3.json"
        );
    }

    let mut manifest_map: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for w in &distil_manifest.weights {
        assert!(
            manifest_map
                .insert(w.key.clone(), w.shape.to_u64_vec())
                .is_none(),
            "duplicate weight key in manifest: {}",
            w.key
        );
    }

    for (k, exp_shape) in &ckpt_shapes {
        if unused_set.contains(k.as_str()) {
            assert!(
                !manifest_map.contains_key(k),
                "unused head key {k} should not be loaded"
            );
            continue;
        }
        let got_shape = manifest_map
            .get(k)
            .unwrap_or_else(|| panic!("manifest missing checkpoint key {k}"));
        assert_eq!(
            got_shape, exp_shape,
            "shape mismatch for {k}: manifest={got_shape:?}, ckpt={exp_shape:?}"
        );
    }
    for k in manifest_map.keys() {
        assert!(
            ckpt_shapes.contains_key(k),
            "manifest declared unknown extra key {k}"
        );
    }

    // Verify 2,048 individual streamed expert regions + 7 pinned groups.
    let streamed_groups: Vec<_> = distil_manifest
        .groups
        .iter()
        .filter(|g| g.kind == BlockGroupKind::StreamedBlock)
        .collect();
    let pinned_groups: Vec<_> = distil_manifest
        .groups
        .iter()
        .filter(|g| g.kind == BlockGroupKind::PinnedShared)
        .collect();
    assert_eq!(streamed_groups.len(), 32 * 64);
    assert_eq!(pinned_groups.len(), 7);

    // Verify PEFT LoRA target names on `qkv_proj` and `o_proj` across all 32 layers.
    for l in 0..32 {
        let qkv_key = format!("model.layers.{l}.self_attn.qkv_proj.weight");
        let o_key = format!("model.layers.{l}.self_attn.o_proj.weight");
        let qkv_w = distil_manifest
            .weights
            .iter()
            .find(|w| w.key == qkv_key)
            .unwrap();
        let o_w = distil_manifest
            .weights
            .iter()
            .find(|w| w.key == o_key)
            .unwrap();
        assert!(qkv_w.quantizable && o_w.quantizable);
        assert!(
            qkv_w
                .lora_target
                .as_deref()
                .unwrap()
                .ends_with(&format!("layers.{l}.self_attn.qkv_proj"))
        );
        assert!(
            o_w.lora_target
                .as_deref()
                .unwrap()
                .ends_with(&format!("layers.{l}.self_attn.o_proj"))
        );
    }

    // 2. Base Instruct manifest: 5,150 loaded + 11 unused = 5,161 keys.
    let base_model = HunyuanImage3Model::instruct();
    let base_manifest = base_model.full_manifest();
    assert_eq!(
        base_manifest.weights.len() + SIGLIP2_UNUSED_HEAD_KEYS,
        HUNYUAN_BASE_KEY_COUNT
    );
    assert!(
        !base_manifest
            .weights
            .iter()
            .any(|w| w.key.starts_with("guidance_emb.") || w.key.starts_with("timestep_r_emb."))
    );

    // 3. Component detection & config inference from synthetic Component built from family JSON.
    let make_comp = |distil: bool| -> Component {
        let tensors: Vec<TfsTensor> = ckpt_shapes
            .iter()
            .filter(|(k, _)| {
                distil || (!k.starts_with("guidance_emb.") && !k.starts_with("timestep_r_emb."))
            })
            .map(|(k, shape)| TfsTensor {
                key: k.clone(),
                dtype: Dtype::BF16,
                shape: shape.clone(),
                body: Body::Data(Location {
                    chunk: 0,
                    offset: 0,
                    length: 0,
                }),
            })
            .collect();
        Component {
            name: "model".into(),
            class: ClassRef::new("hunyuan", "0.1.0", "HunyuanImage3ForCausalMM"),
            config: Config::new(),
            tensors,
            assets: BTreeMap::new(),
            config_file: None,
        }
    };

    let c_distil = make_comp(true);
    assert!(looks_like_hunyuan_image_3_component(&c_distil));
    let inferred_d = HunyuanImage3Config::from_component(&c_distil).unwrap();
    assert!(inferred_d.cfg_distilled && inferred_d.use_meanflow);
    assert_eq!(inferred_d.num_hidden_layers, 32);
    assert_eq!(inferred_d.num_experts, 64);
    assert_eq!(inferred_d.num_attention_heads, 32);
    assert_eq!(inferred_d.num_key_value_heads, 8);
    assert_eq!(inferred_d.attention_head_dim, 128);
    assert_eq!(inferred_d.rms_norm_eps, 1e-5);

    let c_base = make_comp(false);
    let inferred_b = HunyuanImage3Config::from_component(&c_base).unwrap();
    assert!(!inferred_b.cfg_distilled && !inferred_b.use_meanflow);
}

#[test]
fn resolution_group_has_37_canonical_ratios_from_1_4_to_4_1() {
    let rg = ResolutionGroup::hunyuan_1024();
    assert_eq!(rg.len(), 37);
    assert!((rg.tallest_w_over_h() - 0.25).abs() < 1e-9);
    assert!((rg.widest_w_over_h() - 4.0).abs() < 1e-9);
    assert_eq!(rg.get_target_size(1024, 1024), (1024, 1024));
    assert_eq!(rg.get_target_size(16, 9), (1280, 720));
    assert_eq!(rg.get_target_size(9, 16), (720, 1280));
    assert_eq!(rg.get_target_size(4, 3), (1024, 768));
    assert_eq!(rg.get_target_size(3, 4), (768, 1024));
    assert_eq!(rg.get_target_size(10, 1), (2048, 512));
    assert_eq!(rg.get_target_size(1, 10), (512, 2048));
}

#[test]
fn kv_group_interleaved_qkv_and_2d_rope_strictly_before_qk_rmsnorm() {
    let engine = Engine::cpu(SmArch::Sm89);
    let mut cfg = HunyuanImage3Config::tiny(true);
    cfg.num_hidden_layers = 1;
    cfg.hidden_size = 16;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.attention_head_dim = 4;
    cfg.moe_intermediate_size = 8;
    cfg.num_experts = 2;
    cfg.moe_topk = 1;

    let q_norm_w = [1.0f32, 4.0, 0.25, 2.5];
    let k_norm_w = [3.0f32, 0.5, 2.0, 0.125];
    let mut overrides = BTreeMap::new();
    overrides.insert(
        "model.layers.0.self_attn.query_layernorm.weight".to_owned(),
        encode_f32_slice(&q_norm_w, DType::Bf16).unwrap(),
    );
    overrides.insert(
        "model.layers.0.self_attn.key_layernorm.weight".to_owned(),
        encode_f32_slice(&k_norm_w, DType::Bf16).unwrap(),
    );

    let (resolver, weight_map) =
        populate_synthetic_hunyuan_weights(&cfg, DType::Bf16, 99, Some(&overrides)).unwrap();
    let loras = Arc::new(std::sync::RwLock::new(strassen::adapter::LoraSet::empty_arc()));
    let src: Arc<dyn WeightByteSource> =
        HunyuanWeightSource::from_memory(weight_map.clone(), DType::Bf16, loras);
    let mut backend = CudaExecBackend::new(Arc::clone(&engine));
    backend.bind_weight_source(src);

    let seq_len = 6usize; // 2 text + 2x2 image
    let x_vals: Vec<f32> = (0..seq_len * 16).map(|i| ((i as f32) * 0.17).sin()).collect();
    let x_bytes = encode_f32_slice(&x_vals, DType::Bf16).unwrap();

    let image_slices = vec![RopeImageSlice {
        range: 2..6,
        grid_hw: (2, 2),
    }];
    let pos = build_2d_rope_positions(seq_len, &image_slices);
    assert_eq!(pos, vec![(0, 0), (1, 1), (3, 3), (3, 4), (4, 3), (4, 4)]);

    let rope = build_2d_rope_table_f32(seq_len, 4, 10_000.0, &image_slices).unwrap();
    let graph = record_hunyuan_qkv_rope_norm_graph(
        "model.layers.0",
        1,
        seq_len,
        &cfg,
        DType::Bf16,
        &resolver,
    )
    .unwrap();
    let ladder = compile_plan_for(&graph, &backend, &default_test_budget()).unwrap();
    let mut inputs = BTreeMap::new();
    inputs.insert(graph.inputs[0], x_bytes.clone());
    inputs.insert(graph.inputs[1], rope.cos_bytes().unwrap());
    inputs.insert(graph.inputs[2], rope.sin_bytes().unwrap());
    let (out, _) = OomStepDownRunner::run(&graph, &ladder, &mut backend, &inputs).unwrap();
    let qg = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::Bf16).unwrap();

    // Compute raw QKV projection on host to verify exact manual split-half RoPE -> RMSNorm AND
    // confirm RoPE-before-RMSNorm differs substantially from wrong RMSNorm-before-RoPE!
    let qkv_w =
        decode_f32_slice(&weight_map["model.layers.0.self_attn.qkv_proj.weight"], DType::Bf16)
            .unwrap();
    let x_bf16 = decode_f32_slice(&x_bytes, DType::Bf16).unwrap();
    let qkv_dim = cfg.qkv_out_dim();
    let mut q_raw = vec![0.0_f32; seq_len * 4 * 4];
    for s in 0..seq_len {
        let mut qkv_row = vec![0.0_f32; qkv_dim];
        for o in 0..qkv_dim {
            let mut acc = 0.0_f32;
            for i in 0..16 {
                acc += x_bf16[s * 16 + i] * qkv_w[o * 16 + i];
            }
            qkv_row[o] = acc;
        }
        // KV-group interleaved `[H_kv=2, G+2=4, D=4]`: Q heads sit at group indices 0..2 per kv_head.
        for kvh in 0..2 {
            for g in 0..2 {
                let h = kvh * 2 + g;
                let src_base = (kvh * 4 + g) * 4;
                let dst_base = (s * 4 + h) * 4;
                q_raw[dst_base..dst_base + 4].copy_from_slice(&qkv_row[src_base..src_base + 4]);
            }
        }
    }

    let mut max_ref_diff = 0.0_f32;
    let mut max_wrong_diff = 0.0_f32;
    for s in 0..seq_len {
        let c0 = rope.cos[s * 2];
        let c1 = rope.cos[s * 2 + 1];
        let s0 = rope.sin[s * 2];
        let s1 = rope.sin[s * 2 + 1];
        for h in 0..4 {
            let base = (s * 4 + h) * 4;
            // Correct: split-half RoPE BEFORE RMSNorm.
            let r0 = q_raw[base] * c0 - q_raw[base + 2] * s0;
            let r1 = q_raw[base + 1] * c1 - q_raw[base + 3] * s1;
            let r2 = q_raw[base + 2] * c0 + q_raw[base] * s0;
            let r3 = q_raw[base + 3] * c1 + q_raw[base + 1] * s1;
            let inv_rms = 1.0 / ((r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3) * 0.25 + 1e-5).sqrt();
            let expected = [
                r0 * inv_rms * q_norm_w[0],
                r1 * inv_rms * q_norm_w[1],
                r2 * inv_rms * q_norm_w[2],
                r3 * inv_rms * q_norm_w[3],
            ];
            // Wrong: RMSNorm BEFORE RoPE.
            let raw_rms = 1.0
                / ((q_raw[base].powi(2)
                    + q_raw[base + 1].powi(2)
                    + q_raw[base + 2].powi(2)
                    + q_raw[base + 3].powi(2))
                    * 0.25
                    + 1e-5)
                    .sqrt();
            let n0 = q_raw[base] * raw_rms * q_norm_w[0];
            let n1 = q_raw[base + 1] * raw_rms * q_norm_w[1];
            let n2 = q_raw[base + 2] * raw_rms * q_norm_w[2];
            let n3 = q_raw[base + 3] * raw_rms * q_norm_w[3];
            let wrong = [
                n0 * c0 - n2 * s0,
                n1 * c1 - n3 * s1,
                n2 * c0 + n0 * s0,
                n3 * c1 + n1 * s1,
            ];
            for d in 0..4 {
                max_ref_diff = max_ref_diff.max((qg[base + d] - expected[d]).abs());
                max_wrong_diff = max_wrong_diff.max((qg[base + d] - wrong[d]).abs());
            }
        }
    }
    assert!(
        max_wrong_diff > 0.05,
        "RoPE-before-RMSNorm must differ from RMSNorm-before-RoPE, got diff={max_wrong_diff}"
    );
    assert!(
        max_ref_diff < 0.05,
        "KV-group split + 2D RoPE + RMSNorm mismatch vs reference: {max_ref_diff}"
    );
}

#[test]
fn hybrid_segment_attention_matches_explicit_4d_mask_reference() {
    let engine = Engine::cpu(SmArch::Sm89);
    let seq = 10usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let d = 8usize;

    let segs = build_attn_segments(seq, &[3..6, 7..10]);
    assert_eq!(
        segs,
        vec![
            AttnSegment { start: 0, end: 3, bidirectional: false },
            AttnSegment { start: 3, end: 6, bidirectional: true },
            AttnSegment { start: 6, end: 7, bidirectional: false },
            AttnSegment { start: 7, end: 10, bidirectional: true },
        ]
    );

    let mut rng = Noise::torch_cpu(123);
    let q_vals = rng.randn_f32(seq * heads * d);
    let k_vals = rng.randn_f32(seq * kv_heads * d);
    let v_vals = rng.randn_f32(seq * kv_heads * d);

    let resolver = MemoryWeightResolver::new();
    let graph = record_hunyuan_segmented_attention_graph(
        1, seq, seq, 0, heads, kv_heads, d, &segs, DType::F32, &resolver,
    )
    .unwrap();
    let loras = Arc::new(std::sync::RwLock::new(strassen::adapter::LoraSet::empty_arc()));
    let src: Arc<dyn WeightByteSource> =
        HunyuanWeightSource::from_memory(BTreeMap::new(), DType::F32, loras);
    let mut backend = CudaExecBackend::new(engine);
    backend.bind_weight_source(src);
    let ladder = compile_plan_for(&graph, &backend, &default_test_budget()).unwrap();
    let mut inputs = BTreeMap::new();
    inputs.insert(graph.inputs[0], encode_f32_slice(&q_vals, DType::F32).unwrap());
    inputs.insert(graph.inputs[1], encode_f32_slice(&k_vals, DType::F32).unwrap());
    inputs.insert(graph.inputs[2], encode_f32_slice(&v_vals, DType::F32).unwrap());
    let (out, _) = OomStepDownRunner::run(&graph, &ladder, &mut backend, &inputs).unwrap();
    let got = decode_f32_slice(&out.outputs[&graph.outputs[0]], DType::F32).unwrap();

    // Brute-force explicit 4D mask reference.
    let mut mask = vec![vec![false; seq]; seq];
    for (i, row) in mask.iter_mut().enumerate().take(seq) {
        row[..=i].fill(true);
    }
    for sl in [3..6, 7..10] {
        for i in sl.clone() {
            for j in sl.clone() {
                mask[i][j] = true;
            }
        }
    }

    let scale = 1.0 / (d as f32).sqrt();
    let mut max_diff = 0.0f32;
    for qi in 0..seq {
        for h in 0..heads {
            let kvh = h / (heads / kv_heads);
            let mut logits = vec![f32::NEG_INFINITY; seq];
            let mut max_l = f32::NEG_INFINITY;
            for ki in 0..seq {
                if !mask[qi][ki] {
                    continue;
                }
                let mut dot = 0.0f32;
                for c in 0..d {
                    dot += q_vals[(qi * heads + h) * d + c] * k_vals[(ki * kv_heads + kvh) * d + c];
                }
                logits[ki] = dot * scale;
                max_l = max_l.max(logits[ki]);
            }
            let mut probs = vec![0.0f32; seq];
            let mut sum_p = 0.0f32;
            for ki in 0..seq {
                if mask[qi][ki] {
                    probs[ki] = (logits[ki] - max_l).exp();
                    sum_p += probs[ki];
                }
            }
            for c in 0..d {
                let mut acc = 0.0f32;
                for ki in 0..seq {
                    if mask[qi][ki] {
                        acc += (probs[ki] / sum_p) * v_vals[(ki * kv_heads + kvh) * d + c];
                    }
                }
                let g = got[(qi * heads + h) * d + c];
                max_diff = max_diff.max((g - acc).abs());
            }
        }
    }
    assert!(
        max_diff < 1e-5,
        "hybrid segment attention vs 4D mask max_diff={max_diff}"
    );
}

#[test]
fn siglip2_antialiased_pos_embed_and_vision_tower_forward() {
    let src: Vec<f32> = (0..3 * 4 * 4).map(|i| i as f32).collect();
    let id = resize_chw_bilinear_antialias(&src, 3, 4, 4, 4, 4);
    assert_eq!(id, src);

    let const_in = vec![2.75f32; 2 * 16 * 16];
    let down = resize_chw_bilinear_antialias(&const_in, 2, 16, 16, 6, 10);
    assert!(down.iter().all(|&v| (v - 2.75).abs() < 1e-5));
    let up = resize_chw_bilinear_antialias(&const_in, 2, 16, 16, 20, 12);
    assert!(up.iter().all(|&v| (v - 2.75).abs() < 1e-5));

    let pos_in: Vec<f32> = (0..16 * 8).map(|i| (i as f32) * 0.1).collect();
    let pos_out = resize_siglip2_pos_embed(&pos_in, 4, 4, 8, 2, 3, 10).unwrap();
    assert_eq!(pos_out.len(), 10 * 8);
    for pad_idx in 6..10 {
        assert_eq!(&pos_out[pad_idx * 8..(pad_idx + 1) * 8], &pos_out[0..8]);
    }

    let (hp, wp) = na_flex_patch_grid(480, 640, 16, 256);
    assert!(hp * wp <= 256 && hp >= 1 && wp >= 1 && wp >= hp);

    // Regression: `[P, P, C]` patch flattening order.
    {
        let p_cfg = crate::config::Siglip2Config {
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_channels: 3,
            patch_size: 2,
            num_patches: 4,
            max_num_patches: 4,
            layer_norm_eps: 1e-6,
        };
        let mut rgb_4x4 = vec![0u8; 4 * 4 * 3];
        for y in 0..4 {
            for x in 0..4 {
                let idx = (y * 4 + x) * 3;
                rgb_4x4[idx] = (10 + y * 40 + x * 8) as u8;
                rgb_4x4[idx + 1] = (100 + y * 20 + x * 4) as u8;
                rgb_4x4[idx + 2] = (200 + y * 10 + x * 2) as u8;
            }
        }
        let prep = preprocess_siglip2_image(&rgb_4x4, 4, 4, &p_cfg).unwrap();
        assert_eq!((prep.token_height, prep.token_width), (2, 2));
        let patch_dim = 2 * 2 * 3;
        let patch_01 = &prep.pixel_values[patch_dim..2 * patch_dim];
        for dy in 0..2 {
            for dx in 0..2 {
                let src_idx = (dy * 4 + (2 + dx)) * 3;
                for c in 0..3 {
                    let expected = (f32::from(rgb_4x4[src_idx + c]) / 255.0 - 0.5) / 0.5;
                    let got = patch_01[(dy * 2 + dx) * 3 + c];
                    assert!((got - expected).abs() < 1e-6);
                }
            }
        }
    }

    // Full SigLIP2 + LightProjector forward on tiny config.
    let cfg = HunyuanImage3Config::tiny(true);
    let engine = Engine::cpu(SmArch::Sm89);
    let mut pipeline = HunyuanImage3Pipeline::synthetic(engine, cfg.clone(), DType::Bf16, 11).unwrap();
    let rgb = vec![128u8; 64 * 48 * 3];
    let (emb_bytes, prep) = pipeline.encode_siglip2_rgb(&rgb, 64, 48).unwrap();
    let emb = decode_f32_slice(&emb_bytes, DType::Bf16).unwrap();
    assert_eq!(emb.len(), cfg.vit.max_num_patches * cfg.vit_aligner.n_embed);
    assert!(prep.valid_len() <= cfg.vit.max_num_patches);
    assert!(emb.iter().all(|v| v.is_finite()));
}

#[test]
fn autoencoder_kl_conv3d_encoder_and_decoder_shapes_and_finite_outputs() {
    let cfg = HunyuanImage3Config::tiny(true);
    let engine = Engine::cpu(SmArch::Sm89);
    let mut pipeline = HunyuanImage3Pipeline::synthetic(engine, cfg.clone(), DType::Bf16, 17).unwrap();

    let img_vals = vec![0.1f32; 3 * 32 * 32];
    let latents = pipeline.encode_vae_f32(&img_vals, 1, 32, 32, None).unwrap();
    assert_eq!(latents.len(), cfg.vae.latent_channels * 2 * 2);
    assert!(latents.iter().all(|v| v.is_finite()));

    let recon = pipeline.decode_vae_f32(&latents, 1, 2, 2).unwrap();
    assert_eq!(recon.len(), 3 * 32 * 32);
    assert!(recon.iter().all(|v| v.is_finite()));
}

#[test]
fn think_logits_processors_recaption_and_sampler() {
    assert_eq!(
        extract_recaption(
            Some("<think>plan</think><recaption>  A crisp photo  </recaption>"),
            "orig"
        ),
        "A crisp photo"
    );
    assert_eq!(extract_recaption(Some("<think>no close"), "orig"), "orig");
    assert_eq!(extract_recaption(None, "orig"), "orig");

    let mut stage = StageTransitionProcessor::new(vec![(10, vec![20, 21, 22])]);
    let mut scores = vec![0.5f32; 30];
    stage.apply(10, &mut scores);
    assert_eq!(scores[20], 0.0);
    assert!(scores[0].is_infinite() && scores[0].is_sign_negative());

    scores.fill(0.5);
    stage.apply(20, &mut scores);
    assert_eq!(scores[21], 0.0);
    scores.fill(0.5);
    stage.apply(21, &mut scores);
    assert_eq!(scores[22], 0.0);
    scores.fill(0.5);
    stage.apply(22, &mut scores);
    assert_eq!(scores[0], 0.5);

    let slicer = ConditionalSliceVocabProcessor::new(vec![5], vec![12, 13, 14], true);
    let mut s = vec![10.0f32; 20];
    s[12] = 1.0;
    s[13] = 4.5;
    s[14] = 2.0;
    slicer.apply(5, &mut s);
    assert_eq!(s[13], 0.0);
    assert!(s[0].is_infinite() && s[12].is_infinite() && s[14].is_infinite());

    let mut sc1 = vec![0.1, 0.2, 1.5, 0.9, -0.5];
    let mut sc2 = sc1.clone();
    let t1 = sample_next_token(&mut sc1, 0.6, 3, 0.95, &mut SeededRng::new(42));
    let t2 = sample_next_token(&mut sc2, 0.6, 3, 0.95, &mut SeededRng::new(42));
    assert_eq!(t1, t2);

    let sampler = FlowMatchDiscreteSampler::new(8, 3.0);
    assert_eq!(sampler.steps(), 8);
    assert!((sampler.sigmas[0] - 1.0).abs() < 1e-6);
    assert!(sampler.sigmas[8].abs() < 1e-6);
    assert!((sampler.timestep(0) - 1000.0).abs() < 1e-4);
    assert!(sampler.timestep_r(7).abs() < 1e-6);
    assert!(sampler.dt(0) < 0.0);
}

#[test]
fn tiny_end_to_end_distil_and_base_pipelines_with_think_pick_size_and_refs() {
    for distilled in [true, false] {
        let cfg = HunyuanImage3Config::tiny(distilled);
        let engine = Engine::cpu(SmArch::Sm89);
        let rg = cfg.resolution_group();
        let tokenizer = build_tiny_hunyuan_tokenizer(rg.len());

        let mut pipeline = HunyuanImage3Pipeline::synthetic(
            engine,
            cfg,
            DType::Bf16,
            if distilled { 5 } else { 9 },
        )
        .unwrap()
        .with_tokenizer(tokenizer)
        .unwrap();

        let pic = HunyuanPictureInput {
            name: "Cat".into(),
            width: 32,
            height: 32,
            rgb: vec![120u8; 32 * 32 * 3],
        };

        let mut token_callbacks = 0usize;
        let mut step_ms_samples = Vec::new();
        let opts = HunyuanGenerateOptions {
            prompt: "A red fox with <Cat> in snow".into(),
            pictures: vec![pic],
            target_size: None,
            target_megapixels: None,
            steps: 2,
            guidance: 2.5,
            seed: 7,
            prompt_upsampling: true,
            max_new_tokens: 4,
        };
        let t_total = std::time::Instant::now();
        let out = pipeline
            .generate_image(
                &opts,
                |_| token_callbacks += 1,
                |_, _, step_ms| step_ms_samples.push(step_ms),
            )
            .expect("end-to-end generate_image must succeed");
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        assert!(token_callbacks >= 1);
        assert_eq!(step_ms_samples.len(), 2);
        assert!(step_ms_samples.iter().all(|&ms| ms.is_finite() && ms >= 0.0));
        let sum_step_ms: f64 = step_ms_samples.iter().sum();
        assert!(sum_step_ms <= total_ms + 5.0);
        assert!(out.cot.is_some());
        assert_eq!(out.rgb.len(), out.width * out.height * 3);
        assert!(out.width > 0 && out.height > 0);
        assert!(out.think_routing.total_expert_invocations > 0);
        assert!(out.denoise_routing.total_expert_invocations > 0);
        assert!(pipeline.expert_runs() > 0);
    }
}

#[test]
fn rope_table_split_half_smoke() {
    let t = build_2d_rope_table_f32(4, 8, 10_000.0, &[]).unwrap();
    assert_eq!(t.seq_len, 4);
    assert_eq!(t.head_dim, 8);
    assert_eq!(t.cos.len(), 16);
    assert_eq!(t.sin.len(), 16);
}

#[test]
fn build_2d_rope_table_scaled_bit_exact_at_1x_and_anchored_ntk_at_2x() {
    use strassen_components::hires::ntk_by_parts_effective_pos;

    let head_dim = 128usize;
    let half = head_dim / 2;
    let base = 10_000.0_f64;

    let slices_1x = vec![
        RopeImageSlice { range: 4..8, grid_hw: (2, 2) },
        RopeImageSlice { range: 10..26, grid_hw: (4, 4) },
    ];
    let seq_1x = 30usize;
    let ref_1x = build_2d_rope_table_f32(seq_1x, head_dim, base, &slices_1x).unwrap();
    let none_1x = build_2d_rope_table_scaled_f32(seq_1x, head_dim, base, &slices_1x, None).unwrap();
    let same_1x =
        build_2d_rope_table_scaled_f32(seq_1x, head_dim, base, &slices_1x, Some((4, 4))).unwrap();
    assert_eq!(none_1x, ref_1x);
    assert_eq!(same_1x, ref_1x);

    let l = 12usize;
    let base_hw = (64usize, 64usize);
    let gen_hw = (128usize, 128usize);
    let ref_slice = RopeImageSlice { range: 3..7, grid_hw: (2, 2) };
    let gen_slice = RopeImageSlice { range: l..(l + gen_hw.0 * gen_hw.1), grid_hw: gen_hw };
    let seq_2x = l + 260;
    let slices_2x = vec![ref_slice.clone(), gen_slice];
    let unscaled_prefix =
        build_2d_rope_table_f32(l, head_dim, base, std::slice::from_ref(&ref_slice)).unwrap();
    let scaled_2x =
        build_2d_rope_table_scaled_f32(seq_2x, head_dim, base, &slices_2x, Some(base_hw)).unwrap();

    assert_eq!(&scaled_2x.cos[..l * half], &unscaled_prefix.cos[..]);
    assert_eq!(&scaled_2x.sin[..l * half], &unscaled_prefix.sin[..]);

    let base_wh = (base_hw.0 * base_hw.1) as f64;
    let beta_y = (l as f64) + (base_wh - base_hw.0 as f64) * 0.5;
    let beta_x = (l as f64) + (base_wh - base_hw.1 as f64) * 0.5;
    let theta: Vec<f64> = (0..half)
        .map(|k| 1.0 / base.powf((2 * k) as f64 / (head_dim as f64)))
        .collect();

    for i in 0..(head_dim / 4) {
        let ay0 = beta_y * theta[2 * i];
        let ax0 = beta_x * theta[2 * i + 1];
        let idx = l * half + 2 * i;
        assert!((scaled_2x.cos[idx] - ay0.cos() as f32).abs() < 1e-6);
        assert!((scaled_2x.cos[idx + 1] - ax0.cos() as f32).abs() < 1e-6);
    }

    let tok_r1_c2 = l + gen_hw.1 + 2;
    let eff_r_hi = ntk_by_parts_effective_pos(
        1.0, theta[0], 2.0, 64.0, HUNYUAN_ROPE_NTK_ALPHA, HUNYUAN_ROPE_NTK_BETA,
    );
    let eff_r_lo = ntk_by_parts_effective_pos(
        1.0, theta[62], 2.0, 64.0, HUNYUAN_ROPE_NTK_ALPHA, HUNYUAN_ROPE_NTK_BETA,
    );
    assert!((eff_r_hi - 1.0).abs() < 1e-12);
    assert!((eff_r_lo - 0.5).abs() < 1e-12);

    let hi_idx = tok_r1_c2 * half;
    let lo_idx = tok_r1_c2 * half + 62;
    assert!((scaled_2x.cos[hi_idx] - ((beta_y + 1.0) * theta[0]).cos() as f32).abs() < 1e-6);
    assert!((scaled_2x.sin[hi_idx] - ((beta_y + 1.0) * theta[0]).sin() as f32).abs() < 1e-6);
    assert!((scaled_2x.cos[lo_idx] - ((beta_y + 0.5) * theta[62]).cos() as f32).abs() < 1e-6);
    assert!((scaled_2x.sin[lo_idx] - ((beta_y + 0.5) * theta[62]).sin() as f32).abs() < 1e-6);
}

#[test]
fn compute_hires_canvas_size_16px_aligned_across_aspects_at_2mp_and_4mp() {
    let cases = [
        (1024usize, 1024usize, 2.0_f64, 1456usize, 1456usize),
        (1024, 1024, 4.0, 2048, 2048),
        (1280, 720, 2.0, 1936, 1088),
        (1280, 720, 4.0, 2736, 1536),
        (720, 1280, 2.0, 1088, 1936),
        (720, 1280, 4.0, 1536, 2736),
    ];
    for (bw, bh, mp, ew, eh) in cases {
        let (w, h) = compute_hires_canvas_size(bw, bh, mp, 16);
        assert_eq!((w, h), (ew, eh));
        assert!(w.is_multiple_of(16) && h.is_multiple_of(16));
        let base_ar = (bw as f64) / (bh as f64);
        let got_ar = (w as f64) / (h as f64);
        assert!(((got_ar - base_ar) / base_ar).abs() < 0.02);
    }
    assert_eq!(compute_hires_canvas_size(1024, 1024, 99.0, 16), (4096, 4096));
    assert_eq!(compute_hires_canvas_size(1024, 1024, 0.01, 16), (512, 512));
}

#[test]
fn tiled_multidiffusion_grid_and_raised_cosine_constant_field_recovery() {
    use strassen_components::hires::{compute_tile_ranges, raised_cosine_tile_weight_1d};

    let (h, w) = (128usize, 128usize);
    let y_ranges = compute_tile_ranges(h, HUNYUAN_HIRES_TILE_LATENT, HUNYUAN_HIRES_TILE_OVERLAP_LATENT);
    let x_ranges = compute_tile_ranges(w, HUNYUAN_HIRES_TILE_LATENT, HUNYUAN_HIRES_TILE_OVERLAP_LATENT);
    assert_eq!(y_ranges, vec![(0, 72), (56, 128)]);
    assert_eq!(x_ranges, vec![(0, 72), (56, 128)]);

    let channels = 4usize;
    let hw = h * w;
    let mut full_src = vec![0.0_f32; channels * hw];
    for c in 0..channels {
        full_src[c * hw..(c + 1) * hw].fill(1.25_f32 * (c as f32 + 1.0));
    }

    let mut v_acc = vec![0.0_f64; channels * hw];
    let mut w_acc = vec![0.0_f64; hw];
    for (yi, &(y0, y1)) in y_ranges.iter().enumerate() {
        let th = y1 - y0;
        let top_ov = if yi > 0 { y_ranges[yi - 1].1.saturating_sub(y0) } else { 0 };
        let bot_ov = if yi + 1 < y_ranges.len() { y1.saturating_sub(y_ranges[yi + 1].0) } else { 0 };
        let wy = raised_cosine_tile_weight_1d(th, top_ov, bot_ov);
        for (xi, &(x0, x1)) in x_ranges.iter().enumerate() {
            let tw = x1 - x0;
            let left_ov = if xi > 0 { x_ranges[xi - 1].1.saturating_sub(x0) } else { 0 };
            let right_ov = if xi + 1 < x_ranges.len() { x1.saturating_sub(x_ranges[xi + 1].0) } else { 0 };
            let wx = raised_cosine_tile_weight_1d(tw, left_ov, right_ov);

            let tile = extract_chw_tile(&full_src, channels, h, w, y0, y1, x0, x1);
            accumulate_tiled_velocity_f64(
                &mut v_acc, &mut w_acc, &tile, channels, h, w, y0, x0, th, tw, &wy, &wx,
            );
        }
    }

    for &ws in &w_acc {
        assert!((ws - 1.0).abs() < 1e-6);
    }
    for c in 0..channels {
        let expected = 1.25_f64 * (c as f64 + 1.0);
        for p in 0..hw {
            assert!((v_acc[c * hw + p] / w_acc[p] - expected).abs() < 1e-6);
        }
    }
}

#[test]
fn autoencoder_kl_conv3d_tiled_encode_and_decode_fast_path_and_multi_tile() {
    let cfg = HunyuanImage3Config::tiny(true);
    let engine = Engine::cpu(SmArch::Sm89);
    let mut pipeline = HunyuanImage3Pipeline::synthetic(engine, cfg.clone(), DType::Bf16, 23).unwrap();

    // Fast path (2×2 latents <= 64): bit-exact match with untiled encode / decode.
    let img_vals = vec![0.25f32; 3 * 32 * 32];
    let lat_untiled = pipeline.encode_vae_f32(&img_vals, 1, 32, 32, None).unwrap();
    let lat_fast = pipeline.encode_vae_tiled_f32(&img_vals, 1, 32, 32, None).unwrap();
    assert_eq!(lat_untiled, lat_fast);

    let dec_untiled = pipeline.decode_vae_f32(&lat_untiled, 1, 2, 2).unwrap();
    let dec_fast = pipeline.decode_vae_tiled_f32(&lat_untiled, 1, 2, 2).unwrap();
    assert_eq!(dec_untiled, dec_fast);

    // Multi-tile path (64×64 px -> 4×4 latents with tile_lat=2, overlap_lat=1).
    let img_hi_vals: Vec<f32> = (0..(3 * 64 * 64))
        .map(|i| ((i as f32) * 0.03).sin() * 0.5)
        .collect();
    let lat_tiled = pipeline
        .encode_vae_tiled_f32_with(&img_hi_vals, 1, 64, 64, None, 2, 1)
        .unwrap();
    assert_eq!(lat_tiled.len(), cfg.vae.latent_channels * 4 * 4);
    assert!(lat_tiled.iter().all(|v| v.is_finite()));

    let dec_tiled = pipeline
        .decode_vae_tiled_f32_with(&lat_tiled, 1, 4, 4, 2, 1)
        .unwrap();
    assert_eq!(dec_tiled.len(), 3 * 64 * 64);
    assert!(dec_tiled.iter().all(|v| v.is_finite()));
}

#[test]
fn paint_step_yield_gate_preserves_bit_identical_output_and_cancels_cleanly() {
    let cfg = HunyuanImage3Config::tiny(true);
    let engine = Engine::cpu(SmArch::Sm89);
    let rg = cfg.resolution_group();
    let tokenizer = build_tiny_hunyuan_tokenizer(rg.len());

    let mut pipeline = HunyuanImage3Pipeline::synthetic(engine, cfg, DType::Bf16, 13)
        .unwrap()
        .with_tokenizer(tokenizer)
        .unwrap();

    // 1. Baseline unpreempted paint run (3 steps).
    let (base_rgb, base_w, base_h, _) = pipeline
        .paint("A red fox in snow", &[], None, (32, 32), 3, 2.5, 7, |_, _, _| {})
        .unwrap();

    // 2. Preempted run between step 0 and step 1 produces bit-identical RGB output.
    let gate = StepYieldGate::new_arc();
    pipeline.set_yield_gate(Some(Arc::clone(&gate)));
    let steps_seen = Arc::new(AtomicUsize::new(0));
    let mut waiter: Option<std::thread::JoinHandle<YieldWaitOutcome>> = None;
    let (yield_rgb, yield_w, yield_h, _) = pipeline
        .paint("A red fox in snow", &[], None, (32, 32), 3, 2.5, 7, |step_idx, _, _| {
            steps_seen.fetch_add(1, Ordering::Relaxed);
            if step_idx == 0 {
                let handle = gate.request_yield();
                waiter = Some(std::thread::spawn(move || {
                    let outcome = handle.wait_until_yielded();
                    handle.release_yield();
                    outcome
                }));
            }
        })
        .unwrap();
    let outcome = waiter.take().expect("step 0 waiter").join().unwrap();
    assert_eq!(
        outcome,
        YieldWaitOutcome::Yielded {
            step_idx: 0,
            freed_vram_bytes: 0,
        }
    );
    assert_eq!(steps_seen.load(Ordering::Relaxed), 3);
    assert_eq!(gate.stats().yield_count, 1);
    assert_eq!((yield_w, yield_h), (base_w, base_h));
    assert_eq!(yield_rgb, base_rgb);

    // 3. Cancellation while yielded returns `Error::Cancelled` without running steps 1..3.
    let cancel_gate = StepYieldGate::new_arc();
    pipeline.set_yield_gate(Some(Arc::clone(&cancel_gate)));
    let cancel_flag = Arc::new(AtomicBool::new(false));
    pipeline.set_cancel_token(Arc::clone(&cancel_flag));
    let cancel_steps = Arc::new(AtomicUsize::new(0));
    let mut cancel_waiter: Option<std::thread::JoinHandle<YieldWaitOutcome>> = None;
    let res = pipeline.paint(
        "A red fox in snow",
        &[],
        None,
        (32, 32),
        3,
        2.5,
        7,
        |step_idx, _, _| {
            cancel_steps.fetch_add(1, Ordering::Relaxed);
            if step_idx == 0 {
                let handle = cancel_gate.request_yield();
                let gate_c = Arc::clone(&cancel_gate);
                let flag_c = Arc::clone(&cancel_flag);
                cancel_waiter = Some(std::thread::spawn(move || {
                    let outcome = handle.wait_until_yielded();
                    flag_c.store(true, Ordering::Release);
                    gate_c.cancel();
                    handle.release_yield();
                    outcome
                }));
            }
        },
    );
    assert!(matches!(res, Err(strassen::Error::Cancelled)));
    let cancel_outcome = cancel_waiter.take().expect("cancel waiter").join().unwrap();
    assert_eq!(
        cancel_outcome,
        YieldWaitOutcome::Yielded {
            step_idx: 0,
            freed_vram_bytes: 0,
        }
    );
    assert_eq!(cancel_steps.load(Ordering::Relaxed), 1);
}

// ============================================================================
// Focused `strassen::author` Tests: Shape Checks, MoE Streaming, OOM Step-Down,
// Warm Cache, DoRA Fidelity, and Loud Refusal of Unsupported Request Settings
// ============================================================================

#[test]
fn author_record_rejects_weight_shape_mismatch_eagerly() {
    let cfg = HunyuanImage3Config::tiny(true);
    let mut bad_resolver = MemoryWeightResolver::new();
    // Register `gate_and_up_proj` with wrong output rows (`16` instead of `2 * 32 = 64`).
    bad_resolver
        .insert_shaped(
            "model",
            "model.layers.0.mlp.experts.0.gate_and_up_proj.weight",
            vec![16, cfg.hidden_size],
            WeightEncoding::Bf16,
        )
        .unwrap();
    let err = record_hunyuan_expert_graph(0, 0, 2, &cfg, DType::Bf16, &bad_resolver).unwrap_err();
    assert!(matches!(err, AuthorError::WeightShapeMismatch { .. }));

    // Strict equal-shape binary add check (`#5324`) via `Net::record`.
    let desc_a = TensorDesc::contiguous(vec![1, 4, 8], DType::F32);
    let desc_b = TensorDesc::contiguous(vec![1, 3, 8], DType::F32);
    let add_err = Net::record(
        &[("a", desc_a), ("b", desc_b)],
        &MemoryWeightResolver::new(),
        |net, ins| net.add(ins[0], ins[1]),
    )
    .unwrap_err();
    assert!(matches!(add_err, AuthorError::InvalidShape { .. }));
}

#[test]
fn single_expert_moe_streaming_and_oom_stepdown_preserve_parity_and_routing_stats() {
    // 1. Exact FP32 router top-k renormalization + ascending tie break.
    let logits = [
        1.0_f32, 1.0, 0.0, -2.0, // tie between expert 0 and expert 1 -> picks 0, 1
        f32::NAN, 2.0, 5.0, 1.0, // NaN ignored -> picks 2, 1
    ];
    let sched = route_moe_topk_f32(&logits, 2, 4, 2).unwrap();
    assert_eq!(sched.active_experts.len(), 3); // experts 0, 1, 2 (expert 3 NEVER invoked!)
    assert!(sched.active_experts.iter().all(|(e, _)| *e != 3));
    let mut tok0_sum = 0.0_f32;
    let mut tok1_sum = 0.0_f32;
    for (_, assigns) in &sched.active_experts {
        for &(tok, w) in assigns {
            if tok == 0 {
                tok0_sum += w;
            } else {
                tok1_sum += w;
            }
        }
    }
    assert!((tok0_sum - 1.0).abs() < 1e-6);
    assert!((tok1_sum - 1.0).abs() < 1e-6);

    // 2. Single-token decode with 8 experts & top_k=2 executes ONLY 2 experts (never all 8!).
    let mut cfg = HunyuanImage3Config::tiny(true);
    cfg.num_hidden_layers = 1;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 8;
    cfg.moe_intermediate_size = 8;
    cfg.num_experts = 8;
    cfg.moe_topk = 2;

    let engine = Engine::cpu(SmArch::Sm89);
    let mut pipeline =
        HunyuanImage3Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), DType::Bf16, 53).unwrap();
    let x_bytes = encode_f32_slice(&vec![0.25_f32; cfg.hidden_size], DType::Bf16).unwrap();
    let rope = build_2d_rope_table_f32(1, cfg.attention_head_dim, cfg.rope_theta, &[]).unwrap();
    let mut stats = RoutingStats::default();
    let baseline = pipeline
        .forward_hidden(&x_bytes, 1, 1, &rope, None, 0, &[], Some(&mut stats))
        .unwrap();
    assert_eq!(stats.forwards, 1);
    assert_eq!(stats.total_routed_tokens, cfg.moe_topk);
    assert_eq!(stats.total_expert_invocations, cfg.moe_topk);
    assert_eq!(stats.per_layer_active_counts, vec![cfg.moe_topk]);
    assert_eq!(stats.grouped_full_bank_layers, 0);
    assert_eq!(pipeline.expert_runs(), cfg.moe_topk as u64);

    // 3. OOM step-down parity on a multi-block `SigLIP2` graph under tight `vram_cap_bytes` +
    //    injected `oom_limit_bytes` reproduces exact FullResident outputs!
    let mut vit_cfg = cfg.vit.clone();
    vit_cfg.num_hidden_layers = 4;
    let aligner_cfg = cfg.vit_aligner.clone();
    let mut tiny_cfg = cfg.clone();
    tiny_cfg.vit = vit_cfg.clone();
    let (resolver, wmap) =
        populate_synthetic_hunyuan_weights(&tiny_cfg, DType::Bf16, 71, None).unwrap();
    let graph =
        record_siglip2_vision_graph(&vit_cfg, &aligner_cfg, 4, 4, DType::Bf16, &resolver).unwrap();
    let loras = Arc::new(std::sync::RwLock::new(strassen::adapter::LoraSet::empty_arc()));
    let src: Arc<dyn WeightByteSource> =
        HunyuanWeightSource::from_memory(wmap, DType::Bf16, loras);

    let px_bytes = encode_f32_slice(&vec![0.15_f32; 4 * vit_cfg.patch_input_dim()], DType::Bf16).unwrap();
    let pos_bytes = encode_f32_slice(&vec![0.05_f32; 4 * vit_cfg.hidden_size], DType::Bf16).unwrap();
    let mut inputs = BTreeMap::new();
    inputs.insert(graph.inputs[0], px_bytes);
    inputs.insert(graph.inputs[1], pos_bytes);

    let mut full_backend = CudaExecBackend::new(Arc::clone(&engine));
    full_backend.bind_weight_source(Arc::clone(&src));
    let full_ladder = compile_plan_for(&graph, &full_backend, &default_test_budget()).unwrap();
    let (full_out, full_receipt) =
        OomStepDownRunner::run(&graph, &full_ladder, &mut full_backend, &inputs).unwrap();
    assert_eq!(full_receipt.step_downs, 0);

    // Force an OOM on tier 0 so `OomStepDownRunner` steps down to a lower-memory tier.
    assert!(
        full_ladder.plans.len() >= 2,
        "4-block SigLIP2 graph must emit >= 2 residency ladder tiers"
    );
    let tier0_peak = full_ladder.plans[0].peak_total_vram_bytes;
    let mut oom_backend = CudaExecBackend::with_config(
        Arc::clone(&engine),
        LiveBackendConfig {
            enable_cuda_graphs: false,
            oom_limit_bytes: Some(tier0_peak.saturating_sub(1)),
        },
    );
    oom_backend.bind_weight_source(src);
    let (step_out, step_receipt) =
        OomStepDownRunner::run(&graph, &full_ladder, &mut oom_backend, &inputs).unwrap();
    assert!(step_receipt.step_downs >= 1);
    assert!(oom_backend.stats().drain_count >= 1);
    assert_eq!(
        step_out.outputs[&graph.outputs[0]],
        full_out.outputs[&graph.outputs[0]],
        "OOM step-down output must match FullResident bit-for-bit"
    );
    assert!(!baseline.is_empty());
}

#[test]
fn warm_cache_moves_zero_pinned_bytes_on_repeated_dense_layer() {
    let mut cfg = HunyuanImage3Config::tiny(true);
    cfg.num_hidden_layers = 1;
    let engine = Engine::cpu(SmArch::Sm89);
    let (resolver, wmap) = populate_synthetic_hunyuan_weights(&cfg, DType::Bf16, 31, None).unwrap();
    let loras = Arc::new(std::sync::RwLock::new(strassen::adapter::LoraSet::empty_arc()));
    let src: Arc<dyn WeightByteSource> =
        HunyuanWeightSource::from_memory(wmap, DType::Bf16, loras);
    let mut backend = CudaExecBackend::new(engine);
    backend.bind_weight_source(src);

    let graph =
        record_hunyuan_layer_dense_graph(0, 1, 2, 0, &[], &cfg, DType::Bf16, &resolver).unwrap();
    let ladder = compile_plan_for(&graph, &backend, &default_test_budget()).unwrap();
    let rope = build_2d_rope_table_f32(2, cfg.attention_head_dim, cfg.rope_theta, &[]).unwrap();
    let mut inputs = BTreeMap::new();
    inputs.insert(
        graph.inputs[0],
        encode_f32_slice(&vec![0.1_f32; 2 * cfg.hidden_size], DType::Bf16).unwrap(),
    );
    inputs.insert(graph.inputs[1], rope.cos_bytes().unwrap());
    inputs.insert(graph.inputs[2], rope.sin_bytes().unwrap());

    let (out1, _) = OomStepDownRunner::run(&graph, &ladder, &mut backend, &inputs).unwrap();
    assert!(backend.stats().pinned_bytes_uploaded_last_run > 0);
    let warm_before = backend.stats().warm_prepare_hits;

    let (out2, _) = OomStepDownRunner::run(&graph, &ladder, &mut backend, &inputs).unwrap();
    assert_eq!(backend.stats().pinned_bytes_uploaded_last_run, 0);
    assert_eq!(backend.stats().warm_prepare_hits, warm_before + 1);
    assert_eq!(out1.outputs[&graph.outputs[0]], out2.outputs[&graph.outputs[0]]);
}

#[test]
fn dora_preserves_row_magnitudes_for_hunyuan_lora() {
    // 2×2 identity weight with zero LoRA B/A and explicit DoRA row magnitudes `[3.0, 5.0]`
    // MUST rescale row norms to `[3.0, 5.0]` (`#5357`).
    let base = encode_f32_slice(&[1.0_f32, 0.0, 0.0, 1.0], DType::F32).unwrap();
    let down = [0.0_f32; 2];
    let up = [0.0_f32; 2];
    let mag = [3.0_f32, 5.0];
    let dora_set = LoraSet::empty().with_adapter(LoraAdapter::from_layers(
        "dora_test",
        LoraFormat::Dora,
        1.0,
        vec![
            LoraLayerDelta::new(
                "model.layers.0.self_attn.qkv_proj",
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
    let deltas = dora_set.deltas_for("model.layers.0.self_attn.qkv_proj");
    let out_bytes = apply_lora_deltas_bytes(&base, DType::F32, &deltas).unwrap();
    let out = decode_f32_slice(&out_bytes, DType::F32).unwrap();
    assert!((out[0] - 3.0).abs() < 1e-5);
    assert!(out[1].abs() < 1e-5);
    assert!(out[2].abs() < 1e-5);
    assert!((out[3] - 5.0).abs() < 1e-5);
}

#[test]
fn plugin_refuses_unsupported_attention_backend_quant_policy_and_profile() {
    let plugin = HunyuanImage3Plugin::new();
    let cfg = HunyuanImage3Config::tiny(true);
    let rg = cfg.resolution_group();
    let tokenizer = build_tiny_hunyuan_tokenizer(rg.len());

    let make_harness = || {
        let mut h = LocalRunHarness::new();
        let wl = strassen::weights::WeightLoader::synthetic_on(
            Arc::clone(&h.engine),
            QuantLane::Bf16,
            7,
        );
        h.weights.insert_loader("transformer", Arc::new(wl));
        h.weights
            .insert_resource("transformer_config", Arc::new(cfg.clone()));
        h.weights
            .insert_resource("tokenizer", Arc::new(tokenizer.clone()));
        h
    };

    // 1. Explicit non-Auto attention backend refused loudly (`#5355`).
    let mut h_attn = make_harness();
    h_attn.attention_backend = Some(AttentionBackend::Int8Mma);
    let mut ctx_attn = h_attn.ctx().unwrap();
    let err_attn = plugin
        .prepare("generate_turbo", json!({"prompt": "hi", "steps": 1, "megapixels": 0.25}), &Default::default())
        .and_then(|p| plugin.run_prepared(&mut ctx_attn, p))
        .unwrap_err();
    assert!(matches!(err_attn, ModelError::InvalidInput(ref msg) if msg.contains("attention backend")));

    // 2. Explicit unsupported QuantPolicy refused loudly.
    let mut h_quant = make_harness();
    let mut ctx_quant = h_quant
        .ctx()
        .unwrap()
        .with_policies(InferenceProfile::Quality, None, QuantPolicy::force_int8());
    let err_quant = plugin
        .prepare("generate_turbo", json!({"prompt": "hi", "steps": 1, "megapixels": 0.25}), &Default::default())
        .and_then(|p| plugin.run_prepared(&mut ctx_quant, p))
        .unwrap_err();
    assert!(matches!(err_quant, ModelError::InvalidInput(ref msg) if msg.contains("quant policy")));

    // 3. Explicit lossy InferenceProfile refused loudly.
    let mut h_prof = make_harness();
    h_prof.profile = InferenceProfile::Fast;
    let mut ctx_prof = h_prof.ctx().unwrap();
    let err_prof = plugin
        .prepare("generate_turbo", json!({"prompt": "hi", "steps": 1, "megapixels": 0.25}), &Default::default())
        .and_then(|p| plugin.run_prepared(&mut ctx_prof, p))
        .unwrap_err();
    assert!(matches!(err_prof, ModelError::InvalidInput(ref msg) if msg.contains("inference profile")));
}
