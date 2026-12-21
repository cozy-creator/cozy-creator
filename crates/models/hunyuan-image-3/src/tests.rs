use std::collections::{BTreeMap, BTreeSet};

use strassen::{QuantLane, SmArch};
use strassen::graph::VmmBudget;
use strassen::models::{BlockGroupKind, DenoiseGeometry, DitArchitecture};
use strassen::plan::DynamicBound;
use strassen::nn::{Attention, RopeLayout, RopeTable};
use strassen::noise::Noise;
use strassen::tokenizer::Tokenizer;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::weights::WeightLoader;
use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfsTensor};

use crate::config::{
    HUNYUAN_BASE_KEY_COUNT, HUNYUAN_DISTIL_KEY_COUNT, HunyuanImage3Config, HunyuanImage3Model,
    ResolutionGroup, SIGLIP2_UNUSED_HEAD_KEYS, UNUSED_VISION_HEAD_KEYS, build_hunyuan_step_tape,
    looks_like_hunyuan_image_3_component,
};
use crate::moe_transformer::{
    AttnSegment, HUNYUAN_ROPE_NTK_ALPHA, HUNYUAN_ROPE_NTK_BETA, HunyuanDecoderLayerDense,
    RopeImageSlice, build_2d_rope_positions, build_2d_rope_table, build_2d_rope_table_scaled,
    build_attn_segments, run_segmented_attention,
};
use crate::pipeline::{
    ConditionalSliceVocabProcessor, FlowMatchDiscreteScheduler, HUNYUAN_HIRES_TILE_LATENT,
    HUNYUAN_HIRES_TILE_OVERLAP_LATENT, HunyuanGenerateOptions, HunyuanImage3Pipeline,
    HunyuanPictureInput, SeededRng, StageTransitionProcessor, accumulate_tiled_velocity_f64,
    compute_hires_canvas_size, extract_chw_tile, extract_recaption,
    sample_next_token,
};
use crate::siglip2::{
    Siglip2VisionTower, na_flex_patch_grid, preprocess_siglip2_image,
    resize_chw_bilinear_antialias, resize_siglip2_pos_embed,
};
use crate::vae::{HunyuanVaeDecoder, HunyuanVaeEncoder};

/// Build a valid minimal HuggingFace `tokenizer.json` containing every Hunyuan-Image-3 special
/// token needed for end-to-end tiny-model tests (fits cleanly in `vocab_size = 256`).
fn build_tiny_hunyuan_tokenizer(num_ratios: usize) -> Tokenizer {
    let mut vocab = serde_json::Map::new();
    let mut added = Vec::new();
    let mut id: u32 = 0;

    let mut push_special = |tok: &str, vocab: &mut serde_json::Map<String, serde_json::Value>, added: &mut Vec<serde_json::Value>| {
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
    // Add basic ASCII printable characters + whitespace tokens so arbitrary prompts encode cleanly.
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
    assert!(
        (id as usize) <= 256,
        "tiny tokenizer vocab size {id} exceeds 256"
    );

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

    // Verify 2,048 individual ExpertBank regions + 7 pinned groups
    // (`decoder_dense` + 6 stage-scoped `PinnedModule`s: `wte`, `lm_head`, `image_heads`,
    // `siglip2_vision`, `vae_encoder`, `vae_decoder`).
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

    // 2. Base Instruct manifest: 5,150 loaded + 11 unused = 5,161 keys (no guidance_emb / timestep_r_emb).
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
    cfg.hidden_size = 16;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.attention_head_dim = 4;
    cfg.moe_intermediate_size = 8;
    cfg.num_experts = 2;
    cfg.moe_topk = 1;

    // Construct non-uniform query_layernorm & key_layernorm weights so RoPE-before-Norm != Norm-before-RoPE!
    let mut host_map: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let f32_as_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    };
    let q_norm_w = [1.0f32, 4.0, 0.25, 2.5];
    let k_norm_w = [3.0f32, 0.5, 2.0, 0.125];
    host_map.insert(
        "layer.self_attn.query_layernorm.weight".into(),
        f32_as_bf16_bytes(&q_norm_w),
    );
    host_map.insert(
        "layer.self_attn.key_layernorm.weight".into(),
        f32_as_bf16_bytes(&k_norm_w),
    );

    let loader = WeightLoader::from_host_bytes_map_on_engine(engine.clone(), host_map, 99);
    let layer = loader
        .pinned_group("l0", |g| HunyuanDecoderLayerDense::load(&g.pp("layer"), &cfg, 0))
        .unwrap();

    let ctx = StepCtx::with_engine(engine, 256 * 1024).unwrap();
    let seq_len = 6usize; // 2 text + 2x2 image
    let x_vals: Vec<f32> = (0..seq_len * 16)
        .map(|i| ((i as f32) * 0.17).sin())
        .collect();
    let x = ctx.from_host_f32_as_bf16(&x_vals, [1, seq_len, 16]).unwrap();

    let image_slices = vec![RopeImageSlice {
        range: 2..6,
        grid_hw: (2, 2),
    }];
    let pos = build_2d_rope_positions(seq_len, &image_slices);
    // L = 2, h = 2, w = 2 -> beta_y = 2 + (4-2)/2 = 3, beta_x = 3 -> grid (3,3),(3,4),(4,3),(4,4)
    assert_eq!(pos, vec![(0, 0), (1, 1), (3, 3), (3, 4), (4, 3), (4, 4)]);

    let rope = build_2d_rope_table(&ctx, seq_len, 4, 10_000.0, &image_slices).unwrap();
    let (q_got, _k_got, _v_got) = layer.project_qkv_rope_norm(&ctx, &x, &rope).unwrap();

    // Compare against the WRONG order (RMSNorm before RoPE): must differ substantially!
    let qkv = layer.qkv_proj.forward(&ctx, &x).unwrap();
    let qkv_5d = qkv.view([1, seq_len, 2, 4, 4]).unwrap();
    let parts = qkv_5d.split(&[2, 1, 1], 3).unwrap();
    let mut q_wrong = parts[0].contiguous(&ctx).unwrap().view([1, seq_len, 4, 4]).unwrap();
    let mut k_wrong = parts[1].contiguous(&ctx).unwrap().view([1, seq_len, 2, 4]).unwrap();
    rope.apply_qk_in_place(
        &ctx,
        &mut q_wrong,
        &mut k_wrong,
        Some(&layer.query_layernorm),
        Some(&layer.key_layernorm),
    )
    .unwrap();

    let qg = ctx.to_host_f32(&q_got).unwrap();
    let qw = ctx.to_host_f32(&q_wrong).unwrap();
    let max_order_diff = qg
        .iter()
        .zip(qw.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_order_diff > 0.05,
        "RoPE-before-RMSNorm must differ from fused RMSNorm-before-RoPE, got diff={max_order_diff}"
    );

    // Verify exact match against manual split-half RoPE followed by RMSNorm(eps=1e-5).
    let q_raw = ctx
        .to_host_f32(&parts[0].contiguous(&ctx).unwrap().view([1, seq_len, 4, 4]).unwrap())
        .unwrap();
    let cos_host = ctx.to_host_f32(rope.cos()).unwrap();
    let sin_host = ctx.to_host_f32(rope.sin()).unwrap();
    let mut max_ref_diff = 0.0f32;
    for s in 0..seq_len {
        let c0 = cos_host[s * 2];
        let c1 = cos_host[s * 2 + 1];
        let s0 = sin_host[s * 2];
        let s1 = sin_host[s * 2 + 1];
        for h in 0..4 {
            let base = (s * 4 + h) * 4;
            let r0 = q_raw[base] * c0 - q_raw[base + 2] * s0;
            let r1 = q_raw[base + 1] * c1 - q_raw[base + 3] * s1;
            let r2 = q_raw[base + 2] * c0 + q_raw[base] * s0;
            let r3 = q_raw[base + 3] * c1 + q_raw[base + 1] * s1;
            let mean_sq = (r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3) * 0.25;
            let inv_rms = 1.0 / (mean_sq + 1e-5).sqrt();
            let expected = [
                r0 * inv_rms * q_norm_w[0],
                r1 * inv_rms * q_norm_w[1],
                r2 * inv_rms * q_norm_w[2],
                r3 * inv_rms * q_norm_w[3],
            ];
            for d in 0..4 {
                max_ref_diff = max_ref_diff.max((qg[base + d] - expected[d]).abs());
            }
        }
    }
    assert!(
        max_ref_diff < 0.05,
        "KV-group split + 2D RoPE + RMSNorm mismatch vs reference: {max_ref_diff}"
    );
}

#[test]
fn hybrid_segment_attention_matches_explicit_4d_mask_reference() {
    let engine = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(engine, 256 * 1024).unwrap();
    let seq = 10usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let d = 8usize;

    // Text [0..3] causal, cond image [3..6] bidirectional, text [6..7] causal, gen image [7..10] bidirectional.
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

    let q = ctx.from_host_f32(&q_vals, [1, seq, heads, d]).unwrap();
    let k = ctx.from_host_f32(&k_vals, [1, seq, kv_heads, d]).unwrap();
    let v = ctx.from_host_f32(&v_vals, [1, seq, kv_heads, d]).unwrap();

    let attn = Attention::gqa(heads, kv_heads, d).unwrap();
    let got_t = run_segmented_attention(&ctx, &attn, 0, &q, &k, &v, 0, &segs).unwrap();
    let got = ctx.to_host_f32(&got_t).unwrap();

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
    // 1. Identity resize preserves values exactly.
    let src: Vec<f32> = (0..3 * 4 * 4).map(|i| i as f32).collect();
    let id = resize_chw_bilinear_antialias(&src, 3, 4, 4, 4, 4);
    assert_eq!(id, src);

    // 2. Constant field stays constant under both downsample and upsample.
    let const_in = vec![2.75f32; 2 * 16 * 16];
    let down = resize_chw_bilinear_antialias(&const_in, 2, 16, 16, 6, 10);
    assert!(down.iter().all(|&v| (v - 2.75).abs() < 1e-5));
    let up = resize_chw_bilinear_antialias(&const_in, 2, 16, 16, 20, 12);
    assert!(up.iter().all(|&v| (v - 2.75).abs() < 1e-5));

    // 3. Pos embed tail padding copies token 0.
    let pos_in: Vec<f32> = (0..16 * 8).map(|i| (i as f32) * 0.1).collect();
    let pos_out = resize_siglip2_pos_embed(&pos_in, 4, 4, 8, 2, 3, 10).unwrap();
    assert_eq!(pos_out.len(), 10 * 8);
    for pad_idx in 6..10 {
        assert_eq!(&pos_out[pad_idx * 8..(pad_idx + 1) * 8], &pos_out[0..8]);
    }

    // 4. NaFlex patch grid respects max_num_patches.
    let (hp, wp) = na_flex_patch_grid(480, 640, 16, 256);
    assert!(hp * wp <= 256 && hp >= 1 && wp >= 1 && wp >= hp);

    // 4b. Regression test: SigLIP2 patch flattening MUST be `[P, P, C]` (`[dy, dx, c]`)
    // matching HF `Siglip2ImageProcessorFast::convert_image_to_patches`, NOT `[C, P, P]`.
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
        // Exact 4x4 RGB image (no resize since 2x2 patches of size 2 == 4x4), distinct per (y,x,c).
        let mut rgb_4x4 = vec![0u8; 4 * 4 * 3];
        for y in 0..4 {
            for x in 0..4 {
                let idx = (y * 4 + x) * 3;
                rgb_4x4[idx] = (10 + y * 40 + x * 8) as u8; // R
                rgb_4x4[idx + 1] = (100 + y * 20 + x * 4) as u8; // G
                rgb_4x4[idx + 2] = (200 + y * 10 + x * 2) as u8; // B
            }
        }
        let prep = preprocess_siglip2_image(&rgb_4x4, 4, 4, &p_cfg).unwrap();
        assert_eq!((prep.token_height, prep.token_width), (2, 2));
        // Inspect patch (py=0, px=1) covering y in 0..2, x in 2..4:
        // `[dy, dx, c]` -> k = (dy * 2 + dx) * 3 + c.
        let patch_dim = 2 * 2 * 3;
        let patch_01 = &prep.pixel_values[patch_dim..2 * patch_dim];
        for dy in 0..2 {
            for dx in 0..2 {
                let src_idx = (dy * 4 + (2 + dx)) * 3;
                for c in 0..3 {
                    let expected = (f32::from(rgb_4x4[src_idx + c]) / 255.0 - 0.5) / 0.5;
                    let got = patch_01[(dy * 2 + dx) * 3 + c];
                    assert!(
                        (got - expected).abs() < 1e-6,
                        "SigLIP2 patch[dy={dy},dx={dx},c={c}] mismatch: got={got}, expected={expected}"
                    );
                }
            }
        }
    }

    // 5. Full Siglip2VisionTower forward on tiny config.
    let cfg = HunyuanImage3Config::tiny(true);
    let engine = Engine::cpu(SmArch::Sm89);
    let wl = WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, 11);
    let tower = Siglip2VisionTower::load(&wl, &cfg.vit, &cfg.vit_aligner).unwrap();
    let ctx = StepCtx::with_engine(engine, 2 * 1024 * 1024).unwrap();
    let rgb = vec![128u8; 64 * 48 * 3];
    let (emb, prep) = tower.encode_rgb(&ctx, &rgb, 64, 48).unwrap();
    assert_eq!(emb.shape(), &[1, cfg.vit.max_num_patches, cfg.vit_aligner.n_embed]);
    assert!(prep.valid_len() <= cfg.vit.max_num_patches);
    assert!(ctx.to_host_f32(&emb).unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn autoencoder_kl_conv3d_encoder_and_decoder_shapes_and_finite_outputs() {
    let cfg = HunyuanImage3Config::tiny(true);
    let engine = Engine::cpu(SmArch::Sm89);
    let wl = WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, 17);
    let encoder = HunyuanVaeEncoder::load(&wl, &cfg.vae).unwrap();
    let decoder = HunyuanVaeDecoder::load(&wl, &cfg.vae).unwrap();

    let ctx = StepCtx::with_engine(engine, 16 * 1024 * 1024).unwrap();
    let img_vals = vec![0.1f32; 3 * 32 * 32];
    let img = ctx.from_host_f32_as_bf16(&img_vals, [1, 3, 32, 32]).unwrap();
    let latents = encoder.encode(&ctx, &img, None).unwrap();
    assert_eq!(latents.shape(), &[1, cfg.vae.latent_channels, 2, 2]);
    assert!(ctx.to_host_f32(&latents).unwrap().iter().all(|v| v.is_finite()));

    let recon = decoder.decode(&ctx, &latents).unwrap();
    assert_eq!(recon.shape(), &[1, 3, 32, 32]);
    assert!(ctx.to_host_f32(&recon).unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn think_logits_processors_recaption_and_scheduler() {
    // 1. Recaption extraction.
    assert_eq!(
        extract_recaption(Some("<think>plan</think><recaption>  A crisp photo  </recaption>"), "orig"),
        "A crisp photo"
    );
    assert_eq!(extract_recaption(Some("<think>no close"), "orig"), "orig");
    assert_eq!(extract_recaption(None, "orig"), "orig");

    // 3. StageTransitionProcessor forces multi-token transitions cleanly once.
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

    // 4. ConditionalSliceVocabProcessor picks greedy argmax within allowed ratio tokens.
    let slicer = ConditionalSliceVocabProcessor::new(vec![5], vec![12, 13, 14], true);
    let mut s = vec![10.0f32; 20];
    s[12] = 1.0;
    s[13] = 4.5;
    s[14] = 2.0;
    slicer.apply(5, &mut s);
    assert_eq!(s[13], 0.0);
    assert!(s[0].is_infinite() && s[12].is_infinite() && s[14].is_infinite());

    // 5. Seeded sampling is deterministic.
    let mut sc1 = vec![0.1, 0.2, 1.5, 0.9, -0.5];
    let mut sc2 = sc1.clone();
    let t1 = sample_next_token(&mut sc1, 0.6, 3, 0.95, &mut SeededRng::new(42));
    let t2 = sample_next_token(&mut sc2, 0.6, 3, 0.95, &mut SeededRng::new(42));
    assert_eq!(t1, t2);

    // 6. FlowMatchDiscreteScheduler(shift=3.0, steps=8) endpoints and MeanFlow r.
    let sched = FlowMatchDiscreteScheduler::new(8, 3.0);
    assert_eq!(sched.steps(), 8);
    assert!((sched.sigmas[0] - 1.0).abs() < 1e-6);
    assert!(sched.sigmas[8].abs() < 1e-6);
    assert!((sched.timestep(0) - 1000.0).abs() < 1e-4);
    assert!(sched.timestep_r(7).abs() < 1e-6);
    assert!(sched.dt(0) < 0.0);
}

#[test]
fn tiny_end_to_end_distil_and_base_pipelines_with_think_pick_size_and_refs() {
    for distilled in [true, false] {
        let cfg = HunyuanImage3Config::tiny(distilled);
        let engine = Engine::cpu(SmArch::Sm89);
        let wl = WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, if distilled { 5 } else { 9 });
        let rg = cfg.resolution_group();
        let tokenizer = build_tiny_hunyuan_tokenizer(rg.len());

        let pipeline = HunyuanImage3Pipeline::load(&wl, &cfg)
            .unwrap()
            .with_tokenizer(tokenizer)
            .unwrap()
            .with_engine(engine.clone());

        let ctx = StepCtx::with_engine(engine, 32 * 1024 * 1024).unwrap();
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
            // Explicit small size (32x32 -> 2x2 latents) so CPU end-to-end runs in milliseconds!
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
                &ctx,
                &opts,
                |_| token_callbacks += 1,
                |_, _, step_ms| step_ms_samples.push(step_ms),
            )
            .expect("end-to-end generate_image must succeed");
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        assert!(token_callbacks >= 1);
        assert_eq!(step_ms_samples.len(), 2);
        assert!(
            step_ms_samples
                .iter()
                .all(|&ms| ms.is_finite() && ms >= 0.0),
            "per-step ms must be finite non-negative: {step_ms_samples:?}"
        );
        let sum_step_ms: f64 = step_ms_samples.iter().sum();
        assert!(
            sum_step_ms <= total_ms + 5.0,
            "per-step ms must be per-step deltas (not cumulative): sum={sum_step_ms:.2}ms > total={total_ms:.2}ms"
        );
        assert!(out.cot.is_some());
        assert_eq!(out.rgb.len(), out.width * out.height * 3);
        assert!(out.width > 0 && out.height > 0);
        assert!(out.think_routing.total_expert_invocations > 0);
        assert!(out.denoise_routing.total_expert_invocations > 0);
        assert!(pipeline.transformer.experts.total_runs() > 0);
    }
}

#[test]
fn rope_table_split_half_smoke() {
    let engine = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(engine, 64 * 1024).unwrap();
    let t = build_2d_rope_table(&ctx, 4, 8, 10_000.0, &[]).unwrap();
    assert_eq!(t.layout(), RopeLayout::SplitHalf);
    assert_eq!(t.seq_len(), 4);
    assert_eq!(t.rotary_dim(), 8);
    let _ = std::mem::size_of::<RopeTable>();
}

#[test]
fn build_2d_rope_table_scaled_bit_exact_at_1x_and_anchored_ntk_at_2x() {
    use strassen_components::hires::ntk_by_parts_effective_pos;

    let engine = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(engine, 16 * 1024 * 1024).unwrap();
    let head_dim = 128usize;
    let half = head_dim / 2;
    let base = 10_000.0_f64;

    // 1. Bit-exact identity when `base_gen_hw` is `None` or equals `(gen_h, gen_w)`.
    let slices_1x = vec![
        RopeImageSlice {
            range: 4..8,
            grid_hw: (2, 2),
        },
        RopeImageSlice {
            range: 10..26,
            grid_hw: (4, 4),
        },
    ];
    let seq_1x = 30usize;
    let ref_1x = build_2d_rope_table(&ctx, seq_1x, head_dim, base, &slices_1x).unwrap();
    let none_1x =
        build_2d_rope_table_scaled(&ctx, seq_1x, head_dim, base, &slices_1x, None).unwrap();
    let same_1x =
        build_2d_rope_table_scaled(&ctx, seq_1x, head_dim, base, &slices_1x, Some((4, 4))).unwrap();
    let ref_cos = ctx.to_host_f32(ref_1x.cos()).unwrap();
    let ref_sin = ctx.to_host_f32(ref_1x.sin()).unwrap();
    assert_eq!(ctx.to_host_f32(none_1x.cos()).unwrap(), ref_cos);
    assert_eq!(ctx.to_host_f32(none_1x.sin()).unwrap(), ref_sin);
    assert_eq!(ctx.to_host_f32(same_1x.cos()).unwrap(), ref_cos);
    assert_eq!(ctx.to_host_f32(same_1x.sin()).unwrap(), ref_sin);

    // 2. Anchored 2D NTK-by-parts RoPE at 2× scale: 1 MP base `(64, 64)` -> 2× `(128, 128)`
    //    (using a compact slice `gen_h=128, gen_w=2` with base `(64, 1)` or full `(128, 128)` —
    //    here `(128, 16)` vs base `(64, 8)` keeps test runtime tiny while exercising `base_h=64`!).
    let l = 12usize;
    let base_hw = (64usize, 64usize);
    let gen_hw = (128usize, 128usize);
    // Keep sequence compact by testing prefix + ref + first 260 tokens of gen grid (covers rows 0..2).
    let ref_slice = RopeImageSlice {
        range: 3..7,
        grid_hw: (2, 2),
    };
    let gen_slice = RopeImageSlice {
        range: l..(l + gen_hw.0 * gen_hw.1),
        grid_hw: gen_hw,
    };
    let seq_2x = l + 260;
    let slices_2x = vec![ref_slice.clone(), gen_slice];
    let unscaled_prefix =
        build_2d_rope_table(&ctx, l, head_dim, base, std::slice::from_ref(&ref_slice)).unwrap();
    let scaled_2x =
        build_2d_rope_table_scaled(&ctx, seq_2x, head_dim, base, &slices_2x, Some(base_hw))
            .unwrap();

    let s_cos = ctx.to_host_f32(scaled_2x.cos()).unwrap();
    let s_sin = ctx.to_host_f32(scaled_2x.sin()).unwrap();
    let p_cos = ctx.to_host_f32(unscaled_prefix.cos()).unwrap();
    let p_sin = ctx.to_host_f32(unscaled_prefix.sin()).unwrap();

    // Text & reference prefix `[0..l]` must remain bit-exact!
    assert_eq!(&s_cos[..l * half], &p_cos[..]);
    assert_eq!(&s_sin[..l * half], &p_sin[..]);

    // Check anchored origin at `(r=0, c=0)` (token `l`):
    // `beta_y = l + (64 * 64 - 64) / 2`, `beta_x = l + (64 * 64 - 64) / 2` (NOT `(128*128-128)/2`!).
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
        assert!(
            (s_cos[idx] - ay0.cos() as f32).abs() < 1e-6,
            "anchored origin y cos mismatch at band {i}"
        );
        assert!(
            (s_cos[idx + 1] - ax0.cos() as f32).abs() < 1e-6,
            "anchored origin x cos mismatch at band {i}"
        );
    }

    // Check NTK-by-parts band separation at `(r=1, c=2)` (token `l + 1 * 128 + 2`):
    // - Band `i = 0` (`omega_y = 1.0`): `rotations = 64 / (2*pi) ~= 10.19 >= beta(8.0)` -> `gamma = 1.0`,
    //   so `eff_r == 1.0` (native local spacing!).
    // - Band `i = 31` (`omega_y ~= 1.33e-4`): `rotations ~= 0.00136 <= alpha(1.0)` -> `gamma = 0.0`,
    //   so `eff_r == 1.0 / 2.0 == 0.5` (full global interpolation!).
    let tok_r1_c2 = l + gen_hw.1 + 2;
    let eff_r_hi = ntk_by_parts_effective_pos(
        1.0,
        theta[0],
        2.0,
        64.0,
        HUNYUAN_ROPE_NTK_ALPHA,
        HUNYUAN_ROPE_NTK_BETA,
    );
    let eff_r_lo = ntk_by_parts_effective_pos(
        1.0,
        theta[62],
        2.0,
        64.0,
        HUNYUAN_ROPE_NTK_ALPHA,
        HUNYUAN_ROPE_NTK_BETA,
    );
    assert!((eff_r_hi - 1.0).abs() < 1e-12);
    assert!((eff_r_lo - 0.5).abs() < 1e-12);

    let hi_idx = tok_r1_c2 * half;
    let lo_idx = tok_r1_c2 * half + 62;
    assert!((s_cos[hi_idx] - ((beta_y + 1.0) * theta[0]).cos() as f32).abs() < 1e-6);
    assert!((s_sin[hi_idx] - ((beta_y + 1.0) * theta[0]).sin() as f32).abs() < 1e-6);
    assert!((s_cos[lo_idx] - ((beta_y + 0.5) * theta[62]).cos() as f32).abs() < 1e-6);
    assert!((s_sin[lo_idx] - ((beta_y + 0.5) * theta[62]).sin() as f32).abs() < 1e-6);
}

#[test]
fn compute_hires_canvas_size_16px_aligned_across_aspects_at_2mp_and_4mp() {
    let cases = [
        // (base_w, base_h, target_mp, expected_w, expected_h)
        (1024usize, 1024usize, 2.0_f64, 1456usize, 1456usize),
        (1024, 1024, 4.0, 2048, 2048),
        (1280, 720, 2.0, 1936, 1088),
        (1280, 720, 4.0, 2736, 1536),
        (720, 1280, 2.0, 1088, 1936),
        (720, 1280, 4.0, 1536, 2736),
    ];
    for (bw, bh, mp, ew, eh) in cases {
        let (w, h) = compute_hires_canvas_size(bw, bh, mp, 16);
        assert_eq!((w, h), (ew, eh), "base=({bw},{bh}) mp={mp}");
        assert!(w.is_multiple_of(16) && h.is_multiple_of(16));
        let base_ar = (bw as f64) / (bh as f64);
        let got_ar = (w as f64) / (h as f64);
        assert!(
            ((got_ar - base_ar) / base_ar).abs() < 0.02,
            "aspect ratio drift too high for ({bw},{bh}) @ {mp}MP: {base_ar} vs {got_ar}"
        );
    }
    // Clamping guard: values above 16.0 clamp to 16.0, below 0.25 clamp to 0.25.
    assert_eq!(compute_hires_canvas_size(1024, 1024, 99.0, 16), (4096, 4096));
    assert_eq!(compute_hires_canvas_size(1024, 1024, 0.01, 16), (512, 512));
}

#[test]
fn tiled_multidiffusion_grid_and_raised_cosine_constant_field_recovery() {
    use strassen_components::hires::{compute_tile_ranges, raised_cosine_tile_weight_1d};

    let (h, w) = (128usize, 128usize);
    let y_ranges = compute_tile_ranges(h, HUNYUAN_HIRES_TILE_LATENT, HUNYUAN_HIRES_TILE_OVERLAP_LATENT);
    let x_ranges = compute_tile_ranges(w, HUNYUAN_HIRES_TILE_LATENT, HUNYUAN_HIRES_TILE_OVERLAP_LATENT);

    // 128×128 -> exact 2×2 tiles of 72×72 with 16-lat overlap!
    assert_eq!(y_ranges, vec![(0, 72), (56, 128)]);
    assert_eq!(x_ranges, vec![(0, 72), (56, 128)]);
    assert_eq!(y_ranges[0].1 - y_ranges[1].0, 16);
    assert_eq!(x_ranges[0].1 - x_ranges[1].0, 16);

    let channels = 4usize;
    let hw = h * w;
    let mut full_src = vec![0.0_f32; channels * hw];
    for c in 0..channels {
        let val = 1.25_f32 * (c as f32 + 1.0);
        full_src[c * hw..(c + 1) * hw].fill(val);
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
            assert_eq!(tile.len(), channels * th * tw);
            accumulate_tiled_velocity_f64(
                &mut v_acc,
                &mut w_acc,
                &tile,
                channels,
                h,
                w,
                y0,
                x0,
                th,
                tw,
                &wy,
                &wx,
            );
        }
    }

    // Raised-cosine weights form an exact partition of unity everywhere (including 4-way corner).
    for (p, &ws) in w_acc.iter().enumerate() {
        assert!(
            (ws - 1.0).abs() < 1e-6,
            "w_acc partition-of-unity mismatch at pixel {p}: got {ws}"
        );
    }
    // Constant field is recovered identically across every channel and spatial pixel.
    for c in 0..channels {
        let expected = 1.25_f64 * (c as f64 + 1.0);
        for p in 0..hw {
            let got = v_acc[c * hw + p] / w_acc[p];
            assert!(
                (got - expected).abs() < 1e-6,
                "constant-field recovery mismatch at c={c}, p={p}: got={got}, exp={expected}"
            );
        }
    }
}

#[test]
fn autoencoder_kl_conv3d_tiled_encode_and_decode_fast_path_and_multi_tile() {
    let cfg = HunyuanImage3Config::tiny(true);
    let engine = Engine::cpu(SmArch::Sm89);
    let wl = WeightLoader::synthetic_on(engine.clone(), QuantLane::Bf16, 23);
    let encoder = HunyuanVaeEncoder::load(&wl, &cfg.vae).unwrap();
    let decoder = HunyuanVaeDecoder::load(&wl, &cfg.vae).unwrap();

    let ctx = StepCtx::with_engine(engine, 32 * 1024 * 1024).unwrap();
    // 1. Fast path (2×2 latents <= 64): bit-exact match with untiled encode / decode.
    let img_vals = vec![0.25f32; 3 * 32 * 32];
    let img = ctx.from_host_f32_as_bf16(&img_vals, [1, 3, 32, 32]).unwrap();
    let lat_untiled = encoder.encode(&ctx, &img, None).unwrap();
    let lat_fast = encoder.encode_tiled(&ctx, &img, None).unwrap();
    assert_eq!(
        ctx.to_host_f32(&lat_untiled).unwrap(),
        ctx.to_host_f32(&lat_fast).unwrap()
    );
    let dec_untiled = decoder.decode(&ctx, &lat_untiled).unwrap();
    let dec_fast = decoder.decode_tiled(&ctx, &lat_untiled).unwrap();
    assert_eq!(
        ctx.to_host_f32(&dec_untiled).unwrap(),
        ctx.to_host_f32(&dec_fast).unwrap()
    );

    // 2. Multi-tile path (64×64 px -> 4×4 latents with tile_lat=2, overlap_lat=1): finite output
    //    with exact shape across raised-cosine seam overlaps.
    let img_hi_vals: Vec<f32> = (0..(3 * 64 * 64))
        .map(|i| ((i as f32) * 0.03).sin() * 0.5)
        .collect();
    let img_hi = ctx
        .from_host_f32_as_bf16(&img_hi_vals, [1, 3, 64, 64])
        .unwrap();
    let lat_tiled = encoder.encode_tiled_with(&ctx, &img_hi, None, 2, 1).unwrap();
    assert_eq!(lat_tiled.shape(), &[1, cfg.vae.latent_channels, 4, 4]);
    assert!(ctx.to_host_f32(&lat_tiled).unwrap().iter().all(|v| v.is_finite()));

    let dec_tiled = decoder.decode_tiled_with(&ctx, &lat_tiled, 2, 1).unwrap();
    assert_eq!(dec_tiled.shape(), &[1, 3, 64, 64]);
    assert!(ctx.to_host_f32(&dec_tiled).unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn paint_step_yield_gate_preserves_bit_identical_output_and_cancels_cleanly() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use strassen::yield_gate::{StepYieldGate, YieldWaitOutcome};

    let cfg = HunyuanImage3Config::tiny(true);
    let engine = Engine::cpu(SmArch::Sm89);
    let wl = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 13);
    let rg = cfg.resolution_group();
    let tokenizer = build_tiny_hunyuan_tokenizer(rg.len());

    let mut pipeline = HunyuanImage3Pipeline::load(&wl, &cfg)
        .unwrap()
        .with_tokenizer(tokenizer)
        .unwrap()
        .with_engine(Arc::clone(&engine));
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();

    // 1. Baseline unpreempted paint run (3 steps).
    let (base_rgb, base_w, base_h, _) = pipeline
        .paint(&ctx, "A red fox in snow", &[], None, (32, 32), 3, 2.5, 7, |_, _, _| {})
        .unwrap();

    // 2. Preempted run between step 0 and step 1 must produce bit-identical RGB output.
    let gate = StepYieldGate::new_arc();
    pipeline.set_yield_gate(Some(Arc::clone(&gate)));
    let steps_seen = Arc::new(AtomicUsize::new(0));
    let mut waiter: Option<std::thread::JoinHandle<YieldWaitOutcome>> = None;
    let (yield_rgb, yield_w, yield_h, _) = pipeline
        .paint(&ctx, "A red fox in snow", &[], None, (32, 32), 3, 2.5, 7, |step_idx, _, _| {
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
    let outcome = waiter
        .take()
        .expect("step 0 must spawn yield waiter")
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
    assert_eq!((yield_w, yield_h), (base_w, base_h));
    assert_eq!(yield_rgb, base_rgb);

    // 3. Cancellation while yielded returns `Error::Cancelled` without running steps 1..3.
    let cancel_gate = StepYieldGate::new_arc();
    pipeline.set_yield_gate(Some(Arc::clone(&cancel_gate)));
    let cancel_flag = Arc::new(AtomicBool::new(false));
    ctx.set_cancel(Arc::clone(&cancel_flag));
    let cancel_steps = Arc::new(AtomicUsize::new(0));
    let mut cancel_waiter: Option<std::thread::JoinHandle<YieldWaitOutcome>> = None;
    let res = pipeline.paint(
        &ctx,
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
    let cancel_outcome = cancel_waiter
        .take()
        .expect("step 0 must spawn cancel waiter")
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

#[test]
fn hunyuan_image_3_activation_estimate_fits_6gib_vmm_budget_for_1mp_and_4mp() {
    let gib = 1024u64 * 1024 * 1024;
    let mib = 1024u64 * 1024;
    let cap_6gib = 6 * gib;

    let model = HunyuanImage3Model::distil();
    let cfg = &model.config;
    let geom_1mp = DenoiseGeometry::image(1024, 1024);
    let geom_4mp = DenoiseGeometry::image(2048, 2048);
    let patch_px = (cfg.vae_downsample_factor.0 * cfg.patch_size) as u32;
    let seq_1mp = geom_1mp.total_sequence_tokens(patch_px);
    assert_eq!(seq_1mp, 4096 + 512);

    // 1. DynamicBound::MaxActiveExperts must price ONLY routed-token activation scratch, never
    //    double-counting streamed expert weights already priced through `block_groups()`.
    let expert_weight_slab_bytes =
        3u64 * (cfg.moe_intermediate_size as u64) * (cfg.hidden_size as u64) * 2;
    let tape_1mp = build_hunyuan_step_tape(cfg, 1, seq_1mp);
    match tape_1mp.ops.iter().find_map(|op| op.dynamic_bound.as_ref()) {
        Some(DynamicBound::MaxActiveExperts {
            routed_experts,
            max_active_experts,
            bytes_per_expert,
        }) => {
            assert_eq!((*routed_experts, *max_active_experts), (cfg.moe_topk, cfg.num_experts));
            let avg_tokens = (seq_1mp * cfg.moe_topk).div_ceil(cfg.num_experts);
            let expected_act =
                (avg_tokens as u64) * ((2 * cfg.moe_intermediate_size + cfg.hidden_size) as u64) * 2;
            assert_eq!(*bytes_per_expert, expected_act);
            assert!(*bytes_per_expert < expert_weight_slab_bytes);
        }
        other => panic!("expected DynamicBound::MaxActiveExperts, got {other:?}"),
    }

    // 2. Realistic INT8 pinned footprint from manifest (non-stage_only PinnedShared groups).
    let manifest = model.full_manifest();
    let by_key: BTreeMap<&str, _> = manifest.weights.iter().map(|w| (w.key.as_str(), w)).collect();
    let pinned_int8_bytes: u64 = manifest
        .groups
        .iter()
        .filter(|g| g.kind == BlockGroupKind::PinnedShared && !g.stage_only)
        .flat_map(|g| g.weights.iter())
        .map(|k| {
            let w = by_key[k.as_str()];
            let elems: u64 = w.shape.to_u64_vec().into_iter().product();
            elems * if w.quantizable { 1 } else { 2 }
        })
        .sum();

    // 3. 1 MP fallback (`seq = 4608`) fits cleanly under a 6 GiB VmmBudget alongside INT8 pinned
    //    weights, leaving room to stream expert slabs (fails before fix at ~5.96 GiB activations).
    let plugin = crate::HunyuanImage3Plugin::new();
    let empty_slots = strassen_model::WeightSlots::new();
    let tape_1mp = <crate::HunyuanImage3Plugin as strassen_model::ModelPlugin>::build_dry_run_tape(
        &plugin,
        SmArch::Sm89,
        1,
        0,
        &geom_1mp,
        &empty_slots,
    )
    .expect("hunyuan 1 MP dry-run tape");
    let act_1mp = strassen::plan::DevicePrepPlan::prepare(
        &tape_1mp,
        &strassen::plan::OfflineUnknownResolver,
        1,
    )
    .working_activation_bytes();
    assert!(act_1mp < 2 * gib, "1 MP activations ({act_1mp} B) should stay < 2 GiB");
    let budget_1mp = VmmBudget::new(cap_6gib, pinned_int8_bytes, act_1mp)
        .expect("1 MP fallback must fit 6 GiB VmmBudget alongside INT8 pinned weights");
    assert!(budget_1mp.stream_window_bytes >= expert_weight_slab_bytes);

    // 4. 4 MP default (`seq = 16896`) also fits under a 6 GiB VmmBudget (fails before fix at ~9.85 GiB).
    let tape_4mp = <crate::HunyuanImage3Plugin as strassen_model::ModelPlugin>::build_dry_run_tape(
        &plugin,
        SmArch::Sm89,
        1,
        0,
        &geom_4mp,
        &empty_slots,
    )
    .expect("hunyuan 4 MP dry-run tape");
    let act_4mp = strassen::plan::DevicePrepPlan::prepare(
        &tape_4mp,
        &strassen::plan::OfflineUnknownResolver,
        1,
    )
    .working_activation_bytes();
    assert!(act_4mp > act_1mp);
    let budget_4mp = VmmBudget::new(cap_6gib, 256 * mib, act_4mp)
        .expect("4 MP default must fit 6 GiB VmmBudget");
    assert!(budget_4mp.stream_window_bytes >= expert_weight_slab_bytes);
}
