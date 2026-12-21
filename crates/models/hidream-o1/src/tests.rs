use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{Value, json};
use strassen::engine::Engine;
use strassen::noise::Noise;
use strassen::{QuantLane, SmArch};
use strassen::DitArchitecture;
use strassen::tokenizer::Tokenizer;
use strassen::ctx::StepCtx;
use strassen::weights::WeightLoader;
use strassen_media::image::RgbImage;
use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfsTensor};

use crate::config::{
    HIDREAM_O1_BOI_TOKEN, HIDREAM_O1_CKPT_TENSORS, HIDREAM_O1_CLASS_NAME,
    HIDREAM_O1_COMPONENT_NAME, HIDREAM_O1_FIX_POINT, HIDREAM_O1_IM_END_TOKEN,
    HIDREAM_O1_IM_START_TOKEN, HIDREAM_O1_IMAGE_PAD_TOKEN, HIDREAM_O1_LOADED_TENSORS,
    HIDREAM_O1_TMS_TOKEN, HIDREAM_O1_UNUSED_LM_HEAD_KEY, HIDREAM_O1_VISION_END_TOKEN,
    HIDREAM_O1_VISION_START_TOKEN, HiDreamO1Config, HiDreamO1Model, hidream_o1_tensor_quantizable,
    looks_like_hidream_o1_component,
};
use crate::layout::{
    PlacedReference, build_interleaved_mrope_cos_sin, build_sequence, canvas_box,
    chw_to_patch_rows, condition_image, patch_rows_to_chw, prepare_layout, reference_size,
};
use crate::model::HiDreamO1Weights;
use crate::pipeline::{HiDreamO1GenerateParams, HiDreamO1Pipeline};
use crate::sampling::{
    DEV_TIMESTEPS, DevEulerSampler, FlashSampler, UniPCSampler, noise_stream, unipc_schedule,
};
use crate::vision::{fast_pos_embed_interpolate, preprocess_condition_images};

/// Minimal Qwen3-VL-compatible ByteLevel BPE `Tokenizer` with all HiDream-O1 special tokens
/// and small vocabulary (`<= 128`) matching `HiDreamO1Config::tiny_for_tests()`.
fn tiny_qwen3_vl_tokenizer() -> Tokenizer {
    let mut vocab = serde_json::Map::new();
    let base_tokens = [
        " ", "\n", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p",
        "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "Ċ", "Ġ", "user", "assistant", "cat",
        "dog", "red", "blue", "edit",
    ];
    for (idx, tok) in base_tokens.iter().enumerate() {
        vocab.insert((*tok).to_owned(), json!(idx));
    }
    let specials = [
        (HIDREAM_O1_IM_START_TOKEN, 100u32),
        (HIDREAM_O1_IM_END_TOKEN, 101),
        (HIDREAM_O1_VISION_START_TOKEN, 102),
        (HIDREAM_O1_VISION_END_TOKEN, 103),
        (HIDREAM_O1_IMAGE_PAD_TOKEN, 104),
        (HIDREAM_O1_BOI_TOKEN, 105),
        (HIDREAM_O1_TMS_TOKEN, 106),
    ];
    let added_tokens: Vec<Value> = specials
        .iter()
        .map(|(content, id)| {
            json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
    let doc = json!({
        "version": "1.0",
        "added_tokens": added_tokens,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": []
        }
    });
    Tokenizer::from_json_value(&doc).expect("valid tiny Qwen3-VL tokenizer")
}

fn synthetic_rgb(w: usize, h: usize, seed: u8) -> RgbImage {
    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            data.push(((x * 7 + y * 3 + seed as usize) % 256) as u8);
            data.push(((x * 5 + y * 11 + seed as usize * 3) % 256) as u8);
            data.push(((x * 13 + y * 2 + seed as usize * 5) % 256) as u8);
        }
    }
    RgbImage::new(w, h, data).expect("valid rgb image")
}

#[test]
fn manifest_matches_tensorfs_family_758_keys_and_skips_lm_head() {
    let family_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tensorfs-tools/families/hidream-o1.json");
    let raw = std::fs::read_to_string(&family_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", family_path.display()));
    let doc: Value = serde_json::from_str(&raw).expect("valid hidream-o1.json");
    let keys_arr = doc["components"]["model"]["keys"]
        .as_array()
        .expect("components.model.keys array");
    assert_eq!(keys_arr.len(), HIDREAM_O1_CKPT_TENSORS);

    let mut family_map: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for entry in keys_arr {
        let pair = entry.as_array().expect("key/shape pair");
        let k = pair[0].as_str().expect("tensor key").to_owned();
        let sh: Vec<u64> = pair[1]
            .as_array()
            .expect("shape array")
            .iter()
            .map(|v| v.as_u64().expect("u64 dim"))
            .collect();
        assert!(family_map.insert(k.clone(), sh).is_none(), "duplicate family key {k}");
    }
    assert!(
        family_map.contains_key(HIDREAM_O1_UNUSED_LM_HEAD_KEY),
        "family JSON must include unused lm_head.weight"
    );

    let model = HiDreamO1Model::full();
    assert_eq!(model.family(), "hidream-o1");
    assert_eq!(model.component_name(), HIDREAM_O1_COMPONENT_NAME);
    assert_eq!(model.class_names(), &[HIDREAM_O1_CLASS_NAME]);

    let expected = model.expected_tensors();
    assert_eq!(expected.len(), HIDREAM_O1_LOADED_TENSORS);

    let mut manifest_map: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    let mut quantizable_count = 0usize;
    for exp in &expected {
        assert!(
            manifest_map.insert(exp.key.clone(), exp.shape.clone()).is_none(),
            "duplicate manifest key {}",
            exp.key
        );
        assert_eq!(
            exp.quantizable,
            hidream_o1_tensor_quantizable(&exp.key),
            "quantizable mismatch on {}",
            exp.key
        );
        if exp.quantizable {
            quantizable_count += 1;
        }
    }
    // 36 layers * 4 projections (`q_proj`, `k_proj`, `gate_proj`, `up_proj`) = 144 quantizable keys.
    assert_eq!(quantizable_count, 36 * 4);
    assert!(!manifest_map.contains_key(HIDREAM_O1_UNUSED_LM_HEAD_KEY));

    // Exact 1:1 shape match against family JSON (minus unused `lm_head.weight`).
    for (k, sh) in &family_map {
        if k == HIDREAM_O1_UNUSED_LM_HEAD_KEY {
            continue;
        }
        let got = manifest_map
            .get(k)
            .unwrap_or_else(|| panic!("manifest missing required checkpoint key {k}"));
        assert_eq!(got, sh, "shape mismatch on key {k}");
    }
    let extra: Vec<&String> = manifest_map
        .keys()
        .filter(|k| !family_map.contains_key(*k))
        .collect();
    assert!(extra.is_empty(), "unexpected extra manifest keys: {extra:?}");

    // Group structure: embed_tokens (1) + visual (351) + denoise_heads (10) + 36 layers (396).
    let groups = model.block_groups();
    assert_eq!(groups.len(), 3 + 36);
    assert_eq!(groups[0].name, "embed_tokens");
    assert_eq!(groups[0].tensor_keys.len(), 1);
    assert_eq!(groups[1].name, "visual");
    assert_eq!(groups[1].tensor_keys.len(), 351);
    assert_eq!(groups[2].name, "denoise_heads");
    assert_eq!(groups[2].tensor_keys.len(), 10);
    for (i, g) in groups[3..].iter().enumerate() {
        assert_eq!(g.name, format!("language_model.layers.{i}"));
        assert_eq!(g.tensor_keys.len(), 11);
    }

    // Verify `looks_like_hidream_o1_component` & `from_component` round-trip cleanly.
    let tfs_tensors: Vec<TfsTensor> = family_map
        .iter()
        .map(|(k, sh)| TfsTensor {
            key: k.clone(),
            dtype: Dtype::BF16,
            shape: sh.clone(),
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: Dtype::BF16.byte_len(sh).unwrap(),
            }),
        })
        .collect();
    let comp = Component {
        name: HIDREAM_O1_COMPONENT_NAME.into(),
        class: ClassRef::new("transformers", "5.17.0", HIDREAM_O1_CLASS_NAME),
        config: Config::new(),
        tensors: tfs_tensors,
        assets: BTreeMap::new(),
        config_file: None,
    };
    assert!(looks_like_hidream_o1_component(&comp));
    let inferred = HiDreamO1Config::from_component(&comp).expect("infer canonical config");
    assert_eq!(inferred.text.hidden_size, 4096);
    assert_eq!(inferred.text.num_hidden_layers, 36);
    assert_eq!(inferred.text.num_attention_heads, 32);
    assert_eq!(inferred.text.num_key_value_heads, 8);
    assert_eq!(inferred.vision.depth, 27);
    assert_eq!(inferred.vision.deepstack_visual_indexes, vec![8, 16, 24]);
}

#[test]
fn samplers_unipc_flash_and_dev_euler_behave_accurately() {
    // 1. UniPC double-shifted schedule
    let (ts3, sig3) = unipc_schedule(50, 3.0);
    let (_ts1, sig1) = unipc_schedule(50, 1.0);
    assert_eq!(ts3.len(), 50);
    assert_eq!(sig3.len(), 51);
    assert_eq!(ts3[0], 999);
    assert_eq!(*sig3.last().unwrap(), 0.0);
    assert!(sig3.windows(2).all(|w| w[0] > w[1]));
    assert!(sig1.windows(2).all(|w| w[0] > w[1]));
    // Shift 3 stays higher than shift 1 in the interior.
    assert!(sig3[25] > sig1[25]);

    // Exact linear trajectory check for UniPC-bh2: if x_t = (1 - sigma) * x0 + sigma * eps,
    // then `flow = eps - x0 = (x_t - x0) / sigma`, so predicting exact `flow` recovers `x0`!
    let x0_true = [0.25_f32, -0.5, 0.75, -0.1];
    let eps = [1.0_f32, -1.5, 0.5, 2.0];
    let mut unipc = UniPCSampler::new(10, 3.0);
    let s0 = unipc.sigmas[0];
    let mut z: Vec<f32> = x0_true
        .iter()
        .zip(eps.iter())
        .map(|(&x0, &e)| (1.0 - s0) * x0 + s0 * e)
        .collect();
    for i in 0..unipc.timesteps.len() {
        let sigma = unipc.sigmas[i];
        let flow: Vec<f32> = z
            .iter()
            .zip(x0_true.iter())
            .map(|(&zv, &x0)| (zv - x0) / sigma)
            .collect();
        z = unipc.step(i, &flow, &z).unwrap();
    }
    for (got, want) in z.iter().zip(x0_true.iter()) {
        assert!(
            (got - want).abs() < 1e-4,
            "UniPC linear recovery mismatch: got {got}, want {want}"
        );
    }

    // 2. DevEuler on DEV_TIMESTEPS recovers exact x0 on linear flow.
    let euler = DevEulerSampler::dev_default();
    assert_eq!(euler.timesteps.len(), DEV_TIMESTEPS.len());
    let mut ze: Vec<f32> = x0_true
        .iter()
        .zip(eps.iter())
        .map(|(&x0, &e)| (1.0 - euler.sigmas[0]) * x0 + euler.sigmas[0] * e)
        .collect();
    for i in 0..euler.timesteps.len() {
        let sigma = euler.sigmas[i];
        let flow: Vec<f32> = ze
            .iter()
            .zip(x0_true.iter())
            .map(|(&zv, &x0)| (zv - x0) / sigma)
            .collect();
        ze = euler.step(i, &flow, &ze).unwrap();
    }
    for (got, want) in ze.iter().zip(x0_true.iter()) {
        assert!((got - want).abs() < 1e-4, "DevEuler mismatch: got {got}, want {want}");
    }

    // 3. Flash sampler reproducibility & final step (`following == 0.0 -> denoised == x0`).
    let flash = FlashSampler::dev_default();
    let mut rng_a = noise_stream(42);
    let mut rng_b = noise_stream(42);
    let sample = vec![1.0_f32; 64];
    let flow = vec![0.5_f32; 64];
    let out_a = flash.step(0, &flow, &sample, &mut rng_a).unwrap();
    let out_b = flash.step(0, &flow, &sample, &mut rng_b).unwrap();
    assert_eq!(out_a, out_b);
    let last_idx = flash.timesteps.len() - 1;
    let out_last = flash.step(last_idx, &flow, &sample, &mut rng_a).unwrap();
    let expected_x0 = 1.0 - 0.5 * flash.sigmas[last_idx];
    assert!((out_last[0] - expected_x0).abs() < 1e-5);

    // 4. One `torch_cpu(seed + 1)` stream draws the initial noise, then each Flash step's noise.
    let n = sample.len();
    let mut torch = Noise::torch_cpu(43);
    let (want_init, want_step) = (torch.randn_f32(n), torch.randn_f32(n));
    let mut stream = noise_stream(42);
    assert_eq!(stream.randn_f32(n), want_init);
    let unclipped = FlashSampler::new(&[500, 250], 1.0, 0.0);
    let out = unclipped.step(0, &flow, &sample, &mut stream).unwrap();
    for (k, &got) in out.iter().enumerate() {
        let denoised = sample[k] - flow[k] * 0.5;
        assert_eq!(got, 0.25 * want_step[k] + 0.75 * denoised);
    }
}

#[test]
fn layout_sizing_boxes_and_mrope_index_match_upstream() {
    // T2I default -> 4 MP -> 2048x2048
    let t2i = prepare_layout(&[], None, None, None, 32).unwrap();
    assert_eq!((t2i.width, t2i.height), (2048, 2048));
    assert!(t2i.references.is_empty());

    // Megapixels below 3.52 MP are clamped with a warning.
    let clamped = prepare_layout(&[], Some(16.0 / 9.0), Some(1.0), None, 32).unwrap();
    assert!(!clamped.warnings.is_empty());
    assert_eq!(clamped.width % 32, 0);
    assert_eq!(clamped.height % 32, 0);

    // Lone reference without aspect_ratio / megapixels -> `keep_original_aspect`.
    let lone_img = synthetic_rgb(640, 480, 1);
    let lone = prepare_layout(
        &[PlacedReference {
            image: lone_img,
            box_norm: None,
        }],
        None,
        None,
        None,
        32,
    )
    .unwrap();
    assert_eq!(lone.references.len(), 1);
    assert_eq!(lone.width, lone.references[0].width as u32);
    assert_eq!(lone.height, lone.references[0].height as u32);
    assert_eq!(lone.width % 32, 0);
    assert_eq!(lone.height % 32, 0);

    // Reference size tiers
    assert_eq!(reference_size(2048, 1), 2048);
    assert_eq!(reference_size(2048, 2), 1536);
    assert_eq!(reference_size(2048, 4), 1024);
    assert_eq!(reference_size(2048, 8), 768);
    assert_eq!(reference_size(2048, 9), 512);

    // Top-5 layout boxes: 6 boxes triggers warning, canvas appended as (N+1)-th reference,
    // and canvas has non-black drawn box pixels.
    let pics: Vec<PlacedReference> = (0..6)
        .map(|i| PlacedReference {
            image: synthetic_rgb(64, 64, i as u8),
            box_norm: Some([0.05 * (i as f64), 0.1, 0.25 + 0.1 * (i as f64), 0.5]),
        })
        .collect();
    let laid = prepare_layout(&pics, None, None, Some((128, 128)), 32).unwrap();
    assert!(laid.has_boxes);
    assert_eq!(laid.references.len(), 7); // 6 framed refs + 1 layout canvas
    let canvas = laid.references.last().unwrap();
    assert!(
        canvas.data.iter().any(|&b| b > 150),
        "layout canvas must contain bright drawn colored boxes (not clamped near-black)"
    );
    assert!(canvas_box([0.5, 0.5, 0.5, 0.5], 256, 256).is_none());

    // Patch pack/unpack round-trip
    let chw: Vec<f32> = (0..3 * 16 * 16).map(|i| (i as f32) * 0.01).collect();
    let rows = chw_to_patch_rows(&chw, 16, 16, 8).unwrap();
    let back = patch_rows_to_chw(&rows, 16, 16, 8).unwrap();
    assert_eq!(chw, back);

    // Sequence + M-RoPE `get_rope_index_fix_point`
    let tok = tiny_qwen3_vl_tokenizer();
    let seq_t2i = build_sequence(&tok, "red cat", &[], &[], 2, 2).unwrap();
    assert_eq!(seq_t2i.prefix_len, seq_t2i.ids.len() - 1);
    assert_eq!(seq_t2i.total_len(), seq_t2i.prefix_len + 1 + 4);
    // Target patches start at FIX_POINT = 4096.
    assert_eq!(seq_t2i.positions[0][seq_t2i.prefix_len + 1], HIDREAM_O1_FIX_POINT as i64);
    assert_eq!(seq_t2i.positions[1][seq_t2i.prefix_len + 1], HIDREAM_O1_FIX_POINT as i64);
    assert_eq!(seq_t2i.positions[2][seq_t2i.prefix_len + 1], HIDREAM_O1_FIX_POINT as i64);
    // Patch (1, 1) has t=4096, h=4097, w=4097.
    assert_eq!(seq_t2i.positions[0][seq_t2i.prefix_len + 4], HIDREAM_O1_FIX_POINT as i64);
    assert_eq!(seq_t2i.positions[1][seq_t2i.prefix_len + 4], HIDREAM_O1_FIX_POINT as i64 + 1);
    assert_eq!(seq_t2i.positions[2][seq_t2i.prefix_len + 4], HIDREAM_O1_FIX_POINT as i64 + 1);

    // With 1 reference (condition merged grid 2x2 = 4 tokens, ref patch grid 2x2 = 4 tokens):
    let seq_i2i = build_sequence(&tok, "edit dog", &[(1, 2, 2)], &[(2, 2)], 2, 2).unwrap();
    assert_eq!(seq_i2i.image_pad_runs.len(), 1);
    assert_eq!(seq_i2i.image_pad_runs[0].1, 4);
    assert_eq!(seq_i2i.total_len(), seq_i2i.prefix_len + 1 + 4 + 4);
    // Target still starts at FIX_POINT = 4096; ref starts at 4098 (max(target) + 1).
    assert_eq!(seq_i2i.positions[0][seq_i2i.prefix_len + 1], HIDREAM_O1_FIX_POINT as i64);
    assert_eq!(seq_i2i.positions[0][seq_i2i.prefix_len + 5], HIDREAM_O1_FIX_POINT as i64 + 2);

    // Interleaved M-RoPE table dimensions
    let tiny = HiDreamO1Config::tiny_for_tests();
    let (cos, sin) = build_interleaved_mrope_cos_sin(&tiny.text, &seq_i2i.positions).unwrap();
    assert_eq!(cos.len(), seq_i2i.total_len() * (tiny.text.head_dim / 2));
    assert_eq!(sin.len(), cos.len());
    assert!(cos.iter().all(|v| v.is_finite()) && sin.iter().all(|v| v.is_finite()));
}

#[test]
fn vision_tower_and_deepstack_forward_cpu() {
    let cfg = HiDreamO1Config::tiny_for_tests();
    let engine = Engine::cpu(SmArch::Sm90);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 7);
    let weights = HiDreamO1Weights::load(&cfg, &loader).unwrap();
    let vis_mod = weights.visual.as_ref().expect("visual loaded");

    // Two condition images: 16x16 (grid 4x4, merged 2x2=4) and 8x16 (grid 2x4, merged 1x2=2)
    let img1 = synthetic_rgb(16, 16, 1);
    let img2 = synthetic_rgb(16, 8, 2);
    let vi = preprocess_condition_images(&[img1, img2], &cfg.vision).unwrap();
    assert_eq!(vi.grid_thw, vec![(1, 4, 4), (1, 2, 4)]);
    assert_eq!(vi.merged_grids, vec![(1, 2, 2), (1, 1, 2)]);
    assert_eq!(vi.total_patches, 16 + 8);

    // Verify bilinear interpolation helper directly
    let table: Vec<f32> = (0..16 * cfg.vision.hidden_size)
        .map(|i| (i as f32) * 0.001)
        .collect();
    let interp = fast_pos_embed_interpolate(&table, 4, cfg.vision.hidden_size, 2, &vi.grid_thw)
        .unwrap();
    assert_eq!(interp.len(), vi.total_patches * cfg.vision.hidden_size);
    assert!(interp.iter().all(|v| v.is_finite()));

    let ctx = StepCtx::with_engine(engine, 16 * 1024 * 1024).unwrap();
    let out = vis_mod
        .with_pinned(&ctx, |v| v.forward(&ctx, &vi))
        .expect("vision forward");
    assert_eq!(out.pooler_output.shape(), &[6, cfg.text.hidden_size]);
    assert_eq!(
        out.deepstack_features.len(),
        cfg.vision.deepstack_visual_indexes.len()
    );
    let pool_f32 = ctx.to_host_f32(&out.pooler_output).unwrap();
    assert!(pool_f32.iter().all(|v| v.is_finite()));
    for ds in &out.deepstack_features {
        assert_eq!(ds.shape(), &[6, cfg.text.hidden_size]);
        let ds_f32 = ctx.to_host_f32(ds).unwrap();
        assert!(ds_f32.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn tiny_synthetic_end_to_end_t2i_edit_and_layout_boxes_cpu() {
    let cfg = HiDreamO1Config::tiny_for_tests();
    let tok = Arc::new(tiny_qwen3_vl_tokenizer());
    let engine = Engine::cpu(SmArch::Sm90);

    // 1. T2I Full (UniPC + CFG + guidance_interval) WITHOUT vision tower loaded!
    {
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 11);
        let weights = HiDreamO1Weights::load_without_vision(&cfg, &loader).unwrap();
        let mut pipe = HiDreamO1Pipeline::new(Arc::clone(&engine), weights, Arc::clone(&tok), false);
        assert!(!pipe.has_vision_loaded());

        let mut params = HiDreamO1GenerateParams::full("red cat", 42);
        params.explicit_size = Some((16, 16));
        params.steps = Some(3);
        params.guidance = Some(5.0);
        params.guidance_interval = true;

        let mut seen_steps = Vec::new();
        let out = pipe
            .generate(&params, |s, t| seen_steps.push((s, t)), || false)
            .expect("T2I full generate");
        assert!(!out.cancelled);
        assert!(!pipe.has_vision_loaded(), "T2I must never load vision tower");
        assert_eq!((out.width, out.height), (16, 16));
        assert_eq!(out.steps_executed, 3);
        assert_eq!(seen_steps, vec![(1, 3), (2, 3), (3, 3)]);
        assert_eq!(out.image.data.len(), 16 * 16 * 3);
        assert!(out.png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    // 2. Full synthetic pipeline with vision tower: 1-ref edit (Dev Euler) + multi-ref layout boxes (Full UniPC shift=1)
    let mut pipe =
        HiDreamO1Pipeline::synthetic(Arc::clone(&engine), cfg.clone(), Arc::clone(&tok), QuantLane::Bf16, 19, false)
            .unwrap();
    assert!(pipe.has_vision_loaded());

    // 2a. 1-ref edit on Dev (Euler sampler, exercises vision tower + DeepStack injection).
    // Verify condition_image helper on small step first.
    let cond_test = condition_image(&synthetic_rgb(16, 16, 5), 1, 8).unwrap();
    assert_eq!(cond_test.width % 8, 0);
    assert_eq!(cond_test.height % 8, 0);

    let mut edit_params = HiDreamO1GenerateParams::full("edit dog", 7);
    edit_params.explicit_size = Some((16, 16));
    edit_params.steps = Some(2);
    edit_params.guidance = Some(1.0); // no CFG branch
    edit_params.pictures = vec![PlacedReference {
        image: synthetic_rgb(16, 16, 3),
        box_norm: None,
    }];
    let out_edit = pipe
        .generate(&edit_params, |_, _| {}, || false)
        .expect("1-ref edit generate");
    assert!(!out_edit.cancelled);
    assert_eq!((out_edit.width, out_edit.height), (16, 16));
    assert_eq!(out_edit.steps_executed, 2);

    // 2b. Multi-ref + layout boxes (Full UniPC shift=1 + CFG + canvas reference).
    let mut box_params = HiDreamO1GenerateParams::full("cat and dog", 9);
    box_params.explicit_size = Some((32, 32));
    box_params.steps = Some(2);
    box_params.guidance = Some(3.0);
    box_params.pictures = vec![
        PlacedReference {
            image: synthetic_rgb(16, 16, 1),
            box_norm: Some([0.0, 0.0, 0.5, 1.0]),
        },
        PlacedReference {
            image: synthetic_rgb(16, 16, 2),
            box_norm: Some([0.5, 0.0, 1.0, 1.0]),
        },
    ];
    let out_box = pipe
        .generate(&box_params, |_, _| {}, || false)
        .expect("multi-ref boxed generate");
    assert!(!out_box.cancelled);
    assert_eq!((out_box.width, out_box.height), (32, 32));
    assert_eq!(out_box.steps_executed, 2);

    // 2c. Cancellation short-circuits cleanly.
    let out_cancel = pipe
        .generate(&edit_params, |_, _| {}, || true)
        .expect("cancelled generate");
    assert!(out_cancel.cancelled);
    assert_eq!(out_cancel.steps_executed, 0);

    // 3. CFG branch StepGraphs carry distinct `slot_namespace` values (prevents CUDA slot collision).
    let cfg_graphs = crate::pipeline::make_branch_step_graphs(true, 2);
    assert_eq!(cfg_graphs.len(), 2);
    assert_eq!(cfg_graphs[0].slot_namespace(), 0);
    assert_eq!(cfg_graphs[1].slot_namespace(), 1);
    assert_ne!(cfg_graphs[0].slot_namespace(), cfg_graphs[1].slot_namespace());

    // Suppress unused BTreeSet warning if not used elsewhere
    let _: BTreeSet<usize> = BTreeSet::new();
}

#[test]
fn area_resize_preserves_bright_constant_rgb_values() {
    // Regression test for bicubic resize normalization: `resize_bicubic_interleaved_f32` expects
    // `[0.0, 1.0]` normalized floats and clamps output to `[0.0, 1.0]`; passing unnormalized
    // `0..=255` floats collapsed every bright pixel to `RGB(1, 1, 1)`.
    let expected = [200u8, 120u8, 40u8];
    let mut data = Vec::with_capacity(64 * 64 * 3);
    for _ in 0..(64 * 64) {
        data.extend_from_slice(&expected);
    }
    let src = RgbImage::new(64, 64, data).unwrap();
    let resized = crate::area_resize(&src, 128.0, 32).unwrap();
    assert_eq!((resized.width, resized.height), (128, 128));
    for (px_idx, px) in resized.data.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            let diff = i16::from(px[c]) - i16::from(expected[c]);
            assert!(
                diff.abs() <= 1,
                "pixel {px_idx} channel {c} drifted: got {}, expected {} (±1)",
                px[c],
                expected[c]
            );
        }
    }
}
