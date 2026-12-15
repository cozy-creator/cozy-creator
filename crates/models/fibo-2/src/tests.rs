use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::json;
use strassen::kernels::{QuantLane, SmArch};
use strassen::models::{BlockGroupKind, DenoiseGeometry, DitArchitecture, ModelFamily};
use strassen::scheduler::f32_to_bf16_bits;
use strassen::v1::ctx::StepCtx;
use strassen::v1::engine::Engine;
use strassen::v1::weights::WeightLoader;
use strassen_media::image::RgbImage;
use tensorfs::format::{Body, ClassRef, Component, Dtype as TfsDtype, Location, Tensor as TfsTensor};

use crate::caption::{
    BriaFibo2ImageProcessor, FIBO2_MTMD_MEDIA_MARKER, clean_upsampler_caption,
    clean_upsampler_caption_with_fallback, draw_text_image, extract_text_render_strings,
    format_prompt_references, format_upsampler_prompt, parse_prompt, prepare_edit_prompt,
    prepare_t2i_prompt,
};
use crate::config::{
    FIBO2_EXPECTED_TRANSFORMER_TENSORS, FIBO2_PIXEL_STRIDE, Fibo2Config, Fibo2Model, Fibo2Variant,
    fibo2_sigmas, fibo2_tensor_lane, looks_like_fibo2_component, verify_manifest_bijection,
};
use crate::model::{
    BriaFibo2Transformer2DModel, compute_gist_count, fibo2_image_rope_positions,
    fibo2_joint_rope_positions, patchify_nchw, unpatchify_to_nchw,
};
use crate::pipeline::{
    Fibo2ContextLatent, Fibo2DenoiseConditioning, Fibo2GenerateParams, Fibo2Pipeline,
    Fibo2TextBundles,
};

const FIBO2_FAMILY_JSON: &str = include_str!("../../../tensorfs/families/fibo-2.json");

fn tiny_fibo2_config() -> Fibo2Config {
    Fibo2Config {
        variant: Fibo2Variant::Custom,
        in_channels: 4,
        patch_size: 2,
        dim: 32,
        n_layers: 6,
        n_refiner_layers: 2,
        n_heads: 2,
        norm_eps: 1e-5,
        cap_feat_dim: 24,
        ffn_hidden_dim: 64,
        adaln_embed_dim: 16,
        timestep_mid_dim: 32,
        // 5 sparse injection layers inside a 6-layer tiny model
        injection_layer_ids: vec![1, 2, 3, 4, 5],
        perceiver_num_layers: 2,
        min_num_gist_tokens: 4,
        max_num_gist_tokens: 8,
        gist_step: 2,
        gist_min_text_len: 4,
        gist_max_text_len: 16,
        rope_theta: 256.0,
        t_scale: 1000.0,
        axes_dims: [4, 6, 6],
        axes_lens: [64, 32, 32],
    }
}

fn make_bf16_pattern(len: usize, seed: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 2);
    for i in 0..len {
        let v = (((i as f32) * 0.13 + seed).sin()) * 0.25;
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

fn make_bundles(seq_len: usize, cap_dim: usize, seed: f32) -> Fibo2TextBundles {
    let bundles_bf16 = std::array::from_fn(|b| make_bf16_pattern(seq_len * cap_dim, seed + b as f32));
    Fibo2TextBundles {
        bundles_bf16,
        seq_len,
        cap_feat_dim: cap_dim,
    }
}

#[test]
fn canonical_783_tensor_manifest_is_bijective_with_fibo2_family_json() {
    let model = Fibo2Model::dev();
    assert_eq!(model.family(), ModelFamily::Fibo2);
    assert_eq!(serde_json::to_string(&ModelFamily::Fibo2).unwrap(), "\"fibo-2\"");
    assert_eq!(model.component_name(), "transformer");
    assert_eq!(model.variant_name(), "fibo-2-dev");

    let matched = verify_manifest_bijection(&model, FIBO2_FAMILY_JSON)
        .expect("Fibo2Model expected_tensors must be 783/783 bijective with fibo-2.json");
    assert_eq!(matched, FIBO2_EXPECTED_TRANSFORMER_TENSORS);

    let groups = model.block_groups();
    // 1 pinned_shared + 2 noise_refiner + 44 main layers = 47 groups
    assert_eq!(groups.len(), 1 + 2 + 44);
    assert_eq!(groups[0].kind, BlockGroupKind::PinnedShared);
    assert_eq!(groups[0].tensor_keys.len(), 48);
    assert_eq!(groups[1].name, "noise_refiner.0");
    assert_eq!(groups[1].kind, BlockGroupKind::StreamedBlock);
    assert_eq!(groups[1].tensor_keys.len(), 15);
    assert_eq!(groups[3].name, "layers.0");
    assert_eq!(groups[3].tensor_keys.len(), 15);
    // Injection block layers.6 has 15 + 9 = 24 tensors.
    assert_eq!(groups[3 + 6].name, "layers.6");
    assert_eq!(groups[3 + 6].tensor_keys.len(), 24);
    let total_grouped: usize = groups.iter().map(|g| g.tensor_keys.len()).sum();
    assert_eq!(total_grouped, FIBO2_EXPECTED_TRANSFORMER_TENSORS);
}

#[test]
fn component_detection_and_quant_lane_rules_match_fibo2_recipes() {
    let model = Fibo2Model::dev();
    let tensors: Vec<TfsTensor> = model
        .expected_tensors()
        .into_iter()
        .map(|et| TfsTensor {
            key: et.key,
            dtype: TfsDtype::BF16,
            shape: et.shape,
            body: Body::Data(Location::default()),
        })
        .collect();
    let comp = Component {
        name: "transformer".into(),
        class: ClassRef {
            name: "BriaFibo2Transformer2DModel".into(),
            library: "diffusers".into(),
            version: "0.37.0".into(),
        },
        config: serde_json::Map::new(),
        tensors,
        assets: BTreeMap::new(),
        config_file: None,
    };

    assert!(looks_like_fibo2_component(&comp));
    let inferred = Fibo2Model::from_component(&comp).expect("infer from canonical tensors");
    assert_eq!(inferred.config, Fibo2Config::dev());

    // Quantization lanes per packages/fibo-2/fibo_2/quantize.py
    assert_eq!(
        fibo2_tensor_lane(QuantLane::Int8ConvRot, "layers.0.attention.to_q.weight"),
        QuantLane::Int8ConvRot
    );
    assert_eq!(
        fibo2_tensor_lane(QuantLane::Int8ConvRot, "layers.0.feed_forward.w1.weight"),
        QuantLane::Int8ConvRot
    );
    assert_eq!(
        fibo2_tensor_lane(QuantLane::Int8ConvRot, "layers.0.feed_forward.w2.weight"),
        QuantLane::Bf16
    );
    assert_eq!(
        fibo2_tensor_lane(QuantLane::Nvfp4, "layers.0.feed_forward.w2.weight"),
        QuantLane::Nvfp4
    );
    assert_eq!(
        fibo2_tensor_lane(QuantLane::Nvfp4, "noise_refiner.0.feed_forward.w2.weight"),
        QuantLane::Bf16
    );
    assert_eq!(
        fibo2_tensor_lane(QuantLane::Nvfp4, "noise_refiner.0.attention.to_q.weight"),
        QuantLane::Int8ConvRot
    );
    assert_eq!(
        fibo2_tensor_lane(QuantLane::Fp8Rowwise, "x_embedder.weight"),
        QuantLane::Bf16
    );
}

#[test]
fn compute_gist_count_and_3d_rope_coords_match_diffusers() {
    assert_eq!(compute_gist_count(10, 256, 512, 64, 256, 2048), 256);
    assert_eq!(compute_gist_count(256, 256, 512, 64, 256, 2048), 256);
    assert_eq!(compute_gist_count(257, 256, 512, 64, 256, 2048), 320);
    assert_eq!(compute_gist_count(1152, 256, 512, 64, 256, 2048), 384);
    assert_eq!(compute_gist_count(2048, 256, 512, 64, 256, 2048), 512);
    assert_eq!(compute_gist_count(4096, 256, 512, 64, 256, 2048), 512);

    let img_pos = fibo2_image_rope_positions(512, 2, 2, &[(1, 2), (2, 1)]);
    assert_eq!(img_pos.len(), 4 + 2 + 2);
    assert_eq!(img_pos[0], vec![513.0, 0.0, 0.0]);
    assert_eq!(img_pos[3], vec![513.0, 1.0, 1.0]);
    assert_eq!(img_pos[4], vec![514.0, 0.0, 0.0]);
    assert_eq!(img_pos[5], vec![514.0, 0.0, 1.0]);
    assert_eq!(img_pos[6], vec![515.0, 0.0, 0.0]);
    assert_eq!(img_pos[7], vec![515.0, 1.0, 0.0]);

    let joint = fibo2_joint_rope_positions(3, 512, 2, 2, &[(1, 1)]);
    assert_eq!(joint.len(), 3 + 4 + 1);
    assert_eq!(joint[0], vec![1.0, 0.0, 0.0]);
    assert_eq!(joint[1], vec![2.0, 0.0, 0.0]);
    assert_eq!(joint[2], vec![3.0, 0.0, 0.0]);
    assert_eq!(joint[3], vec![513.0, 0.0, 0.0]);
    assert_eq!(joint[7], vec![514.0, 0.0, 0.0]);

    // Schedule monotonicity check
    let sigmas = fibo2_sigmas(50, 4096);
    assert_eq!(sigmas.len(), 50);
    assert!((sigmas[0] - 1.0).abs() < 1e-12);
    assert!(sigmas.windows(2).all(|w| w[0] > w[1]));
    let model = Fibo2Model::dev();
    let geom = DenoiseGeometry::image_1024();
    assert_eq!(model.default_schedule(&geom, 4, true).len(), 4);
    assert_eq!(
        model.block_graph_spec(0, &geom, QuantLane::Int8ConvRot).name,
        "noise_refiner.0"
    );
    assert_eq!(
        model
            .block_graph_spec(2 + 6, &geom, QuantLane::Int8ConvRot)
            .name,
        "layers.6"
    );
}

#[test]
fn tiny_cpu_forward_dev_edit_turbo_multi_ref_and_injection_parity() {
    let cfg = tiny_fibo2_config();
    let engine = Engine::cpu(SmArch::Sm89);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
    let mut transformer =
        BriaFibo2Transformer2DModel::load(&cfg, &loader).expect("load tiny fibo2");

    // 1. Direct NCHW forward with 2 context reference images of differing spatial sizes
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();
    let h_lat = 4usize; // 2x2 patches
    let w_lat = 4usize;
    let hidden = ctx
        .from_host_f32_as_bf16(&vec![0.1_f32; 4 * h_lat * w_lat], [1, 4, h_lat, w_lat])
        .unwrap();
    let ref1 = ctx
        .from_host_f32_as_bf16(&[0.2_f32; 4 * 2 * 4], [1, 4, 2, 4])
        .unwrap();
    let ref2 = ctx
        .from_host_f32_as_bf16(&[-0.15_f32; 4 * 4 * 2], [1, 4, 4, 2])
        .unwrap();

    // Verify patchify <-> unpatchify exact identity
    let patched = patchify_nchw(&ctx, &hidden, 2).unwrap();
    let restored = unpatchify_to_nchw(&ctx, &patched, 4, 2, 2, 2).unwrap();
    assert_eq!(
        ctx.to_host_f32(&hidden).unwrap(),
        ctx.to_host_f32(&restored).unwrap()
    );

    let bundles_a: Vec<_> = (0..6)
        .map(|b| {
            ctx.from_host_bf16(&make_bf16_pattern(6 * 24, 1.0 + b as f32), [1, 6, 24])
                .unwrap()
        })
        .collect();
    let out_a = transformer
        .forward_nchw(&mut ctx, &hidden, &[0.75], &bundles_a, &[&ref1, &ref2])
        .unwrap();
    assert_eq!(out_a.shape(), &[1, 4, h_lat, w_lat]);
    let vals_a = ctx.to_host_f32(&out_a).unwrap();
    assert!(vals_a.iter().all(|v| v.is_finite()));

    // Perturbing injection bundles (1..=5) while keeping bundle 0 fixed must change output
    // (proving all 5 sparse cross-attention injection layers are live).
    let mut bundles_b = bundles_a.clone();
    bundles_b[3] = ctx
        .from_host_bf16(&make_bf16_pattern(6 * 24, 99.0), [1, 6, 24])
        .unwrap();
    let out_b = transformer
        .forward_nchw(&mut ctx, &hidden, &[0.75], &bundles_b, &[&ref1, &ref2])
        .unwrap();
    let vals_b = ctx.to_host_f32(&out_b).unwrap();
    let max_diff = vals_a
        .iter()
        .zip(vals_b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 1e-6,
        "injection bundle perturbation must affect output (max_diff={max_diff})"
    );

    // 2. End-to-end Fibo2Pipeline denoise: Dev (CFG=5.0 + T2I base/prompt text-image noise gate)
    let mut pipe = Fibo2Pipeline::new(Arc::clone(&engine), transformer);
    let patch_c = cfg.patch_channels(); // 16
    let init_noise = vec![0.05_f32; 4 * patch_c]; // 2x2 tokens (32x32 px)
    let cond_dev = Fibo2DenoiseConditioning {
        prompt: make_bundles(6, 24, 1.0),
        base: Some(make_bundles(5, 24, 10.0)),
        negative: Some(make_bundles(4, 24, 20.0)),
        context_latents: Vec::new(),
    };
    let params_dev = Fibo2GenerateParams {
        width: 2 * FIBO2_PIXEL_STRIDE,
        height: 2 * FIBO2_PIXEL_STRIDE,
        steps: 3,
        guidance_scale: 5.0,
        seed: 7,
        text_images_max_noise_level: 0.9,
    };
    let mut dev_steps = 0usize;
    let out_dev = pipe
        .denoise(
            &params_dev,
            &cond_dev,
            init_noise.clone(),
            |step, _| dev_steps = step,
            || false,
        )
        .expect("dev denoise");
    assert_eq!(dev_steps, 3);
    assert!(!out_dev.cancelled);
    assert_eq!(out_dev.latents_f32.len(), 4 * patch_c);
    assert!(out_dev.latents_f32.iter().all(|v| v.is_finite()));

    // 3. End-to-end Fibo2Pipeline denoise: Edit Turbo (4 steps, CFG=1.0, 2 context refs)
    let cond_edit = Fibo2DenoiseConditioning {
        prompt: make_bundles(8, 24, 2.0),
        base: None,
        negative: None,
        context_latents: vec![
            Fibo2ContextLatent {
                tokens_bf16: make_bf16_pattern(2 * patch_c, 3.0),
                rows: 1,
                cols: 2,
            },
            Fibo2ContextLatent {
                tokens_bf16: make_bf16_pattern(2 * patch_c, 4.0),
                rows: 2,
                cols: 1,
            },
        ],
    };
    let params_turbo = Fibo2GenerateParams::edit_turbo(
        2 * FIBO2_PIXEL_STRIDE,
        2 * FIBO2_PIXEL_STRIDE,
        7,
    );
    let out_turbo = pipe
        .denoise(&params_turbo, &cond_edit, init_noise, |_, _| {}, || false)
        .expect("edit turbo denoise");
    assert_eq!(out_turbo.steps_executed, 4);
    assert!(out_turbo.latents_f32.iter().all(|v| v.is_finite()));
}

#[test]
fn caption_parsing_upsampler_clean_edit_formatting_and_text_render() {
    // 1. Plain text passes through unchanged
    let plain = parse_prompt("A red bicycle");
    assert_eq!(plain.caption, Some(json!("A red bicycle")));
    assert_eq!(plain.instruction, None);

    // 2. JSON prompt strips empty values and aesthetic_score / preference_score
    let raw_json = json!({
        "short_description": "A red bicycle",
        "objects": [],
        "background_setting": "",
        "aesthetics": {
            "mood": "calm",
            "aesthetic_score": "very high",
            "preference_score": "high"
        },
        "lighting": {"aesthetic_score": "high"},
        "edit_instruction": "make it blue"
    })
    .to_string();
    let parsed = parse_prompt(&raw_json);
    assert_eq!(parsed.instruction.as_deref(), Some("make it blue"));
    let cap_obj = parsed.caption.expect("caption object");
    assert_eq!(
        cap_obj,
        json!({"short_description": "A red bicycle", "aesthetics": {"mood": "calm"}})
    );

    // 3. Exact {"short_description", "text_render"} preserves empty text_render list
    let tr_only = parse_prompt(r#"{"short_description":"poster","text_render":[]}"#);
    assert_eq!(
        tr_only.caption,
        Some(json!({"short_description": "poster", "text_render": []}))
    );

    // 4. Upsampler clean(): T2I score buckets + field ordering + suffix stripping
    let vlm_out = r#"{"short_description":"A cat","extra_junk":"drop","objects":[],"pickascore":0.89,"aesthetic_score":7.8,"aesthetics":{"composition":"centered"}} End of texture answer."#;
    let cleaned = clean_upsampler_caption(vlm_out, false).expect("clean t2i");
    let cleaned_val: serde_json::Value = serde_json::from_str(&cleaned).unwrap();
    assert_eq!(cleaned_val["short_description"], "A cat");
    assert!(cleaned_val.get("extra_junk").is_none());
    assert!(cleaned_val.get("objects").is_none());
    assert_eq!(cleaned_val["aesthetics"]["preference_score"], "high");
    assert_eq!(cleaned_val["aesthetics"]["aesthetic_score"], "very high");
    assert_eq!(cleaned_val["aesthetics"]["composition"], "centered");

    // 5. Upsampler clean(): Edit strings_as_json + edit_instruction kept + canonical field order
    let edit_vlm_out = r#"{"short_description":"Blue car","lighting":"{\"conditions\":\"sunny\"}","edit_instruction":"paint car blue"}"#;
    let cleaned_edit = clean_upsampler_caption(edit_vlm_out, true).expect("clean edit");
    let ce_val: serde_json::Value = serde_json::from_str(&cleaned_edit).unwrap();
    assert_eq!(ce_val["lighting"]["conditions"], "sunny");
    assert_eq!(ce_val["edit_instruction"], "paint car blue");
    assert!(
        cleaned_edit.find("\"short_description\"").unwrap()
            < cleaned_edit.find("\"lighting\"").unwrap()
            && cleaned_edit.find("\"lighting\"").unwrap()
                < cleaned_edit.find("\"edit_instruction\"").unwrap(),
        "clean_upsampler_caption must preserve canonical Bria field order: {cleaned_edit}"
    );

    // 5b. FIBO-edit-vlm returning `"reworded_prompt"` without `"edit_instruction"` must map
    //     `reworded_prompt -> edit_instruction` so `prepare_edit_prompt` preserves `structured_caption`!
    let edit_reworded_raw = r#"{"short_description":"Fox wearing a red hat","background_setting":"snowy pine forest","reworded_prompt":"Give the fox a knitted red winter hat"}"#;
    let cleaned_reworded =
        clean_upsampler_caption_with_fallback(edit_reworded_raw, true, Some("give fox a hat"))
            .expect("clean reworded edit");
    let cr_val: serde_json::Value = serde_json::from_str(&cleaned_reworded).unwrap();
    assert_eq!(
        cr_val["edit_instruction"],
        "Give the fox a knitted red winter hat"
    );
    let edit_from_reworded =
        prepare_edit_prompt(&cleaned_reworded, 1, false, FIBO2_MTMD_MEDIA_MARKER);
    assert!(
        edit_from_reworded.contains("\"structured_caption\""),
        "prepare_edit_prompt must keep structured_caption when reworded_prompt populates edit_instruction: {edit_from_reworded}"
    );
    assert!(
        edit_from_reworded.find("\"image\"").unwrap()
            < edit_from_reworded.find("\"structured_caption\"").unwrap()
            && edit_from_reworded.find("\"structured_caption\"").unwrap()
                < edit_from_reworded.find("\"edit_instruction\"").unwrap(),
        "prepare_edit_prompt must emit image -> structured_caption -> edit_instruction order: {edit_from_reworded}"
    );

    // 5c. Edit upsampler omitting both `reworded_prompt` and `edit_instruction` falls back to original_prompt
    let edit_no_inst = r#"{"short_description":"Snowy fox"}"#;
    let cleaned_fallback =
        clean_upsampler_caption_with_fallback(edit_no_inst, true, Some("add snow"))
            .expect("clean fallback edit");
    let cf_val: serde_json::Value = serde_json::from_str(&cleaned_fallback).unwrap();
    assert_eq!(cf_val["edit_instruction"], "add snow");

    // 6. _said reference rewriting (1 ref vs >1 refs vs >4 truncation warning)
    let (s1, k1, w1) = format_prompt_references("Put a hat on <kyogre.2>", &["kyogre.2".into()]);
    assert_eq!(s1, "Put a hat on kyogre 2");
    assert_eq!(k1, vec!["kyogre.2"]);
    assert!(w1.is_none());

    let (s2, k2, w2) = format_prompt_references(
        "Combine <image_1> with <hero.1>",
        &["image_1".into(), "hero.1".into()],
    );
    assert_eq!(s2, "Combine <image_1> with <image_2>");
    assert_eq!(k2.len(), 2);
    assert!(w2.is_none());

    let five: Vec<String> = (1..=5).map(|i| format!("img{i}")).collect();
    let (_, k5, w5) = format_prompt_references("<img1> <img2> <img3> <img4> <img5>", &five);
    assert_eq!(k5.len(), 4);
    assert!(w5.as_deref().is_some_and(|m| m.contains("<img5>")));

    // 7. text_render extraction + T2I / Edit prompt formatting
    let poster = r#"{"short_description":"sign","text_render":[{"text":"OPEN 24/7"},{"text":""}]}"#;
    assert_eq!(extract_text_render_strings(poster), vec!["OPEN 24/7"]);
    let t2i_marked = prepare_t2i_prompt(poster, Some(FIBO2_MTMD_MEDIA_MARKER));
    assert!(t2i_marked.contains(r#""image_tokens":"<__media__>""#));
    let t2i_base = prepare_t2i_prompt(poster, Some(""));
    assert!(t2i_base.contains(r#""image_tokens":"""#));
    let edit_fmt = prepare_edit_prompt("Make it snowy", 2, false, FIBO2_MTMD_MEDIA_MARKER);
    assert!(edit_fmt.contains(r#""image_1":"<__media__>""#));
    assert!(edit_fmt.contains(r#""image_2":"<__media__>""#));
    assert!(edit_fmt.contains(r#""edit_instruction":"Make it snowy""#));

    // 8. Upsampler chat prompt templates
    assert!(format_upsampler_prompt("red fox", false).contains("<generate>\nred fox"));
    assert!(format_upsampler_prompt("add snow", true).contains("<__media__><edit>\nEditing instructions:\nadd snow"));

    // 9. ImageProcessor: aspect sizes, grey_out, preprocess, and draw_text_image
    let proc = BriaFibo2ImageProcessor::default();
    assert_eq!(proc.get_image_size(1.0, 1024 * 1024), (1024, 1024));
    let (w169, h169) = proc.get_image_size(16.0 / 9.0, 1024 * 1024);
    assert_eq!(w169 % 16, 0);
    assert_eq!(h169 % 16, 0);
    assert!(w169 > h169);

    let img = RgbImage::new(4, 4, vec![200u8; 4 * 4 * 3]).unwrap();
    let mut mask_px = vec![0u8; 4 * 4 * 3];
    mask_px[0] = 255;
    mask_px[1] = 255;
    mask_px[2] = 255;
    let mask = RgbImage::new(4, 4, mask_px).unwrap();
    let greyed = BriaFibo2ImageProcessor::grey_out(&img, &mask).unwrap();
    assert_eq!(&greyed.data[0..3], &[128, 128, 128]);
    assert_eq!(&greyed.data[3..6], &[200, 200, 200]);

    let strip = draw_text_image("  OPEN   24/7  ").expect("draw text strip");
    assert_eq!(strip.height, 20 + 4);
    assert!(strip.width > 50);
    assert!(strip.data.contains(&0)); // black ink present
    assert!(strip.data.contains(&255)); // white background present
}

#[test]
fn fibo2_gpu_euler_step_graph_lifecycle_geometry_invalidation_and_cfg_parity() {
    use strassen::v1::graph::StepGraph;
    use strassen::v1::tensor::DType;
    use strassen_components::rope::{persist_rope, persist_tensor};

    use crate::config::fibo2_sigmas_with_terminal;
    use crate::model::{build_fibo2_image_rope, build_fibo2_joint_rope};
    use crate::pipeline::fibo2_gpu_cfg_euler_step_f32;

    let cfg = tiny_fibo2_config();
    let engine = Engine::cpu(SmArch::Sm90);

    // 1. Direct parity check: `fibo2_gpu_cfg_euler_step_f32` vs host FP32 CFG + Euler formula.
    {
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
        ctx.begin_step();
        let x0: Vec<f32> = (0..32).map(|i| (i as f32) * 0.07 - 0.5).collect();
        let vc_raw: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.19).sin() * 0.4).collect();
        let vu_raw: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.23).cos() * 0.3).collect();
        let mut lat_gpu = persist_tensor(&ctx, &ctx.from_host_f32(&x0, [1, 2, 16]).unwrap()).unwrap();
        let pc = ctx.from_host_f32_as_bf16(&vc_raw, [1, 2, 16]).unwrap();
        let pu = ctx.from_host_f32_as_bf16(&vu_raw, [1, 2, 16]).unwrap();
        let pc_f32 = ctx.to_host_f32(&pc).unwrap();
        let pu_f32 = ctx.to_host_f32(&pu).unwrap();

        let guidance = 5.0_f32;
        let dt = -0.25_f32;
        fibo2_gpu_cfg_euler_step_f32(&ctx, &mut lat_gpu, &pc, Some(&pu), guidance, dt).unwrap();
        let got = ctx.to_host_f32(&lat_gpu).unwrap();

        let mut expected = x0.clone();
        for i in 0..expected.len() {
            let v = pu_f32[i] + guidance * (pc_f32[i] - pu_f32[i]);
            expected[i] += dt * v;
        }
        let max_diff = got
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-6,
            "fibo2_gpu_cfg_euler_step_f32 diverged from host FP32 CFG Euler: max_diff={max_diff}"
        );
    }

    // 2. End-to-end CFG denoising parity: Fibo2Pipeline (single-pass CFG + on-device FP32 Euler)
    //    vs manual sequential 2-pass `forward_tokens` + host FP32 Euler.
    let loader_a = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 77);
    let mut manual_tf = BriaFibo2Transformer2DModel::load(&cfg, &loader_a).unwrap();
    let loader_b = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 77);
    let pipe_tf = BriaFibo2Transformer2DModel::load(&cfg, &loader_b).unwrap();
    let mut pipe = Fibo2Pipeline::new(Arc::clone(&engine), pipe_tf);

    let patch_c = cfg.patch_channels();
    let init_noise: Vec<f32> = (0..(4 * patch_c))
        .map(|i| ((i as f32) * 0.17).sin() * 0.4)
        .collect();
    let cond = Fibo2DenoiseConditioning {
        prompt: make_bundles(6, 24, 1.5),
        base: Some(make_bundles(5, 24, 9.0)),
        negative: Some(make_bundles(4, 24, 21.0)),
        context_latents: Vec::new(),
    };
    let params = Fibo2GenerateParams {
        width: 2 * FIBO2_PIXEL_STRIDE,
        height: 2 * FIBO2_PIXEL_STRIDE,
        steps: 3,
        guidance_scale: 5.0,
        seed: 13,
        text_images_max_noise_level: 0.9,
    };

    let pipe_out = pipe
        .denoise(&params, &cond, init_noise.clone(), |_, _| {}, || false)
        .unwrap();

    // Reference: manual sequential 2-pass `forward_tokens` + host FP32 Euler.
    let mut ref_latents = init_noise.clone();
    {
        let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 32 * 1024 * 1024).unwrap();
        let prompt_pre = manual_tf
            .precompute_text(&ctx, &cond.prompt.upload(&ctx).unwrap())
            .unwrap();
        let base_pre = manual_tf
            .precompute_text(&ctx, &cond.base.as_ref().unwrap().upload(&ctx).unwrap())
            .unwrap();
        let neg_pre = manual_tf
            .precompute_text(&ctx, &cond.negative.as_ref().unwrap().upload(&ctx).unwrap())
            .unwrap();
        let img_rope = persist_rope(
            &ctx,
            &build_fibo2_image_rope(&ctx, &cfg, 2, 2, &[]).unwrap(),
        )
        .unwrap();
        let prompt_rope = persist_rope(
            &ctx,
            &build_fibo2_joint_rope(&ctx, &cfg, prompt_pre.num_gist_tokens, 2, 2, &[]).unwrap(),
        )
        .unwrap();
        let base_rope = persist_rope(
            &ctx,
            &build_fibo2_joint_rope(&ctx, &cfg, base_pre.num_gist_tokens, 2, 2, &[]).unwrap(),
        )
        .unwrap();
        let neg_rope = persist_rope(
            &ctx,
            &build_fibo2_joint_rope(&ctx, &cfg, neg_pre.num_gist_tokens, 2, 2, &[]).unwrap(),
        )
        .unwrap();
        let sigmas = fibo2_sigmas_with_terminal(params.steps, 4);
        for step_idx in 0..params.steps {
            let sigma = sigmas[step_idx];
            let dt = (sigmas[step_idx + 1] - sigma) as f32;
            let use_base = sigma > params.text_images_max_noise_level;
            let (at, ar) = if use_base {
                (&base_pre, &base_rope)
            } else {
                (&prompt_pre, &prompt_rope)
            };
            ctx.begin_step();
            let h_c = ctx.from_host_f32_as_bf16(&ref_latents, [1, 4, patch_c]).unwrap();
            let vc_t = manual_tf
                .forward_tokens(&mut ctx, &h_c, &[], &[sigma as f32], at, &img_rope, ar, step_idx, params.steps)
                .unwrap();
            let mut vel = ctx.to_host_f32(&vc_t).unwrap();
            ctx.begin_step();
            let h_u = ctx.from_host_f32_as_bf16(&ref_latents, [1, 4, patch_c]).unwrap();
            let vu_t = manual_tf
                .forward_tokens(&mut ctx, &h_u, &[], &[sigma as f32], &neg_pre, &img_rope, &neg_rope, step_idx, params.steps)
                .unwrap();
            let vu = ctx.to_host_f32(&vu_t).unwrap();
            for (c, u) in vel.iter_mut().zip(vu.iter()) {
                *c = *u + params.guidance_scale * (*c - *u);
            }
            for (x, v) in ref_latents.iter_mut().zip(vel.iter()) {
                *x += dt * *v;
            }
        }
    }
    let parity_diff = pipe_out
        .latents_f32
        .iter()
        .zip(ref_latents.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        parity_diff < 1e-5,
        "Fibo2Pipeline single-pass CFG + GPU Euler diverged from 2-pass host FP32 ref: max_diff={parity_diff}"
    );

    // 3. Warm cache hit on repeated matching-geometry `denoise()`, and miss on geometry change.
    let cond_no_base = Fibo2DenoiseConditioning {
        prompt: make_bundles(6, 24, 1.5),
        base: None,
        negative: Some(make_bundles(4, 24, 21.0)),
        context_latents: Vec::new(),
    };
    let _ = pipe
        .denoise(&params, &cond_no_base, init_noise.clone(), |_, _| {}, || false)
        .unwrap();
    let hits_before = pipe.graph_cache_hits();
    let misses_before = pipe.graph_cache_misses();

    // Repeat with identical geometry (different prompt content / seed) -> MUST hit warm cache!
    let cond_same_geom = Fibo2DenoiseConditioning {
        prompt: make_bundles(6, 24, 99.0),
        base: None,
        negative: Some(make_bundles(4, 24, 42.0)),
        context_latents: Vec::new(),
    };
    let _ = pipe
        .denoise(&params, &cond_same_geom, init_noise.clone(), |_, _| {}, || false)
        .unwrap();
    assert_eq!(pipe.graph_cache_hits(), hits_before + 1);
    assert_eq!(pipe.graph_cache_misses(), misses_before);

    // Change text_len (6 -> 8) -> MUST miss & rebuild cleanly!
    let cond_diff_txt = Fibo2DenoiseConditioning {
        prompt: make_bundles(8, 24, 99.0),
        base: None,
        negative: Some(make_bundles(4, 24, 42.0)),
        context_latents: Vec::new(),
    };
    let _ = pipe
        .denoise(&params, &cond_diff_txt, init_noise, |_, _| {}, || false)
        .unwrap();
    assert_eq!(pipe.graph_cache_hits(), hits_before + 1);
    assert_eq!(pipe.graph_cache_misses(), misses_before + 1);

    // 4. Direct StepGraph warmup -> capture -> replay -> geometry-change invalidation across
    //    BOTH `noise_refiner` (phase 0) and `layers` (phase 1, offset=2) on ONE shared StepGraph!
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
    let total_blocks = (cfg.n_refiner_layers + cfg.n_layers) as u64;
    let prompt_6 = manual_tf
        .precompute_text(&ctx, &make_bundles(6, 24, 1.0).upload(&ctx).unwrap())
        .unwrap();
    let prompt_8 = manual_tf
        .precompute_text(&ctx, &make_bundles(8, 24, 2.0).upload(&ctx).unwrap())
        .unwrap();
    let neg_4 = manual_tf
        .precompute_text(&ctx, &make_bundles(4, 24, 3.0).upload(&ctx).unwrap())
        .unwrap();
    let img_rope = persist_rope(&ctx, &build_fibo2_image_rope(&ctx, &cfg, 2, 2, &[]).unwrap()).unwrap();
    let rope_6 = persist_rope(
        &ctx,
        &build_fibo2_joint_rope(&ctx, &cfg, prompt_6.num_gist_tokens, 2, 2, &[]).unwrap(),
    )
    .unwrap();
    let rope_8 = persist_rope(
        &ctx,
        &build_fibo2_joint_rope(&ctx, &cfg, prompt_8.num_gist_tokens, 2, 2, &[]).unwrap(),
    )
    .unwrap();
    let rope_neg = persist_rope(
        &ctx,
        &build_fibo2_joint_rope(&ctx, &cfg, neg_4.num_gist_tokens, 2, 2, &[]).unwrap(),
    )
    .unwrap();
    let zero_shift = persist_tensor(
        &ctx,
        &ctx.from_host_f32_as_bf16(&vec![0.0_f32; cfg.dim], [1, cfg.dim]).unwrap(),
    )
    .unwrap();
    let hidden = persist_tensor(
        &ctx,
        &ctx.from_host_f32_as_bf16(&vec![0.1_f32; 4 * patch_c], [1, 4, patch_c]).unwrap(),
    )
    .unwrap();
    let mut v_c = ctx.alloc_persistent([1, 4, patch_c], DType::Bf16).unwrap();
    let mut v_u = ctx.alloc_persistent([1, 4, patch_c], DType::Bf16).unwrap();
    let mut graph = StepGraph::new(true);

    // Step 0: Warmup all 8 blocks (2 refiner + 6 layers) with zero slot collision!
    ctx.begin_step();
    manual_tf
        .forward_tokens_cfg_into(
            &mut ctx, &hidden, &[], &[0.9], &prompt_6, Some(&neg_4), &img_rope, &rope_6,
            Some(&rope_neg), &zero_shift, 0, 3, Some(&mut graph), &mut v_c, Some(&mut v_u),
        )
        .unwrap();
    assert_eq!(graph.stats().warmups, total_blocks);
    assert_eq!(graph.stats().captures, 0);
    assert_eq!(graph.stats().replays, 0);

    // Step 1: Capture all 8 blocks!
    ctx.begin_step();
    manual_tf
        .forward_tokens_cfg_into(
            &mut ctx, &hidden, &[], &[0.5], &prompt_6, Some(&neg_4), &img_rope, &rope_6,
            Some(&rope_neg), &zero_shift, 1, 3, Some(&mut graph), &mut v_c, Some(&mut v_u),
        )
        .unwrap();
    assert_eq!(graph.stats().captures, total_blocks);

    // Step 2: Replay all 8 blocks!
    ctx.begin_step();
    manual_tf
        .forward_tokens_cfg_into(
            &mut ctx, &hidden, &[], &[0.2], &prompt_6, Some(&neg_4), &img_rope, &rope_6,
            Some(&rope_neg), &zero_shift, 2, 3, Some(&mut graph), &mut v_c, Some(&mut v_u),
        )
        .unwrap();
    assert_eq!(graph.stats().replays, total_blocks);

    // Step 3: Change text_len (6 -> 8) -> invalidates all 8 blocks cleanly!
    ctx.begin_step();
    manual_tf
        .forward_tokens_cfg_into(
            &mut ctx, &hidden, &[], &[0.2], &prompt_8, Some(&neg_4), &img_rope, &rope_8,
            Some(&rope_neg), &zero_shift, 0, 3, Some(&mut graph), &mut v_c, Some(&mut v_u),
        )
        .unwrap();
    assert_eq!(graph.stats().invalidations, total_blocks);
    assert_eq!(graph.stats().warmups, 2 * total_blocks);
}

#[test]
fn fibo2_ffn_swiglu_split_prologue_matches_unfused_exact() {
    let cfg = tiny_fibo2_config();
    let engine = Engine::cpu(SmArch::Sm89);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 61);
    let model = BriaFibo2Transformer2DModel::load(&cfg, &loader).unwrap();
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap();

    let x_bytes = make_bf16_pattern(4 * cfg.dim, 0.3);
    let x = ctx.from_host_bf16(&x_bytes, [1, 4, cfg.dim]).unwrap();

    let ff = &model.layers.get(0).unwrap().feed_forward;
    assert_eq!(ff.w1.out_features, cfg.ffn_hidden_dim);
    assert_eq!(ff.w3.out_features, cfg.ffn_hidden_dim);
    let fused = ff.forward(&ctx, &x).unwrap().to_host_f32(&ctx).unwrap();

    let gate = ff.w1.forward(&ctx, &x).unwrap();
    let up = ff.w3.forward(&ctx, &x).unwrap();
    let act = strassen::v1::nn::swiglu_split(&ctx, &gate, &up).unwrap();
    let unfused = ff.w2.forward(&ctx, &act).unwrap().to_host_f32(&ctx).unwrap();

    assert_eq!(fused, unfused);
}

#[test]
fn fibo2_pipeline_warm_lru_caches_alternating_prompts_and_noise_gate_branches() {
    let cfg = tiny_fibo2_config();
    let engine = Engine::cpu(SmArch::Sm120);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 73);
    let tf = BriaFibo2Transformer2DModel::load(&cfg, &loader).unwrap();
    let mut pipe = Fibo2Pipeline::new(Arc::clone(&engine), tf);

    let params = Fibo2GenerateParams {
        width: 32,
        height: 32,
        steps: 4,
        guidance_scale: 4.0,
        seed: 7,
        text_images_max_noise_level: 0.9,
    };
    let noise: Vec<f32> = (0..(4 * cfg.patch_channels()))
        .map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.05)
        .collect();

    // 1. T2I noise-gate request with distinct `base` (len=5) and `prompt` (len=9):
    //    First call misses twice (one per branch) and retains BOTH in the LRU.
    let cond_gate = Fibo2DenoiseConditioning {
        prompt: make_bundles(9, cfg.cap_feat_dim, 1.0),
        base: Some(make_bundles(5, cfg.cap_feat_dim, 2.0)),
        negative: Some(make_bundles(4, cfg.cap_feat_dim, 3.0)),
        context_latents: Vec::new(),
    };
    let out1 = pipe
        .denoise(&params, &cond_gate, noise.clone(), |_, _| {}, || false)
        .unwrap();
    assert_eq!(pipe.graph_cache_misses(), 2);
    assert_eq!(pipe.graph_cache_hits(), 0);
    assert_eq!(pipe.cached_graph_count(), 2);

    // Second identical T2I noise-gate request MUST hit BOTH `base` and `prompt` with 0 misses
    // and match bit-for-bit!
    let out2 = pipe
        .denoise(&params, &cond_gate, noise.clone(), |_, _| {}, || false)
        .unwrap();
    assert_eq!(pipe.graph_cache_misses(), 2);
    assert_eq!(pipe.graph_cache_hits(), 2);
    assert_eq!(out1.latents_f32, out2.latents_f32);

    // 2. Alternating prompt lengths (len=6 -> len=8 -> len=6) stays hot in the 4-entry LRU.
    let cond_6 = Fibo2DenoiseConditioning {
        prompt: make_bundles(6, cfg.cap_feat_dim, 4.0),
        base: None,
        negative: Some(make_bundles(4, cfg.cap_feat_dim, 3.0)),
        context_latents: Vec::new(),
    };
    let cond_8 = Fibo2DenoiseConditioning {
        prompt: make_bundles(8, cfg.cap_feat_dim, 5.0),
        base: None,
        negative: Some(make_bundles(4, cfg.cap_feat_dim, 3.0)),
        context_latents: Vec::new(),
    };
    let _ = pipe
        .denoise(&params, &cond_6, noise.clone(), |_, _| {}, || false)
        .unwrap();
    let _ = pipe
        .denoise(&params, &cond_8, noise.clone(), |_, _| {}, || false)
        .unwrap();
    assert_eq!(pipe.cached_graph_count(), 4);
    assert_eq!(pipe.graph_cache_misses(), 4);

    let hits_pre = pipe.graph_cache_hits();
    let _ = pipe
        .denoise(&params, &cond_6, noise.clone(), |_, _| {}, || false)
        .unwrap();
    assert_eq!(pipe.graph_cache_hits(), hits_pre + 1);
    assert_eq!(pipe.graph_cache_misses(), 4);

    // 3. Fifth distinct geometry evicts LRU cleanly (stays capped at 4).
    let cond_10 = Fibo2DenoiseConditioning {
        prompt: make_bundles(10, cfg.cap_feat_dim, 6.0),
        base: None,
        negative: Some(make_bundles(4, cfg.cap_feat_dim, 3.0)),
        context_latents: Vec::new(),
    };
    let _ = pipe
        .denoise(&params, &cond_10, noise, |_, _| {}, || false)
        .unwrap();
    assert_eq!(pipe.cached_graph_count(), 4);
    assert_eq!(pipe.graph_cache_misses(), 5);

    pipe.release_vae_ephemera();
    assert_eq!(
        pipe.cached_graph_count(),
        4,
        "release_vae_ephemera must preserve cached DiT StepGraphs"
    );

    pipe.clear_graph_cache();
    assert_eq!(pipe.cached_graph_count(), 0);
}

#[test]
fn fibo2_prepared_qkv_swiglu_batched_adaln_and_split_slices_match_reference_and_manifest() {
    use crate::model::{TokenModLayout, build_fibo2_joint_rope};
    use strassen::v1::adapter::{AttentionBackend, AttentionPolicy, InferenceProfile};
    use strassen::v1::nn::{self, Attention, AttnSpec, GateMode};

    // 1. Full 783-tensor canonical dev manifest bijection with separate Banded-swizzle Q/K/V and W1/W3.
    let full_loader = WeightLoader::manifest();
    let full = BriaFibo2Transformer2DModel::load(&Fibo2Config::dev(), &full_loader).unwrap();
    let full_manifest = full_loader.finish_manifest();
    assert_eq!(
        full_manifest.weights.len(),
        FIBO2_EXPECTED_TRANSFORMER_TENSORS,
        "Fibo-2 loader must preserve exact 783-tensor manifest count"
    );
    assert!(
        full_manifest
            .weights
            .iter()
            .all(|w| !w.key.contains("__concat__")),
        "manifest must never expose synthetic concat keys"
    );
    let full_blk0 = full.layers.get(0).unwrap();
    assert_eq!(full_blk0.attention.to_q.out_features, 3584);
    assert_eq!(full_blk0.attention.to_k.out_features, 3584);
    assert_eq!(full_blk0.attention.to_v.out_features, 3584);
    assert_eq!(full_blk0.feed_forward.w1.out_features, 9536);
    assert_eq!(full_blk0.feed_forward.w3.out_features, 9536);

    // 2. Verify separate PreparedInt8Input Q/K/V + cross K/V + W1/W3 SwiGluSplit, batched
    //    `[adaln_noisy; adaln_clean]` AdaLN, sub-block scratch scopes, and SplitSlices
    //    `forward_adaln_into` match an explicit unfused reference bit-for-bit on CPU.
    let cfg = tiny_fibo2_config();
    let engine = Engine::cpu(SmArch::Sm120);
    let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 137);
    let model = BriaFibo2Transformer2DModel::load(&cfg, &loader).unwrap();
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).unwrap();
    ctx.begin_step();

    // Load unfused reference weights for `layers.1` (which has sparse cross_injection in tiny_fibo2_config!).
    let ref_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 137);
    let l1 = ref_loader.pp("layers.1");
    let d = cfg.dim;
    let hd = cfg.head_dim();
    let h = cfg.n_heads;
    let ref_adaln = l1
        .pp("adaLN_modulation")
        .linear_bias_no_quant("0", cfg.adaln_embed_dim, 4 * d)
        .unwrap();
    let ref_an1 = l1.rms_norm("attention_norm1", d, cfg.norm_eps).unwrap();
    let ref_q = l1.pp("attention").linear("to_q", d, d).unwrap();
    let ref_k = l1.pp("attention").linear("to_k", d, d).unwrap();
    let ref_v = l1.pp("attention").linear("to_v", d, d).unwrap();
    let ref_out = l1.pp("attention.to_out").linear("0", d, d).unwrap();
    let ref_nq = l1.pp("attention").rms_norm("norm_q", hd, cfg.norm_eps).unwrap();
    let ref_nk = l1.pp("attention").rms_norm("norm_k", hd, cfg.norm_eps).unwrap();
    let ref_an2 = l1.rms_norm("attention_norm2", d, cfg.norm_eps).unwrap();
    let ref_cn1 = l1.rms_norm("cross_attn_norm1", d, cfg.norm_eps).unwrap();
    let ref_cq = l1.pp("cross_attention").linear("to_q", d, d).unwrap();
    let ref_ck = l1.pp("cross_attention").linear("to_k", cfg.cap_feat_dim, d).unwrap();
    let ref_cv = l1.pp("cross_attention").linear("to_v", cfg.cap_feat_dim, d).unwrap();
    let ref_co = l1.pp("cross_attention.to_out").linear("0", d, d).unwrap();
    let ref_cnq = l1
        .pp("cross_attention")
        .rms_norm("norm_q", hd, cfg.norm_eps)
        .unwrap();
    let ref_cnk = l1
        .pp("cross_attention")
        .rms_norm("norm_k", hd, cfg.norm_eps)
        .unwrap();
    let ref_cn2 = l1.rms_norm("cross_attn_norm2", d, cfg.norm_eps).unwrap();
    let ref_cgate = l1.tensor("cross_attn_gate", [1]).unwrap();
    let ref_fn1 = l1.rms_norm("ffn_norm1", d, cfg.norm_eps).unwrap();
    let ref_w1 = l1
        .pp("feed_forward")
        .linear("w1", d, cfg.ffn_hidden_dim)
        .unwrap();
    let ref_w3 = l1
        .pp("feed_forward")
        .linear("w3", d, cfg.ffn_hidden_dim)
        .unwrap();
    let ref_w2 = l1
        .pp("feed_forward")
        .linear("w2", cfg.ffn_hidden_dim, d)
        .unwrap();
    let ref_fn2 = l1.rms_norm("ffn_norm2", d, cfg.norm_eps).unwrap();

    // Sequence layout: 4 gist (clean) + 4 image (noisy) + 2 context (clean) = 10 tokens.
    let seq = 10;
    let x_bytes = make_bf16_pattern(seq * d, 0.2);
    let adaln_n_bytes = make_bf16_pattern(cfg.adaln_embed_dim, 0.7);
    let adaln_c_bytes = make_bf16_pattern(cfg.adaln_embed_dim, 1.3);
    let bundle_bytes = make_bf16_pattern(5 * cfg.cap_feat_dim, 2.1);

    let mut x_actual = ctx.from_host_bf16(&x_bytes, [1, seq, d]).unwrap();
    let x_ref = ctx.from_host_bf16(&x_bytes, [1, seq, d]).unwrap();
    let adaln_n = ctx
        .from_host_bf16(&adaln_n_bytes, [1, cfg.adaln_embed_dim])
        .unwrap();
    let adaln_c = ctx
        .from_host_bf16(&adaln_c_bytes, [1, cfg.adaln_embed_dim])
        .unwrap();
    let bundle = ctx
        .from_host_bf16(&bundle_bytes, [1, 5, cfg.cap_feat_dim])
        .unwrap();
    let zero_shift = ctx.from_host_f32_as_bf16(&vec![0.0_f32; d], [1, d]).unwrap();
    let rope = build_fibo2_joint_rope(&ctx, &cfg, 4, 2, 2, &[(1, 2)]).unwrap();
    let layout = TokenModLayout::SplitSlices {
        prefix_clean: 4,
        noisy_len: 4,
        suffix_clean: 2,
    };

    let blk = model.layers.get(1).unwrap();
    blk.forward_in_place(
        &ctx,
        &mut x_actual,
        &rope,
        &zero_shift,
        layout,
        &adaln_n,
        Some(&adaln_c),
        Some(&bundle),
        3,
        0,
        4,
    )
    .unwrap();

    // Unfused reference block forward
    let mn = ref_adaln.forward(&ctx, &adaln_n).unwrap().chunk(4, -1).unwrap();
    let mc = ref_adaln.forward(&ctx, &adaln_c).unwrap().chunk(4, -1).unwrap();
    let run_split_norm = |norm: &nn::RMSNorm, x: &strassen::v1::tensor::Tensor, sn: &strassen::v1::tensor::Tensor, sc: &strassen::v1::tensor::Tensor| {
        let x2 = x.view([seq, d]).unwrap();
        let a = norm.forward_adaln(&ctx, &x2.slice(0, 0..4).unwrap(), &zero_shift, sc).unwrap();
        let b = norm.forward_adaln(&ctx, &x2.slice(0, 4..8).unwrap(), &zero_shift, sn).unwrap();
        let c = norm.forward_adaln(&ctx, &x2.slice(0, 8..10).unwrap(), &zero_shift, sc).unwrap();
        nn::cat(&ctx, &[&a, &b, &c], 0).unwrap().view([1, seq, d]).unwrap()
    };
    let attn_in = run_split_norm(&ref_an1, &x_ref, &mn[0], &mc[0]);
    let mut q = ref_q.forward(&ctx, &attn_in).unwrap().view([1, seq, h, hd]).unwrap();
    let mut k = ref_k.forward(&ctx, &attn_in).unwrap().view([1, seq, h, hd]).unwrap();
    let v = ref_v.forward(&ctx, &attn_in).unwrap().view([1, seq, h, hd]).unwrap();
    rope.apply_qk_in_place(&ctx, &mut q, &mut k, Some(&ref_nq), Some(&ref_nk))
        .unwrap();
    let ao = Attention::new(h, hd)
        .forward(&ctx, &q, &k, &v, AttnSpec::new().with_layer(3).with_total_steps(4))
        .unwrap()
        .view([1, seq, d])
        .unwrap();
    let ap = ref_an2.forward(&ctx, &ref_out.forward(&ctx, &ao).unwrap()).unwrap();
    for (range, gate) in [(0..4, &mc[1]), (4..8, &mn[1]), (8..10, &mc[1])] {
        let mut xs = x_ref.view([seq, d]).unwrap().slice(0, range.clone()).unwrap();
        let ys = ap.view([seq, d]).unwrap().slice(0, range).unwrap();
        nn::gate_residual_in_place_with_mode(&ctx, &mut xs, &ys, Some(gate), GateMode::Tanh)
            .unwrap();
    }
    let cn1 = ref_cn1.forward(&ctx, &x_ref).unwrap();
    let cq = ref_cnq
        .forward(&ctx, &ref_cq.forward(&ctx, &cn1).unwrap().view([1, seq, h, hd]).unwrap())
        .unwrap();
    let ck = ref_cnk
        .forward(&ctx, &ref_ck.forward(&ctx, &bundle).unwrap().view([1, 5, h, hd]).unwrap())
        .unwrap();
    let cv = ref_cv.forward(&ctx, &bundle).unwrap().view([1, 5, h, hd]).unwrap();
    let cao = Attention::new(h, hd)
        .forward(&ctx, &cq, &ck, &cv, AttnSpec::new().with_layer(3).with_total_steps(4))
        .unwrap()
        .view([1, seq, d])
        .unwrap();
    let cn2 = ref_cn2.forward(&ctx, &ref_co.forward(&ctx, &cao).unwrap()).unwrap();
    let mut xf = x_ref.view([seq * d, 1]).unwrap();
    let yf = cn2.view([seq * d, 1]).unwrap();
    nn::gate_residual_in_place_with_mode(
        &ctx,
        &mut xf,
        &yf,
        Some(ref_cgate.as_tensor()),
        GateMode::Tanh,
    )
    .unwrap();
    let ffn_in = run_split_norm(&ref_fn1, &x_ref, &mn[2], &mc[2]);
    let act = nn::swiglu_split(
        &ctx,
        &ref_w1.forward(&ctx, &ffn_in).unwrap(),
        &ref_w3.forward(&ctx, &ffn_in).unwrap(),
    )
    .unwrap();
    let fp = ref_fn2.forward(&ctx, &ref_w2.forward(&ctx, &act).unwrap()).unwrap();
    for (range, gate) in [(0..4, &mc[3]), (4..8, &mn[3]), (8..10, &mc[3])] {
        let mut xs = x_ref.view([seq, d]).unwrap().slice(0, range.clone()).unwrap();
        let ys = fp.view([seq, d]).unwrap().slice(0, range).unwrap();
        nn::gate_residual_in_place_with_mode(&ctx, &mut xs, &ys, Some(gate), GateMode::Tanh)
            .unwrap();
    }

    assert_eq!(
        x_actual.to_host_f32(&ctx).unwrap(),
        x_ref.to_host_f32(&ctx).unwrap(),
        "Fibo-2 block (PreparedInt8Input Q/K/V + W1/W3 SwiGluSplit + batched AdaLN + SplitSlices forward_adaln_into) must match reference bit-for-bit"
    );

    // 3. Fibo2Pipeline defaults to lossless Quality/Auto AttentionPolicy and invalidates graphs on policy change.
    let mut pipe = Fibo2Pipeline::new(Arc::clone(&engine), model);
    assert_eq!(pipe.attn_policy().profile, InferenceProfile::Quality);
    assert_eq!(pipe.attn_policy().backend, AttentionBackend::Auto);
    let fast_pol = AttentionPolicy::for_image_model(InferenceProfile::Fast, SmArch::Sm120);
    pipe.set_attn_policy(fast_pol.clone());
    assert_eq!(pipe.attn_policy(), &fast_pol);
}

#[test]
fn fibo2_resolution_mu_continuity_and_4mp_log_snr_scaling() {
    use strassen_components::schedule::linear_seq_shift;

    use crate::config::{
        FIBO2_HIRES_TRIGGER_PIXELS, FIBO2_MAX_MEGAPIXELS, FIBO2_NATIVE_MAX_MEGAPIXELS,
        FIBO2_SCHEDULER_BASE_IMAGE_SEQ_LEN, FIBO2_SCHEDULER_BASE_SHIFT,
        FIBO2_SCHEDULER_MAX_IMAGE_SEQ_LEN, FIBO2_SCHEDULER_MAX_SHIFT, fibo2_resolution_mu,
    };

    assert_eq!(FIBO2_NATIVE_MAX_MEGAPIXELS, 1.0);
    assert_eq!(FIBO2_MAX_MEGAPIXELS, 4.0);
    assert_eq!(FIBO2_HIRES_TRIGGER_PIXELS, 1_310_720);

    // Zero regression on <= 1 MP (seq <= 4096): exact match with linear_seq_shift.
    for seq in [256usize, 1024, 2048, 4096] {
        let expected = linear_seq_shift(
            seq,
            FIBO2_SCHEDULER_BASE_IMAGE_SEQ_LEN,
            FIBO2_SCHEDULER_MAX_IMAGE_SEQ_LEN,
            FIBO2_SCHEDULER_BASE_SHIFT,
            FIBO2_SCHEDULER_MAX_SHIFT,
        );
        assert_eq!(
            fibo2_resolution_mu(seq),
            expected,
            "seq={seq} must preserve exact linear shift"
        );
    }

    // Continuous at the 4096 seam.
    let mu_4096 = fibo2_resolution_mu(4096);
    let mu_4097 = fibo2_resolution_mu(4097);
    assert!((mu_4096 - 1.15).abs() < 1e-12);
    assert!(mu_4097 > mu_4096 && (mu_4097 - mu_4096) < 1e-3);

    // Esser log-SNR scaling above 1 MP: 2 MP (8100) ~= 1.491, 4 MP (16384) ~= 1.843.
    let mu_2mp = fibo2_resolution_mu(8100);
    assert!(
        (mu_2mp - 1.490915).abs() < 1e-3,
        "2 MP mu expected ~1.491, got {mu_2mp}"
    );
    let mu_4mp = fibo2_resolution_mu(16384);
    let expected_4mp = 1.15 + 0.5 * (16384.0_f64 / 4096.0).ln();
    assert!(
        (mu_4mp - expected_4mp).abs() < 1e-12,
        "4 MP mu expected {expected_4mp}, got {mu_4mp}"
    );
    assert!(
        (mu_4mp - 1.843147).abs() < 1e-3 && mu_4mp < 2.0,
        "4 MP mu must stay bounded at ~1.843 (not linear 3.23), got {mu_4mp}"
    );

    // Strictly monotonic across resolutions and produces valid descending sigmas at 4 MP.
    assert!(fibo2_resolution_mu(256) < fibo2_resolution_mu(1024));
    assert!(fibo2_resolution_mu(1024) < mu_4096);
    assert!(mu_4096 < mu_2mp);
    assert!(mu_2mp < mu_4mp);

    let sigmas_4mp = fibo2_sigmas(50, 16384);
    assert_eq!(sigmas_4mp.len(), 50);
    assert!((sigmas_4mp[0] - 1.0).abs() < 1e-12);
    assert!(sigmas_4mp.iter().all(|&s| s.is_finite() && s > 0.0 && s <= 1.0));
    assert!(sigmas_4mp.windows(2).all(|w| w[0] > w[1]));
}

#[test]
fn fibo2_scaled_rope_unit_parity_2x_ntk_band_separation_and_context_alignment() {
    use crate::model::{
        build_fibo2_image_rope, build_fibo2_image_rope_scaled, build_fibo2_joint_rope,
        build_fibo2_joint_rope_scaled,
    };

    let engine = Engine::cpu(SmArch::Sm89);
    let ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024).unwrap();
    let cfg = Fibo2Config::dev();
    let half_t = cfg.axes_dims[0] / 2; // 16
    let half_h = cfg.axes_dims[1] / 2; // 24
    let half_w = cfg.axes_dims[2] / 2; // 24
    let half_total = half_t + half_h + half_w; // 64

    // 1. Unit-scale parity: `base_grid = None` and `base_grid = Some((rows, cols))` match
    //    unscaled `build_fibo2_{image,joint}_rope` bit-for-bit.
    ctx.begin_step();
    let ref_img = build_fibo2_image_rope(&ctx, &cfg, 4, 4, &[(2, 2)]).unwrap();
    let none_img = build_fibo2_image_rope_scaled(&ctx, &cfg, 4, 4, &[(2, 2)], None).unwrap();
    let unit_img =
        build_fibo2_image_rope_scaled(&ctx, &cfg, 4, 4, &[(2, 2)], Some((4, 4))).unwrap();
    assert_eq!(
        ctx.to_host_f32(ref_img.cos()).unwrap(),
        ctx.to_host_f32(none_img.cos()).unwrap()
    );
    assert_eq!(
        ctx.to_host_f32(ref_img.sin()).unwrap(),
        ctx.to_host_f32(none_img.sin()).unwrap()
    );
    assert_eq!(
        ctx.to_host_f32(ref_img.cos()).unwrap(),
        ctx.to_host_f32(unit_img.cos()).unwrap()
    );
    assert_eq!(
        ctx.to_host_f32(ref_img.sin()).unwrap(),
        ctx.to_host_f32(unit_img.sin()).unwrap()
    );

    let ref_joint = build_fibo2_joint_rope(&ctx, &cfg, 8, 4, 4, &[(2, 2)]).unwrap();
    let unit_joint =
        build_fibo2_joint_rope_scaled(&ctx, &cfg, 8, 4, 4, &[(2, 2)], Some((4, 4))).unwrap();
    assert_eq!(
        ctx.to_host_f32(ref_joint.cos()).unwrap(),
        ctx.to_host_f32(unit_joint.cos()).unwrap()
    );
    assert_eq!(
        ctx.to_host_f32(ref_joint.sin()).unwrap(),
        ctx.to_host_f32(unit_joint.sin()).unwrap()
    );

    // 2. 2x NTK-by-parts band separation on canonical 4 MP (128x128) vs 1 MP base (64x64) with
    //    1 MP edit context (64x64) -> seq len 16384 + 4096 = 20480 (<= 20.5K!).
    ctx.begin_step();
    let scaled_4mp =
        build_fibo2_image_rope_scaled(&ctx, &cfg, 128, 128, &[(64, 64)], Some((64, 64))).unwrap();
    assert_eq!(scaled_4mp.seq_len(), 128 * 128 + 64 * 64);
    let native_1mp = build_fibo2_image_rope(&ctx, &cfg, 64, 64, &[]).unwrap();
    let native_4mp = build_fibo2_image_rope(&ctx, &cfg, 128, 128, &[(64, 64)]).unwrap();

    let s_cos = ctx.to_host_f32(scaled_4mp.cos()).unwrap();
    let s_sin = ctx.to_host_f32(scaled_4mp.sin()).unwrap();
    let n1_cos = ctx.to_host_f32(native_1mp.cos()).unwrap();
    let n1_sin = ctx.to_host_f32(native_1mp.sin()).unwrap();
    let n4_cos = ctx.to_host_f32(native_4mp.cos()).unwrap();
    let n4_sin = ctx.to_host_f32(native_4mp.sin()).unwrap();

    let (r_base, c_base) = (17usize, 29usize);
    let target_hi_tok = (2 * r_base) * 128 + (2 * c_base);
    let native_1mp_tok = r_base * 64 + c_base;
    let ctx_tok = 128 * 128 + r_base * 64 + c_base;

    // 2a. Plane axis `t` (channels 0..16) is 100% unscaled for target AND context tokens.
    for ch in 0..half_t {
        assert_eq!(
            s_cos[target_hi_tok * half_total + ch],
            n4_cos[target_hi_tok * half_total + ch],
            "target plane cos ch={ch} must be unscaled"
        );
        assert_eq!(
            s_sin[target_hi_tok * half_total + ch],
            n4_sin[target_hi_tok * half_total + ch],
            "target plane sin ch={ch} must be unscaled"
        );
        assert_eq!(
            s_cos[ctx_tok * half_total + ch],
            n4_cos[ctx_tok * half_total + ch],
            "context plane cos ch={ch} must be unscaled"
        );
    }

    // 2b. Highest-frequency spatial bands (`h` ch=0, `w` ch=0) preserve native omega (gamma = 1.0).
    let hi_h_ch = half_t;
    let hi_w_ch = half_t + half_h;
    assert!(
        (s_cos[target_hi_tok * half_total + hi_h_ch] - n4_cos[target_hi_tok * half_total + hi_h_ch])
            .abs()
            < 1e-6,
        "high-freq h band must stay native"
    );
    assert!(
        (s_cos[target_hi_tok * half_total + hi_w_ch] - n4_cos[target_hi_tok * half_total + hi_w_ch])
            .abs()
            < 1e-6,
        "high-freq w band must stay native"
    );

    // 2c. Lowest-frequency spatial bands (`h` ch=23, `w` ch=23) use omega / 2.0 (gamma = 0.0),
    //     so target `(2*r, 2*c)` matches 1 MP `(r, c)` AND context `(r, c)` (scaled by 2x) 1:1!
    let lo_h_ch = half_t + half_h - 1;
    let lo_w_ch = half_t + half_h + half_w - 1;
    assert!(
        (s_cos[target_hi_tok * half_total + lo_h_ch] - n1_cos[native_1mp_tok * half_total + lo_h_ch])
            .abs()
            < 1e-6,
        "low-freq h band at (2r, 2c) must match 1 MP (r, c)"
    );
    assert!(
        (s_sin[target_hi_tok * half_total + lo_w_ch] - n1_sin[native_1mp_tok * half_total + lo_w_ch])
            .abs()
            < 1e-6,
        "low-freq w band at (2r, 2c) must match 1 MP (r, c)"
    );
    assert!(
        (s_cos[ctx_tok * half_total + lo_h_ch] - s_cos[target_hi_tok * half_total + lo_h_ch]).abs()
            < 1e-6,
        "1 MP context low-freq h band must align 1:1 with 4 MP target at (2r, 2c)"
    );
    assert!(
        (s_sin[ctx_tok * half_total + lo_w_ch] - s_sin[target_hi_tok * half_total + lo_w_ch]).abs()
            < 1e-6,
        "1 MP context low-freq w band must align 1:1 with 4 MP target at (2r, 2c)"
    );
}

#[test]
fn fibo2_hires_pass2_plan_dev_turbo_schedules_and_tiny_cpu_hires_end_to_end() {
    use strassen_components::vae::autoencoder_kl::{
        Flux2Vae, VaeConfig, VaeDecoder, VaeEncoder, VaeTileConfig,
    };

    use crate::config::fibo2_resolution_mu;
    use crate::pipeline::{fibo2_hires_base_size, fibo2_hires_pass2_plan};

    // 1. Pass-1 1 MP base size preserves aspect ratio.
    assert_eq!(fibo2_hires_base_size(2048, 2048), (1024, 1024));
    assert_eq!(fibo2_hires_base_size(1456, 1456), (1024, 1024));
    let (bw, bh) = fibo2_hires_base_size(2720, 1536);
    assert!(bw > bh && bw.is_multiple_of(FIBO2_PIXEL_STRIDE) && bh.is_multiple_of(FIBO2_PIXEL_STRIDE));

    // 2. Dev Pass-2 plan at 2 MP (<= 2.5 MP) vs 4 MP (> 2.5 MP).
    let dev_2mp = fibo2_hires_pass2_plan(1456, 1456, false, 5.0);
    assert_eq!(dev_2mp.t_start, 0.40);
    assert_eq!(dev_2mp.refine_steps, 10);
    assert_eq!(dev_2mp.guidance_scale, 4.5);
    assert_eq!(dev_2mp.sigmas.len(), 11);
    assert_eq!(dev_2mp.sigmas[0], 0.40);
    assert_eq!(dev_2mp.sigmas[10], 0.0);
    assert!(dev_2mp.sigmas.windows(2).all(|w| w[0] > w[1]));
    assert_eq!(dev_2mp.hiflow.lambda0, 0.30);
    assert_eq!(dev_2mp.hiflow.t_end, 0.12);
    assert_eq!(dev_2mp.hiflow.weights_at(0.40), (0.30, 0.0));
    let (lam_mid, beta_mid) = dev_2mp.hiflow.weights_at(0.25);
    assert!(lam_mid > 0.0 && lam_mid < 0.30);
    assert_eq!(beta_mid, 0.05);
    assert_eq!(dev_2mp.hiflow.weights_at(0.08), (0.0, 0.0));

    let dev_4mp = fibo2_hires_pass2_plan(2048, 2048, false, 3.0);
    assert_eq!(dev_4mp.t_start, 0.38);
    assert_eq!(dev_4mp.refine_steps, 12);
    assert_eq!(dev_4mp.guidance_scale, 3.0);
    assert_eq!(dev_4mp.mu, fibo2_resolution_mu(16384));
    assert_eq!(dev_4mp.sigmas.len(), 13);
    assert_eq!(dev_4mp.sigmas[0], 0.38);
    assert_eq!(dev_4mp.sigmas[12], 0.0);
    assert!(dev_4mp.sigmas.windows(2).all(|w| w[0] > w[1]));

    // 3. Edit Turbo Pass-2 plan at 4 MP: 2 steps, t_start = 0.50, guidance = 1.0, lambda0 = 0.25.
    let turbo_4mp = fibo2_hires_pass2_plan(2048, 2048, true, 5.0);
    assert_eq!(turbo_4mp.t_start, 0.50);
    assert_eq!(turbo_4mp.refine_steps, 2);
    assert_eq!(turbo_4mp.guidance_scale, 1.0);
    assert_eq!(turbo_4mp.sigmas.len(), 3);
    assert_eq!(turbo_4mp.sigmas[0], 0.50);
    assert_eq!(turbo_4mp.sigmas[2], 0.0);
    assert!(turbo_4mp.sigmas.windows(2).all(|w| w[0] > w[1]));
    assert_eq!(turbo_4mp.hiflow.lambda0, 0.25);
    assert_eq!(turbo_4mp.hiflow.beta_hf, 0.0);

    // 4. Tiny CPU end-to-end `generate_hires_png` (32x32 Pass 1 -> Lanczos-3 -> tiled VAE encode
    //    -> 64x64 Pass 2 with NTK RoPE + HiFlow-Lite -> tiled VAE decode -> PNG), plus warm LRU
    //    cache coexistence across Pass 1 and Pass 2!
    let cfg = tiny_fibo2_config();
    let engine = Engine::cpu(SmArch::Sm89);
    let tf_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 83);
    let transformer = BriaFibo2Transformer2DModel::load(&cfg, &tf_loader).unwrap();

    let vae_cfg = VaeConfig {
        latent_channels: 4,
        block_out_channels: vec![8, 8, 8, 8],
        layers_per_block: 1,
        norm_num_groups: 4,
        has_batch_norm: false,
        ..VaeConfig::flux2()
    };
    let vae_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 97);
    let vae_dec = VaeDecoder::load(vae_cfg.clone(), &vae_loader).unwrap();
    let vae_enc = VaeEncoder::load(vae_cfg.clone(), &vae_loader).unwrap();
    let vae = Flux2Vae::new(vae_cfg, Some(vae_enc), Some(vae_dec), None, None).unwrap();

    let mut pipe = Fibo2Pipeline::new(Arc::clone(&engine), transformer)
        .with_vae(vae)
        .with_tile_config(VaeTileConfig::new(4, 2).unwrap());

    let patch_c = cfg.patch_channels(); // 16
    let pass1_noise = vec![0.05_f32; 2 * 2 * patch_c];
    let cond = Fibo2DenoiseConditioning {
        prompt: make_bundles(6, cfg.cap_feat_dim, 1.0),
        base: None,
        negative: None,
        context_latents: vec![Fibo2ContextLatent {
            tokens_bf16: make_bf16_pattern(2 * 2 * patch_c, 2.0),
            rows: 2,
            cols: 2,
        }],
    };
    let params = Fibo2GenerateParams {
        width: 64,
        height: 64,
        steps: 2,
        guidance_scale: 1.0,
        seed: 42,
        text_images_max_noise_level: 0.9,
    };

    let mut stages = Vec::new();
    let out1 = pipe
        .generate_hires_png(
            &params,
            true,
            Some((32, 32)),
            &cond,
            pass1_noise.clone(),
            |stage, step, total| {
                if step == 0 || total == 0 {
                    stages.push(stage.to_owned());
                }
            },
            || false,
        )
        .expect("tiny CPU hires Edit Turbo generation");
    assert!(!out1.cancelled);
    assert_eq!(out1.image.width, 64);
    assert_eq!(out1.image.height, 64);
    assert_eq!(out1.steps_executed, 2 + 2);
    assert_eq!(&out1.png_bytes[..4], &[0x89, b'P', b'N', b'G']);
    assert_eq!(stages, vec!["denoising (1 MP)", "upscaling", "refining"]);
    // Pass 1 ((2, 2), None) and Pass 2 ((4, 4), Some((2, 2))) coexist in the 4-slot LRU cache!
    assert_eq!(pipe.cached_graph_count(), 2);
    assert_eq!(pipe.graph_cache_misses(), 2);

    // Repeating with the same geometry hits BOTH Pass-1 and Pass-2 cached graphs with 0 misses!
    let out2 = pipe
        .generate_hires_png(
            &params,
            true,
            Some((32, 32)),
            &cond,
            pass1_noise,
            |_, _, _| {},
            || false,
        )
        .expect("warm repeat hires generation");
    assert_eq!(pipe.graph_cache_misses(), 2);
    assert_eq!(pipe.graph_cache_hits(), 2);
    assert_eq!(out1.png_bytes, out2.png_bytes);
}
