use std::collections::BTreeMap;

use serde_json::json;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::internal::models::{BlockGroupKind, DenoiseGeometry, DitArchitecture};
use strassen::weights::WeightLoader;
use strassen::{QuantLane, SmArch};
use strassen_media::image::RgbImage;
use tensorfs::format::{Body, ClassRef, Component, Dtype as TfsDtype, Location, Tensor as TfsTensor};

use crate::caption::{
    BriaFibo2ImageProcessor, FIBO2_MTMD_MEDIA_MARKER, clean_upsampler_caption,
    clean_upsampler_caption_with_fallback, draw_text_image, extract_text_render_strings,
    format_upsampler_prompt, parse_prompt, prepare_edit_prompt,
    prepare_t2i_prompt,
};
use crate::config::{
    FIBO2_EXPECTED_TRANSFORMER_TENSORS, FIBO2_PIXEL_STRIDE, Fibo2Config, Fibo2Model, fibo2_sigmas,
    fibo2_tensor_lane, looks_like_fibo2_component, verify_manifest_bijection,
};
use crate::model::{
    BriaFibo2Transformer2DModel, compute_gist_count, fibo2_image_rope_positions,
    fibo2_joint_rope_positions, patchify_nchw, unpatchify_to_nchw,
};

const FIBO2_FAMILY_JSON: &str = include_str!("../../../tensorfs/families/fibo-2.json");

#[test]
fn canonical_783_tensor_manifest_is_bijective_with_fibo2_family_json() {
    let model = Fibo2Model::dev();
    assert_eq!(model.family(), "fibo-2");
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
fn patchify_unpatchify_round_trip_identity() {
    let ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 4 * 1024 * 1024).unwrap();
    let hidden = ctx
        .from_host_f32_as_bf16(
            &(0..4 * 4 * 4)
                .map(|i| ((i as f32) * 0.17 - 2.0).sin())
                .collect::<Vec<_>>(),
            [1, 4, 4, 4],
        )
        .unwrap();
    let patched = patchify_nchw(&ctx, &hidden, 2).unwrap();
    let restored = unpatchify_to_nchw(&ctx, &patched, 4, 2, 2, 2).unwrap();
    assert_eq!(
        ctx.to_host_f32(&hidden).unwrap(),
        ctx.to_host_f32(&restored).unwrap()
    );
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

    // 6. text_render extraction + T2I / Edit prompt formatting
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
fn fibo2_gpu_cfg_euler_step_matches_host_fp32_formula() {
    use strassen_components::rope::persist_tensor;

    use crate::pipeline::fibo2_gpu_cfg_euler_step_f32;

    let ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm90), 8 * 1024 * 1024).unwrap();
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

#[test]
fn fibo2_manifest_loader_preserves_783_tensors_and_projection_dims() {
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

    let ctx = StepCtx::with_engine(Engine::cpu(SmArch::Sm89), 64 * 1024 * 1024).unwrap();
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
fn fibo2_hires_pass2_plan_dev_and_turbo_schedules() {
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
}

#[test]
fn fibo2_token_bucketing_preserves_exact_masked_parity_and_eliminates_cache_misses() {
    use std::sync::Arc;
    use strassen_components::fixture::f32_to_bf16_bytes;
    use crate::config::Fibo2Variant;
    use crate::pipeline::{
        Fibo2DenoiseConditioning, Fibo2GenerateParams, Fibo2Pipeline, Fibo2TextBundles,
        bucket_fibo2_text_len,
    };

    assert_eq!(bucket_fibo2_text_len(0), 0);
    assert_eq!(bucket_fibo2_text_len(1), 128);
    assert_eq!(bucket_fibo2_text_len(128), 128);
    assert_eq!(bucket_fibo2_text_len(129), 256);
    assert_eq!(bucket_fibo2_text_len(612), 640);
    assert_eq!(bucket_fibo2_text_len(619), 640);
    assert_eq!(bucket_fibo2_text_len(4096), 4096);

    let cfg = Fibo2Config {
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
        injection_layer_ids: vec![1, 2, 3, 4, 5],
        perceiver_num_layers: 2,
        min_num_gist_tokens: 4,
        max_num_gist_tokens: 8,
        gist_step: 2,
        gist_min_text_len: 4,
        gist_max_text_len: 32,
        rope_theta: 256.0,
        t_scale: 1000.0,
        axes_dims: [4, 6, 6],
        axes_lens: [64, 32, 32],
    };

    let make_bundles = |seq_len: usize, seed_offset: f32| -> Fibo2TextBundles {
        let cap = cfg.cap_feat_dim;
        let bundles_bf16 = std::array::from_fn(|b_idx| {
            let vals: Vec<f32> = (0..(seq_len * cap))
                .map(|i| (((i + b_idx * 17) % 29) as f32 - 14.0) * 0.05 + seed_offset)
                .collect();
            f32_to_bf16_bytes(&vals)
        });
        Fibo2TextBundles {
            bundles_bf16,
            seq_len,
            cap_feat_dim: cap,
        }
    };

    let init_latents: Vec<f32> = (0..(2 * 2 * cfg.patch_channels()))
        .map(|i| ((i % 19) as f32 - 9.0) * 0.1)
        .collect();
    let params = Fibo2GenerateParams {
        width: 32,
        height: 32,
        steps: 2,
        guidance_scale: 1.0,
        seed: 42,
        text_images_max_noise_level: 0.9,
    };

    // 1. Exact numerical parity between unbucketed and 128-token bucketed + `-1e9`-masked paths.
    let cond_len5 = Fibo2DenoiseConditioning {
        prompt: make_bundles(5, 0.0),
        base: None,
        negative: None,
        context_latents: Vec::new(),
    };
    let engine_unb = Engine::cpu(SmArch::Sm90);
    let loader_unb = WeightLoader::synthetic_on(Arc::clone(&engine_unb), QuantLane::Bf16, 13);
    let mut pipe_unb =
        Fibo2Pipeline::new(engine_unb, BriaFibo2Transformer2DModel::load(&cfg, &loader_unb).unwrap())
            .with_token_bucketing(false);
    let out_unb = pipe_unb
        .denoise(&params, &cond_len5, init_latents.clone(), |_, _| {}, || false)
        .unwrap();

    let engine_bkt = Engine::cpu(SmArch::Sm90);
    let loader_bkt = WeightLoader::synthetic_on(Arc::clone(&engine_bkt), QuantLane::Bf16, 13);
    let mut pipe_bkt =
        Fibo2Pipeline::new(engine_bkt, BriaFibo2Transformer2DModel::load(&cfg, &loader_bkt).unwrap())
            .with_token_bucketing(true);
    let out_bkt = pipe_bkt
        .denoise(&params, &cond_len5, init_latents.clone(), |_, _| {}, || false)
        .unwrap();

    assert_eq!(out_unb.latents_f32.len(), out_bkt.latents_f32.len());
    let max_diff = out_unb
        .latents_f32
        .iter()
        .zip(out_bkt.latents_f32.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "bucket-padded + exact-masked Fibo-2 cross-injection must match unpadded output (max_diff={max_diff})"
    );

    // 2. Varying prompt length within the same 128-token bucket & gist bucket (5 -> 7 tokens, both
    //    compute_gist_count == 6 and bucket == 128) hits the warm graph cache with ZERO rebuilds,
    //    whereas unbucketed suffers a miss on every prompt length change.
    assert_eq!(
        compute_gist_count(5, cfg.min_num_gist_tokens, cfg.max_num_gist_tokens, cfg.gist_step, cfg.gist_min_text_len, cfg.gist_max_text_len),
        compute_gist_count(7, cfg.min_num_gist_tokens, cfg.max_num_gist_tokens, cfg.gist_step, cfg.gist_min_text_len, cfg.gist_max_text_len)
    );
    let cond_len7 = Fibo2DenoiseConditioning {
        prompt: make_bundles(7, 0.02),
        base: None,
        negative: None,
        context_latents: Vec::new(),
    };
    let _ = pipe_bkt
        .denoise(&params, &cond_len7, init_latents.clone(), |_, _| {}, || false)
        .unwrap();
    assert_eq!(pipe_bkt.graph_cache_misses(), 1);
    assert_eq!(pipe_bkt.graph_cache_hits(), 1);
    assert_eq!(pipe_bkt.cached_graph_count(), 1);

    let _ = pipe_unb
        .denoise(&params, &cond_len7, init_latents, |_, _| {}, || false)
        .unwrap();
    assert_eq!(pipe_unb.graph_cache_misses(), 2);
    assert_eq!(pipe_unb.graph_cache_hits(), 0);
}
