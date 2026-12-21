#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::thread;

use cozy_plugin_spec::{ImageFormat, ModelOutput, SchemaError};
use serde_json::json;
use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};
use strassen::author::{AuthorError, decode_f32_slice, encode_f32_slice};
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, HardwareBudget, LiveBackendConfig, NodeId,
    OomStepDownRunner, ResidencyMode, VMM_PAGE_GRANULARITY_BYTES, compile_plan_ladder,
};
use strassen::models::{BlockGroupKind, DitArchitecture};
use strassen::weights::WeightLoader;
use strassen::{DType, QuantLane, SmArch, StepYieldGate, YieldWaitOutcome};
use strassen_components::fixture::f32_to_bf16_bytes;
use strassen_components::vae::autoencoder_kl::{VaeConfig, VaeDecoder, VaeEncoder};
use strassen_components::vae::{SHARED_FLUX2_VAE_RESOURCE_KEY, SharedFlux2VaeHandle};
use strassen_media::image::RgbImage;
use strassen_model::{
    ErasedModelPlugin, LocalRunHarness, ModelError, ModelPlugin, ModelSession,
    compare_against_oracle,
};
use tensorfs::format::{Body, ClassRef, Component, Dtype as TfsDtype, Location, Tensor as TfsTensor};

use crate::Flux2Vae;
use crate::caption::{
    BriaFibo2ImageProcessor, FIBO2_MTMD_MEDIA_MARKER, clean_upsampler_caption,
    clean_upsampler_caption_with_fallback, draw_text_image, extract_text_render_strings,
    format_upsampler_prompt, parse_prompt, prepare_edit_prompt, prepare_t2i_prompt,
};
use crate::config::{
    FIBO2_ADALN_EMBED_DIM, FIBO2_EXPECTED_TRANSFORMER_TENSORS, FIBO2_FINAL_NORM_EPS,
    FIBO2_HIRES_TRIGGER_PIXELS, FIBO2_MAX_MEGAPIXELS, FIBO2_NATIVE_MAX_MEGAPIXELS,
    FIBO2_PIXEL_STRIDE, FIBO2_SCHEDULER_BASE_IMAGE_SEQ_LEN, FIBO2_SCHEDULER_BASE_SHIFT,
    FIBO2_SCHEDULER_MAX_IMAGE_SEQ_LEN, FIBO2_SCHEDULER_MAX_SHIFT,
    FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES, Fibo2Config, Fibo2DenoiseConditioning,
    Fibo2GenerateParams, Fibo2Model, Fibo2TextBundles, bucket_fibo2_text_len,
    fibo2_cfg_euler_step_f32, fibo2_hires_base_size, fibo2_hires_pass2_plan, fibo2_resolution_mu,
    fibo2_sigmas, fibo2_tensor_lane, looks_like_fibo2_component, verify_manifest_bijection,
};
use crate::model::{
    FIBO2_TEXT_PAD_LOGIT_BIAS, Fibo2StepSpec, compute_fibo2_image_rope_tables_f32,
    compute_fibo2_joint_rope_tables_f32, compute_gist_count, derive_manifest_from_author_forward,
    encode_fibo2_rope_tables_f32, fibo2_image_rope_positions, fibo2_joint_rope_positions,
    fibo2_timestep_sinusoidal_pair_bytes, patchify_nchw_f32, populate_synthetic_fibo2_weights,
    record_fibo2_full_graph, record_fibo2_perceiver_graph, record_fibo2_step_graph,
    synthetic_tensor_values, unpatchify_to_nchw_f32,
};
use crate::plugin::{Fibo2Plugin, Fibo2Session, Rmbg3OutputMode, apply_rmbg3_matte_to_rgba8};

const FIBO2_FAMILY_JSON: &str = include_str!("../../../tensorfs-tools/families/fibo-2.json");

// ============================================================================
// 1. Canonical 783-Tensor Bijection, Component Detection, Quant Lanes,
//    Gist Count, 3D RoPE, Patchify/Unpatchify, Captions, Schedules & Hires
// ============================================================================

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

    let sigmas = fibo2_sigmas(50, 4096);
    assert_eq!(sigmas.len(), 50);
    assert!((sigmas[0] - 1.0).abs() < 1e-12);
    assert!(sigmas.windows(2).all(|w| w[0] > w[1]));
}

#[test]
fn patchify_unpatchify_round_trip_identity() {
    let hidden: Vec<f32> = (0..4 * 4 * 4)
        .map(|i| ((i as f32) * 0.17 - 2.0).sin())
        .collect();
    let patched = patchify_nchw_f32(&hidden, 1, 4, 4, 4, 2).unwrap();
    let restored = unpatchify_to_nchw_f32(&patched, 1, 4, 2, 2, 2).unwrap();
    assert_eq!(hidden, restored);
}

#[test]
fn caption_parsing_upsampler_clean_edit_formatting_and_text_render() {
    let plain = parse_prompt("A red bicycle");
    assert_eq!(plain.caption, Some(json!("A red bicycle")));
    assert_eq!(plain.instruction, None);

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

    let tr_only = parse_prompt(r#"{"short_description":"poster","text_render":[]}"#);
    assert_eq!(
        tr_only.caption,
        Some(json!({"short_description": "poster", "text_render": []}))
    );

    let vlm_out = r#"{"short_description":"A cat","extra_junk":"drop","objects":[],"pickascore":0.89,"aesthetic_score":7.8,"aesthetics":{"composition":"centered"}} End of texture answer."#;
    let cleaned = clean_upsampler_caption(vlm_out, false).expect("clean t2i");
    let cleaned_val: serde_json::Value = serde_json::from_str(&cleaned).unwrap();
    assert_eq!(cleaned_val["short_description"], "A cat");
    assert!(cleaned_val.get("extra_junk").is_none());
    assert!(cleaned_val.get("objects").is_none());
    assert_eq!(cleaned_val["aesthetics"]["preference_score"], "high");
    assert_eq!(cleaned_val["aesthetics"]["aesthetic_score"], "very high");
    assert_eq!(cleaned_val["aesthetics"]["composition"], "centered");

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
    assert!(edit_from_reworded.contains("\"structured_caption\""));
    assert!(
        edit_from_reworded.find("\"image\"").unwrap()
            < edit_from_reworded.find("\"structured_caption\"").unwrap()
            && edit_from_reworded.find("\"structured_caption\"").unwrap()
                < edit_from_reworded.find("\"edit_instruction\"").unwrap()
    );

    let edit_no_inst = r#"{"short_description":"Snowy fox"}"#;
    let cleaned_fallback =
        clean_upsampler_caption_with_fallback(edit_no_inst, true, Some("add snow"))
            .expect("clean fallback edit");
    let cf_val: serde_json::Value = serde_json::from_str(&cleaned_fallback).unwrap();
    assert_eq!(cf_val["edit_instruction"], "add snow");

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

    assert!(format_upsampler_prompt("red fox", false).contains("<generate>\nred fox"));
    assert!(
        format_upsampler_prompt("add snow", true)
            .contains("<__media__><edit>\nEditing instructions:\nadd snow")
    );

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
    assert!(strip.data.contains(&0));
    assert!(strip.data.contains(&255));
}

#[test]
fn fibo2_cfg_euler_step_matches_host_fp32_formula() {
    let x0: Vec<f32> = (0..32).map(|i| (i as f32) * 0.07 - 0.5).collect();
    let vc: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.19).sin() * 0.4).collect();
    let vu: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.23).cos() * 0.3).collect();

    let guidance = 5.0_f32;
    let dt = -0.25_f32;
    let mut got = x0.clone();
    fibo2_cfg_euler_step_f32(&mut got, &vc, Some(&vu), guidance, dt).unwrap();

    let mut expected = x0;
    for i in 0..expected.len() {
        let v = vu[i] + guidance * (vc[i] - vu[i]);
        expected[i] += dt * v;
    }
    let max_diff = got
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-6, "max_diff={max_diff}");
}

#[test]
fn fibo2_manifest_derivation_preserves_783_tensors_and_projection_dims() {
    let (tensors, _) = derive_manifest_from_author_forward(&Fibo2Config::dev()).unwrap();
    assert_eq!(tensors.len(), FIBO2_EXPECTED_TRANSFORMER_TENSORS);
    assert!(tensors.iter().all(|w| !w.key.contains("__concat__")));
    let find_shape = |k: &str| {
        tensors
            .iter()
            .find(|t| t.key == k)
            .map(|t| t.shape.clone())
            .unwrap()
    };
    assert_eq!(find_shape("layers.0.attention.to_q.weight"), vec![3584, 3584]);
    assert_eq!(find_shape("layers.0.attention.to_k.weight"), vec![3584, 3584]);
    assert_eq!(find_shape("layers.0.attention.to_v.weight"), vec![3584, 3584]);
    assert_eq!(find_shape("layers.0.feed_forward.w1.weight"), vec![9536, 3584]);
    assert_eq!(find_shape("layers.0.feed_forward.w3.weight"), vec![9536, 3584]);
    assert_eq!(find_shape("layers.6.cross_attn_gate"), vec![1]);
}

#[test]
fn fibo2_resolution_mu_continuity_and_4mp_log_snr_scaling() {
    use strassen::diffusion::linear_seq_shift;

    assert_eq!(FIBO2_NATIVE_MAX_MEGAPIXELS, 1.0);
    assert_eq!(FIBO2_MAX_MEGAPIXELS, 4.0);
    assert_eq!(FIBO2_HIRES_TRIGGER_PIXELS, 1_310_720);

    for seq in [256usize, 1024, 2048, 4096] {
        let expected = linear_seq_shift(
            seq,
            FIBO2_SCHEDULER_BASE_IMAGE_SEQ_LEN,
            FIBO2_SCHEDULER_MAX_IMAGE_SEQ_LEN,
            FIBO2_SCHEDULER_BASE_SHIFT,
            FIBO2_SCHEDULER_MAX_SHIFT,
        );
        assert_eq!(fibo2_resolution_mu(seq), expected);
    }

    let mu_4096 = fibo2_resolution_mu(4096);
    let mu_4097 = fibo2_resolution_mu(4097);
    assert!((mu_4096 - 1.15).abs() < 1e-12);
    assert!(mu_4097 > mu_4096 && (mu_4097 - mu_4096) < 1e-3);

    let mu_2mp = fibo2_resolution_mu(8100);
    assert!((mu_2mp - 1.490915).abs() < 1e-3);
    let mu_4mp = fibo2_resolution_mu(16384);
    let expected_4mp = 1.15 + 0.5 * (16384.0_f64 / 4096.0).ln();
    assert!((mu_4mp - expected_4mp).abs() < 1e-12);
    assert!((mu_4mp - 1.843147).abs() < 1e-3 && mu_4mp < 2.0);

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
    let cfg = Fibo2Config::dev();
    let half_t = cfg.axes_dims[0] / 2;
    let half_h = cfg.axes_dims[1] / 2;
    let half_w = cfg.axes_dims[2] / 2;
    let half_total = half_t + half_h + half_w;

    // 1. Unit-scale parity: `base_grid = None` and `base_grid = Some((rows, cols))` match bit-for-bit.
    let (ref_cos, ref_sin) =
        compute_fibo2_image_rope_tables_f32(&cfg, 4, 4, &[(2, 2)], None).unwrap();
    let (unit_cos, unit_sin) =
        compute_fibo2_image_rope_tables_f32(&cfg, 4, 4, &[(2, 2)], Some((4, 4))).unwrap();
    assert_eq!(ref_cos, unit_cos);
    assert_eq!(ref_sin, unit_sin);

    let (rj_cos, rj_sin) =
        compute_fibo2_joint_rope_tables_f32(&cfg, 8, 4, 4, &[(2, 2)], None).unwrap();
    let (uj_cos, uj_sin) =
        compute_fibo2_joint_rope_tables_f32(&cfg, 8, 4, 4, &[(2, 2)], Some((4, 4))).unwrap();
    assert_eq!(rj_cos, uj_cos);
    assert_eq!(rj_sin, uj_sin);

    // 2. 2x NTK-by-parts band separation on canonical 4 MP (128x128) vs 1 MP base (64x64).
    let (s_cos, s_sin) =
        compute_fibo2_image_rope_tables_f32(&cfg, 128, 128, &[(64, 64)], Some((64, 64))).unwrap();
    assert_eq!(s_cos.len(), (128 * 128 + 64 * 64) * half_total);
    let (n1_cos, n1_sin) = compute_fibo2_image_rope_tables_f32(&cfg, 64, 64, &[], None).unwrap();
    let (n4_cos, n4_sin) =
        compute_fibo2_image_rope_tables_f32(&cfg, 128, 128, &[(64, 64)], None).unwrap();

    let (r_base, c_base) = (17usize, 29usize);
    let target_hi_tok = (2 * r_base) * 128 + (2 * c_base);
    let native_1mp_tok = r_base * 64 + c_base;
    let ctx_tok = 128 * 128 + r_base * 64 + c_base;

    for ch in 0..half_t {
        assert_eq!(
            s_cos[target_hi_tok * half_total + ch],
            n4_cos[target_hi_tok * half_total + ch]
        );
        assert_eq!(
            s_sin[target_hi_tok * half_total + ch],
            n4_sin[target_hi_tok * half_total + ch]
        );
        assert_eq!(s_cos[ctx_tok * half_total + ch], n4_cos[ctx_tok * half_total + ch]);
    }

    let hi_h_ch = half_t;
    let hi_w_ch = half_t + half_h;
    assert!((s_cos[target_hi_tok * half_total + hi_h_ch] - n4_cos[target_hi_tok * half_total + hi_h_ch]).abs() < 1e-6);
    assert!((s_cos[target_hi_tok * half_total + hi_w_ch] - n4_cos[target_hi_tok * half_total + hi_w_ch]).abs() < 1e-6);

    let lo_h_ch = half_t + half_h - 1;
    let lo_w_ch = half_t + half_h + half_w - 1;
    assert!((s_cos[target_hi_tok * half_total + lo_h_ch] - n1_cos[native_1mp_tok * half_total + lo_h_ch]).abs() < 1e-6);
    assert!((s_sin[target_hi_tok * half_total + lo_w_ch] - n1_sin[native_1mp_tok * half_total + lo_w_ch]).abs() < 1e-6);
    assert!((s_cos[ctx_tok * half_total + lo_h_ch] - s_cos[target_hi_tok * half_total + lo_h_ch]).abs() < 1e-6);
    assert!((s_sin[ctx_tok * half_total + lo_w_ch] - s_sin[target_hi_tok * half_total + lo_w_ch]).abs() < 1e-6);
}

#[test]
fn fibo2_hires_pass2_plan_dev_and_turbo_schedules() {
    assert_eq!(fibo2_hires_base_size(2048, 2048), (1024, 1024));
    assert_eq!(fibo2_hires_base_size(1456, 1456), (1024, 1024));
    let (bw, bh) = fibo2_hires_base_size(2720, 1536);
    assert!(bw > bh && bw.is_multiple_of(FIBO2_PIXEL_STRIDE) && bh.is_multiple_of(FIBO2_PIXEL_STRIDE));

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
    assert_eq!(bucket_fibo2_text_len(0), 0);
    assert_eq!(bucket_fibo2_text_len(1), 128);
    assert_eq!(bucket_fibo2_text_len(128), 128);
    assert_eq!(bucket_fibo2_text_len(129), 256);
    assert_eq!(bucket_fibo2_text_len(612), 640);
    assert_eq!(bucket_fibo2_text_len(619), 640);
    assert_eq!(bucket_fibo2_text_len(4096), 4096);

    let cfg = Fibo2Config::tiny_test();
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

    let cond_len5 = Fibo2DenoiseConditioning {
        prompt: make_bundles(5, 0.0),
        base: None,
        negative: None,
        context_latents: Vec::new(),
    };
    let mut sess_unb = Fibo2Session::synthetic(
        Engine::cpu(SmArch::Sm90),
        cfg.clone(),
        13,
        DType::Bf16,
        false,
    )
    .unwrap()
    .with_token_bucketing(false);
    let out_unb = sess_unb
        .denoise_tokens(&params, &cond_len5, init_latents.clone(), |_, _| {}, || false)
        .unwrap();

    let mut sess_bkt = Fibo2Session::synthetic(
        Engine::cpu(SmArch::Sm90),
        cfg.clone(),
        13,
        DType::Bf16,
        false,
    )
    .unwrap()
    .with_token_bucketing(true);
    let out_bkt = sess_bkt
        .denoise_tokens(&params, &cond_len5, init_latents.clone(), |_, _| {}, || false)
        .unwrap();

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

    // Varying prompt length within the same 128-token & gist bucket (5 -> 7 tokens) hits the
    // warm step plan cache with ZERO rebuilds, whereas unbucketed suffers a miss!
    assert_eq!(
        compute_gist_count(
            5,
            cfg.min_num_gist_tokens,
            cfg.max_num_gist_tokens,
            cfg.gist_step,
            cfg.gist_min_text_len,
            cfg.gist_max_text_len
        ),
        compute_gist_count(
            7,
            cfg.min_num_gist_tokens,
            cfg.max_num_gist_tokens,
            cfg.gist_step,
            cfg.gist_min_text_len,
            cfg.gist_max_text_len
        )
    );
    let cond_len7 = Fibo2DenoiseConditioning {
        prompt: make_bundles(7, 0.02),
        base: None,
        negative: None,
        context_latents: Vec::new(),
    };
    let _ = sess_bkt
        .denoise_tokens(&params, &cond_len7, init_latents.clone(), |_, _| {}, || false)
        .unwrap();
    assert_eq!(sess_bkt.step_plan_misses(), 1);
    assert_eq!(sess_bkt.step_plan_hits(), 3);

    let _ = sess_unb
        .denoise_tokens(&params, &cond_len7, init_latents, |_, _| {}, || false)
        .unwrap();
    assert_eq!(sess_unb.step_plan_misses(), 2);
    assert_eq!(sess_unb.step_plan_hits(), 2);
}

// ============================================================================
// 2. Record-Time Shape Mismatch Refusal & Independent Eager F32 Parity
// ============================================================================

#[test]
fn author_recording_rejects_weight_shape_mismatch_at_record_time() {
    let cfg = Fibo2Config::tiny_test();
    let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let mut resolver = populate_synthetic_fibo2_weights(&cfg, 7, DType::F32, &mut backend).unwrap();
    resolver
        .insert_f32("model", "layers.0.attention.to_q.weight", vec![cfg.dim + 4, cfg.dim])
        .unwrap();

    let err = record_fibo2_full_graph(&cfg, 4, 0, 5, 5, false, DType::F32, &resolver)
        .expect_err("wrong weight shape must fail at record time");
    assert!(
        matches!(err, AuthorError::WeightShapeMismatch { ref key, .. } if key == "layers.0.attention.to_q.weight"),
        "expected WeightShapeMismatch on layers.0.attention.to_q.weight, got {err:?}"
    );
}

fn ref_linear(x: &[f32], w: &[f32], b: Option<&[f32]>, rows: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * n];
    for r in 0..rows {
        for o in 0..n {
            let mut acc = b.map_or(0.0_f64, |bias| f64::from(bias[o]));
            for i in 0..k {
                acc += f64::from(x[r * k + i]) * f64::from(w[o * k + i]);
            }
            out[r * n + o] = acc as f32;
        }
    }
    out
}

fn ref_rms_norm(x: &[f32], w: &[f32], rows: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * d];
    for r in 0..rows {
        let mut ms = 0.0_f64;
        for c in 0..d {
            let v = f64::from(x[r * d + c]);
            ms += v * v;
        }
        let inv = (1.0 / (ms / (d as f64) + f64::from(eps)).sqrt()) as f32;
        for c in 0..d {
            out[r * d + c] = x[r * d + c] * inv * w[c];
        }
    }
    out
}

fn ref_layer_norm_no_affine(x: &[f32], rows: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * d];
    for r in 0..rows {
        let mut mean = 0.0_f64;
        for c in 0..d {
            mean += f64::from(x[r * d + c]);
        }
        mean /= d as f64;
        let mut var = 0.0_f64;
        for c in 0..d {
            let diff = f64::from(x[r * d + c]) - mean;
            var += diff * diff;
        }
        let inv = 1.0 / (var / (d as f64) + f64::from(eps)).sqrt();
        for c in 0..d {
            out[r * d + c] = ((f64::from(x[r * d + c]) - mean) * inv) as f32;
        }
    }
    out
}

fn ref_silu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v / (1.0_f32 + (-v).exp())).collect()
}

fn ref_rope_interleaved(
    x: &[f32],
    cos: &[f32],
    sin: &[f32],
    seq: usize,
    heads: usize,
    hd: usize,
) -> Vec<f32> {
    let half = hd / 2;
    let mut out = vec![0.0_f32; x.len()];
    for s in 0..seq {
        for h in 0..heads {
            let base = (s * heads + h) * hd;
            for p in 0..half {
                let x0 = x[base + 2 * p];
                let x1 = x[base + 2 * p + 1];
                let c = cos[s * half + p];
                let sn = sin[s * half + p];
                out[base + 2 * p] = x0 * c - x1 * sn;
                out[base + 2 * p + 1] = x0 * sn + x1 * c;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn ref_attention(
    w: &BTreeMap<String, Vec<f32>>,
    prefix: &str,
    x: &[f32],
    kv_src: &[f32],
    rope: Option<(&[f32], &[f32])>,
    bias: Option<&[f32]>,
    q_dim: usize,
    kv_dim: usize,
    heads: usize,
    hd: usize,
    eps: f32,
) -> Vec<f32> {
    let sq = x.len() / q_dim;
    let sk = kv_src.len() / kv_dim;
    let inner = heads * hd;
    let mut q = ref_linear(x, &w[&format!("{prefix}.to_q.weight")], None, sq, q_dim, inner);
    let mut k = ref_linear(kv_src, &w[&format!("{prefix}.to_k.weight")], None, sk, kv_dim, inner);
    let v = ref_linear(kv_src, &w[&format!("{prefix}.to_v.weight")], None, sk, kv_dim, inner);

    q = ref_rms_norm(&q, &w[&format!("{prefix}.norm_q.weight")], sq * heads, hd, eps);
    k = ref_rms_norm(&k, &w[&format!("{prefix}.norm_k.weight")], sk * heads, hd, eps);
    if let Some((cos, sin)) = rope {
        q = ref_rope_interleaved(&q, cos, sin, sq, heads, hd);
        k = ref_rope_interleaved(&k, cos, sin, sk, heads, hd);
    }

    let inv_sqrt = 1.0_f64 / (hd as f64).sqrt();
    let mut ctx_out = vec![0.0_f32; sq * inner];
    for h in 0..heads {
        for qi in 0..sq {
            let mut scores = vec![0.0_f64; sk];
            let mut max_s = f64::NEG_INFINITY;
            for ki in 0..sk {
                let mut dot = 0.0_f64;
                for d in 0..hd {
                    dot += f64::from(q[(qi * heads + h) * hd + d])
                        * f64::from(k[(ki * heads + h) * hd + d]);
                }
                let mut s = dot * inv_sqrt;
                if let Some(b) = bias {
                    s += f64::from(b[ki]);
                }
                scores[ki] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0_f64;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            for d in 0..hd {
                let mut acc = 0.0_f64;
                for ki in 0..sk {
                    acc += (scores[ki] / sum_e) * f64::from(v[(ki * heads + h) * hd + d]);
                }
                ctx_out[(qi * heads + h) * hd + d] = acc as f32;
            }
        }
    }
    ref_linear(
        &ctx_out,
        &w[&format!("{prefix}.to_out.0.weight")],
        None,
        sq,
        inner,
        q_dim,
    )
}

fn ref_ffn(
    w: &BTreeMap<String, Vec<f32>>,
    prefix: &str,
    x: &[f32],
    d: usize,
    ff: usize,
) -> Vec<f32> {
    let seq = x.len() / d;
    let w1 = ref_linear(x, &w[&format!("{prefix}.w1.weight")], None, seq, d, ff);
    let w3 = ref_linear(x, &w[&format!("{prefix}.w3.weight")], None, seq, d, ff);
    let gated: Vec<f32> = ref_silu(&w1).iter().zip(w3.iter()).map(|(&a, &b)| a * b).collect();
    ref_linear(&gated, &w[&format!("{prefix}.w2.weight")], None, seq, ff, d)
}

#[allow(clippy::too_many_arguments)]
fn ref_fibo2_block(
    w: &BTreeMap<String, Vec<f32>>,
    cfg: &Fibo2Config,
    prefix: &str,
    x: &[f32],
    rope: (&[f32], &[f32]),
    prefix_clean: usize,
    noisy_len: usize,
    adaln_noisy: &[f32],
    adaln_clean: &[f32],
    inj_bundle: Option<&[f32]>,
    inj_bias: Option<&[f32]>,
) -> Vec<f32> {
    let d = cfg.dim;
    let seq = x.len() / d;
    let mod_n = ref_linear(
        adaln_noisy,
        &w[&format!("{prefix}.adaLN_modulation.0.weight")],
        Some(&w[&format!("{prefix}.adaLN_modulation.0.bias")]),
        1,
        cfg.adaln_embed_dim,
        4 * d,
    );
    let mod_c = ref_linear(
        adaln_clean,
        &w[&format!("{prefix}.adaLN_modulation.0.weight")],
        Some(&w[&format!("{prefix}.adaLN_modulation.0.bias")]),
        1,
        cfg.adaln_embed_dim,
        4 * d,
    );
    let is_noisy = |s: usize| s >= prefix_clean && s < prefix_clean + noisy_len;

    let mut attn_in = ref_rms_norm(x, &w[&format!("{prefix}.attention_norm1.weight")], seq, d, cfg.norm_eps);
    for s in 0..seq {
        let m = if is_noisy(s) { &mod_n } else { &mod_c };
        for c in 0..d {
            attn_in[s * d + c] *= 1.0 + m[c];
        }
    }
    let attn_out = ref_attention(
        w,
        &format!("{prefix}.attention"),
        &attn_in,
        &attn_in,
        Some(rope),
        None,
        d,
        d,
        cfg.n_heads,
        cfg.head_dim(),
        cfg.norm_eps,
    );
    let attn_post = ref_rms_norm(&attn_out, &w[&format!("{prefix}.attention_norm2.weight")], seq, d, cfg.norm_eps);
    let mut h = x.to_vec();
    for s in 0..seq {
        let m = if is_noisy(s) { &mod_n } else { &mod_c };
        for c in 0..d {
            h[s * d + c] += m[d + c].tanh() * attn_post[s * d + c];
        }
    }

    if let Some(bundle) = inj_bundle {
        let cn1 = ref_rms_norm(&h, &w[&format!("{prefix}.cross_attn_norm1.weight")], seq, d, cfg.norm_eps);
        let ca = ref_attention(
            w,
            &format!("{prefix}.cross_attention"),
            &cn1,
            bundle,
            None,
            inj_bias,
            d,
            cfg.cap_feat_dim,
            cfg.n_heads,
            cfg.head_dim(),
            cfg.norm_eps,
        );
        let cn2 = ref_rms_norm(&ca, &w[&format!("{prefix}.cross_attn_norm2.weight")], seq, d, cfg.norm_eps);
        let gate = w[&format!("{prefix}.cross_attn_gate")][0].tanh();
        for (hv, &cv) in h.iter_mut().zip(cn2.iter()) {
            *hv += gate * cv;
        }
    }

    let mut ffn_in = ref_rms_norm(&h, &w[&format!("{prefix}.ffn_norm1.weight")], seq, d, cfg.norm_eps);
    for s in 0..seq {
        let m = if is_noisy(s) { &mod_n } else { &mod_c };
        for c in 0..d {
            ffn_in[s * d + c] *= 1.0 + m[2 * d + c];
        }
    }
    let ffn_out = ref_ffn(w, &format!("{prefix}.feed_forward"), &ffn_in, d, cfg.ffn_hidden_dim);
    let ffn_post = ref_rms_norm(&ffn_out, &w[&format!("{prefix}.ffn_norm2.weight")], seq, d, cfg.norm_eps);
    for s in 0..seq {
        let m = if is_noisy(s) { &mod_n } else { &mod_c };
        for c in 0..d {
            h[s * d + c] += m[3 * d + c].tanh() * ffn_post[s * d + c];
        }
    }
    h
}

#[allow(clippy::too_many_arguments)]
fn ref_fibo2_forward(
    w: &BTreeMap<String, Vec<f32>>,
    cfg: &Fibo2Config,
    image_tokens: &[f32],
    ctx_tokens: Option<&[f32]>,
    t_sin_pair: &[f32],
    img_rope: (&[f32], &[f32]),
    joint_rope: (&[f32], &[f32]),
    bundle_0: &[f32],
    inj_bundles: &[Vec<f32>],
    inj_bias: Option<&[f32]>,
) -> Vec<f32> {
    let d = cfg.dim;
    let img_len = image_tokens.len() / cfg.patch_channels();
    let text_len = bundle_0.len() / cfg.cap_feat_dim;
    let num_gist = compute_gist_count(
        text_len,
        cfg.min_num_gist_tokens,
        cfg.max_num_gist_tokens,
        cfg.gist_step,
        cfg.gist_min_text_len,
        cfg.gist_max_text_len,
    );

    // Perceiver Resampler
    let mut latents = w["perceiver.latent_queries"][..num_gist * d].to_vec();
    for i in 0..cfg.perceiver_num_layers {
        let lp = format!("perceiver.layers.{i}");
        let nc = ref_rms_norm(&latents, &w[&format!("{lp}.cross_attn_norm.weight")], num_gist, d, cfg.norm_eps);
        let ca = ref_attention(
            w,
            &format!("{lp}.cross_attention"),
            &nc,
            bundle_0,
            None,
            None,
            d,
            cfg.cap_feat_dim,
            cfg.n_heads,
            cfg.head_dim(),
            cfg.norm_eps,
        );
        for (a, b) in latents.iter_mut().zip(ca.iter()) {
            *a += *b;
        }
        let ns = ref_rms_norm(&latents, &w[&format!("{lp}.self_attn_norm.weight")], num_gist, d, cfg.norm_eps);
        let sa = ref_attention(
            w,
            &format!("{lp}.self_attention"),
            &ns,
            &ns,
            None,
            None,
            d,
            d,
            cfg.n_heads,
            cfg.head_dim(),
            cfg.norm_eps,
        );
        for (a, b) in latents.iter_mut().zip(sa.iter()) {
            *a += *b;
        }
        let nf = ref_rms_norm(&latents, &w[&format!("{lp}.ffn_norm.weight")], num_gist, d, cfg.norm_eps);
        let ff = ref_ffn(w, &format!("{lp}.ffn"), &nf, d, cfg.ffn_hidden_dim);
        for (a, b) in latents.iter_mut().zip(ff.iter()) {
            *a += *b;
        }
    }
    let gist = ref_rms_norm(&latents, &w["perceiver.norm_out.weight"], num_gist, d, cfg.norm_eps);

    // Timestep embedder
    let t0 = ref_silu(&ref_linear(
        t_sin_pair,
        &w["t_embedder.mlp.0.weight"],
        Some(&w["t_embedder.mlp.0.bias"]),
        2,
        FIBO2_ADALN_EMBED_DIM,
        cfg.timestep_mid_dim,
    ));
    let adaln_pair = ref_linear(
        &t0,
        &w["t_embedder.mlp.2.weight"],
        Some(&w["t_embedder.mlp.2.bias"]),
        2,
        cfg.timestep_mid_dim,
        cfg.adaln_embed_dim,
    );
    let adaln_noisy = &adaln_pair[..cfg.adaln_embed_dim];
    let adaln_clean = &adaln_pair[cfg.adaln_embed_dim..];

    // x_embedder + noise_refiner
    let mut packed = image_tokens.to_vec();
    if let Some(ct) = ctx_tokens {
        packed.extend_from_slice(ct);
    }
    let img_seq = packed.len() / cfg.patch_channels();
    let mut img_stream = ref_linear(
        &packed,
        &w["x_embedder.weight"],
        Some(&w["x_embedder.bias"]),
        img_seq,
        cfg.patch_channels(),
        d,
    );
    for i in 0..cfg.n_refiner_layers {
        img_stream = ref_fibo2_block(
            w,
            cfg,
            &format!("noise_refiner.{i}"),
            &img_stream,
            img_rope,
            0,
            img_len,
            adaln_noisy,
            adaln_clean,
            None,
            None,
        );
    }

    // Main layers
    let mut hidden = gist;
    hidden.extend_from_slice(&img_stream);
    for i in 0..cfg.n_layers {
        let inj_b = cfg
            .injection_bundle_index(i)
            .map(|idx1| inj_bundles[idx1 - 1].as_slice());
        let bias = inj_b.and(inj_bias);
        hidden = ref_fibo2_block(
            w,
            cfg,
            &format!("layers.{i}"),
            &hidden,
            joint_rope,
            num_gist,
            img_len,
            adaln_noisy,
            adaln_clean,
            inj_b,
            bias,
        );
    }

    // Final layer
    let img_only = &hidden[num_gist * d..(num_gist + img_len) * d];
    let mut normed = ref_layer_norm_no_affine(img_only, img_len, d, FIBO2_FINAL_NORM_EPS);
    let c_silu = ref_silu(adaln_noisy);
    let scale = ref_linear(
        &c_silu,
        &w["final_layer.adaLN_modulation.1.weight"],
        Some(&w["final_layer.adaLN_modulation.1.bias"]),
        1,
        cfg.adaln_embed_dim,
        d,
    );
    for s in 0..img_len {
        for c in 0..d {
            normed[s * d + c] *= 1.0 + scale[c];
        }
    }
    ref_linear(
        &normed,
        &w["final_layer.linear.weight"],
        Some(&w["final_layer.linear.bias"]),
        img_len,
        d,
        cfg.patch_channels(),
    )
}

fn synthetic_f32_weight_map(cfg: &Fibo2Config, seed: u64) -> BTreeMap<String, Vec<f32>> {
    let (tensors, _) = derive_manifest_from_author_forward(cfg).unwrap();
    tensors
        .iter()
        .enumerate()
        .map(|(idx, exp)| {
            let numel: usize = exp.shape.iter().map(|&d| d as usize).product();
            (exp.key.clone(), synthetic_tensor_values(&exp.key, idx, numel, seed))
        })
        .collect()
}

#[test]
fn author_forward_matches_independent_eager_reference_t2i_edit_cfg_and_bucketed_mask() {
    let cfg = Fibo2Config::tiny_test();
    let mut backend = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let resolver = populate_synthetic_fibo2_weights(&cfg, 23, DType::F32, &mut backend).unwrap();
    let ref_weights = synthetic_f32_weight_map(&cfg, 23);

    let budget = HardwareBudget {
        usable_vram_bytes: 256 * 1024 * 1024,
        vram_cap_bytes: None,
        pcie_h2d_gbps: 25.0,
        steps: 4,
        block_compute_ms_hint: 5.0,
    };

    for (ctx_grids, bucket_mask) in [
        (&[][..], false),
        (&[(1usize, 2usize)][..], false),
        (&[(1usize, 2usize)][..], true),
    ] {
        let (rows, cols) = (2usize, 2usize);
        let img_tokens = rows * cols;
        let ctx_tokens: usize = ctx_grids.iter().map(|&(r, c)| r * c).sum();
        let text_len = 5usize;
        let inj_len = if bucket_mask { 8 } else { text_len };
        let num_gist = compute_gist_count(
            text_len,
            cfg.min_num_gist_tokens,
            cfg.max_num_gist_tokens,
            cfg.gist_step,
            cfg.gist_min_text_len,
            cfg.gist_max_text_len,
        );

        let image_tokens: Vec<f32> = (0..img_tokens * cfg.patch_channels())
            .map(|i| ((i as f32) * 0.13).sin() * 0.4)
            .collect();
        let ctx_data: Option<Vec<f32>> = (ctx_tokens > 0).then(|| {
            (0..ctx_tokens * cfg.patch_channels())
                .map(|i| ((i as f32) * 0.19).cos() * 0.3)
                .collect()
        });
        let t_pair_bytes =
            fibo2_timestep_sinusoidal_pair_bytes(0.75, cfg.t_scale, DType::F32).unwrap();
        let t_pair_f32 = decode_f32_slice(&t_pair_bytes, DType::F32).unwrap();

        let (img_cos, img_sin) =
            compute_fibo2_image_rope_tables_f32(&cfg, rows, cols, ctx_grids, None).unwrap();
        let (j_cos, j_sin) =
            compute_fibo2_joint_rope_tables_f32(&cfg, num_gist, rows, cols, ctx_grids, None)
                .unwrap();

        let bundle_0: Vec<f32> = (0..text_len * cfg.cap_feat_dim)
            .map(|i| ((i as f32) * 0.07).sin() * 0.3)
            .collect();
        let mut inj_bundles_f32 = Vec::new();
        for k in 0..cfg.injection_layer_ids.len() {
            let mut b = vec![0.0_f32; inj_len * cfg.cap_feat_dim];
            for i in 0..text_len * cfg.cap_feat_dim {
                b[i] = (((i + (k + 1) * 31) as f32) * 0.09).cos() * 0.25;
            }
            inj_bundles_f32.push(b);
        }
        let bias_f32: Option<Vec<f32>> = bucket_mask.then(|| {
            (0..inj_len)
                .map(|i| if i < text_len { 0.0 } else { FIBO2_TEXT_PAD_LOGIT_BIAS })
                .collect()
        });

        let expected = ref_fibo2_forward(
            &ref_weights,
            &cfg,
            &image_tokens,
            ctx_data.as_deref(),
            &t_pair_f32,
            (&img_cos, &img_sin),
            (&j_cos, &j_sin),
            &bundle_0,
            &inj_bundles_f32,
            bias_f32.as_deref(),
        );

        // 1. Full single-recording graph parity vs independent F32 reference.
        let full_graph = record_fibo2_full_graph(
            &cfg,
            img_tokens,
            ctx_tokens,
            text_len,
            inj_len,
            bucket_mask,
            DType::F32,
            &resolver,
        )
        .unwrap();
        let full_ladder = compile_plan_ladder(&full_graph, backend.target(), &budget).unwrap();
        let (img_cos_b, img_sin_b) = encode_fibo2_rope_tables_f32(&img_cos, &img_sin);
        let (j_cos_b, j_sin_b) = encode_fibo2_rope_tables_f32(&j_cos, &j_sin);

        let mut full_ins = vec![
            encode_f32_slice(&image_tokens, DType::F32).unwrap(),
            t_pair_bytes.clone(),
            img_cos_b.clone(),
            img_sin_b.clone(),
            j_cos_b.clone(),
            j_sin_b.clone(),
            encode_f32_slice(&bundle_0, DType::F32).unwrap(),
        ];
        for b in &inj_bundles_f32 {
            full_ins.push(encode_f32_slice(b, DType::F32).unwrap());
        }
        if let Some(ref cd) = ctx_data {
            full_ins.push(encode_f32_slice(cd, DType::F32).unwrap());
        }
        if let Some(ref bf) = bias_f32 {
            full_ins.push(encode_f32_slice(bf, DType::F32).unwrap());
        }
        let mut full_map = BTreeMap::new();
        for (&vid, bytes) in full_graph.inputs.iter().zip(full_ins) {
            full_map.insert(vid, bytes);
        }
        let (full_out, _) =
            OomStepDownRunner::run(&full_graph, &full_ladder, &mut backend, &full_map).unwrap();
        let got_full =
            decode_f32_slice(&full_out.outputs[&full_graph.outputs[0]], DType::F32).unwrap();
        let max_diff = got_full
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "ctx_tokens={ctx_tokens} bucket_mask={bucket_mask}: full author graph diverged from F32 ref (max_diff={max_diff})"
        );

        // 2. Split Perceiver + Step (and fused single-pass CFG!) matches full graph bit-for-bit!
        let perc_graph =
            record_fibo2_perceiver_graph(&cfg, text_len, DType::F32, &resolver).unwrap();
        let perc_ladder = compile_plan_ladder(&perc_graph, backend.target(), &budget).unwrap();
        let mut perc_map = BTreeMap::new();
        perc_map.insert(
            perc_graph.inputs[0],
            encode_f32_slice(&bundle_0, DType::F32).unwrap(),
        );
        let (perc_out, _) =
            OomStepDownRunner::run(&perc_graph, &perc_ladder, &mut backend, &perc_map).unwrap();
        let gist_bytes = perc_out.outputs[&perc_graph.outputs[0]].clone();

        let step_spec = Fibo2StepSpec {
            img_tokens,
            ctx_tokens,
            cond_gist_tokens: num_gist,
            cond_inj_text_len: inj_len,
            cond_has_inj_bias: bucket_mask,
            do_cfg: true,
            neg_gist_tokens: num_gist,
            neg_inj_text_len: inj_len,
            neg_has_inj_bias: bucket_mask,
        };
        let step_graph = record_fibo2_step_graph(&cfg, &step_spec, DType::F32, &resolver).unwrap();
        let step_ladder = compile_plan_ladder(&step_graph, backend.target(), &budget).unwrap();
        let mut step_ins = vec![
            encode_f32_slice(&image_tokens, DType::F32).unwrap(),
            t_pair_bytes.clone(),
            img_cos_b,
            img_sin_b,
            gist_bytes.clone(),
            j_cos_b.clone(),
            j_sin_b.clone(),
        ];
        for b in &inj_bundles_f32 {
            step_ins.push(encode_f32_slice(b, DType::F32).unwrap());
        }
        if let Some(ref cd) = ctx_data {
            step_ins.push(encode_f32_slice(cd, DType::F32).unwrap());
        }
        if let Some(ref bf) = bias_f32 {
            step_ins.push(encode_f32_slice(bf, DType::F32).unwrap());
        }
        // Duplicate cond as neg branch to verify fused CFG cond/uncond outputs are bit-identical!
        step_ins.push(gist_bytes);
        step_ins.push(j_cos_b);
        step_ins.push(j_sin_b);
        for b in &inj_bundles_f32 {
            step_ins.push(encode_f32_slice(b, DType::F32).unwrap());
        }
        if let Some(ref bf) = bias_f32 {
            step_ins.push(encode_f32_slice(bf, DType::F32).unwrap());
        }
        let mut step_map = BTreeMap::new();
        for (&vid, bytes) in step_graph.inputs.iter().zip(step_ins) {
            step_map.insert(vid, bytes);
        }
        let (step_out, _) =
            OomStepDownRunner::run(&step_graph, &step_ladder, &mut backend, &step_map).unwrap();
        assert_eq!(
            step_out.outputs[&step_graph.outputs[0]],
            full_out.outputs[&full_graph.outputs[0]],
            "split Perceiver + Step cond output must be bit-identical to full graph"
        );
        assert_eq!(
            step_out.outputs[&step_graph.outputs[1]],
            full_out.outputs[&full_graph.outputs[0]],
            "fused CFG uncond output with identical inputs must be bit-identical to cond output"
        );
    }
}

// ============================================================================
// 3. Residency Ladder: FullResident Cold -> Warm 0 B Pinned -> OOM Step-Down
//    Bit-Identical & Unplanned Allocation Negative Control
// ============================================================================

#[test]
fn residency_ladder_full_resident_warm_zero_upload_and_oom_step_down_bit_identical() {
    const MIB: u64 = 1024 * 1024;
    let cfg = Fibo2Config::tiny_test();
    let mut backend_full = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let resolver =
        populate_synthetic_fibo2_weights(&cfg, 31, DType::Bf16, &mut backend_full).unwrap();

    let (rows, cols) = (2usize, 2usize);
    let img_tokens = rows * cols;
    let text_len = 5usize;
    let num_gist = compute_gist_count(
        text_len,
        cfg.min_num_gist_tokens,
        cfg.max_num_gist_tokens,
        cfg.gist_step,
        cfg.gist_min_text_len,
        cfg.gist_max_text_len,
    );

    let spec = Fibo2StepSpec {
        img_tokens,
        ctx_tokens: 0,
        cond_gist_tokens: num_gist,
        cond_inj_text_len: text_len,
        cond_has_inj_bias: false,
        do_cfg: false,
        neg_gist_tokens: 0,
        neg_inj_text_len: 0,
        neg_has_inj_bias: false,
    };
    let graph = record_fibo2_step_graph(&cfg, &spec, DType::Bf16, &resolver).unwrap();
    // 2 noise_refiner + 6 main layers = 8 streamed blocks
    assert_eq!(graph.blocks.len(), 8);

    let (img_cos, img_sin) =
        compute_fibo2_image_rope_tables_f32(&cfg, rows, cols, &[], None).unwrap();
    let (j_cos, j_sin) =
        compute_fibo2_joint_rope_tables_f32(&cfg, num_gist, rows, cols, &[], None).unwrap();
    let (img_cos_b, img_sin_b) = encode_fibo2_rope_tables_f32(&img_cos, &img_sin);
    let (j_cos_b, j_sin_b) = encode_fibo2_rope_tables_f32(&j_cos, &j_sin);

    let mut ordered = vec![
        encode_f32_slice(&vec![0.1_f32; img_tokens * cfg.patch_channels()], DType::Bf16).unwrap(),
        fibo2_timestep_sinusoidal_pair_bytes(0.5, cfg.t_scale, DType::Bf16).unwrap(),
        img_cos_b,
        img_sin_b,
        encode_f32_slice(&vec![0.05_f32; num_gist * cfg.dim], DType::Bf16).unwrap(),
        j_cos_b,
        j_sin_b,
    ];
    for _ in 0..cfg.injection_layer_ids.len() {
        ordered.push(
            encode_f32_slice(&vec![0.03_f32; text_len * cfg.cap_feat_dim], DType::Bf16).unwrap(),
        );
    }
    let mut inputs = BTreeMap::new();
    for (&vid, bytes) in graph.inputs.iter().zip(ordered) {
        inputs.insert(vid, bytes);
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

    // Warm 2nd run: 0 B pinned weight movement & bit-identical output.
    let (out_warm, _) =
        OomStepDownRunner::run(&graph, &ladder, &mut backend_full, &inputs).unwrap();
    assert_eq!(out_warm.outputs, out_full.outputs);
    assert_eq!(out_warm.allocations_during_run, 0);
    assert_eq!(backend_full.stats().pinned_bytes_uploaded_last_run, 0);
    assert_eq!(backend_full.stats().pinned_bytes_uploaded_total, pinned_after_cold);
    assert!(backend_full.stats().warm_prepare_hits >= 1);

    // Tight injected OOM cap steps down cleanly & produces bit-identical output.
    let mut backend_oom = CudaExecBackend::with_config(
        Engine::cpu(SmArch::Sm120),
        LiveBackendConfig {
            enable_cuda_graphs: false,
            oom_limit_bytes: Some(5 * VMM_PAGE_GRANULARITY_BYTES),
        },
    );
    let _ = populate_synthetic_fibo2_weights(&cfg, 31, DType::Bf16, &mut backend_oom).unwrap();
    let (out_oom, receipt_oom) =
        OomStepDownRunner::run(&graph, &ladder, &mut backend_oom, &inputs).unwrap();
    assert!(receipt_oom.step_downs >= 1);
    assert_ne!(receipt_oom.winning_mode, ResidencyMode::FullResident);
    assert!(backend_oom.stats().drain_count >= 1);
    assert_eq!(out_oom.allocations_during_run, 0);
    assert_eq!(out_oom.outputs, out_full.outputs);

    // Negative control: unplanned allocation after Ready MUST fail loudly!
    let mut backend_bad = CudaExecBackend::new(Engine::cpu(SmArch::Sm120));
    let _ = populate_synthetic_fibo2_weights(&cfg, 31, DType::Bf16, &mut backend_bad).unwrap();
    backend_bad.inject_unplanned_alloc_at_node = Some(NodeId(0));
    let err = OomStepDownRunner::run(&graph, &ladder, &mut backend_bad, &inputs)
        .expect_err("unplanned allocation after Ready must fail loudly");
    assert!(matches!(err, ExecError::UnplannedAllocation { count: 1 }));
}

// ============================================================================
// 4. End-to-End `Fibo2Plugin` Execution (Dev CFG & Non-CFG), Cold-Boot Stages,
//    Oracle Taps, Warm Plan Persistence, LoRA Hot-Swap, Cancellation, Yield Gate,
//    and `rmbg-3` Matte Compositing
// ============================================================================

struct TinyMockFibo2TextEncoder {
    layer_dim: usize,
}

impl strassen_model::TextEncoderService for TinyMockFibo2TextEncoder {
    fn encode(
        &self,
        req: &strassen_model::TextEncodeRequest,
    ) -> strassen_model::Result<strassen_model::TextEncodeOutput> {
        let seq = 4usize;
        let hidden_dim = FIBO2_TEXT_UNIQUE_LAYER_OUT_INDICES.len() * self.layer_dim;
        let vals: Vec<f32> = (0..seq * hidden_dim)
            .map(|i| (((i + req.prompt.len()) as f32) * 0.03).sin() * 0.25 + 0.05)
            .collect();
        Ok(strassen_model::TextEncodeOutput {
            hidden_states: vals,
            hidden_states_bf16: None,
            shape: vec![seq, hidden_dim],
            attention_mask: None,
            image_pad_mask: None,
            pooled: None,
            token_count: seq,
        })
    }
}

fn build_tiny_flux2_vae(latent_channels: u64) -> Flux2Vae {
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
    Flux2Vae::new(cfg, Some(enc), Some(dec), None, None).expect("tiny Flux2Vae")
}

#[test]
fn model_plugin_executes_author_dit_vae_stages_taps_lora_cancel_and_yield_gate_end_to_end() {
    for guidance in [1.0_f64, 3.5_f64] {
        let cfg = Fibo2Config::tiny_test();
        let engine = Engine::cpu(SmArch::Sm120);
        let vae = Arc::new(build_tiny_flux2_vae(cfg.in_channels as u64));
        let session = Fibo2Session::synthetic(Arc::clone(&engine), cfg.clone(), 42, DType::Bf16, false)
            .unwrap()
            .with_token_bucketing(false);

        let plugin = Fibo2Plugin::new().with_graphs(false);
        assert_eq!(plugin.spec().id, "_/fibo-2");

        let gate = StepYieldGate::new_arc();
        let handle = gate.request_yield();
        let waiter = thread::spawn(move || {
            let outcome = handle.wait_until_yielded();
            handle.release_yield();
            outcome
        });

        let mut harness = LocalRunHarness::new()
            .with_engine(Arc::clone(&engine))
            .with_text_encoder(TinyMockFibo2TextEncoder {
                layer_dim: cfg.cap_feat_dim / 3,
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

        let payload = json!({
            "prompt": "editorial portrait of a brass astrolabe",
            "width": 64,
            "height": 64,
            "steps": 2,
            "guidance": guidance,
            "seed": 7
        });

        let (output, report) = {
            let mut ctx = harness.ctx().unwrap();
            let out = plugin
                .run_wire(&mut ctx, "generate", payload.clone())
                .expect("Fibo2Plugin end-to-end execution must succeed");
            let rep = ctx.oracle_report(plugin.spec().id, "f32", 7);
            assert_eq!(ctx.emitted_images().len(), 1);
            (out, rep)
        };

        assert_eq!(
            harness.sink.stages,
            vec!["loading text encoder", "encoding prompt", "denoising", "decoding"],
            "guidance={guidance} must emit explicit cold-boot TE stages before denoising"
        );
        let outcome = waiter.join().unwrap();
        assert!(matches!(outcome, YieldWaitOutcome::Yielded { step_idx: 0, .. }));

        match output {
            ModelOutput::Image(img) => {
                assert_eq!(img.width, 64);
                assert_eq!(img.height, 64);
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
            let _ = plugin.run_wire(&mut ctx, "generate", payload.clone()).unwrap();
            let rep = ctx.oracle_report(plugin.spec().id, "f32", 7);
            let sess = ctx.session_as_mut::<Fibo2Session>().unwrap();
            (
                rep,
                sess.cached_plan_count(),
                sess.backend().stats().pinned_bytes_uploaded_last_run,
            )
        };
        assert!(warm_plans >= 2);
        assert_eq!(warm_pinned_last, 0);
        assert!(compare_against_oracle(&report, &report_warm, 0.9999, 60.0).unwrap().passed);

        // Runtime LoRA replacement invalidates cache and measurably alters step-0 velocity.
        let lora_delta = LoraLayerDelta::new(
            "final_layer.linear",
            cfg.dim,
            cfg.patch_channels(),
            2,
            4.0,
            vec![0.5_f32; 2 * cfg.dim],
            vec![0.5_f32; cfg.patch_channels() * 2],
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
            ctx.session_as_mut::<Fibo2Session>()
                .unwrap()
                .set_loras(lora_set)
                .unwrap();
            let _ = plugin.run_wire(&mut ctx, "generate", payload.clone()).unwrap();
            ctx.oracle_report(plugin.spec().id, "f32", 7)
        };
        assert_ne!(report_lora.taps[1].sketch, report.taps[1].sketch);

        // Cooperative cancellation aborts cleanly.
        {
            harness
                .cancel
                .store(true, std::sync::atomic::Ordering::Release);
            let mut ctx = harness.ctx().unwrap();
            assert!(matches!(
                plugin.run_wire(&mut ctx, "generate", payload),
                Err(ModelError::Cancelled)
            ));
            harness
                .cancel
                .store(false, std::sync::atomic::Ordering::Release);
        }

        // Retired `keep_unchanged` and unknown keys fail closed.
        {
            let mut ctx = harness.ctx().unwrap();
            let retired = plugin
                .run_wire(&mut ctx, "generate", json!({"prompt": "hi", "keep_unchanged": true}))
                .unwrap_err();
            assert!(matches!(
                retired,
                ModelError::Schema(SchemaError::RetiredField { ref field, .. }) if field == "keep_unchanged"
            ));
            let unknown = plugin
                .run_wire(&mut ctx, "generate", json!({"prompt": "hi", "rogue_knob": 1}))
                .unwrap_err();
            assert!(matches!(
                unknown,
                ModelError::Schema(SchemaError::UnknownField { ref field, .. }) if field == "rogue_knob"
            ));
        }
    }

    // Companion `rmbg-3` matte compositing preserves all three output modes (`rgba`, `white`, `mask`).
    let orig = RgbImage::new(2, 2, vec![100, 150, 200, 10, 20, 30, 50, 60, 70, 200, 210, 220]).unwrap();
    let matte_rgba = vec![
        255, 255, 255, 255, 0, 0, 0, 255,
        128, 128, 128, 255, 255, 255, 255, 255,
    ];
    let cutout = apply_rmbg3_matte_to_rgba8(&orig, &matte_rgba, 2, 2, Rmbg3OutputMode::RgbaCutout).unwrap();
    assert_eq!(&cutout[0..4], &[100, 150, 200, 255]);
    assert_eq!(&cutout[4..8], &[10, 20, 30, 0]);
    let white = apply_rmbg3_matte_to_rgba8(&orig, &matte_rgba, 2, 2, Rmbg3OutputMode::WhiteBackground).unwrap();
    assert_eq!(&white[4..8], &[255, 255, 255, 255]);
    let mask = apply_rmbg3_matte_to_rgba8(&orig, &matte_rgba, 2, 2, Rmbg3OutputMode::AlphaMask).unwrap();
    assert_eq!(&mask[0..4], &[255, 255, 255, 255]);
    assert_eq!(&mask[4..8], &[0, 0, 0, 255]);
}
