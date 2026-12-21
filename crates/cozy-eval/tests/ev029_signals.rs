//! One release signal per criterion. Every fixture is generated in memory.
use cozy_eval::protocols::score_ocr_targets;
use cozy_eval::{
    ComparisonConfig, EvalLane, EvalProtocol, EvalReport, EvalTrack, GateThresholds, ItemEvalScore,
    aggregate_report, compare_reports, dinov2_shortest_edge_resize_hw, evaluate_gate,
};
use serde_json::json;

#[test]
fn repeated_text_consumes_distinct_occurrences() {
    let twice = ["SALE".into(), "SALE".into()];
    assert_eq!(score_ocr_targets(&twice, "sale!").exact_match_accuracy, 0.5);
    assert_eq!(
        score_ocr_targets(&twice, "Sale, SALE").exact_match_accuracy,
        1.
    );
    let overlap = ["New York".into(), "York City".into()];
    assert_eq!(
        score_ocr_targets(&overlap, "New York City").exact_match_accuracy,
        0.5
    );
    let nested = ["York".into(), "New York".into()];
    assert_eq!(
        score_ocr_targets(&nested, "New York York").exact_match_accuracy,
        1.
    );
    assert_eq!(
        score_ocr_targets(&["A1".into()], "A10").exact_match_accuracy,
        0.
    );
}

#[test]
fn dinov2_matches_hf_floor_not_nearest_integer() {
    // Transformers 4.52.4 image_transforms.get_resize_output_image_size
    // with facebook/dinov2-base (shortest_edge=256), inclusive of transpose.
    assert_eq!(
        dinov2_shortest_edge_resize_hw(1280, 768, 256).unwrap(),
        (256, 426)
    );
    assert_eq!(
        dinov2_shortest_edge_resize_hw(768, 1280, 256).unwrap(),
        (426, 256)
    );
    assert!(dinov2_shortest_edge_resize_hw(usize::MAX, 1, 256).is_err());
}

fn judged(preset: &str, sc: f64, overall: f64) -> EvalReport {
    let mut protocol = EvalProtocol::new("quality", EvalLane::QualityBenchmark, vec![], 42);
    protocol.vlm_preset = preset.to_owned();
    let row: ItemEvalScore = serde_json::from_value(json!({
        "model":"m", "track":"edit", "item_id":"a", "status":"ok",
        "vlm":{"sc":sc, "overall":overall, "copy_paste_detected":false, "rationale":"ok", "raw_response":""}
    })).unwrap();
    let rows = vec![row];
    let models = vec!["m".into()];
    let aggregates = aggregate_report(&rows, &models, &Default::default());
    let gate = evaluate_gate(&protocol, &aggregates, &GateThresholds::default(), None).unwrap();
    EvalReport::build(
        protocol,
        models,
        vec![EvalTrack::ImageEdit],
        aggregates,
        gate,
        rows,
    )
    .unwrap()
}

#[test]
fn one_default_semantic_drop_is_one_regression() {
    let before = judged("viescore", 9., 9.);
    let after = judged("viescore", 7., 7.);
    let diff = compare_reports(&before, &after, &ComparisonConfig::default()).unwrap();
    assert_eq!(diff.regressions.len(), 1, "{:?}", diff.regressions);
    assert!(diff.regressions[0].contains("SC"));
    let separate = "vlm-aesthetic-rubric";
    let ind = compare_reports(
        &judged(separate, 9., 9.),
        &judged(separate, 9., 7.),
        &ComparisonConfig::default(),
    )
    .unwrap();
    assert_eq!(ind.regressions.len(), 1);
}

#[test]
fn dinov2_center_crop_splits_a_step_edge_symmetrically() {
    // An even resized width (426) places the input midpoint BETWEEN the two
    // middle columns. Bicubic interpolation with symmetric taps must map
    // mirrored complementary pixels to complementary values. Rounding to
    // 427 instead centers one tap on the edge and shifts the crop by 1/2 px.
    let pixels: Vec<u8> = (0..1280 * 768)
        .flat_map(|p| {
            if p % 1280 < 640 {
                [255, 0, 0]
            } else {
                [0, 0, 0]
            }
        })
        .collect();
    let chw = cozy_eval::preprocess_dinov2_image_rgb_u8(&pixels, 1280, 768, 256, 224).unwrap();
    let center = 112 * 224 + 112;
    let red = |i: usize| chw[i] * 0.229 + 0.485;
    assert!(red(center - 1) > 0.85 && red(center) < 0.15);
    assert!((red(center - 1) + red(center) - 1.0).abs() < 1e-5);
}

#[test]
fn local_edit_keeps_its_preservation_score_but_exact_copy_fails() {
    let dir = tempfile::tempdir().unwrap();
    let suite = json!({"suite_name":"local-edit", "items":[{
        "id":"paint", "track":"edit", "prompt":"Paint a white square", "input_image":"ref.png"
    }]});
    std::fs::write(dir.path().join("suite.json"), suite.to_string()).unwrap();
    let mut pixels: Vec<u8> = (0..100 * 100 * 3).map(|i| (i % 128) as u8).collect();
    let source = strassen_media::encode_png_rgb(&pixels, 100, 100).unwrap();
    std::fs::write(dir.path().join("ref.png"), &source).unwrap();
    for model in ["copied", "edited"] {
        let folder = dir.path().join(model).join("edit");
        std::fs::create_dir_all(&folder).unwrap();
        if model == "edited" {
            for y in 0..10 {
                pixels[y * 300..y * 300 + 30].fill(255);
            }
        }
        std::fs::write(
            folder.join("paint.png"),
            strassen_media::encode_png_rgb(&pixels, 100, 100).unwrap(),
        )
        .unwrap();
    }
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_cozy-eval"))
        .current_dir(dir.path())
        .args([
            "score",
            "--manifest",
            "suite.json",
            "--models",
            "copied,edited",
            "--results-dir",
            ".",
            "--no-sheets",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report =
        cozy_eval::report::load_json_report(&dir.path().join("eval_reports/scores.json")).unwrap();
    let edited = &report.aggregates["edited"];
    let copied = &report.aggregates["copied"];
    assert_eq!(edited.pass_rate, 1.);
    assert!(
        edited.tracks[&EvalTrack::ImageEdit]
            .ssim_luma
            .as_ref()
            .unwrap()
            .mean
            > 0.97
    );
    assert_eq!(copied.pass_rate, 0.);
    assert!(copied.tracks[&EvalTrack::ImageEdit].ssim_luma.is_none());
}
