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
