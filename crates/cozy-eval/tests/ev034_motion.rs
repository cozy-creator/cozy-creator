use cozy_eval::manifest::BenchmarkSuite;
use serde_json::{Value, json};

fn suite(track: &str, direction: Option<&str>) -> Value {
    let mut item = json!({"id":"motion", "track":track, "prompt":"controlled sequence"});
    if let Some(direction) = direction {
        item["required_motion"] = json!(direction);
    }
    json!({"suite_name":"motion-fixture", "items":[item]})
}

#[test]
fn motion_is_a_typed_video_only_requirement() {
    assert!(serde_json::from_value::<BenchmarkSuite>(suite("video", Some("maybe"))).is_err());
    let image: BenchmarkSuite = serde_json::from_value(suite("t2i", Some("left"))).unwrap();
    assert!(image.validate().is_err());
    for direction in [None, Some("left"), Some("right"), Some("up"), Some("down")] {
        let original = suite("video", direction);
        let decoded: BenchmarkSuite = serde_json::from_value(original.clone()).unwrap();
        decoded.validate().unwrap();
        let item = &serde_json::to_value(decoded).unwrap()["items"][0];
        assert_eq!(
            item.get("required_motion"),
            original["items"][0].get("required_motion")
        );
    }
}
#[test]
fn motion_abstention_and_wrong_direction_survive_rescoring_and_aggregation() {
    use cozy_eval::manifest::{ChangeKind, EvalLane};
    use cozy_eval::validity::{
        EvalProtocol, GateThresholds, ItemEvalScore, Verdict, aggregate_report, evaluate_gate,
    };
    let limits = GateThresholds::default();
    let protocol = EvalProtocol::new(
        "motion",
        EvalLane::QualityBenchmark,
        vec![ChangeKind::WeightQuantization],
        42,
    );
    let row = |i: usize, status: &str, observed: &str| {
        let mut motion = json!({"status":status, "required":"right", "intervals":[]});
        if status == "measured" {
            motion["observed"] = json!(observed);
        }
        let mut r: ItemEvalScore = serde_json::from_value(json!({
            "model":"controls", "item_id":format!("motion-{i}"), "track":"video", "status":"ok",
            "motion":motion, "vlm":{"sc":10.0,"overall":10.0,"copy_paste_detected":false,"rationale":"test"}
        })).unwrap();
        r.compute_failure_flags(&limits);
        r
    };
    let evaluate = |rows: &[ItemEvalScore]| {
        let agg = aggregate_report(rows, &["controls".into()], &Default::default());
        evaluate_gate(&protocol, &agg, &limits, None)
            .unwrap()
            .verdict
    };
    let mut rows: Vec<_> = (0..20).map(|i| row(i, "measured", "right")).collect();
    assert_eq!(evaluate(&rows), Verdict::Pass);
    for (status, observed, expected) in [
        ("measured", "left", Verdict::Fail),
        ("stationary", "", Verdict::Fail),
        ("insufficient_tracks", "", Verdict::Indeterminate),
        ("conflicting_motion", "", Verdict::Indeterminate),
        ("unavailable", "", Verdict::Indeterminate),
    ] {
        rows[0] = row(0, status, observed);
        assert!(!rows[0].passed());
        assert_eq!(evaluate(&rows), expected);
        assert_eq!(evaluate(&rows[..1]), expected);
    }
}

#[test]
fn motion_requirement_and_sampling_are_stamped_only_when_requested() {
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path();
    let dir = base.join("renders");
    std::fs::create_dir_all(&dir).unwrap();
    let run = |expected: Option<&str>, frames: &str| {
        let manifest = base.join("suite.json");
        let out = base.join("report");
        std::fs::write(&manifest, suite("video", expected).to_string()).unwrap();
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_cozy-eval"))
            .args(["score", "--manifest"])
            .arg(manifest)
            .arg("--results-dir")
            .arg(&dir)
            .arg("--out-dir")
            .arg(&out)
            .args([
                "--models",
                "controls",
                "--tracks",
                "video",
                "--video-keyframes",
                frames,
                "--no-sheets",
            ])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let doc: Value =
            serde_json::from_slice(&std::fs::read(out.join("scores.json")).unwrap()).unwrap();
        if expected.is_some() {
            assert_eq!(doc["items"][0]["motion"]["status"], "unavailable");
            assert_ne!(doc["gate"]["verdict"], "PASS");
        } else {
            assert!(doc["items"][0].get("motion").is_none());
        }
        doc["protocol"]["metric_impls"]["required_motion"].clone()
    };
    assert!(run(None, "8").is_null());
    let right = run(Some("right"), "8");
    assert!(right.is_string());
    assert_ne!(right, run(Some("left"), "8"));
    assert_ne!(right, run(Some("right"), "16"));
}
