use cozy_eval::{bench::schema::PromptCase, manifest::BenchmarkSuite};
use serde_json::json;

#[test]
fn subject_labels_survive_both_dataset_readers_and_the_benchmark_adapter() {
    let labels = json!(["Sam", "Sam", "Lee", null]);
    let case: PromptCase = serde_json::from_value(json!({
        "id":"two-subjects", "title":"People", "category":"multi_ref", "prompt":"Show them",
        "ref_paths":["front.png","profile.png","second.png","pose.png"],
        "identity_subjects":labels, "is_human":true
    }))
    .unwrap();
    let item = case.to_eval_item();
    let serialized = serde_json::to_value(&item).unwrap();
    assert_eq!(serialized["identity_subjects"], labels);

    let suite: BenchmarkSuite = serde_json::from_value(json!({
        "schema_version":1, "suite_name":"controls","items":[serialized]
    }))
    .unwrap();
    suite.validate().unwrap();
    assert_eq!(suite.items[0], item);
}

#[test]
fn invalid_reference_counts_fail_at_manifest_validation() {
    let suite: BenchmarkSuite = serde_json::from_value(json!({
        "schema_version":1, "suite_name":"controls","items":[{
            "id":"face", "track":"ref", "prompt":"show both", "is_human":true,
            "input_image":"one.png", "identity_subjects":["A","B"]
        }]
    }))
    .unwrap();
    let err = suite.validate().unwrap_err().to_string();
    assert!(err.contains("identity_subjects"), "{err}");
}

use cozy_eval::metrics::face_id::{FaceIdScorer, FaceIdStatus};
use face_detailer::{DetectedFace, FaceDetector, FaceEmbedder};
use strassen_media::RgbImage;

struct OneFace;
impl FaceDetector for OneFace {
    fn detect(&self, image: &RgbImage) -> face_detailer::Result<Vec<DetectedFace>> {
        if image.data[0] == 7 {
            return Err(face_detailer::FaceDetailerError::Config(
                "excluded donor".into(),
            ));
        }
        Ok(vec![DetectedFace {
            bbox: [20.0, 20.0, 92.0, 92.0],
            score: 1.0,
            landmarks: [
                [38.3, 51.7],
                [73.5, 51.5],
                [56.0, 71.7],
                [41.5, 92.4],
                [70.7, 92.2],
            ],
        }])
    }
}

struct TwoIdentities;
impl FaceEmbedder for TwoIdentities {
    fn embed(&self, img: &RgbImage, _: &DetectedFace) -> face_detailer::Result<Vec<f32>> {
        let mid = (img.height / 2 * img.width + img.width / 2) * 3;
        Ok(vec![img.data[mid] as f32, img.data[mid + 1] as f32])
    }
}

fn portrait(color: [u8; 3]) -> RgbImage {
    RgbImage::new(112, 112, color.repeat(112 * 112)).unwrap()
}

#[test]
fn one_output_cannot_match_two_required_people_from_separate_photos() {
    let refs = [portrait([255, 0, 0]), portrait([204, 153, 0])];
    let scorer = FaceIdScorer::new(OneFace, TwoIdentities);
    let labels: cozy_eval::metrics::identity::IdentitySubjects =
        serde_json::from_value(json!(["A", "B"])).unwrap();
    let obs = labels.score_image(&scorer, &refs, &refs[0]).unwrap();
    assert_eq!(obs.status, FaceIdStatus::MissingFaceInOutput);
    assert_eq!(obs.matched_pairs.len(), 1);
    assert_eq!(obs.similarity, Some(0.5));
}

#[test]
fn pose_donor_is_ignored_and_alternate_views_count_once() {
    let refs = [
        portrait([255, 0, 0]),
        portrait([7, 24, 2]),
        portrait([0, 127, 0]),
    ];
    let labels: cozy_eval::metrics::identity::IdentitySubjects =
        serde_json::from_value(json!(["A", null, "A"])).unwrap();
    let scorer = FaceIdScorer::new(OneFace, TwoIdentities);
    let same = labels.score_image(&scorer, &refs, &refs[0]).unwrap();
    assert_eq!(same.ref_faces_detected, 1);
    // Unit-normalized orthogonal views have a normalized center (1,1) / sqrt(2).
    assert_eq!(same.similarity, Some(0.7071));
    assert_eq!(same.status, FaceIdStatus::Scored);
    let video = labels
        .score_video(&scorer, &refs, &[refs[0].clone(), refs[2].clone()])
        .unwrap();
    assert_eq!(video.face_detection_coverage, 1.0);
    assert_eq!(video.target.unwrap().ref_faces_detected, 2);
    let donors: cozy_eval::metrics::identity::IdentitySubjects =
        serde_json::from_value(json!([null, null, null])).unwrap();
    assert!(!donors.applies(true));
}

#[test]
fn required_person_loss_cannot_hide_among_good_items() {
    use cozy_eval::manifest::EvalLane;
    use cozy_eval::validity::{
        EvalProtocol, GateThresholds, ItemEvalScore, Verdict, aggregate_report, evaluate_gate,
    };
    let thresholds = GateThresholds::default();
    let rows:Vec<ItemEvalScore>=(0..10).map(|i|{
        let mut row:ItemEvalScore=serde_json::from_value(json!({
            "model":"portrait", "track":"ref", "item_id":format!("case-{i}"),
            "status":"ok", "is_human":true,"identity_required":true,
            "face_id":{
                "ref_faces_detected":2,"out_faces_detected":if i==0 {1}else{2},
                "similarity":if i==0 {0.5}else{1.0},"status":if i==0 {"missing_face_in_output"}else{"scored"}
            }
        })).unwrap();
        row.compute_failure_flags(&thresholds);
        row
    }).collect();
    let aggregate = aggregate_report(&rows, &["portrait".into()], &Default::default());
    let protocol = EvalProtocol::new("roles", EvalLane::QualityBenchmark, vec![], 42);
    let gate = evaluate_gate(&protocol, &aggregate, &thresholds, None).unwrap();
    assert_eq!(gate.verdict, Verdict::Fail);
    assert!(
        gate.reasons
            .iter()
            .any(|reason| reason.contains("required identity"))
    );
}

#[test]
fn both_commands_refuse_missing_identity_evidence_before_grading() {
    use std::{fs, process::Command};
    let temp = tempfile::tempdir().unwrap();
    let case: PromptCase = serde_json::from_value(json!({
        "id":"portrait","title":"Portrait","category":"ref","prompt":"show the person",
        "ref_paths":["one.png"], "is_human":true, "identity_subjects":["A"]
    }))
    .unwrap();
    fs::write(temp.path().join("one.png"), b"not decoded in preflight").unwrap();
    fs::write(temp.path().join("suite.json"), json!([case]).to_string()).unwrap();
    fs::write(
        temp.path().join("manifest.json"),
        json!({
            "schema_version":1, "suite_name":"subject-control", "items":[case.to_eval_item()]
        })
        .to_string(),
    )
    .unwrap();

    for args in [
        &[
            "score",
            "--manifest",
            "manifest.json",
            "--models",
            "fixture",
            "--no-sheets",
        ][..],
        &[
            "bench",
            "report",
            "--suite",
            "suite.json",
            "--cache-dir",
            "cache",
            "--out",
            "report",
        ][..],
    ] {
        let result = Command::new(env!("CARGO_BIN_EXE_cozy-eval"))
            .current_dir(temp.path())
            .args(args)
            .output()
            .unwrap();
        let reason = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success(), "{args:?}");
        assert!(
            reason.contains("identity_subjects requires a configured FaceID scorer"),
            "{args:?}: {reason}"
        );
    }
}

#[test]
fn role_only_changes_which_output_person_counts_across_frames() {
    let refs = [portrait([255, 0, 0]), portrait([0, 255, 0])];
    let scorer = FaceIdScorer::new(OneFace, TwoIdentities);
    let frames = [refs[0].clone(), refs[1].clone(), refs[1].clone()];
    for (roles, coverage) in [
        (json!(["target", null]), 0.3333),
        (json!([null, "target"]), 0.6667),
    ] {
        let labels: cozy_eval::metrics::identity::IdentitySubjects =
            serde_json::from_value(roles).unwrap();
        let result = labels.score_video(&scorer, &refs, &frames).unwrap();
        assert_eq!(result.face_detection_coverage, coverage);
        let target = result.target.unwrap();
        assert_eq!(target.similarity, Some(coverage));
        assert_eq!(target.status, FaceIdStatus::MissingFaceInOutput);
    }
}
