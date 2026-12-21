//! Release checks for paired renderer changes. No model weights, GPU, or network.
use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use cozy_eval::{
    ChangeKind, ComparisonConfig, EvalLane, EvalProtocol, EvalReport, EvalTrack, GateThresholds,
    ItemEvalScore, Verdict, aggregate_report, compare_reports, evaluate_gate, save_json_report,
    validate_lane_for_changes,
};
use serde_json::json;

const BIN: &str = env!("CARGO_BIN_EXE_cozy-eval");

fn paired_report(psnr: f64) -> EvalReport {
    let protocol = serde_json::from_value(json!({
        "suite_name": "parity", "eval_lane": "paired-parity", "changes": ["post-latent"],
        "git_sha": "abc", "runtime_version": "rc", "machine": "pod-a", "baseline_machine": "pod-a",
        "gpu_model": "rtx-4090", "execution_lane": "default", "seed": 42, "timestamp_utc": "",
        "same_pod": true
    }))
    .unwrap();
    let row: ItemEvalScore = serde_json::from_value(json!({
        "model": "example", "track": "t2i", "item_id": "a", "status": "ok",
        "paired_parity": {
            "ssim_luma": 1., "ssim_rgb": 1., "ms_ssim": 1., "norm_l1": 0.,
            "mse": 0., "psnr_db": psnr, "frac_changed": 0., "edge_diff": 0., "hist_sim": 1.
        }
    }))
    .unwrap();
    let models = vec![row.model.clone()];
    let rows = vec![row];
    let agg = aggregate_report(&rows, &models, &Default::default());
    let gate = evaluate_gate(&protocol, &agg, &GateThresholds::default(), None).unwrap();
    EvalReport::build(
        protocol,
        models,
        vec![EvalTrack::TextToImage],
        agg,
        gate,
        rows,
    )
    .unwrap()
}

#[test]
fn absolute_failure_is_not_a_successful_regression_check() {
    let dir = tempfile::tempdir().unwrap();
    let before = paired_report(99.);
    let after = paired_report(20.);
    assert_eq!(before.gate.verdict, Verdict::Pass);
    assert_eq!(after.gate.verdict, Verdict::Fail);
    save_json_report(&before, &dir.path().join("before.json")).unwrap();
    save_json_report(&after, &dir.path().join("after.json")).unwrap();
    let compare = |name: &str| {
        Command::new(BIN)
            .current_dir(dir.path())
            .args([
                "compare",
                "--baseline",
                "before.json",
                "--candidate",
                name,
                "--fail-on-regression",
            ])
            .output()
            .unwrap()
    };
    assert!(compare("before.json").status.success());
    let failed = compare("after.json");
    assert!(
        !failed.status.success(),
        "{}",
        String::from_utf8_lossy(&failed.stdout)
    );
    let report = compare_reports(&before, &after, &ComparisonConfig::default()).unwrap();
    assert_eq!(report.verdict, Verdict::Fail);
    let saved = serde_json::to_value(report).unwrap();
    assert_eq!(saved["candidate_verdict"], "FAIL");
    assert_eq!(saved["relative_verdict"], "PASS");
}

#[test]
fn partial_baseline_coverage_cannot_pass() {
    let report = paired_report(99.);
    let mut rows = report.items.clone();
    let mut missing = rows[0].clone();
    missing.item_id = "b".to_owned();
    missing.paired_parity = None;
    rows.push(missing);
    let agg = aggregate_report(&rows, &report.models, &Default::default());
    let gate = evaluate_gate(&report.protocol, &agg, &GateThresholds::default(), None).unwrap();
    assert_eq!(gate.verdict, Verdict::Fail);
}

#[test]
fn new_protocol_has_no_implicit_same_pod_claim() {
    let proto = EvalProtocol::new(
        "a",
        EvalLane::PairedParity,
        vec![ChangeKind::PostLatent],
        42,
    );
    assert!(!proto.same_pod);
    assert!(validate_lane_for_changes(EvalLane::PairedParity, &[]).is_err());
    let mut report = paired_report(99.);
    let old = report.clone();
    report.protocol = proto;
    assert_ne!(
        compare_reports(&old, &report, &Default::default())
            .unwrap()
            .verdict,
        Verdict::Pass
    );
}

fn pair(dir: &Path, width: usize) {
    let suite = json!({"suite_name":"parity","items":[{"id":"a","track":"t2i","prompt":"test"}]});
    fs::write(dir.join("suite.json"), suite.to_string()).unwrap();
    for (arm, w) in [("before", 32), ("after", width)] {
        let folder = dir.join(arm).join("example/t2i");
        fs::create_dir_all(&folder).unwrap();
        let pixels: Vec<u8> = (0..w * 32 * 3).map(|i| (i * 17 % 256) as u8).collect();
        fs::write(
            folder.join("a.png"),
            strassen_media::encode_png_rgb(&pixels, w as u32, 32).unwrap(),
        )
        .unwrap();
    }
}

fn score(dir: &Path, args: &[&str]) -> Output {
    Command::new(BIN)
        .current_dir(dir)
        .args([
            "score",
            "--manifest",
            "suite.json",
            "--eval-lane",
            "paired-parity",
            "--results-dir",
            "after",
            "--baseline-results-dir",
            "before",
            "--no-sheets",
        ])
        .args(args)
        .output()
        .unwrap()
}

const PROVENANCE: &[&str] = &[
    "--machine",
    "pod-a",
    "--baseline-machine",
    "pod-a",
    "--change",
    "post-latent",
];

#[test]
fn paired_cli_refuses_unknown_provenance() {
    let dir = tempfile::tempdir().unwrap();
    pair(dir.path(), 32);
    assert!(!score(dir.path(), &[]).status.success());
    assert!(!score(dir.path(), &PROVENANCE[..4]).status.success());
    assert!(!score(dir.path(), &PROVENANCE[4..]).status.success());
    let mut bad = PROVENANCE.to_vec();
    bad[5] = "weight-quantization";
    assert!(!score(dir.path(), &bad).status.success());
    let ok = score(dir.path(), PROVENANCE);
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let read = || {
        cozy_eval::report::load_json_report(&dir.path().join("eval_reports/scores.json")).unwrap()
    };
    assert_eq!(read().gate.verdict, Verdict::Pass);
    let mut mixed = PROVENANCE.to_vec();
    mixed[3] = "pod-b";
    assert!(score(dir.path(), &mixed).status.success());
    assert_eq!(read().gate.verdict, Verdict::Indeterminate);
}

#[test]
fn paired_cli_rejects_geometry_and_receipt_mismatches_before_pass() {
    let dir = tempfile::tempdir().unwrap();
    pair(dir.path(), 64);
    let resized = score(dir.path(), PROVENANCE);
    assert!(!resized.status.success());
    assert!(String::from_utf8_lossy(&resized.stderr).contains("geometry"));
    pair(dir.path(), 32);
    let forged = json!({"model":"example","target":"example","track":"t2i","item_id":"a",
        "status":"ok","seed":42,"machine":"other","output_sha256":"bad"});
    fs::write(
        dir.path().join("before/example/t2i/a.meta.json"),
        forged.to_string(),
    )
    .unwrap();
    let stale = score(dir.path(), PROVENANCE);
    assert!(!stale.status.success());
    assert!(String::from_utf8_lossy(&stale.stderr).contains("provenance"));
}
