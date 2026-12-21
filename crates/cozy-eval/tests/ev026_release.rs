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
    paired_report_items(&[psnr])
}

fn paired_report_items(psnrs: &[f64]) -> EvalReport {
    let protocol = serde_json::from_value(json!({
        "suite_name": "parity", "eval_lane": "paired-parity", "changes": ["post-latent"],
        "git_sha": "abc", "runtime_version": "rc", "machine": "pod-a", "baseline_machine": "pod-a",
        "gpu_model": "rtx-4090", "execution_lane": "default", "seed": 42, "timestamp_utc": "",
        "same_pod": true, "paired_source": "test-control"
    }))
    .unwrap();
    let rows: Vec<ItemEvalScore> = psnrs
        .iter()
        .enumerate()
        .map(|(i, psnr)| {
            serde_json::from_value(json!({
                "model": "example", "track": "t2i", "item_id": format!("item-{i}"), "status": "ok",
                "extra_metrics": {"paired_native_psnr_db": psnr},
                "paired_parity": {
                    "ssim_luma": 1., "ssim_rgb": 1., "ms_ssim": 1., "norm_l1": 0.,
                    "mse": 0., "psnr_db": psnr, "frac_changed": 0., "edge_diff": 0., "hist_sim": 1.
                }
            }))
            .unwrap()
        })
        .collect();
    let models = vec![rows[0].model.clone()];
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
fn one_broken_item_cannot_be_averaged_away() {
    let mut psnrs = vec![99.; 9];
    psnrs.push(20.);
    assert_eq!(paired_report_items(&psnrs).gate.verdict, Verdict::Fail);
    assert_eq!(paired_report_items(&[99.; 10]).gate.verdict, Verdict::Pass);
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
    report.protocol.same_pod = proto.same_pod;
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

#[test]
fn paired_video_checks_every_timestamp_and_frame() {
    if ["ffprobe", "ffmpeg"]
        .into_iter()
        .any(|tool| Command::new(tool).arg("-version").output().is_err())
    {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let make = |name: &str, filter: &str| {
        let file = dir.path().join(name);
        let out = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x64:rate=8:duration=1",
                "-vf",
                filter,
                "-c:v",
                "mpeg4",
                "-g",
                "1",
                "-threads",
                "1",
            ])
            .arg(&file)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        file
    };
    let reference = make("base.mp4", "null");
    let damaged = make("middle.mp4", "negate=enable=eq(n\\,3)");
    let short = make("truncated.mp4", "trim=end_frame=7");
    let psnr = |path: &Path| {
        cozy_eval::metrics::video::paired_video_psnr(&reference, path, &Default::default())
    };
    assert_eq!(psnr(&reference).unwrap(), 99.);
    assert!(psnr(&damaged).unwrap() < 10.);
    assert!(psnr(&short).is_err());
}

#[test]
fn fine_detail_must_survive_even_when_thumbnail_psnr_is_high() {
    let dir = tempfile::tempdir().unwrap();
    pair(dir.path(), 1024);
    // A 1024x32 alternating +/-10 RGB pattern nearly cancels when rescaled by 2.
    // At native resolution every channel has |error| = 10, or ~28.13 dB.
    for (arm, amplitude) in [("before", 0i32), ("after", 10)] {
        let pixels: Vec<u8> = (0..1024 * 32)
            .flat_map(|n| {
                let base = 30 + (n % 1024) / 6;
                let diff = if n % 2 == 0 { amplitude } else { -amplitude };
                [(base + diff) as u8; 3]
            })
            .collect();
        fs::write(
            dir.path().join(arm).join("example/t2i/a.png"),
            strassen_media::encode_png_rgb(&pixels, 1024, 32).unwrap(),
        )
        .unwrap();
    }
    assert!(score(dir.path(), PROVENANCE).status.success());
    let report =
        cozy_eval::report::load_json_report(&dir.path().join("eval_reports/scores.json")).unwrap();
    let paired = &report.aggregates["example"].tracks[&EvalTrack::TextToImage];
    assert!(paired.psnr_db.as_ref().unwrap().mean > 36.);
    assert!((paired.paired_native_psnr_db.as_ref().unwrap().mean - 28.13).abs() < 0.01);
    assert_eq!(report.gate.verdict, Verdict::Fail);
}
