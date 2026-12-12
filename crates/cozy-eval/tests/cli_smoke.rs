//! Integration tests for the compiled `cozy-eval` CLI binary covering bare-filename outputs,
//! `--lora` forwarding, and multi-model `--label` refusal.

use std::process::Command;

use cozy_eval::manifest::{ChangeKind, EvalLane, EvalTrack};
use cozy_eval::report::{EvalReport, save_json_report};
use cozy_eval::validity::{
    EvalProtocol, GateThresholds, ItemEvalScore, aggregate_report, evaluate_gate,
};

#[test]
fn cli_bare_filenames_lora_forwarding_and_multi_model_label_refusal() {
    let bin = env!("CARGO_BIN_EXE_cozy-eval");
    let dir = tempfile::tempdir().unwrap();

    // 1. Multi-model + --label must fail cleanly rather than colliding outputs
    let bad_label = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "run",
            "--models",
            "qwen-image-2,fibo-2",
            "--tracks",
            "t2i",
            "--label",
            "shared_label",
            "--dry-run",
        ])
        .output()
        .expect("run cozy-eval");
    assert!(!bad_label.status.success());
    let stderr = String::from_utf8_lossy(&bad_label.stderr);
    assert!(stderr.contains("--label"), "expected --label refusal, got: {stderr}");

    // 2. Single model + --label + --lora forwards `--lora` in dry-run argv
    let ok_lora = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "run",
            "--models",
            "flux-3-klein",
            "--tracks",
            "t2i",
            "--items",
            "t2i_01_counting_boxes",
            "--label",
            "step_500",
            "--lora",
            "org/char-lora@step500:0.8",
            "--dry-run",
        ])
        .output()
        .expect("run cozy-eval with --lora");
    assert!(
        ok_lora.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&ok_lora.stderr)
    );
    let stdout = String::from_utf8_lossy(&ok_lora.stdout);
    assert!(
        stdout.contains("--lora org/char-lora@step500:0.8"),
        "expected --lora in dry-run output, got:\n{stdout}"
    );

    // 3. Bare filenames for `compare --out-md diff.md --out-json diff.json` succeed (no create_dir_all(""))
    let proto = EvalProtocol::new(
        "suite_v1",
        EvalLane::QualityBenchmark,
        vec![ChangeKind::NewWeights],
        42,
    );
    let row = ItemEvalScore {
        model: "flux-3-klein".to_owned(),
        track: EvalTrack::TextToImage,
        item_id: "t2i_01".to_owned(),
        category: "counting".to_owned(),
        is_human: false,
        expect_scene_change: false,
        status: "ok".to_owned(),
        elapsed_s: Some(1.5),
        output_image: None,
        input_image: None,
        signal: None,
        copy_paste: None,
        face_id: None,
        vlm: None,
        subject_sim: None,
        image_text_sim: None,
        extra_metrics: Default::default(),
        failure_flags: Vec::new(),
    };
    let models = vec!["flux-3-klein".to_owned()];
    let agg = aggregate_report(std::slice::from_ref(&row), &models, &Default::default());
    let gate = evaluate_gate(&proto, &agg, &GateThresholds::default(), None).unwrap();
    let report = EvalReport::build(
        proto,
        models,
        vec![EvalTrack::TextToImage],
        agg,
        gate,
        vec![row],
    )
    .unwrap();
    save_json_report(&report, &dir.path().join("base.json")).unwrap();
    save_json_report(&report, &dir.path().join("cand.json")).unwrap();

    let cmp = Command::new(bin)
        .current_dir(dir.path())
        .args([
            "compare",
            "--baseline",
            "base.json",
            "--candidate",
            "cand.json",
            "--out-md",
            "diff.md",
            "--out-json",
            "diff.json",
        ])
        .output()
        .expect("run cozy-eval compare");
    assert!(
        cmp.status.success(),
        "bare-filename compare failed: {}",
        String::from_utf8_lossy(&cmp.stderr)
    );
    assert!(dir.path().join("diff.md").is_file());
    assert!(dir.path().join("diff.json").is_file());
}
