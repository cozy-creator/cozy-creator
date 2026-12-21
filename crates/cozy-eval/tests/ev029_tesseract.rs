//! Scorer contract tests with a synthetic executable. No installed OCR weights or GPU.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output};

use serde_json::{Value, json};

const BIN: &str = env!("CARGO_BIN_EXE_cozy-eval");
const TESS: &[&str] = &["--ocr-backend", "tesseract"];

fn fixture() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir_all(root.join("res/control/t2i")).unwrap();
    fs::create_dir(root.join("tessdata")).unwrap();
    fs::write(root.join("tessdata/eng.traineddata"), b"fixture").unwrap();
    fs::write(
        root.join("suite.json"),
        json!({
            "suite_name":"synthetic",
            "items":[{"id":"sign","track":"t2i","prompt":"Sign","expected_text":["SALE","SALE"]}]
        })
        .to_string(),
    )
    .unwrap();
    let data: Vec<u8> = (0..64 * 32 * 3).map(|i| (i % 255) as u8).collect();
    let png = strassen_media::encode_png_rgb(&data, 64, 32).unwrap();
    fs::write(root.join("res/control/t2i/sign.png"), png).unwrap();
    dir
}

fn script(path: &Path, text: &str) {
    fs::write(path, text).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
}

fn fake(root: &Path, action: &str) {
    script(
        &root.join("tesseract"),
        &format!(
            r#"#!/bin/sh
set -eu
case "$1" in
  --version) echo "tesseract 5.3.4"; exit 0;;
  --list-langs) printf 'List of available languages in "%s/tessdata/" (1):\neng\n' "$PWD"; exit 0;;
esac
test -f "$1"
test "$2" = stdout
echo "$*" >> calls
{action}
"#
        ),
    );
}

fn score(root: &Path, dir: &str, options: &[&str]) -> Output {
    Command::new(BIN)
        .current_dir(root)
        .env("PATH", root)
        .args([
            "score",
            "--manifest",
            "suite.json",
            "--models",
            "control",
            "--results-dir",
            "res",
            "--out-dir",
            dir,
            "--protocol",
            "ocr",
            "--no-sheets",
        ])
        .args(options)
        .output()
        .unwrap()
}

fn report(root: &Path, dir: &str) -> Value {
    serde_json::from_slice(&fs::read(root.join(dir).join("scores.json")).unwrap()).unwrap()
}

#[test]
fn standalone_ocr_preserves_multiplicity_and_gates_only_when_requested() {
    let dir = fixture();
    let root = dir.path();
    fake(root, "echo SALE");
    let out = score(root, "ungated", TESS);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let data = report(root, "ungated");
    assert_eq!(data["items"][0]["ocr"]["exact_match_accuracy"], 0.5);
    assert_eq!(data["protocols"]["ocr"]["control"]["items_evaluated"], 1);
    assert_eq!(data["gate"]["verdict"], "PASS");
    assert_eq!(data["protocol"]["vlm_judge"], "disabled");
    let log = fs::read_to_string(root.join("calls")).unwrap();
    assert_eq!(log.lines().count(), 1);
    assert!(log.contains("--psm 11") && log.contains("-l eng") && !log.contains("SALE"));
    let strict = ["--ocr-backend", "tesseract", "--require-ocr-exact"];
    assert!(!score(root, "bad", &strict).status.success());
    assert_eq!(report(root, "bad")["gate"]["verdict"], "FAIL");
    fake(root, "echo SALE SALE");
    assert!(score(root, "good", &strict).status.success());
    assert_eq!(report(root, "good")["gate"]["verdict"], "PASS");
}

#[test]
fn opt_in_never_falls_back_when_tesseract_fails_or_text_is_missing() {
    let dir = fixture();
    let root = dir.path();
    assert!(!score(root, "missing", TESS).status.success());
    fake(root, "exit 9");
    assert!(!score(root, "failed", TESS).status.success());
    assert!(!root.join("failed/scores.json").exists());
    fake(root, "echo SALE SALE");
    assert!(
        !score(
            root,
            "bad-language",
            &["--ocr-backend", "tesseract", "--ocr-language", "ita"]
        )
        .status
        .success()
    );
    assert!(
        !score(root, "no-backend", &["--require-ocr-exact"])
            .status
            .success()
    );
    assert!(
        !score(root, "no-vlm", &["--ocr-backend", "vlm"])
            .status
            .success()
    );
    assert_eq!(
        fs::read_to_string(root.join("calls"))
            .unwrap()
            .lines()
            .count(),
        1
    );
    fs::remove_file(root.join("res/control/t2i/sign.png")).unwrap();
    assert!(
        !score(
            root,
            "missing-image",
            &["--ocr-backend", "tesseract", "--require-ocr-exact"]
        )
        .status
        .success()
    );
}

#[test]
fn tesseract_does_not_replace_a_requested_vlm_or_issue_duplicate_ocr_calls() {
    let dir = fixture();
    let root = dir.path();
    fake(root, "echo SALE SALE");
    fs::create_dir(root.join("project")).unwrap();
    fs::write(root.join("project/project.db"), b"scratch").unwrap();
    script(
        &root.join("judge"),
        r#"#!/bin/sh
set -eu
test "$1" = run
echo run >> calls-judge
echo '{"type":"run.completed","sequence_number":1,"run":{"status":"completed","result":{"texts":["{\"SC\":9,\"copy_paste_detected\":false,\"reasoning\":\"correct\"}"]}}}'
"#,
    );
    let judge = root.join("judge");
    let proj = root.join("project");
    let out = score(
        root,
        "both",
        &[
            "--ocr-backend",
            "tesseract",
            "--vlm-machine",
            "synthetic",
            "--cozy-bin",
            judge.to_str().unwrap(),
            "--project-dir",
            proj.to_str().unwrap(),
        ],
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let results = report(root, "both");
    assert_eq!(results["items"][0]["ocr"]["exact_match_accuracy"], 1.0);
    assert_eq!(results["items"][0]["vlm"]["sc"], 9.);
    assert_eq!(
        fs::read_to_string(root.join("calls"))
            .unwrap()
            .lines()
            .count(),
        1
    );
    assert_eq!(
        fs::read_to_string(root.join("project/calls-judge"))
            .unwrap()
            .lines()
            .count(),
        1
    );
}

#[test]
fn ocr_layout_language_assets_and_policy_are_part_of_comparison_identity() {
    let dir = fixture();
    let root = dir.path();
    fake(root, "echo SALE SALE");
    let line = [
        "--ocr-backend",
        "tesseract",
        "--ocr-language",
        "eng",
        "--ocr-layout",
        "single-line",
    ];
    assert!(score(root, "line", &line).status.success());
    let log = fs::read_to_string(root.join("calls")).unwrap();
    assert!(log.contains("--psm 7"));
    assert!(score(root, "sparse", TESS).status.success());
    assert!(
        score(
            root,
            "strict",
            &["--ocr-backend", "tesseract", "--require-ocr-exact"]
        )
        .status
        .success()
    );
    fs::write(root.join("tessdata/eng.traineddata"), b"changed").unwrap();
    assert!(score(root, "changed", TESS).status.success());
    let read = |name: &str| {
        cozy_eval::report::load_json_report(&root.join(name).join("scores.json")).unwrap()
    };
    let sparse = read("sparse");
    for other in ["line", "strict", "changed"] {
        let cmp = cozy_eval::compare_reports(&sparse, &read(other), &Default::default()).unwrap();
        assert_eq!(cmp.verdict, cozy_eval::Verdict::Indeterminate);
    }
}

#[test]
fn no_implicit_local_ocr_and_invalid_transcripts_do_not_become_scores() {
    let dir = fixture();
    let root = dir.path();
    fake(root, "printf '%05000d' 1");
    assert!(score(root, "default", &[]).status.success());
    assert!(!root.join("calls").exists());
    let over = score(root, "too-long", TESS);
    assert!(!over.status.success());
    assert!(String::from_utf8_lossy(&over.stderr).contains("exceeds OCR scoring limits"));
    fake(root, r"printf '\377'");
    let invalid = score(root, "invalid", TESS);
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("invalid or truncated"));
    assert!(!root.join("invalid/scores.json").exists());
}

#[test]
fn empty_target_set_is_rejected_and_missing_images_in_a_larger_arm_fail_coverage() {
    let dir = fixture();
    let root = dir.path();
    fake(root, "echo SALE SALE");
    fs::write(
        root.join("suite.json"),
        json!({
            "suite_name":"test",
            "items":[{"id":"sign","track":"t2i","prompt":"sign"}]
        })
        .to_string(),
    )
    .unwrap();
    let strict = ["--ocr-backend", "tesseract", "--require-ocr-exact"];
    let empty = score(root, "empty", &strict);
    assert!(!empty.status.success());
    assert!(String::from_utf8_lossy(&empty.stderr).contains("no eligible image text"));
    assert!(!root.join("calls").exists());
    fs::write(
        root.join("suite.json"),
        json!({
            "suite_name":"test",
            "items":[{"id":"sign","track":"t2i","prompt":"sign","expected_text":["SALE","SALE"]},
                {"id":"missing","track":"t2i","prompt":"sign","expected_text":["NOON"]}]
        })
        .to_string(),
    )
    .unwrap();
    assert!(!score(root, "partial", &strict).status.success());
    let result = report(root, "partial");
    assert_eq!(result["gate"]["verdict"], "FAIL");
    assert!(result["gate"]["reasons"].to_string().contains("scored 1/2"));
}
