//! No model inference, network or live machine. These exercise the CLI handoff.
use serde_json::Value;
use std::fs;
use std::path::Path;
use std::process::{Command, Output};

fn bench(dir: &Path, verb: &str) -> Command {
    fs::write(
        dir.join("suite.json"),
        r#"[{"id":"t2i","title":"Fixture","category":"t2i","prompt":"fixture","is_human":true}]"#,
    )
    .unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_cozy-eval"));
    cmd.current_dir(dir)
        .args(["bench", verb, "--suite", "suite.json", "--out", "report"])
        .args(["--cache-dir", "cache", "--cozy-bin", "./no-live-cozy"]);
    if verb == "rc" {
        cmd.args(["--machine", "unused", "--models", "qwen-image-2"])
            .args(["--gpu", "rtx-4060-ti", "--version", "0.30.0-rc.1"]);
    }
    cmd
}

fn report(dir: &Path, output: Output) -> Value {
    assert!(output.status.success(), "{output:?}");
    serde_json::from_slice(&fs::read(dir.join("report/report-data.json")).unwrap()).unwrap()
}

#[test]
fn rc_and_report_expose_the_same_native_weight_options() {
    let dir = tempfile::tempdir().unwrap();
    for verb in ["rc", "report"] {
        let out = bench(dir.path(), verb).arg("--help").output().unwrap();
        assert!(out.status.success(), "{out:?}");
        let help = String::from_utf8(out.stdout).unwrap();
        for flag in [
            "--yunet-model",
            "--arcface-model",
            "--face-id-dir",
            "--clip-vision-model",
            "--dinov2-weights",
        ] {
            assert!(help.contains(flag), "bench {verb} did not expose {flag}");
        }
    }
}

#[test]
fn rc_dry_run_and_skip_eval_load_no_weights_or_judge() {
    for verb in ["rc", "report"] {
        let dir = tempfile::tempdir().unwrap();
        let mut cmd = bench(dir.path(), verb);
        if verb == "rc" {
            cmd.args(["--dry-run", "--no-vlm"]);
        } else {
            cmd.arg("--skip-eval");
        }
        let out = cmd
            .args(["--face-id-dir", "./unavailable"])
            .args(["--clip-vision-model", "./unavailable-clip.safetensors"])
            .args(["--dinov2-weights", "./unavailable-dino.safetensors"])
            .output()
            .unwrap();
        let data = report(dir.path(), out);
        assert_eq!(data["scoring"]["skipped"], true);
        assert_eq!(data["scoring"]["vlm_enabled"], false);
        for name in ["face_id", "clip_i", "dinov2_i"] {
            assert_eq!(data["scoring"][name]["configured"], false);
            assert_eq!(data["scoring"][name]["measured_records"], 0);
        }
    }
}

#[test]
fn absent_weights_are_not_identity_evidence() {
    let dir = tempfile::tempdir().unwrap();
    let data = report(dir.path(), bench(dir.path(), "report").output().unwrap());
    assert_eq!(data["scoring"]["skipped"], false);
    assert_eq!(data["scoring"]["face_id"]["configured"], false);
    assert_eq!(data["scoring"]["face_id"]["measured_records"], 0);
    assert_eq!(data["scoring"]["vlm_enabled"], false);
}

#[test]
fn invalid_native_options_fail_before_remote_work() {
    let dir = tempfile::tempdir().unwrap();
    for verb in ["rc", "report"] {
        for (flag, expected) in [
            ("--yunet-model", "requires --arcface-model"),
            ("--arcface-model", "requires --yunet-model"),
            ("--face-id-dir", "does not exist"),
            ("--clip-vision-model", "missing-weights"),
            ("--dinov2-weights", "missing-weights"),
            ("--clip-text-model", "retired"),
        ] {
            let out = bench(dir.path(), verb)
                .args([flag, "missing-weights"])
                .output()
                .unwrap();
            let error = String::from_utf8_lossy(&out.stderr);
            assert!(!out.status.success(), "bench {verb} accepted {flag}");
            assert!(error.contains(expected), "bench {verb} {flag}: {error}");
            assert!(!dir.path().join("cache").exists());
        }
    }
}

#[test]
fn native_only_mode_cannot_silently_drop_an_explicit_judge() {
    let dir = tempfile::tempdir().unwrap();
    let out = bench(dir.path(), "rc")
        .args(["--no-vlm", "--vlm-machine", "explicit", "--dry-run"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let error = String::from_utf8_lossy(&out.stderr);
    assert!(
        error.contains("--vlm-machine") && error.contains("--no-vlm"),
        "{error}"
    );
}

#[test]
fn discovered_weights_must_be_nonempty_before_a_render() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("yunet.safetensors"), b"fixture").unwrap();
    fs::write(dir.path().join("auraface.safetensors"), []).unwrap();
    for verb in ["rc", "report"] {
        let out = bench(dir.path(), verb)
            .args(["--face-id-dir", "."])
            .output()
            .unwrap();
        assert!(!out.status.success());
        let error = String::from_utf8_lossy(&out.stderr);
        assert!(
            error.contains("auraface.safetensors") && error.contains("non-empty"),
            "{error}"
        );
        assert!(!dir.path().join("cache").exists());
    }
}
