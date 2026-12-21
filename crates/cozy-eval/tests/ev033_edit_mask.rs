//! Real score invocations on programmatically generated, pixel-aligned controls.
use std::{fs, path::Path, process::Command};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn fixture(root: &Path, inside: bool, outside: bool) -> Value {
    let png = |pixels: &[u8]| strassen_media::encode_png_rgb(pixels, 32, 32).unwrap();
    let mut pixels = vec![255; 32 * 32 * 3];
    for y in 0..32 {
        for x in 0..32 {
            if (x / 4 + y / 4) % 2 == 0 {
                let start = 3 * (32 * y + x);
                pixels[start..start + 3].fill(100);
            }
        }
    }
    fs::write(root.join("source.png"), png(&pixels)).unwrap();
    let mut mask = vec![0; pixels.len()];
    mask[..3].fill(255);
    let encoded = png(&mask);
    fs::write(root.join("mask.png"), &encoded).unwrap();
    if inside {
        pixels[..3].fill(0);
    }
    if outside {
        pixels[3..6].fill(0);
    }
    let out = root.join("results/example/edit");
    fs::create_dir_all(&out).unwrap();
    fs::write(out.join("a.png"), png(&pixels)).unwrap();
    json!({
        "suite_name":"local", "items":[{"track":"edit","id":"a","prompt":"edit",
        "input_image":"source.png","edit_mask":{
            "path":"mask.png","sha256":hex::encode(Sha256::digest(&encoded)),
            "delta_e_threshold":5,"min_changed_inside":1,"max_changed_outside":0
        }}]
    })
}

fn score(root: &Path, suite: &Value) -> Result<Value, String> {
    fs::write(root.join("suite.json"), suite.to_string()).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_cozy-eval"))
        .current_dir(root)
        .args([
            "score",
            "--manifest",
            "suite.json",
            "--results-dir",
            "results",
            "--models",
            "example",
            "--out-dir",
            "out",
            "--no-sheets",
        ])
        .output()
        .unwrap();
    if !result.status.success() {
        return Err(String::from_utf8_lossy(&result.stderr).into_owned());
    }
    Ok(serde_json::from_slice(&fs::read(root.join("out/scores.json")).unwrap()).unwrap())
}

#[test]
fn reject_one_outside_pixel_even_with_a_valid_change_inside() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut suite = fixture(root, true, true);
    let report = score(root, &suite).unwrap();
    assert_eq!(report["gate"]["verdict"], "FAIL");
    let row = &report["items"][0];
    assert_eq!(row["extra_metrics"]["edit_mask.changed_inside"], 1.0);
    assert_eq!(row["extra_metrics"]["edit_mask.changed_outside"], 1.0);
    assert_eq!(row["failure_flags"], json!(["protected_region_changed"]));
    let md = fs::read_to_string(root.join("out/scorecard.md")).unwrap();
    assert!(md.contains("| example | a | 1 | 1 | 1 | 0 | 5 |"));

    suite["items"][0]["edit_mask"]["max_changed_outside"] = json!(1);
    let tolerated = score(root, &suite).unwrap();
    assert_eq!(tolerated["gate"]["verdict"], "PASS");
    assert_ne!(
        report["protocol"]["metric_impls"]["edit_mask"],
        tolerated["protocol"]["metric_impls"]["edit_mask"]
    );
}

#[test]
fn missing_candidate_is_not_a_measured_zero() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let suite = fixture(root, true, false);
    fs::rename(
        root.join("results/example/edit/a.png"),
        root.join("absent.png"),
    )
    .unwrap();
    let report = score(root, &suite).unwrap();
    let row = &report["items"][0];
    assert_ne!(report["gate"]["verdict"], "PASS");
    assert!(
        row["failure_flags"]
            .as_array()
            .unwrap()
            .contains(&json!("edit_mask_unmeasured"))
    );
    assert!(
        row["extra_metrics"]
            .get("edit_mask.changed_outside")
            .is_none()
    );
}

#[test]
fn preserve_tiny_edits_and_reject_wrong_location_even_after_rescoring() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let good = score(root, &fixture(root, true, false)).unwrap();
    assert_eq!(good["gate"]["verdict"], "PASS");
    let wrong = score(root, &fixture(root, false, true)).unwrap();
    let mut row: cozy_eval::ItemEvalScore =
        serde_json::from_value(wrong["items"][0].clone()).unwrap();
    row.vlm = Some(cozy_eval::metrics::vlm_judge::parse_viescore_response(r#"{"SC":10}"#).unwrap());
    row.compute_failure_flags(&Default::default());
    let flags = serde_json::to_value(row.failure_flags).unwrap();
    for name in ["protected_region_changed", "edit_region_unchanged"] {
        assert!(flags.as_array().unwrap().contains(&json!(name)));
    }
    let mut legacy = fixture(root, true, true);
    legacy["items"][0]
        .as_object_mut()
        .unwrap()
        .remove("edit_mask");
    let old = score(root, &legacy).unwrap();
    assert_eq!(old["gate"]["verdict"], "PASS");
    assert!(old["protocol"]["metric_impls"].get("edit_mask").is_none());
}

#[test]
fn reject_invalid_mask_path_digest_geometry_and_coverage() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    for (field, bad) in [
        ("path", json!("../mask.png")),
        ("sha256", json!("0".repeat(64))),
        ("min_changed_inside", json!(2)),
        ("delta_e_threshold", json!(-1)),
    ] {
        let mut spec = fixture(root, true, false);
        spec["items"][0]["edit_mask"][field] = bad;
        assert!(score(root, &spec).is_err(), "{field}");
    }
    for (width, value) in [(16, 0), (32, 0), (32, 255), (32, 128)] {
        let mut s = fixture(root, true, false);
        let bytes =
            strassen_media::encode_png_rgb(&vec![value; width * 32 * 3], width as u32, 32).unwrap();
        fs::write(root.join("mask.png"), &bytes).unwrap();
        s["items"][0]["edit_mask"]["sha256"] = json!(hex::encode(Sha256::digest(&bytes)));
        assert!(score(root, &s).is_err(), "{width} {value}");
    }
}
