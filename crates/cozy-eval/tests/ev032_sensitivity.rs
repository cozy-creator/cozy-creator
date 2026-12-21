//! Independent synthetic measurements for the offline sensitivity command.
use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use serde_json::{Value, json};

const BIN: &str = env!("CARGO_BIN_EXE_cozy-eval");

fn tensor(dir: &Path, name: &str, values: &[f32]) -> String {
    let file = format!("{name}.f32");
    let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(dir.join(&file), bytes).unwrap();
    file
}

fn capture(input: &str, reference: &str, candidate: &str, layer: &str) -> Value {
    json!({
        "split":"calibration", "case_id":"case", "probe":"operator", "task":"edit", "conditioning":"reference",
        "step":3, "seed":42, "layer":layer, "input_shape":[1,2], "output_shape":[1,2],
        "reference":{"input":input,"output":reference}, "candidate":{"input":input,"output":candidate}
    })
}

fn run(dir: &Path, rows: Vec<Value>) -> Output {
    let manifest =
        json!({"schema":"cozy.sensitivity/1","model":"m@1","recipe":"example","captures":rows});
    fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    Command::new(BIN)
        .current_dir(dir)
        .args([
            "sensitivity",
            "--manifest",
            "manifest.json",
            "--out-json",
            "result.json",
        ])
        .output()
        .unwrap()
}

fn measure(dir: &Path, rows: Vec<Value>) -> Value {
    let out = run(dir, rows);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&fs::read(dir.join("result.json")).unwrap()).unwrap()
}

#[test]
fn equal_weight_errors_have_different_activation_impact() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path();
    // W = I, perturb either diagonal by +1. Both ||dW||_F = 1.
    let x = tensor(dir, "x", &[10., 1.]);
    let first = tensor(dir, "first", &[20., 1.]);
    let second = tensor(dir, "second", &[10., 2.]);
    let a = capture(&x, &x, &first, "a");
    let b = capture(&x, &x, &second, "b");
    let y = tensor(dir, "y", &[1., 10.]);
    let mut hold = capture(&y, &y, &tensor(dir, "hold", &[2., 10.]), "a");
    hold["split"] = json!("held-out");
    hold["seed"] = json!(43);
    hold["case_id"] = json!("held-out-case");
    let report = measure(dir, vec![b, a, hold]);
    let rows = report["measurements"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0]["layer"], "a");
    assert_eq!(rows[0]["candidate_capture"]["output"], "first.f32");
    assert_eq!(rows[1]["layer"], "b");
    let high = rows[0]["candidate"]["relative_l2"].as_f64().unwrap();
    let low = rows[1]["candidate"]["relative_l2"].as_f64().unwrap();
    assert!((high - 10. / 101f64.sqrt()).abs() < 1e-12 && (high / low - 10.).abs() < 1e-12);
    assert_eq!(rows[2]["split"], "held-out");
    assert_eq!(
        rows[2]["candidate"]["relative_l2"],
        rows[1]["candidate"]["relative_l2"]
    );
}

#[test]
fn restoration_and_zero_energy_are_explicit() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path();
    let x = tensor(dir, "x", &[1., 2.]);
    let zeros = tensor(dir, "zero", &[0., 0.]);
    let mut row = capture(&x, &zeros, &x, "layer");
    row["probe"] = json!("denoiser");
    row["restored"] = json!({"input":x,"output":zeros});
    let report = measure(dir, vec![row]);
    let metric = &report["measurements"][0];
    assert_eq!(metric["candidate"]["relative_l2"], Value::Null);
    assert_eq!(metric["candidate"]["max_abs_error"], 2.);
    assert_eq!(metric["restored"]["relative_l2"], 0.);
    assert_eq!(metric["reduction_fraction"], 1.);
}

#[test]
fn logits_use_distribution_drift_even_when_absolute_offsets_change() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path();
    let x = tensor(dir, "x", &[0., 1.]);
    let mut row = capture(&x, &x, &tensor(dir, "shift", &[100., 101.]), "decode");
    row["probe"] = json!("logits");
    row["restored"] = json!({"input":x,"output":tensor(dir,"flip",&[1.,0.])});
    let report = measure(dir, vec![row]);
    let result = &report["measurements"][0];
    assert!(result["candidate"]["mean_kl_nats"].as_f64().unwrap().abs() < 1e-12);
    let kl = result["restored"]["mean_kl_nats"].as_f64().unwrap();
    assert!((kl - 0.5f64.tanh()).abs() < 1e-12);
    assert_eq!(result["restored"]["top1_disagreement"], 1.);
}

#[test]
fn reject_mismatch_nonfinite_sketch_and_split_leakage() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path();
    let x = tensor(dir, "x", &[1., 2.]);
    let y = tensor(dir, "y", &[3., 4.]);
    let row = capture(&x, &x, &y, "layer");
    let mut mismatch = row.clone();
    mismatch["candidate"]["input"] = json!(y);
    let mut short = row.clone();
    short["output_shape"] = json!([2, 2]);
    let mut sketch = row.clone();
    sketch["reference"] = json!({"sketch":[1.,2.]});
    let mut nonfinite = row.clone();
    nonfinite["candidate"]["output"] = json!(tensor(dir, "nan", &[f32::NAN, 1.]));
    let mut held = row.clone();
    held["split"] = json!("held-out");
    held["case_id"] = json!("other-id-same-input");
    for bad in [
        vec![mismatch],
        vec![short],
        vec![sketch],
        vec![nonfinite],
        vec![row.clone(), row.clone()],
        vec![row, held],
    ] {
        let output = run(dir, bad);
        assert!(!output.status.success());
        assert!(!String::from_utf8_lossy(&output.stderr).contains("unrecognized subcommand"));
        assert!(!dir.join("result.json").exists());
    }
}

#[test]
fn missed_percentile_sample_still_contributes_to_full_tensor_metrics() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path();
    let mut values = vec![1.; 8192];
    let reference = tensor(dir, "reference", &values);
    // Only odd rows enter the 4096 midpoint samples.
    values[2000] = 65.;
    let output = tensor(dir, "output", &values);
    let mut row = capture(&output, &reference, &output, "block");
    row["input_shape"] = json!([8192, 1]);
    row["output_shape"] = json!([8192, 1]);
    let report = measure(dir, vec![row]);
    let r = &report["measurements"][0];
    assert_eq!(r["input"]["peak_row"], 2000);
    let err = &r["candidate"];
    assert_eq!(err["max_abs_error"], 64.);
    assert_eq!(err["worst_row"], 2000);
    assert_eq!(err["percentile_rows"], 4096);
    assert_eq!(err["p99_row_rms"], 0.);
    assert!((err["relative_l2"].as_f64().unwrap() - 0.5f64.sqrt()).abs() < 1e-12);
}
