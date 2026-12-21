//! Exhaustive hand-computable two-key fixture independent of the planning algorithm.
use serde_json::{Value, json};
use std::process::Command;

fn measurement(scheme: &str, payload: u64, errors: [f64; 2]) -> Value {
    let selected = ["a", "b"].map(|key| {
        json!({
            "encoded_payload_bytes":payload,
            "spec":{"component":"dit","key":key,"source_dtype":"F32","dtype":"F32","shape":[1,256],
                    "strategy":"fixture/1","encoding":{"scheme":scheme}}
        })
    });
    let (a, b) = (errors[0], errors[1]);
    // Reversed on purpose. The two arrays don't have an ordering contract.
    let rows = [("b", b), ("a", a)].map(|(key, error)| {
        json!({
            "component":"dit","key":key,"source_bytes_read":1024,
            "relative_frobenius":error,"sse":error*error,"energy":1.0
        })
    });
    json!({
        "schema":"tensorfs.quantization-preview/1","mode":"measure",
        "source_header":format!("sha256:{}", "a".repeat(64)), "implementation":"b".repeat(64),
        "identity":if scheme=="nvfp4" {"c".repeat(64)} else {"d".repeat(64)},
        "scheme":scheme,"selected_keys":2,"encoded_payload_bytes":payload*2,
        "source_bytes_read":2048,"measurements":rows,"selected":selected
    })
}

fn run(reports: &[Value], budget: u64, extra: &[&str]) -> std::process::Output {
    let temp = tempfile::tempdir().unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_cozy-eval"));
    cmd.arg("precision-plan")
        .arg("--max-payload-bytes")
        .arg(budget.to_string());
    for (i, report) in reports.iter().enumerate() {
        let path = temp.path().join(format!("{i}.json"));
        std::fs::write(&path, report.to_string()).unwrap();
        cmd.arg("--report").arg(path);
    }
    cmd.args(extra).output().unwrap()
}

fn plan(reports: &[Value], budget: u64, extra: &[&str]) -> Value {
    let out = run(reports, budget, extra);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn best_mixed_choice_is_invariant_to_report_order() {
    let cheap = measurement("nvfp4", 148, [0.5, 0.10]);
    let wide = measurement("fp8.rowwise", 260, [0.05, 0.01]);
    let mixed = plan(&[cheap.clone(), wide.clone()], 408, &[]);
    assert_eq!(mixed, plan(&[wide, cheap], 408, &[]));
    assert_eq!(mixed["selected_payload_bytes"], 408);
    assert_eq!(mixed["worst_relative_frobenius"], 0.1);
    assert_eq!(mixed["choices"][0]["scheme"], "fp8.rowwise");
    assert_eq!(mixed["choices"][1]["scheme"], "nvfp4");
    assert_eq!(mixed["production_qualified"], false);
}

#[test]
fn exact_protection_has_real_cost_and_unknown_keys_fail() {
    let r = measurement("nvfp4", 148, [0.5, 0.10]);
    let reports = &[r];
    let keep = &["--keep", "dit:b"];
    let m = plan(reports, 1172, keep);
    assert_eq!(m["choices"][1]["scheme"], "source");
    assert_eq!(m["selected_payload_bytes"], 1172);
    for (budget, flags) in [(1171, &keep[..]), (3000, &["--keep", "dit:c"][..])] {
        let bad = run(reports, budget, flags);
        assert!(!bad.status.success());
        assert!(bad.stdout.is_empty());
    }
    assert_eq!(plan(reports, 2048, &[])["worst_relative_frobenius"], 0.0);
}

#[test]
fn mismatched_or_missing_evidence_must_fail_closed() {
    let good = measurement("nvfp4", 148, [0.5, 0.10]);
    for (ptr, bad) in [
        (
            "/source_header",
            json!(format!("sha256:{}", "f".repeat(64))),
        ),
        ("/implementation", json!("e".repeat(64))),
        ("/selected/1/spec/shape", json!([2, 128])),
        ("/selected/0/spec/encoding/scheme", json!("nvfp4")),
        ("/mode", json!("plan")),
        ("/measurements/0/key", json!("a")),
        ("/measurements/0/sse", json!(1000.0)),
        ("/measurements/1/source_bytes_read", json!(0)),
        ("/selected_keys", json!(1)),
    ] {
        let mut report = measurement("fp8.rowwise", 260, [0.1, 0.01]);
        *report.pointer_mut(ptr).unwrap() = bad;
        let out = run(&[good.clone(), report], 500, &[]);
        assert!(!out.status.success(), "{ptr}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("precision evidence"),
            "{ptr}"
        );
        assert!(out.stdout.is_empty());
    }
}

#[test]
fn nvfp4_global_scale_pass_does_not_double_the_storage_bill() {
    let mut r = measurement("nvfp4", 148, [0.5, 0.10]);
    r["measurements"][0]["source_bytes_read"] = json!(2048);
    r["source_bytes_read"] = json!(3072);
    let p = plan(&[r], 1172, &["--keep", "dit:b"]);
    assert_eq!(p["source_payload_bytes"], 2048);
    assert_eq!(p["selected_payload_bytes"], 1172);
}
