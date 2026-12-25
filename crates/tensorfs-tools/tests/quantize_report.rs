//! Exercise the tfs process and an interrupted writer against two tiny F32 matrices.
use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use serde_json::Value;
use tensorfs::format::{ClassRef, Dtype};
use tensorfs::{Client, Config, Open};
use tensorfs_tools::quantize::{select_tensors, SchemeSpec, SelectionOptions};
use tensorfs_tools::{open_writer, ConversionControl, Quantization, WriterOptions};

fn fixture(dir: &Path, interrupt: bool) {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let client = Client::new(Config {
                cache_dir: dir.join("store"),
                ..Config::from_env()
            })
            .unwrap();
            let mut writer = open_writer(
                &client,
                WriterOptions {
                    dest: Some(&dir.join("in.cozytensors")),
                    ..Default::default()
                },
            )
            .unwrap();
            for (component, value) in [("first", 0.0_f32), ("second", 1.0)] {
                let mut c = writer
                    .component(
                        component,
                        ClassRef::new("test", "1", "Test"),
                        Default::default(),
                        None,
                    )
                    .unwrap();
                c.set_arch("cozy.test/1").unwrap();
                c.put(
                    "weight",
                    Dtype::F32,
                    &[1, 256],
                    &mut value.to_le_bytes().repeat(256).as_slice(),
                )
                .unwrap();
                c.put(
                    "bias",
                    Dtype::F32,
                    &[1],
                    &mut value.to_le_bytes().as_slice(),
                )
                .unwrap();
            }
            writer.commit().await.unwrap();
            if interrupt {
                let source = client
                    .open(
                        dir.join("in.cozytensors").to_str().unwrap(),
                        &Open {
                            gpus: Some(vec![]),
                            ..Default::default()
                        },
                    )
                    .await
                    .unwrap();
                let specs = select_tensors(
                    &source,
                    &SelectionOptions {
                        default_scheme: &SchemeSpec::parse("fp8.rowwise").unwrap(),
                        overrides: &[],
                        components: &[],
                        includes: &[],
                        excludes: &[],
                        output_precision: "preserve",
                        strict_includes: true,
                        always_apply_scheme_default_excludes: false,
                        require_all_components: true,
                    },
                )
                .unwrap();
                let mut partial = open_writer(
                    &client,
                    WriterOptions {
                        dest: Some(&dir.join("out.cozytensors")),
                        base: Some(&source),
                        resume: Some("partial"),
                        ..Default::default()
                    },
                )
                .unwrap();
                let options = Quantization {
                    tensors: &specs.tensors,
                    component: Some("first"),
                    calibration: None,
                    max_buffer_bytes: 1 << 20,
                    max_new_bytes: u64::MAX,
                    max_relative_frobenius: None,
                    control: &ConversionControl::default(),
                };
                let result = partial.quantize(&source, &options).await.unwrap();
                let mut json = Vec::new();
                use tensorfs_tools::quantize::write_report;
                write_report(&mut json, &source, &options, &result).unwrap();
                let report: Value = serde_json::from_slice(&json).unwrap();
                assert_eq!(report["coverage"]["unmeasured"], 1);
                assert_eq!(row(&report, "second", "weight")["status"], "unmeasured");
                assert_eq!(report["worst_relative_frobenius"], Value::Null);
                // A bounded sink fills before the JSON header finishes.
                assert!(write_report(&mut [0u8; 8][..], &source, &options, &result).is_err());
                // Drop before commit so the CLI must resume the first component from the journal.
            }
        });
}

fn quantize(dir: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tfs"))
        .current_dir(dir)
        .args([
            "quantize",
            "in.cozytensors",
            "--json",
            "--store",
            "store",
            "--dest",
            "out.cozytensors",
        ])
        .args(extra)
        .output()
        .unwrap()
}

fn read_report(dir: &Path, extra: &[&str]) -> Value {
    let out = quantize(dir, extra);
    assert!(out.status.success(), "{out:?}");
    let summary: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(summary.get("tensors").is_none());
    serde_json::from_slice(&fs::read(dir.join("report.json")).unwrap()).unwrap()
}

fn row<'a>(doc: &'a Value, comp: &str, key: &str) -> &'a Value {
    doc["tensors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["component"] == comp && row["key"] == key)
        .unwrap()
}

#[test]
fn fresh_measurements_cover_every_key_and_leave_output_bytes_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    fixture(p, false);
    let plain = quantize(p, &["--scheme", "ggml.q8_0"]);
    assert!(plain.status.success(), "{plain:?}");
    fs::rename(p.join("out.cozytensors"), p.join("plain.cozytensors")).unwrap();
    let report = read_report(p, &["--scheme", "ggml.q8_0", "--report", "report.json"]);
    assert_eq!(
        fs::read(p.join("plain.cozytensors")).unwrap(),
        fs::read(p.join("out.cozytensors")).unwrap()
    );
    assert_eq!(report["coverage"]["measured"], 2);
    assert_eq!(report["coverage"]["excluded"], 2);
    assert_eq!(report["coverage"]["saturation_measured"], 0);
    assert_eq!(report["tensors"].as_array().unwrap().len(), 4);
    let exact = row(&report, "first", "weight");
    assert_eq!(exact["status"], "measured");
    assert_eq!(exact["source_payload_bytes"], 1024);
    assert_eq!(exact["measurement"]["energy"], 0.0);
    assert_eq!(exact["measurement"]["relative_frobenius"], 0.0);
    assert_eq!(exact["measurement"]["saturated_elements"], Value::Null);
    assert_eq!(exact["measurement"]["new_bytes_written"], 272);
    assert_eq!(
        row(&report, "second", "weight")["measurement"]["energy"],
        256.0
    );
    assert_eq!(row(&report, "first", "bias")["status"], "excluded");
    assert!(report["identity"].as_str().unwrap().len() >= 64);
}

#[test]
fn resumed_keys_have_no_measurements_and_measured_zero_is_distinct() {
    let dir = tempfile::tempdir().unwrap();
    fixture(dir.path(), true);
    let report = read_report(
        dir.path(),
        &[
            "--scheme",
            "fp8.rowwise",
            "--resume",
            "partial",
            "--report",
            "report.json",
        ],
    );
    assert_eq!(report["coverage"]["measured"], 1);
    assert_eq!(report["coverage"]["reused"], 1);
    assert_eq!(report["coverage"]["saturation_measured"], 1);
    assert_eq!(row(&report, "first", "weight")["status"], "reused");
    assert_eq!(row(&report, "first", "weight")["measurement"], Value::Null);
    assert_eq!(
        row(&report, "second", "weight")["measurement"]["saturated_elements"],
        0
    );
}

#[test]
fn report_output_errors_do_not_publish_or_replace_a_file() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    fixture(p, false);
    fs::write(p.join("occupied"), b"preserve").unwrap();
    for path in ["occupied", "missing/report", "./out.cozytensors", "--json"] {
        let out = quantize(p, &["--report", path]);
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stdout).contains("--report"));
        assert!(!p.join("out.cozytensors").exists());
        assert_eq!(fs::read(p.join("occupied")).unwrap(), b"preserve");
    }
}
