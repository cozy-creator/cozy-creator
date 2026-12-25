use std::path::Path;
use std::process::{Command, Output};

use serde_json::Value;
use tensorfs::format::{ClassRef, Dtype};
use tensorfs::{Client, Config};
use tensorfs_tools::{open_writer, WriterOptions};

fn fixture(dir: &Path) {
    with_rows(dir, 2);
}

fn with_rows(dir: &Path, rows: usize) {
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
            let mut w = open_writer(
                &client,
                WriterOptions {
                    dest: Some(&dir.join("in.cozytensors")),
                    ..Default::default()
                },
            )
            .unwrap();
            {
                let mut c = w
                    .component(
                        "main",
                        ClassRef::new("test", "1.0.0", "Demo"),
                        Default::default(),
                        None,
                    )
                    .unwrap();
                c.set_arch("cozy.test/1").unwrap();
                let values: Vec<_> = (0..rows * 256)
                    .flat_map(|n| match n {
                        x if x == (rows - 1) * 256 + 35 => 1f32.to_le_bytes(),
                        x if x / 256 == rows - 1 => 0f32.to_le_bytes(),
                        _ => (((n % 256) as f32 - 128.0) / 257.0).to_le_bytes(),
                    })
                    .collect();
                c.put(
                    "a.weight",
                    Dtype::F32,
                    &[rows as u64, 256],
                    &mut values.as_slice(),
                )
                .unwrap();
                c.put(
                    "bias",
                    Dtype::F32,
                    &[1],
                    &mut 0.0_f32.to_le_bytes().as_slice(),
                )
                .unwrap();
                c.put("skip", Dtype::F32, &[1, 256], &mut &values[..1024])
                    .unwrap();
            }
            w.commit().await.unwrap();
        });
}

fn invoke(dir: &Path, verb: &str, scheme: &str, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tfs"))
        .current_dir(dir)
        .args([
            verb,
            "in.cozytensors",
            "--store",
            "store",
            "--json",
            "--scheme",
            scheme,
            "--exclude",
            "skip",
        ])
        .args(extra)
        .output()
        .unwrap()
}
fn ok(out: Output) -> Value {
    assert!(out.status.success(), "{out:?}");
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn plan_and_measure_agree_with_real_conversion_without_output() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fixture(dir);
    for scheme in [
        "fp8.rowwise",
        "int8.convrot",
        "w4a8.convrot",
        "nvfp4",
        "ggml.q8_0",
        "ggml.q5_0",
        "ggml.q5_1",
        "ggml.q4_k",
        "ggml.q5_k",
        "ggml.q6_k",
    ] {
        let plan = ok(invoke(dir, "plan", scheme, &[]));
        assert_eq!(plan["selected_keys"], 1);
        assert_eq!(plan["source_bytes_read"], 0);
        assert_eq!(plan["excluded"][0]["reason"], "rank");
        assert_eq!(plan["excluded"][1]["reason"], "exclude");
        let measured = ok(invoke(dir, "measure", scheme, &[]));
        assert_eq!(plan["selected"], measured["selected"]);
        let outlier = &measured["measurements"][0]["largest_row_outlier"];
        assert_eq!(outlier["row"], 1);
        assert_eq!(outlier["column"], 35);
        assert_eq!(outlier["peak_to_rms"], 16.0);
        assert_eq!(
            measured["measurements"][0]["saturated_elements"].is_null(),
            scheme.starts_with("ggml.")
        );
        assert_eq!(measured["new_bytes_written"], 0);
        assert_eq!(measured["written_tensors"], 0);
        assert!(!dir.join("out.cozytensors").exists());
        let real = ok(invoke(
            dir,
            "quantize",
            scheme,
            &["--dest", "out.cozytensors"],
        ));
        assert_eq!(
            plan["encoded_payload_bytes"], real["new_bytes_written"],
            "{scheme}"
        );
        assert_eq!(
            measured["worst_relative_frobenius"], real["worst_relative_frobenius"],
            "{scheme}"
        );
        assert_eq!(measured["source_bytes_read"], real["source_bytes_read"]);
        std::fs::remove_file(dir.join("out.cozytensors")).unwrap();
    }
}

#[test]
fn nvfp4_scans_later_chunks_for_the_global_maximum() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    with_rows(dir, 768);
    let measured = ok(invoke(dir, "measure", "nvfp4", &["--max-buffer-mib", "1"]));
    let real = ok(invoke(
        dir,
        "quantize",
        "nvfp4",
        &["--max-buffer-mib", "1", "--dest", "out.cozytensors"],
    ));
    assert_eq!(
        measured["worst_relative_frobenius"],
        real["worst_relative_frobenius"]
    );
    assert_eq!(measured["source_bytes_read"], 2 * 768 * 256 * 4);
    assert_eq!(
        measured["measurements"][0]["largest_row_outlier"]["row"],
        767
    );
    assert_eq!(measured["measurements"][0]["amax"], 1.0);
}

#[test]
fn only_measure_requires_a_valid_payload() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    fixture(dir);
    let path = dir.join("in.cozytensors");
    let (_, bytes, header) = tensorfs::store::file::header(&path).unwrap();
    let (layout, _) = tensorfs::store::file::layout(&header, bytes.len() as u64).unwrap();
    let mut data = std::fs::read(&path).unwrap();
    data[layout[0].0 as usize] ^= 1;
    std::fs::write(path, data).unwrap();
    assert_eq!(
        ok(invoke(dir, "plan", "ggml.q8_0", &[]))["source_bytes_read"],
        0
    );
    assert!(!invoke(dir, "measure", "ggml.q8_0", &[]).status.success());
}

#[test]
fn analysis_rejects_writer_options_and_ineligible_inputs() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fixture(dir);
    for verb in ["plan", "measure"] {
        for flag in ["--upload", "--dest", "--name", "--resume"] {
            let out = invoke(dir, verb, "fp8.rowwise", &[flag, "local/blocked"]);
            assert!(!out.status.success());
        }
        let out = invoke(dir, verb, "fp8.rowwise", &["--include", "bias"]);
        assert!(!out.status.success());
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("rank-2")
                || String::from_utf8_lossy(&out.stderr).contains("rank-2")
        );
    }
}
