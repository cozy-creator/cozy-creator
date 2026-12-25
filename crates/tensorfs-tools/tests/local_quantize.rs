//! A real CLI process owns the local writer for its entire invocation.
use std::{path::Path, process::Command};

use tensorfs::format::{ClassRef, Dtype};
use tensorfs::store::StoreWriter;
use tensorfs::{Client, Config};
use tensorfs_tools::{WriterOptions, open_writer};

fn portable_input(dir: &Path) {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let client = Client::new(Config {
                cache_dir: dir.join("fixture-store"),
                ..Config::from_env()
            })
            .unwrap();
            let mut writer = open_writer(
                &client,
                WriterOptions {
                    dest: Some(&dir.join("input.cozytensors")),
                    ..Default::default()
                },
            )
            .unwrap();
            let mut component = writer
                .component(
                    "dit",
                    ClassRef::new("test", "1", "Test"),
                    Default::default(),
                    None,
                )
                .unwrap();
            component.set_arch("cozy.test/1").unwrap();
            component
                .put(
                    "weight",
                    Dtype::F32,
                    &[1, 256],
                    &mut 1.0_f32.to_le_bytes().repeat(256).as_slice(),
                )
                .unwrap();
            writer.commit().await.unwrap();
        });
}

fn cli(dir: &Path) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_tfs"));
    c.current_dir(dir)
        .arg("--store")
        .arg(dir.join("store"))
        .arg("--json");
    c
}

#[test]
fn publish_to_owned_store_then_verify_in_a_new_process() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    portable_input(p);
    let convert = || {
        cli(p)
            .args([
                "quantize",
                "./input.cozytensors",
                "--scheme",
                "fp8.rowwise",
                "--name",
                "local/quantized",
            ])
            .output()
            .unwrap()
    };

    // A different process holding the same root must still block publication.
    let external = StoreWriter::open_exclusive(p.join("store")).unwrap();
    let busy = convert();
    assert!(!busy.status.success());
    assert!(
        String::from_utf8_lossy(&busy.stdout).contains("STORE_BUSY"),
        "{busy:?}"
    );
    drop(external);

    let converted = convert();
    assert!(converted.status.success(), "{converted:?}");
    let doc: serde_json::Value = serde_json::from_slice(&converted.stdout).unwrap();
    assert_eq!(doc["encoded_keys"], 1);
    assert_eq!(doc["lane"], "fp8");

    let verify = cli(p)
        .args(["verify", "local/quantized", "--lane", "fp8"])
        .output()
        .unwrap();
    assert!(verify.status.success(), "{verify:?}");
    let inspect = cli(p)
        .args(["inspect", "local/quantized", "--lane", "fp8"])
        .output()
        .unwrap();
    assert!(inspect.status.success(), "{inspect:?}");
    let loaded: serde_json::Value = serde_json::from_slice(&inspect.stdout).unwrap();
    assert_eq!(loaded["header"], doc["header"]);
    assert_eq!(loaded["tree"], doc["tree"]);
    assert!(
        loaded["components"][0]["tensors"][0]["encoding"]
            .as_str()
            .unwrap()
            .starts_with("fp8.rowwise")
    );
}
