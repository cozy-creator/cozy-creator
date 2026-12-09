use std::{env, fs, path::PathBuf};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(require_aot)");
    println!("cargo:rerun-if-env-changed=TENSORFS_REQUIRE_AOT");
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let local_dir = root.join("kernels/aot");
    let legacy_dir = root.join("../tensorfs/kernels/aot");
    let (catalog, aot_dir, is_legacy) = if local_dir.join("catalog.rs").exists() {
        (local_dir.join("catalog.rs"), local_dir, false)
    } else {
        (legacy_dir.join("catalog.rs"), legacy_dir, true)
    };
    println!(
        "cargo:rerun-if-changed={}",
        if catalog.exists() {
            aot_dir.to_string_lossy().into_owned()
        } else {
            ".".to_owned()
        }
    );
    println!("cargo:rerun-if-changed=../tensorfs-py/kernels");
    if env::var("TENSORFS_REQUIRE_AOT").is_ok_and(|v| v == "1") {
        assert!(
            catalog.exists(),
            "CUDA wheels require prebuilt TensorFS kernels; run crates/tensorfs-py/kernels/build.py first"
        );
        println!("cargo:rustc-cfg=require_aot");
    }
    let source = if catalog.exists() {
        for name in ["kernels.py", "build.py", "abi.py"] {
            assert_eq!(
                fs::read(root.join("../tensorfs-py/kernels").join(name)).unwrap(),
                fs::read(aot_dir.join(format!("source-{name}")))
                    .expect("AOT source receipt"),
                "prebuilt TensorFS kernels are stale; rebuild the AOT catalog"
            );
        }
        let raw = fs::read_to_string(&catalog).expect("read the prebuilt CUDA kernel catalog");
        if is_legacy {
            raw.replace("\"/kernels/aot/", "\"/../tensorfs/kernels/aot/")
        } else {
            raw
        }
    } else {
        "pub static BINARIES: &[Binary] = &[];\n".into()
    };
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("kernels.rs"),
        source,
    )
    .unwrap();
}
