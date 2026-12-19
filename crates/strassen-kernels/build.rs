//! Build script for `strassen-kernels`: generates `$OUT_DIR/abi_generated.rs` from
//! `kernels.toml` via `strassen-kernels-codegen` (`cr-403`).

use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set"),
    );
    let spec_path = manifest_dir.join("kernels.toml");
    println!("cargo:rerun-if-changed={}", spec_path.display());

    let spec = strassen_kernels_codegen::load_spec_from_path(&spec_path)
        .unwrap_or_else(|e| panic!("failed to load {}: {e}", spec_path.display()));
    let generated = strassen_kernels_codegen::generate_rust(&spec)
        .unwrap_or_else(|e| panic!("failed to generate Rust ABI bindings: {e}"));

    let out_dir =
        PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let out_file = out_dir.join("abi_generated.rs");
    std::fs::write(&out_file, generated)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", out_file.display()));
}
