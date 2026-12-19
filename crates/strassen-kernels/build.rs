//! Build script for `strassen-kernels`:
//! 1. Generates `$OUT_DIR/abi_generated.rs` from `kernels.toml` via `strassen-kernels-codegen` (`cr-403`).
//! 2. Generates `$OUT_DIR/kernel_pins_generated.rs` from `COZY_KERNEL_PINS_FILE` (defaulting to
//!    `crates/strassen-kernels/kernel-pins.toml`), failing closed when `COZY_REQUIRE_KERNEL_PINS=1`
//!    (`cr-404`).

use std::path::PathBuf;

fn parse_bool_env(name: &str) -> bool {
    match std::env::var(name) {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "false" => false,
            "1" | "true" => true,
            other => panic!(
                "invalid boolean value `{other}` for {name}; expected `1`, `true`, `0`, or `false`"
            ),
        },
        Err(std::env::VarError::NotPresent) => false,
        Err(std::env::VarError::NotUnicode(_)) => {
            panic!("{name} must be valid UTF-8")
        }
    }
}

fn main() {
    let manifest_dir =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set"));
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR not set"));

    // 1. Generate C-ABI bindings from `kernels.toml`.
    let spec_path = manifest_dir.join("kernels.toml");
    println!("cargo:rerun-if-changed={}", spec_path.display());

    let spec = strassen_kernels_codegen::load_spec_from_path(&spec_path)
        .unwrap_or_else(|e| panic!("failed to load {}: {e}", spec_path.display()));
    let abi_generated = strassen_kernels_codegen::generate_rust(&spec)
        .unwrap_or_else(|e| panic!("failed to generate Rust ABI bindings: {e}"));

    let abi_out = out_dir.join("abi_generated.rs");
    std::fs::write(&abi_out, abi_generated)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", abi_out.display()));

    // 2. Generate compiled-in `KERNEL_PINS` table from `COZY_KERNEL_PINS_FILE` (or default `kernel-pins.toml`).
    println!("cargo:rerun-if-env-changed=COZY_KERNEL_PINS_FILE");
    println!("cargo:rerun-if-env-changed=COZY_REQUIRE_KERNEL_PINS");
    println!("cargo:rerun-if-env-changed=COZY_KERNEL_PINS_PLATFORM_SET");

    let pins_path = match std::env::var("COZY_KERNEL_PINS_FILE") {
        Ok(raw) if !raw.trim().is_empty() => PathBuf::from(raw.trim()),
        Ok(_) | Err(std::env::VarError::NotPresent) => manifest_dir.join("kernel-pins.toml"),
        Err(std::env::VarError::NotUnicode(_)) => {
            panic!("COZY_KERNEL_PINS_FILE must be valid UTF-8")
        }
    };
    println!("cargo:rerun-if-changed={}", pins_path.display());

    let strict = parse_bool_env("COZY_REQUIRE_KERNEL_PINS");
    let platform_set_raw = std::env::var("COZY_KERNEL_PINS_PLATFORM_SET").unwrap_or_default();
    let platform_set = strassen_kernels_codegen::PlatformSet::parse(&platform_set_raw)
        .unwrap_or_else(|e| panic!("{e}"));

    let pins_manifest = strassen_kernels_codegen::load_kernel_pins_from_path(&pins_path)
        .unwrap_or_else(|e| panic!("failed to load kernel pins {}: {e}", pins_path.display()));
    let pins_generated = strassen_kernels_codegen::generate_kernel_pins_rust(
        &pins_manifest,
        &spec,
        strict,
        platform_set,
    )
    .unwrap_or_else(|e| {
        panic!(
            "kernel pins validation failed for {}: {e}",
            pins_path.display()
        )
    });

    let pins_out = out_dir.join("kernel_pins_generated.rs");
    std::fs::write(&pins_out, pins_generated)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", pins_out.display()));
}
