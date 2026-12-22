//! Build script for `strassen-kernels`:
//! 1. Generates `$OUT_DIR/abi_generated.rs` from `csrc/include/strassen_kernels_abi.h` via
//!    `strassen-kernels-codegen` (`cr-403`, `cr-440`).
//! 2. Generates `$OUT_DIR/kernel_pins_generated.rs` from `COZY_KERNEL_PINS_FILE` (defaulting to
//!    `crates/strassen-kernels/kernel-pins.toml`), with **code-driven** strictness resolved purely
//!    from Cargo profile and Cargo features (`strict-kernel-pins*`, `dev-unpinned-kernels`) —
//!    NEVER from a shell environment variable logic gate (`cr-404`, `cl-1446`).

use std::path::PathBuf;

use strassen_kernels_codegen::{
    KernelPinsBuildFeatures, detect_cargo_profile_dir, resolve_kernel_pins_build_policy,
};

fn main() {
    let manifest_dir =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set"));
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR not set"));

    // 1. Generate C-ABI bindings from `csrc/include/strassen_kernels_abi.h`.
    let spec_path = manifest_dir.join("csrc/include/strassen_kernels_abi.h");
    println!("cargo:rerun-if-changed={}", spec_path.display());

    let spec = strassen_kernels_codegen::load_spec_from_path(&spec_path)
        .unwrap_or_else(|e| panic!("failed to load {}: {e}", spec_path.display()));
    let abi_generated = strassen_kernels_codegen::generate_rust(&spec)
        .unwrap_or_else(|e| panic!("failed to generate Rust ABI bindings: {e}"));

    let abi_out = out_dir.join("abi_generated.rs");
    std::fs::write(&abi_out, abi_generated)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", abi_out.display()));

    // 2. Reject retired build env-var logic gates loudly (`cl-1446`, Owner Rule #2).
    println!("cargo:rerun-if-env-changed=COZY_REQUIRE_KERNEL_PINS");
    println!("cargo:rerun-if-env-changed=COZY_KERNEL_PINS_PLATFORM_SET");
    if std::env::var_os("COZY_REQUIRE_KERNEL_PINS").is_some() {
        panic!(
            "COZY_REQUIRE_KERNEL_PINS is retired (cl-1446): kernel pin strictness is code-driven \
             (release/dist/rc-dev `cozy` builds are strict by default; pass Cargo feature \
             `strict-kernel-pins` or `strict-kernel-pins-linux-x86_64`, or opt a non-dist dev \
             build out with `--features dev-unpinned-kernels`)."
        );
    }
    if std::env::var_os("COZY_KERNEL_PINS_PLATFORM_SET").is_some() {
        panic!(
            "COZY_KERNEL_PINS_PLATFORM_SET is retired (cl-1446): platform coverage is code-driven \
             (default `all`; pass Cargo feature `strict-kernel-pins-linux-x86_64` for Linux x86_64 \
             RC builds)."
        );
    }

    // 3. Resolve code-driven strictness policy from Cargo profile + `OUT_DIR` profile dir + features.
    let profile = std::env::var("PROFILE").expect("PROFILE not set by Cargo");
    let profile_dir = detect_cargo_profile_dir(&out_dir);
    let features = KernelPinsBuildFeatures {
        strict_all: std::env::var_os("CARGO_FEATURE_STRICT_KERNEL_PINS").is_some(),
        strict_linux_x86_64: std::env::var_os("CARGO_FEATURE_STRICT_KERNEL_PINS_LINUX_X86_64")
            .is_some(),
        strict_release: std::env::var_os("CARGO_FEATURE_STRICT_KERNEL_PINS_RELEASE").is_some(),
        dev_unpinned: std::env::var_os("CARGO_FEATURE_DEV_UNPINNED_KERNELS").is_some(),
    };
    let policy = resolve_kernel_pins_build_policy(&profile, profile_dir, features)
        .unwrap_or_else(|e| panic!("invalid kernel pins build configuration: {e}"));

    // 4. Generate compiled-in `KERNEL_PINS` table from `COZY_KERNEL_PINS_FILE` (or default `kernel-pins.toml`).
    println!("cargo:rerun-if-env-changed=COZY_KERNEL_PINS_FILE");
    let pins_path = match std::env::var("COZY_KERNEL_PINS_FILE") {
        Ok(raw) if !raw.trim().is_empty() => PathBuf::from(raw.trim()),
        Ok(_) | Err(std::env::VarError::NotPresent) => manifest_dir.join("kernel-pins.toml"),
        Err(std::env::VarError::NotUnicode(_)) => {
            panic!("COZY_KERNEL_PINS_FILE must be valid UTF-8")
        }
    };
    println!("cargo:rerun-if-changed={}", pins_path.display());

    let pins_manifest = strassen_kernels_codegen::load_kernel_pins_from_path(&pins_path)
        .unwrap_or_else(|e| panic!("failed to load kernel pins {}: {e}", pins_path.display()));
    let pins_generated = strassen_kernels_codegen::generate_kernel_pins_rust(
        &pins_manifest,
        &spec,
        policy.strict,
        policy.platform_set,
    )
    .unwrap_or_else(|e| {
        panic!(
            "kernel pins validation failed for {} (profile={profile}, strict={}, platform_set={}): {e}",
            pins_path.display(),
            policy.strict,
            policy.platform_set.as_str(),
        )
    });

    let pins_out = out_dir.join("kernel_pins_generated.rs");
    std::fs::write(&pins_out, pins_generated)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", pins_out.display()));
}
