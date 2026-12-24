//! Compiled-in content-addressed kernel sidecar pins (`cr-404`).
//!
//! Every release (`dist` / `cozy` release default) and RC-dev (`strict-kernel-pins-linux-x86_64`)
//! `cozy` binary enforces strict compiled-in pins in code (`crates/strassen-kernels/build.rs`)
//! using the Sigstore-attested `KERNEL-PINS-<hash12>.toml` emitted by
//! `.github/workflows/_build-kernels.yaml`. That binds the `cozy` binary directly to the exact
//! `(sha256, schema_hash, kernel_input_hash, url)` of every shipped per-SM CUDA sidecar
//! (`.so` / `.dll`) and Apple Silicon Metal shader library (`.metallib`), eliminating
//! rolling-channel ABI skew.

use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

/// Canonical Rust target triple for this compiled binary, matching `KERNEL_PINS[*].target`.
pub const CURRENT_TARGET: &str = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
    "x86_64-unknown-linux-gnu"
} else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
    "aarch64-unknown-linux-gnu"
} else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
    "aarch64-apple-darwin"
} else if cfg!(all(windows, target_arch = "x86_64")) {
    "x86_64-pc-windows-msvc"
} else if cfg!(all(windows, target_arch = "aarch64")) {
    "aarch64-pc-windows-msvc"
} else {
    "unreleased"
};

static ALLOW_UNPINNED_KERNELS: AtomicBool = AtomicBool::new(false);

/// One compiled-in immutable kernel sidecar pin for a shipped `(target, sm)` pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelPin {
    pub target: &'static str,
    pub os: &'static str,
    pub arch: &'static str,
    pub sm: &'static str,
    pub local_name: &'static str,
    pub asset_name: &'static str,
    pub sha256: &'static str,
    pub schema_hash: u64,
    pub kernel_input_hash: &'static str,
    pub url: &'static str,
}

/// Owned version of [`KernelPin`] for JSON serialization/deserialization (e.g. when `engine`
/// inspects `<candidate_cozy> __cozy_runtime --print-kernel-pins`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnedKernelPin {
    pub target: String,
    pub os: String,
    pub arch: String,
    pub sm: String,
    pub local_name: String,
    pub asset_name: String,
    pub sha256: String,
    pub schema_hash: u64,
    pub kernel_input_hash: String,
    pub url: String,
}

impl From<&KernelPin> for OwnedKernelPin {
    fn from(pin: &KernelPin) -> Self {
        Self {
            target: pin.target.to_owned(),
            os: pin.os.to_owned(),
            arch: pin.arch.to_owned(),
            sm: pin.sm.to_owned(),
            local_name: pin.local_name.to_owned(),
            asset_name: pin.asset_name.to_owned(),
            sha256: pin.sha256.to_owned(),
            schema_hash: pin.schema_hash,
            kernel_input_hash: pin.kernel_input_hash.to_owned(),
            url: pin.url.to_owned(),
        }
    }
}

impl From<KernelPin> for OwnedKernelPin {
    fn from(pin: KernelPin) -> Self {
        Self::from(&pin)
    }
}

/// JSON-serializable report of the compiled-in kernel pins carried by a `cozy` binary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelPinsReport {
    pub abi_version: u32,
    pub schema_hash: String,
    pub kernel_input_hash: String,
    pub strict: bool,
    pub pins: Vec<OwnedKernelPin>,
}

include!(concat!(env!("OUT_DIR"), "/kernel_pins_generated.rs"));

/// Look up the compiled-in kernel pin for `(target, sm)` (e.g. `("x86_64-unknown-linux-gnu", "sm120")`
/// or `("aarch64-apple-darwin", "apple")`).
pub fn kernel_pin(target: &str, sm: &str) -> Option<&'static KernelPin> {
    KERNEL_PINS
        .iter()
        .find(|pin| pin.target == target && pin.sm == sm)
}

/// Iterate over all compiled-in kernel pins for a given Rust target triple.
pub fn kernel_pins_for_target(target: &str) -> impl Iterator<Item = &'static KernelPin> {
    KERNEL_PINS.iter().filter(move |pin| pin.target == target)
}

/// Return `true` iff `s` is a valid 64-character hexadecimal SHA-256 digest.
#[inline]
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Return `true` iff this binary was compiled with strict kernel pin enforcement enabled.
#[inline]
pub const fn strict_kernel_pins_enabled() -> bool {
    KERNEL_PINS_STRICT
}

/// Return `true` iff this binary was compiled as a dev build permitted to honor the explicit
/// `--allow-unpinned-kernels` override: debug builds (`cfg!(debug_assertions)`) or builds
/// explicitly opting in via Cargo feature `dev-unpinned-kernels` (which `build.rs` forbids under
/// the `dist` release profile and `strict-kernel-pins*`).
#[inline]
pub const fn allow_unpinned_kernels_build_allowed() -> bool {
    cfg!(any(debug_assertions, feature = "dev-unpinned-kernels"))
}

/// Enable or disable the explicit dev-only unpinned kernel override in-process (`cl-1446`).
///
/// Only explicit CLI/dev opt-ins (`--allow-unpinned-kernels` or a dev-gated `--strassen` hot-swap)
/// on dev builds may enable this; release/non-dev builds always ignore the override. ABI version,
/// `struct_size`, `SIDECAR_SCHEMA_HASH`, embedded `(built_sm, built_os)`, and required slots
/// remain enforced even when active.
#[inline]
pub fn set_allow_unpinned_kernels(allow: bool) {
    ALLOW_UNPINNED_KERNELS.store(
        allow && allow_unpinned_kernels_build_allowed(),
        Ordering::Release,
    );
}

#[inline]
fn allow_unpinned_kernels_effective(
    build_allowed: bool,
    override_set: bool,
    argv_has_flag: bool,
) -> bool {
    build_allowed && (override_set || argv_has_flag)
}

/// Return `true` iff an explicit dev-only unpinned kernel override is active on a dev build
/// (either via [`set_allow_unpinned_kernels`] or `--allow-unpinned-kernels` passed on process
/// argv). Release/non-dev builds always return `false`. Never reads any environment variable
/// (`cl-1446`).
pub fn allow_unpinned_kernels_active() -> bool {
    allow_unpinned_kernels_effective(
        allow_unpinned_kernels_build_allowed(),
        ALLOW_UNPINNED_KERNELS.load(Ordering::Acquire),
        std::env::args_os().any(|arg| arg == "--allow-unpinned-kernels"),
    )
}

/// Look up the compiled-in expected lowercase 64-hex SHA-256 digest for `(target, sm)` when the
/// pin carries both a valid SHA-256 and a matching [`crate::SIDECAR_SCHEMA_HASH`].
pub fn expected_sha256(target: &str, sm: &str) -> Option<&'static str> {
    let pin = kernel_pin(target, sm)?;
    if is_valid_sha256_hex(pin.sha256) && pin.schema_hash == crate::SIDECAR_SCHEMA_HASH {
        Some(pin.sha256)
    } else {
        None
    }
}

/// Look up the compiled-in expected SHA-256 digest for `arch` on [`CURRENT_TARGET`].
#[inline]
pub fn expected_sha256_for_arch(arch: crate::SmArch) -> Option<&'static str> {
    expected_sha256(CURRENT_TARGET, arch.as_str())
}

/// Stream all bytes from `reader` and compute its lowercase 64-hex SHA-256 digest.
pub fn sha256_reader(reader: &mut impl io::Read) -> io::Result<String> {
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(encode_hex_lower(&hasher.finalize()))
}

/// Compute the lowercase 64-hex SHA-256 digest of the file at `path`.
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    sha256_reader(&mut file)
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Build a JSON-serializable [`KernelPinsReport`] describing the pins compiled into this binary.
pub fn current_pins_report() -> KernelPinsReport {
    KernelPinsReport {
        abi_version: crate::SIDECAR_ABI_VERSION,
        schema_hash: format!("0x{:016x}", crate::SIDECAR_SCHEMA_HASH),
        kernel_input_hash: KERNEL_INPUT_HASH.to_owned(),
        strict: KERNEL_PINS_STRICT,
        pins: KERNEL_PINS.iter().map(OwnedKernelPin::from).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::ARCH_SPECS;
    use std::path::PathBuf;
    use strassen_kernels_codegen::{
        CPU_PIN_SM, CUDA_RUNTIME_PIN_LOCAL_NAME, CUDA_RUNTIME_PIN_SM, KernelPinEntry, KernelPinsBuildFeatures,
        KernelPinsBuildPolicy, KernelPinsManifest, PlatformSet, compute_schema_hash,
        generate_kernel_pins_rust, load_spec_from_path, parse_kernel_pins,
        required_pins_for_platform_set, resolve_kernel_pins_build_policy, validate_kernel_pins,
    };

    #[test]
    fn kernel_pins_cover_every_arch_spec_and_apple_metal() {
        let mut expected_pairs: Vec<(
            &'static str,
            &'static str,
            &'static str,
            &'static str,
            String,
        )> = Vec::new();
        for spec in &ARCH_SPECS {
            let sm = spec.arch.as_str();
            if spec.ship_linux_x86_64 {
                expected_pairs.push((
                    "x86_64-unknown-linux-gnu",
                    "linux",
                    "x86_64",
                    sm,
                    spec.arch.sidecar_filename_for_os(false),
                ));
            }
            if spec.ship_linux_aarch64 {
                expected_pairs.push((
                    "aarch64-unknown-linux-gnu",
                    "linux",
                    "aarch64",
                    sm,
                    spec.arch.sidecar_filename_for_os(false),
                ));
            }
            if spec.ship_windows_x86_64 {
                expected_pairs.push((
                    "x86_64-pc-windows-msvc",
                    "windows",
                    "x86_64",
                    sm,
                    spec.arch.sidecar_filename_for_os(true),
                ));
            }
        }
        for (target, os, arch) in [
            ("x86_64-unknown-linux-gnu", "linux", "x86_64"),
            ("aarch64-unknown-linux-gnu", "linux", "aarch64"),
            ("x86_64-pc-windows-msvc", "windows", "x86_64"),
        ] {
            expected_pairs.push((
                target,
                os,
                arch,
                CUDA_RUNTIME_PIN_SM,
                CUDA_RUNTIME_PIN_LOCAL_NAME.to_owned(),
            ));
        }
        for (target, os, name) in [
            ("x86_64-unknown-linux-gnu", "linux", "libstrassen_kernels_cpu.so"),
            ("x86_64-pc-windows-msvc", "windows", "strassen_kernels_cpu.dll"),
        ] {
            expected_pairs.push((target, os, "x86_64", CPU_PIN_SM, name.to_owned()));
        }
        expected_pairs.push((
            "aarch64-apple-darwin",
            "macos",
            "aarch64",
            "apple",
            "strassen_kernels_apple.metallib".to_owned(),
        ));

        // Verify codegen's REQUIRED_KERNEL_PINS_ALL stays 1-to-1 with ARCH_SPECS + Apple Metal.
        let codegen_required = required_pins_for_platform_set(PlatformSet::All);
        assert_eq!(codegen_required.len(), expected_pairs.len());
        for (target, os, arch, sm, local_name) in &expected_pairs {
            assert!(
                codegen_required.iter().any(|r| {
                    r.target == *target
                        && r.os == *os
                        && r.arch == *arch
                        && r.sm == *sm
                        && r.local_name == local_name.as_str()
                }),
                "codegen REQUIRED_KERNEL_PINS_ALL missing ({target}, {sm})"
            );
        }

        // Verify compiled-in KERNEL_PINS covers every expected entry (in default local-dev build).
        if !KERNEL_PINS_STRICT {
            assert_eq!(KERNEL_PINS.len(), expected_pairs.len());
            for (target, os, arch, sm, local_name) in &expected_pairs {
                let pin = kernel_pin(target, sm)
                    .unwrap_or_else(|| panic!("KERNEL_PINS missing ({target}, {sm})"));
                assert_eq!(pin.os, *os);
                assert_eq!(pin.arch, *arch);
                assert_eq!(pin.local_name, local_name.as_str());
                assert_eq!(pin.schema_hash, crate::SIDECAR_SCHEMA_HASH);
            }
        }

        // Lookup helpers work as expected.
        let sm120 = kernel_pin("x86_64-unknown-linux-gnu", "sm120").unwrap();
        assert_eq!(sm120.local_name, "libstrassen_kernels_sm120.so");
        assert!(kernel_pin("x86_64-unknown-linux-gnu", "sm999").is_none());
        assert_eq!(
            kernel_pins_for_target("x86_64-unknown-linux-gnu").count(),
            10
        );
    }

    #[test]
    fn sha256_validator_and_pins_report_json_roundtrip() {
        let valid = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        assert!(is_valid_sha256_hex(valid));
        assert!(is_valid_sha256_hex(&valid.to_ascii_uppercase()));
        assert!(!is_valid_sha256_hex(""));
        assert!(!is_valid_sha256_hex(&valid[..63]));
        assert!(!is_valid_sha256_hex(&format!("{}z", &valid[..63])));

        let report = current_pins_report();
        assert_eq!(report.abi_version, crate::SIDECAR_ABI_VERSION);
        assert_eq!(
            report.schema_hash,
            format!("0x{:016x}", crate::SIDECAR_SCHEMA_HASH)
        );
        assert_eq!(report.strict, KERNEL_PINS_STRICT);
        assert_eq!(report.pins.len(), KERNEL_PINS.len());

        let json = serde_json::to_string(&report).expect("serialize KernelPinsReport");
        let parsed: KernelPinsReport =
            serde_json::from_str(&json).expect("deserialize KernelPinsReport");
        assert_eq!(parsed, report);
    }

    #[test]
    fn strict_validation_catches_stale_schema_missing_sms_and_invalid_sha256() {
        let spec_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("csrc/include/strassen_kernels_abi.h");
        let spec = load_spec_from_path(&spec_path).expect("load strassen_kernels_abi.h");
        let schema_hash = compute_schema_hash(&spec);
        let input_hash = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let valid_sha = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

        let make_valid_manifest = |platform_set: PlatformSet| {
            KernelPinsManifest {
            schema_version: 1,
            abi_version: spec.abi_version,
            schema_hash: Some(schema_hash),
            kernel_input_hash: input_hash.to_owned(),
            pins: required_pins_for_platform_set(platform_set)
                .into_iter()
                .map(|req| KernelPinEntry {
                    target: req.target.to_owned(),
                    os: req.os.to_owned(),
                    arch: req.arch.to_owned(),
                    sm: req.sm.to_owned(),
                    local_name: req.local_name.to_owned(),
                    asset_name: format!("{}-aaaaaaaaaaaa", req.local_name),
                    sha256: valid_sha.to_owned(),
                    schema_hash: Some(schema_hash),
                    kernel_input_hash: input_hash.to_owned(),
                    url: format!(
                        "https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-aaaaaaaaaaaa/{}-aaaaaaaaaaaa",
                        req.local_name
                    ),
                })
                .collect(),
        }
        };

        // 1. Valid strict `all` manifest succeeds.
        let full = make_valid_manifest(PlatformSet::All);
        validate_kernel_pins(&full, &spec, true, PlatformSet::All, Some(input_hash)).unwrap();
        let code = generate_kernel_pins_rust(&full, &spec, true, PlatformSet::All).unwrap();
        assert!(code.contains("pub const KERNEL_PINS_STRICT: bool = true;"));

        // 2. Valid strict `linux-x86_64` manifest passes `LinuxX86_64`, fails `All`.
        let linux_only = make_valid_manifest(PlatformSet::LinuxX86_64);
        validate_kernel_pins(&linux_only, &spec, true, PlatformSet::LinuxX86_64, None).unwrap();
        let err =
            validate_kernel_pins(&linux_only, &spec, true, PlatformSet::All, None).unwrap_err();
        assert!(err.contains("missing required pin"));

        // 3. Stale `schema_hash` fails loudly (both strict and populated non-strict).
        let mut stale_schema = full.clone();
        stale_schema.schema_hash = Some(schema_hash ^ 0x1);
        let err =
            validate_kernel_pins(&stale_schema, &spec, true, PlatformSet::All, None).unwrap_err();
        assert!(err.contains("schema_hash mismatch"));
        let err =
            validate_kernel_pins(&stale_schema, &spec, false, PlatformSet::All, None).unwrap_err();
        assert!(err.contains("schema_hash mismatch"));

        // 3b. Omitting `schema_hash` on a populated release manifest fails loudly.
        let mut missing_schema = full.clone();
        missing_schema.schema_hash = None;
        for pin in &mut missing_schema.pins {
            pin.schema_hash = None;
        }
        let err = validate_kernel_pins(&missing_schema, &spec, true, PlatformSet::All, None)
            .unwrap_err();
        assert!(err.contains("missing required schema_hash"));

        // 3c. Committed placeholder `kernel-pins.toml` omits `schema_hash`, derives it from
        // `strassen_kernels_abi.h`, and fails closed when compiled under strict release policy (`cl-1446`).
        let placeholder = parse_kernel_pins(include_str!("../kernel-pins.toml"))
            .expect("parse checked-in placeholder kernel-pins.toml");
        assert_eq!(placeholder.schema_hash, None);
        validate_kernel_pins(&placeholder, &spec, false, PlatformSet::All, None)
            .expect("unpinned placeholder must validate without a hand-copied schema_hash");
        let strict_placeholder_err =
            validate_kernel_pins(&placeholder, &spec, true, PlatformSet::All, None).unwrap_err();
        assert!(strict_placeholder_err.contains("missing required schema_hash"));

        // 3d. Code-driven strictness policy is profile/feature driven (zero env-var gate).
        assert_eq!(
            resolve_kernel_pins_build_policy(
                "release",
                Some("dist"),
                KernelPinsBuildFeatures::default()
            )
            .unwrap(),
            KernelPinsBuildPolicy {
                strict: true,
                platform_set: PlatformSet::All,
            }
        );
        assert_eq!(
            resolve_kernel_pins_build_policy(
                "release",
                Some("release"),
                KernelPinsBuildFeatures {
                    strict_release: true,
                    ..Default::default()
                }
            )
            .unwrap(),
            KernelPinsBuildPolicy {
                strict: true,
                platform_set: PlatformSet::All,
            }
        );

        // 4. Wrong `abi_version` fails loudly.
        let mut stale_abi = full.clone();
        stale_abi.abi_version += 1;
        let err =
            validate_kernel_pins(&stale_abi, &spec, true, PlatformSet::All, None).unwrap_err();
        assert!(err.contains("abi_version mismatch"));

        // 5. Missing one SM fails loudly.
        let mut missing_sm = linux_only.clone();
        missing_sm.pins.retain(|p| p.sm != "sm120");
        let err = validate_kernel_pins(&missing_sm, &spec, true, PlatformSet::LinuxX86_64, None)
            .unwrap_err();
        assert!(err.contains("sm120"));

        // 6. Invalid `sha256` fails loudly.
        let mut bad_sha = linux_only.clone();
        bad_sha.pins[0].sha256 = "not-a-valid-sha256".to_owned();
        let err = validate_kernel_pins(&bad_sha, &spec, true, PlatformSet::LinuxX86_64, None)
            .unwrap_err();
        assert!(err.contains("sha256"));

        // 7. Empty `url` fails loudly.
        let mut empty_url = linux_only.clone();
        empty_url.pins[0].url.clear();
        let err = validate_kernel_pins(&empty_url, &spec, true, PlatformSet::LinuxX86_64, None)
            .unwrap_err();
        assert!(err.contains("url"));

        // 8. Empty `kernel_input_hash` fails strict mode.
        let mut empty_input = linux_only.clone();
        empty_input.kernel_input_hash.clear();
        let err = validate_kernel_pins(&empty_input, &spec, true, PlatformSet::LinuxX86_64, None)
            .unwrap_err();
        assert!(err.contains("kernel_input_hash"));
    }

    #[test]
    fn allow_unpinned_kernels_effective_is_disabled_on_non_dev_builds() {
        assert!(!allow_unpinned_kernels_effective(false, false, false));
        assert!(!allow_unpinned_kernels_effective(false, true, false));
        assert!(!allow_unpinned_kernels_effective(false, false, true));
        assert!(!allow_unpinned_kernels_effective(false, true, true));

        assert!(!allow_unpinned_kernels_effective(true, false, false));
        assert!(allow_unpinned_kernels_effective(true, true, false));
        assert!(allow_unpinned_kernels_effective(true, false, true));
        assert!(allow_unpinned_kernels_effective(true, true, true));
    }
}
