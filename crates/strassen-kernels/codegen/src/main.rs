//! CLI entrypoint for `strassen-kernels-codegen`:
//!
//! ```text
//! strassen-kernels-codegen [--spec <strassen_kernels_abi.h>] --print-hash
//! strassen-kernels-codegen [--spec <strassen_kernels_abi.h>] --print-abi-version
//! strassen-kernels-codegen --print-sms <linux-x86_64|linux-aarch64|windows-x86_64>
//! strassen-kernels-codegen --spec <strassen_kernels_abi.h> --sm <sm80..sm121> --os <linux|windows> --out-dir <dir> [--rust-out <file>]
//! strassen-kernels-codegen [--spec <strassen_kernels_abi.h>] --check-pins <pins.toml> [--platform-set <all|linux-x86_64>] [--expected-input-hash <sha256>]
//! strassen-kernels-codegen [--spec <strassen_kernels_abi.h>] --missing-pins <pins.toml|none> --expected-input-hash <sha256> [--platform-set <all|linux-x86_64>]
//! strassen-kernels-codegen [--spec <strassen_kernels_abi.h>] --merge-pins --input-hash <sha256> --out <pins.toml> [--base <pins.toml>] --add <target|os|arch|sm|local_name|asset_name|sha256|url>...
//! strassen-kernels-codegen [--spec <strassen_kernels_abi.h>] --generate-pins-rust <pins.toml> --rust-out <file> [--strict] [--platform-set <all|linux-x86_64>]
//! ```
//!
//! Emits into `--out-dir`:
//! - `kernel_table.hpp` (typed C++20 declarations + `KernelTable` + `sizeof`/`offsetof` `static_assert`s)
//! - `kernel_table.cu` (C++20 designated initializers, zero `reinterpret_cast`, `STRASSEN_ENABLE_*` guards)
//! - `required_symbols.cmake` (`STRASSEN_REQUIRED_SYMBOLS`, `STRASSEN_SUPPORTED_ENABLE_GUARDS`, `STRASSEN_SPILL_ALLOWANCES`)

use std::path::PathBuf;
use std::process::ExitCode;

use strassen_kernels_codegen::{
    KernelPinEntry, PlatformSet, compute_schema_hash, format_kernel_pins_toml,
    generate_cmake_required_symbols, generate_cpp_header, generate_cpp_source,
    generate_kernel_pins_rust, generate_rust, load_kernel_pins_from_path, load_spec_from_path,
    merge_kernel_pins, missing_pins_for_platform_set, shipped_sm_codes_for_platform,
    validate_kernel_pins,
};

fn default_spec_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("codegen manifest dir should have parent")
        .join("csrc/include/strassen_kernels_abi.h")
}

fn usage() {
    eprintln!(
        "Usage:\n  \
         strassen-kernels-codegen [--spec <strassen_kernels_abi.h>] --print-hash\n  \
         strassen-kernels-codegen [--spec <strassen_kernels_abi.h>] --print-abi-version\n  \
         strassen-kernels-codegen --print-sms <linux-x86_64|linux-aarch64|windows-x86_64>\n  \
         strassen-kernels-codegen --spec <strassen_kernels_abi.h> --sm <arch> --os <linux|windows> --out-dir <dir> [--rust-out <file>]\n  \
         strassen-kernels-codegen [--spec <strassen_kernels_abi.h>] --check-pins <pins.toml> [--platform-set <all|linux-x86_64>] [--expected-input-hash <sha256>]\n  \
         strassen-kernels-codegen [--spec <strassen_kernels_abi.h>] --missing-pins <pins.toml|none> --expected-input-hash <sha256> [--platform-set <all|linux-x86_64>]\n  \
         strassen-kernels-codegen [--spec <strassen_kernels_abi.h>] --merge-pins --input-hash <sha256> --out <pins.toml> [--base <pins.toml>] --add <target|os|arch|sm|local|asset|sha256|url>...\n  \
         strassen-kernels-codegen [--spec <strassen_kernels_abi.h>] --generate-pins-rust <pins.toml> --rust-out <file> [--strict] [--platform-set <all|linux-x86_64>]"
    );
}

fn parse_add_pin_spec(
    raw: &str,
    schema_hash: u64,
    input_hash: &str,
) -> Result<KernelPinEntry, String> {
    let parts: Vec<&str> = raw.split('|').collect();
    if parts.len() != 8 {
        return Err(format!(
            "invalid `--add` value `{raw}`: expected 8 `|`-separated fields: target|os|arch|sm|local_name|asset_name|sha256|url"
        ));
    }
    Ok(KernelPinEntry {
        target: parts[0].to_string(),
        os: parts[1].to_string(),
        arch: parts[2].to_string(),
        sm: parts[3].to_string(),
        local_name: parts[4].to_string(),
        asset_name: parts[5].to_string(),
        sha256: parts[6].to_string(),
        schema_hash: Some(schema_hash),
        kernel_input_hash: input_hash.to_string(),
        url: parts[7].to_string(),
    })
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut spec_path: Option<PathBuf> = None;
    let mut sm: Option<String> = None;
    let mut os: Option<String> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut rust_out: Option<PathBuf> = None;
    let mut print_hash = false;
    let mut print_abi_version = false;
    let mut print_sms: Option<String> = None;
    let mut check_pins: Option<PathBuf> = None;
    let mut missing_pins: Option<String> = None;
    let mut merge_pins = false;
    let mut base_pins: Option<PathBuf> = None;
    let mut out_file: Option<PathBuf> = None;
    let mut input_hash: Option<String> = None;
    let mut expected_input_hash: Option<String> = None;
    let mut platform_set = PlatformSet::All;
    let mut strict = false;
    let mut generate_pins_rust_path: Option<PathBuf> = None;
    let mut add_specs: Vec<String> = Vec::new();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--spec" => {
                spec_path = Some(PathBuf::from(
                    args.next().ok_or("--spec requires a path argument")?,
                ));
            }
            "--sm" => {
                sm = Some(args.next().ok_or("--sm requires an arch argument")?);
            }
            "--os" => {
                os = Some(args.next().ok_or("--os requires linux|windows")?);
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(
                    args.next().ok_or("--out-dir requires a directory path")?,
                ));
            }
            "--rust-out" => {
                rust_out = Some(PathBuf::from(
                    args.next().ok_or("--rust-out requires a file path")?,
                ));
            }
            "--print-hash" => {
                print_hash = true;
            }
            "--print-abi-version" => {
                print_abi_version = true;
            }
            "--print-sms" => {
                print_sms = Some(
                    args.next()
                        .ok_or("--print-sms requires <linux-x86_64|linux-aarch64|windows-x86_64>")?,
                );
            }
            "--check-pins" => {
                check_pins = Some(PathBuf::from(
                    args.next().ok_or("--check-pins requires a path argument")?,
                ));
            }
            "--missing-pins" => {
                missing_pins = Some(
                    args.next()
                        .ok_or("--missing-pins requires a path or `none`")?,
                );
            }
            "--merge-pins" => {
                merge_pins = true;
            }
            "--base" => {
                base_pins = Some(PathBuf::from(
                    args.next().ok_or("--base requires a path argument")?,
                ));
            }
            "--out" => {
                out_file = Some(PathBuf::from(
                    args.next().ok_or("--out requires a file path")?,
                ));
            }
            "--input-hash" => {
                input_hash = Some(
                    args.next()
                        .ok_or("--input-hash requires a 64-hex SHA-256")?,
                );
            }
            "--expected-input-hash" => {
                expected_input_hash = Some(
                    args.next()
                        .ok_or("--expected-input-hash requires a 64-hex SHA-256")?,
                );
            }
            "--platform-set" => {
                let raw = args
                    .next()
                    .ok_or("--platform-set requires `all` or `linux-x86_64`")?;
                platform_set = PlatformSet::parse(&raw)?;
            }
            "--strict" => {
                strict = true;
            }
            "--generate-pins-rust" => {
                generate_pins_rust_path = Some(PathBuf::from(
                    args.next()
                        .ok_or("--generate-pins-rust requires a path argument")?,
                ));
            }
            "--add" => {
                add_specs.push(args.next().ok_or("--add requires a pin specification")?);
            }
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            other => {
                return Err(format!("unknown argument `{other}`"));
            }
        }
    }

    if let Some(platform) = print_sms {
        let sms = shipped_sm_codes_for_platform(&platform)?;
        println!("{}", sms.join(","));
        return Ok(());
    }

    let spec_path = spec_path.unwrap_or_else(default_spec_path);
    let spec = load_spec_from_path(&spec_path)?;

    if print_hash {
        println!("0x{:016x}", compute_schema_hash(&spec));
    }
    if print_abi_version {
        println!("{}", spec.abi_version);
    }

    if let Some(pins_path) = check_pins {
        let manifest = load_kernel_pins_from_path(&pins_path)?;
        validate_kernel_pins(
            &manifest,
            &spec,
            true,
            platform_set,
            expected_input_hash.as_deref(),
        )?;
        return Ok(());
    }

    if let Some(pins_arg) = missing_pins {
        let expected_in = expected_input_hash
            .as_deref()
            .ok_or("missing required `--expected-input-hash <sha256>` with `--missing-pins`")?;
        let manifest = if pins_arg == "none" || !PathBuf::from(&pins_arg).is_file() {
            None
        } else {
            load_kernel_pins_from_path(&PathBuf::from(&pins_arg)).ok()
        };
        for req in
            missing_pins_for_platform_set(manifest.as_ref(), &spec, platform_set, expected_in)
        {
            println!(
                "{}\t{}\t{}\t{}\t{}",
                req.target, req.os, req.arch, req.sm, req.local_name
            );
        }
        return Ok(());
    }

    if merge_pins {
        let in_hash = input_hash
            .as_deref()
            .ok_or("missing required `--input-hash <sha256>` with `--merge-pins`")?;
        let out = out_file
            .as_ref()
            .ok_or("missing required `--out <pins.toml>` with `--merge-pins`")?;
        let base = match base_pins.as_ref() {
            Some(p) if p.is_file() => Some(load_kernel_pins_from_path(p)?),
            _ => None,
        };
        let schema_hash = compute_schema_hash(&spec);
        let mut additions = Vec::with_capacity(add_specs.len());
        for raw in &add_specs {
            additions.push(parse_add_pin_spec(raw, schema_hash, in_hash)?);
        }
        let merged = merge_kernel_pins(base.as_ref(), &additions, &spec, in_hash)?;
        if let Some(parent) = out.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        std::fs::write(out, format_kernel_pins_toml(&merged))
            .map_err(|e| format!("failed to write {}: {e}", out.display()))?;
        return Ok(());
    }

    if let Some(pins_path) = generate_pins_rust_path {
        let out = rust_out
            .as_ref()
            .ok_or("missing required `--rust-out <file>` with `--generate-pins-rust`")?;
        let manifest = load_kernel_pins_from_path(&pins_path)?;
        let generated = generate_kernel_pins_rust(&manifest, &spec, strict, platform_set)?;
        if let Some(parent) = out.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        std::fs::write(out, generated)
            .map_err(|e| format!("failed to write {}: {e}", out.display()))?;
        return Ok(());
    }

    if (print_hash || print_abi_version) && out_dir.is_none() && rust_out.is_none() {
        return Ok(());
    }

    if let Some(rust_path) = rust_out {
        if let Some(parent) = rust_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        let rust_src = generate_rust(&spec)?;
        std::fs::write(&rust_path, rust_src)
            .map_err(|e| format!("failed to write {}: {e}", rust_path.display()))?;
    }

    if let Some(dir) = out_dir {
        let sm = sm.ok_or("missing required `--sm <arch>` when `--out-dir` is set")?;
        let os = os.ok_or("missing required `--os <linux|windows>` when `--out-dir` is set")?;
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("failed to create {}: {e}", dir.display()))?;

        let hpp = generate_cpp_header(&spec)?;
        let cu = generate_cpp_source(&spec, &sm, &os)?;
        let cmake = generate_cmake_required_symbols(&spec, &sm, &os)?;

        std::fs::write(dir.join("kernel_table.hpp"), hpp)
            .map_err(|e| format!("failed to write kernel_table.hpp: {e}"))?;
        std::fs::write(dir.join("kernel_table.cu"), cu)
            .map_err(|e| format!("failed to write kernel_table.cu: {e}"))?;
        std::fs::write(dir.join("required_symbols.cmake"), cmake)
            .map_err(|e| format!("failed to write required_symbols.cmake: {e}"))?;
    }

    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            usage();
            ExitCode::FAILURE
        }
    }
}
