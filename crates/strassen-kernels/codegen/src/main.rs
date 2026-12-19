//! CLI entrypoint for `strassen-kernels-codegen`:
//!
//! ```text
//! strassen-kernels-codegen --spec <kernels.toml> --sm <sm80..sm121> --os <linux|windows> --out-dir <dir>
//! ```
//!
//! Emits into `--out-dir`:
//! - `kernel_table.hpp` (typed C++20 declarations + `KernelTable` + `sizeof`/`offsetof` `static_assert`s)
//! - `kernel_table.cu` (C++20 designated initializers, zero `reinterpret_cast`, `STRASSEN_ENABLE_*` guards)
//! - `required_symbols.cmake` (`STRASSEN_REQUIRED_SYMBOLS`, `STRASSEN_SUPPORTED_ENABLE_GUARDS`, `STRASSEN_SPILL_ALLOWANCES`)

use std::path::PathBuf;
use std::process::ExitCode;

use strassen_kernels_codegen::{
    compute_schema_hash, generate_cmake_required_symbols, generate_cpp_header, generate_cpp_source,
    generate_rust, load_spec_from_path,
};

fn usage() {
    eprintln!(
        "Usage: strassen-kernels-codegen --spec <kernels.toml> [--sm <arch> --os <linux|windows> --out-dir <dir>] [--rust-out <file>] [--print-hash] [--print-abi-version]"
    );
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
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            other => {
                return Err(format!("unknown argument `{other}`"));
            }
        }
    }

    let spec_path = spec_path.ok_or("missing required `--spec <kernels.toml>`")?;
    let spec = load_spec_from_path(&spec_path)?;

    if print_abi_version {
        println!("{}", spec.abi_version);
        if !print_hash && out_dir.is_none() && rust_out.is_none() {
            return Ok(());
        }
    }

    if print_hash {
        println!("0x{:016x}", compute_schema_hash(&spec));
        if out_dir.is_none() && rust_out.is_none() {
            return Ok(());
        }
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
