//! CLI entrypoint for `cozy-codegen` (`--write` | `--check`).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use cozy_codegen::{check_all, write_all};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Write,
    Check,
}

fn default_repo_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(root) = manifest_dir.parent().and_then(|p| p.parent()) {
        return root.to_path_buf();
    }
    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn usage() -> &'static str {
    "Usage: cozy-codegen (--write | --check) [--root <repo-root>]"
}

fn parse_args() -> Result<(Mode, PathBuf), String> {
    let mut mode: Option<Mode> = None;
    let mut root: Option<PathBuf> = None;
    let mut args = env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--write" => {
                if mode.is_some() {
                    return Err(format!("conflicting mode flags\n{}", usage()));
                }
                mode = Some(Mode::Write);
            }
            "--check" => {
                if mode.is_some() {
                    return Err(format!("conflicting mode flags\n{}", usage()));
                }
                mode = Some(Mode::Check);
            }
            "--root" => {
                let value = args
                    .next()
                    .ok_or_else(|| format!("--root requires a path argument\n{}", usage()))?;
                root = Some(PathBuf::from(value));
            }
            "-h" | "--help" => {
                return Err(usage().to_owned());
            }
            other => {
                return Err(format!("unknown argument `{other}`\n{}", usage()));
            }
        }
    }

    let mode =
        mode.ok_or_else(|| format!("missing required flag --write or --check\n{}", usage()))?;
    Ok((mode, root.unwrap_or_else(default_repo_root)))
}

fn main() -> ExitCode {
    let (mode, repo_root) = match parse_args() {
        Ok(parsed) => parsed,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };

    match mode {
        Mode::Write => match write_all(&repo_root) {
            Ok(paths) => {
                for path in paths {
                    println!("cozy-codegen: wrote {}", path.display());
                }
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("cozy-codegen: error: {err}");
                ExitCode::FAILURE
            }
        },
        Mode::Check => match check_all(&repo_root) {
            Ok(paths) => {
                println!(
                    "cozy-codegen: ok ({} generated files up to date)",
                    paths.len()
                );
                ExitCode::SUCCESS
            }
            Err(drift) => {
                for item in drift {
                    eprintln!(
                        "cozy-codegen: drift in {}: {}",
                        item.path.display(),
                        item.reason
                    );
                }
                eprintln!("cozy-codegen: run `scripts/codegen.sh --write` to regenerate");
                ExitCode::FAILURE
            }
        },
    }
}
