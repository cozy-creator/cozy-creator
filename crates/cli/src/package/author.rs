//! `cozy package build|publish|yank|delete`: authoring for `cozy.package/1` packages (`xs-247`).
//!
//! `cozy package build` compiles `cozy.toml` (plus optional `cozy.lock` and `wasm32-wasip2`
//! component) into a deterministic, statically validated `manifest.json`.
//! `cozy package publish` sends the built package directory by content to Calcifer, which
//! validates and uploads the content-addressed blobs to TensorHub.
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::ExitCode,
};

use api::{
    calcifer::hub::{At, PackageDeleted, PackagePublish, PackageUnyanked, PackageYanked, Published, job},
    error::{Error, Kind},
};
use cozy_package::author::{BuildInput, CozyToml, compile_cozy_toml};

use super::PackageRef;
use crate::{Context, calcifer_client::path, output, run};

/// Build a `cozy.package/1` package directory (`cozy.toml` -> deterministic `manifest.json`).
pub(crate) async fn build(
    ctx: &Context,
    dir: Option<PathBuf>,
    out: Option<PathBuf>,
    skip_cargo: bool,
) -> Result<ExitCode, Error> {
    let cwd = std::env::current_dir()
        .map_err(|e| Error::new(Kind::Internal, "cwd", format!("the working directory: {e}")))?;
    let pkg_dir = dir.unwrap_or(cwd);
    let out_dir = out.unwrap_or_else(|| pkg_dir.clone());
    let toml_path = pkg_dir.join("cozy.toml");
    let cozy_toml = fs::read_to_string(&toml_path).map_err(|e| {
        Error::new(
            Kind::NotFound,
            "cozy_toml_missing",
            format!("{}: {e}", toml_path.display()),
        )
        .remedy("Run `cozy package build` in a directory containing `cozy.toml`.")
    })?;
    let parsed_toml: CozyToml = toml::from_str(&cozy_toml).map_err(|e| {
        Error::new(
            Kind::Validation,
            "cozy_toml_invalid",
            format!("{}: {e}", toml_path.display()),
        )
    })?;

    let lock_path = pkg_dir.join("cozy.lock");
    let cozy_lock = fs::read_to_string(&lock_path).ok();

    let mut module_wasm: Option<Vec<u8>> = None;
    let cargo_toml = pkg_dir.join("Cargo.toml");
    if cargo_toml.is_file() && !skip_cargo {
        let dir_for_cargo = pkg_dir.clone();
        let status = tokio::task::spawn_blocking(move || {
            std::process::Command::new("cargo")
                .args(["build", "--target", "wasm32-wasip2", "--release"])
                .current_dir(&dir_for_cargo)
                .status()
        })
        .await
        .map_err(|e| {
            Error::new(
                Kind::Internal,
                "cargo_build_failed",
                format!("cargo build task panicked: {e}"),
            )
        })?
        .map_err(|e| {
            Error::new(
                Kind::Unavailable,
                "cargo_build_failed",
                format!("failed to invoke `cargo build --target wasm32-wasip2 --release`: {e}"),
            )
        })?;
        if !status.success() {
            return Err(Error::new(
                Kind::Validation,
                "cargo_build_failed",
                format!(
                    "`cargo build --target wasm32-wasip2 --release` exited with status {status}"
                ),
            ));
        }
        if let Some(wasm_file) = discover_built_wasm(&pkg_dir)? {
            let bytes = fs::read(&wasm_file).map_err(|e| {
                Error::new(
                    Kind::Unavailable,
                    "wasm_unreadable",
                    format!("{}: {e}", wasm_file.display()),
                )
            })?;
            module_wasm = Some(bytes);
        }
    } else if pkg_dir.join("module.wasm").is_file() {
        module_wasm = Some(fs::read(pkg_dir.join("module.wasm")).map_err(|e| {
            Error::new(
                Kind::Unavailable,
                "wasm_unreadable",
                format!("{}: {e}", pkg_dir.join("module.wasm").display()),
            )
        })?);
    }

    let mut kernel_bytes = BTreeMap::new();
    for kernel in &parsed_toml.kernels {
        let kpath = pkg_dir.join(&kernel.path);
        let bytes = fs::read(&kpath).map_err(|e| {
            Error::new(
                Kind::NotFound,
                "kernel_bundle_missing",
                format!("{}: {e}", kpath.display()),
            )
        })?;
        kernel_bytes.insert(kernel.path.clone(), bytes);
    }

    let built = compile_cozy_toml(BuildInput {
        cozy_toml,
        cozy_lock,
        described_json: None,
        module_wasm: module_wasm.clone(),
        kernel_bytes,
    })
    .map_err(|e| Error::new(Kind::Validation, "package_build_failed", e.to_string()))?;

    fs::create_dir_all(&out_dir).map_err(|e| {
        Error::new(
            Kind::Unavailable,
            "package_out_unwritable",
            format!("{}: {e}", out_dir.display()),
        )
    })?;
    let manifest_path = out_dir.join("manifest.json");
    platform::durable::replace(&manifest_path, built.manifest_json.as_bytes(), 0o644).map_err(
        |e| {
            Error::new(
                Kind::Unavailable,
                "manifest_unwritable",
                format!("{}: {e}", manifest_path.display()),
            )
        },
    )?;

    if let Some(bytes) = module_wasm {
        let out_wasm = out_dir.join("module.wasm");
        if out_wasm != pkg_dir.join("module.wasm") || !out_wasm.is_file() {
            platform::durable::replace(&out_wasm, &bytes, 0o644).map_err(|e| {
                Error::new(
                    Kind::Unavailable,
                    "wasm_unwritable",
                    format!("{}: {e}", out_wasm.display()),
                )
            })?;
        }
    }

    if let Some(lock_text) = &built.lock_toml {
        platform::durable::replace(&lock_path, lock_text.as_bytes(), 0o644).map_err(|e| {
            Error::new(
                Kind::Unavailable,
                "lock_unwritable",
                format!("{}: {e}", lock_path.display()),
            )
        })?;
    }

    if ctx.json {
        output::json(&serde_json::json!({
            "package": built.manifest.package,
            "release": built.manifest.release,
            "manifest": manifest_path.display().to_string(),
            "sha256": built.manifest_sha256,
            "has_module": built.manifest.module.is_some(),
        }));
    } else {
        output::Record::new()
            .field("package", format!("{}@{}", built.manifest.package, built.manifest.release))
            .field("manifest", manifest_path.display().to_string())
            .field("sha256", &built.manifest_sha256)
            .print(ctx);
    }
    Ok(ExitCode::SUCCESS)
}

fn discover_built_wasm(pkg_dir: &Path) -> Result<Option<PathBuf>, Error> {
    let release_dir = pkg_dir
        .join("target")
        .join("wasm32-wasip2")
        .join("release");
    if let Ok(raw_cargo) = fs::read_to_string(pkg_dir.join("Cargo.toml"))
        && let Ok(parsed) = toml::from_str::<toml::Table>(&raw_cargo)
    {
        let target_name = parsed
            .get("lib")
            .and_then(|v| v.get("name"))
            .and_then(toml::Value::as_str)
            .or_else(|| {
                parsed
                    .get("package")
                    .and_then(|v| v.get("name"))
                    .and_then(toml::Value::as_str)
            });
        if let Some(name) = target_name {
            let expected = release_dir.join(format!("{}.wasm", name.replace('-', "_")));
            if expected.is_file() {
                return Ok(Some(expected));
            }
        }
    }
    let Ok(entries) = fs::read_dir(&release_dir) else {
        return Ok(None);
    };
    let mut candidates: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|ext| ext == "wasm"))
        .collect();
    candidates.sort();
    match candidates.len() {
        0 => Ok(None),
        1 => Ok(candidates.into_iter().next()),
        _ => {
            let names: Vec<String> = candidates
                .iter()
                .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
                .collect();
            Err(Error::new(
                Kind::Validation,
                "wasm_ambiguous",
                format!(
                    "multiple `.wasm` files found in {} ({}) and none matches `[lib]`/`[package] name` in Cargo.toml",
                    release_dir.display(),
                    names.join(", ")
                ),
            ))
        }
    }
}

/// Send the package directory by content for publication.
async fn sent(
    ctx: &Context,
    dir: Option<PathBuf>,
) -> Result<(PathBuf, api::code::LocalCode, Option<String>), Error> {
    let dir = match dir {
        Some(d) => d,
        None => std::env::current_dir().map_err(|e| {
            Error::new(Kind::Internal, "cwd", format!("the working directory: {e}"))
        })?,
    };
    let (code, project) = crate::send::Sender::local_code(ctx, &dir).await?;
    Ok((dir, code, project))
}

pub(crate) async fn publish(
    ctx: &Context,
    dir: Option<PathBuf>,
    root: bool,
) -> Result<ExitCode, Error> {
    let (_dir, code, project) = sent(ctx, dir).await?;
    let going = run::job(
        ctx,
        job::PACKAGE_PUBLISH,
        &PackagePublish { root },
        None,
        Some(code),
        project,
    )
    .await?;
    let result: Published = run::done(ctx, going).await?;
    if ctx.json {
        output::json(&result);
    } else {
        let mut record = output::Record::new()
            .field("package", format!("{}@{}", result.package, result.release))
            .field("status", &result.status)
            .field("uploaded", output::bytes(result.uploaded_bytes))
            .field("hub", &result.hub);
        for warning in &result.warnings {
            record = record.note(format!("warning: {warning}"));
        }
        record.print(ctx);
    }
    if !result.changed {
        output::say(ctx, "bump `version` in cozy.toml and run `cozy package build` to publish a new release");
        output::next(ctx, &["cozy package build", "cozy package publish"]);
    }
    Ok(ExitCode::SUCCESS)
}

pub(crate) async fn yank(ctx: &Context, package: &PackageRef, undo: bool) -> Result<ExitCode, Error> {
    let Some(release) = &package.release else {
        return Err(Error::new(
            Kind::Usage,
            "yank_release_required",
            "Specify a release to yank",
        ).next(format!("cozy package yank {package}@<release>")));
    };
    let hub = At { hub: Some(ctx.hub().to_string()) };
    let at = path(&["v1", "packages", &package.org, &package.name, "releases", release, "yank"]);
    let calcifer = ctx.calcifer().await?;
    if undo {
        let result: PackageUnyanked = calcifer.delete_query(&at, &hub).await?;
        match ctx.json {
            true => output::json(&result),
            false => output::Record::new()
                .field("package", format!("{}@{}", result.package, result.release))
                .field(
                    "status",
                    if result.changed {
                        "un-yanked"
                    } else {
                        "not yanked"
                    },
                )
                .note("It is the unversioned default again when it is the newest release.")
                .print(ctx),
        }
        return Ok(ExitCode::SUCCESS);
    }
    let result: PackageYanked = calcifer.post(&at, &hub, None).await?;
    match ctx.json {
        true => output::json(&result),
        false => output::Record::new()
            .field("package", format!("{}@{}", result.package, result.release))
            .field(
                "status",
                if result.changed {
                    "yanked"
                } else {
                    "already yanked"
                },
            )
            .field("yanked at", &result.yanked_at)
            .note("Machines that hold it keep it; only an exact pin installs it.")
            .print(ctx),
    }
    Ok(ExitCode::SUCCESS)
}

/// `--yes` explicitly confirms permanent deletion before any request is sent.
pub(crate) async fn delete(ctx: &Context, package: &PackageRef) -> Result<ExitCode, Error> {
    if package.release.is_some() {
        return Err(Error::new(Kind::Usage, "package_release_not_taken", "Delete removes the whole package; yank withdraws one release")
            .next(format!("cozy package yank {package}")));
    }
    if !ctx.yes {
        return Err(Error::new(Kind::Usage, "package_delete_unconfirmed", format!("Deleting {package} and all its releases cannot be undone"))
            .next(format!("cozy package delete {package} --yes")));
    }
    let at = path(&["v1", "packages", &package.org, &package.name]);
    let result: PackageDeleted = ctx.calcifer().await?.delete_query(&at, &At { hub: Some(ctx.hub().to_string()) }).await?;
    if ctx.json {
        output::json(&result);
    } else {
        output::Record::of(&result).note("Existing installed copies remain on their machines.").print(ctx);
    }
    Ok(ExitCode::SUCCESS)
}
