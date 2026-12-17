//! Local Python code execution (`pyproject.toml`/`uv.lock`) is retired (`PR-CUTOVER-1`).
//!
//! Any attempt to stage, prepare, describe, or install local Python code fails loudly with
//! `legacy_python_local_code_retired`. Shared process containment (`private_process`), tree
//! materialization helpers, and machine-named install error formatting remain here for callers.
use std::{
    collections::BTreeMap,
    fmt::Display,
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
    time::{Duration, SystemTime},
};

use api::{
    calcifer::{Kind as RunKind, On, Run, StagedInput, Status, SubmitRun},
    code::{self as shared, LocalCode},
    config::Origin,
    error::{Error, Kind},
    ids::Digest,
    machine as v1,
};
use platform::{durable, paths::Home};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{api::Api, rentals::Hubs};

mod private_process;
pub(crate) use private_process::active as private_process_active;
pub(crate) use private_process::cancel as cancel_private_processes;
pub(crate) use private_process::retire as retire_private_processes;

pub(crate) fn project_tool_output(command: &mut Command) -> std::io::Result<std::process::Output> {
    private_process::output(command)
}

pub(crate) use api::target::local;

/// A distribution name as PEP 503 normalizes it (`Qwen_Image.2` is `qwen-image-2`).
pub(crate) fn distribution(name: &str) -> String {
    name.split(['-', '_', '.'])
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("-")
        .to_ascii_lowercase()
}

pub(crate) fn refuse(code: &str, detail: impl Display) -> Error {
    Error::new(Kind::Validation, code, detail.to_string())
}

/// Loud refusal for retired Python `pyproject.toml`/`uv.lock` local-code execution.
pub(crate) fn retired_error() -> Error {
    Error::new(
        Kind::Validation,
        "legacy_python_local_code_retired",
        "legacy Python local-code execution (`pyproject.toml`/`uv.lock`) is retired; use published Strassen packages or installed `.wasm` packages instead",
    )
}

/// Local code as a run names it.
pub(crate) struct Source {
    pub package: String,
    pub source: v1::LocalSource,
    pub inputs: Vec<StagedInput>,
    pub environment: Digest,
}

/// What an install answered: the code's interface, the machine's name for the installation, and
/// the machine it is on.
#[derive(Debug)]
pub(crate) struct Installed {
    pub interface: Value,
    pub installation: Option<String>,
    pub machine: Option<String>,
}

/// What a kept interface is filed under.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Filed {
    pub package: String,
    pub manifest: String,
    pub environment: Digest,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<PathBuf>,
}

impl Source {
    pub(crate) fn filed(&self) -> Filed {
        Filed {
            package: self.package.clone(),
            manifest: self.source.manifest.clone(),
            environment: self.environment,
            project: crate::private_io::current()
                .map(|scope| crate::project::vault::logical(&scope.storage.view_root)),
        }
    }
}

/// Local source `manifest` (`sha256:<hex>`) as kept in Calcifer's home, and its length.
pub(crate) fn kept_manifest(home: &Home, manifest: &str) -> Option<(Digest, u64)> {
    let dir = crate::private_io::cache(
        crate::private_io::current().as_ref(),
        home.calcifer().join("local"),
        "local",
    )
    .ok()?;
    let length = fs::metadata(dir.join(format!("{}.json", manifest.trim_start_matches("sha256:"))))
        .ok()?
        .len();
    Some((manifest.parse().ok()?, length))
}

/// Local code a project's text names (`./dir[/fn]`, `./script.py[/fn]`, `~/…`, an absolute path, or a git URL).
pub(crate) fn target(text: &str, cwd: Option<&Path>, home: &Path) -> Option<Result<(PathBuf, Option<String>), Error>> {
    let raw = text.trim();
    if let Some(found) = crate::git_code::target(raw) {
        return Some(found);
    }
    let path = local(raw, cwd.unwrap_or(Path::new("")), home)?;
    if !path.is_absolute() {
        let said = format!("{raw} isn't a folder in this project.");
        return Some(Err(Error::new(Kind::Usage, "target_relative", said)
            .remedy("Name local code by its path from the project's folder.")));
    }
    Some(shared::split(&path).ok_or_else(|| {
        Error::new(
            Kind::NotFound,
            "target_not_found",
            format!("{raw} isn't a package folder or a script in the project."),
        )
    }))
}

fn copies(home: &Home) -> Result<PathBuf, Error> {
    crate::private_io::cache(
        crate::private_io::current().as_ref(),
        home.calcifer().join("code"),
        "code",
    )
}

fn hex(digest: &Digest) -> String {
    digest.to_string().trim_start_matches("sha256:").to_owned()
}

pub(crate) fn copy_of(home: &Home, code: &LocalCode) -> Result<PathBuf, Error> {
    Ok(copies(home)?.join(hex(&code.tree)))
}

pub(crate) fn own(_api: &Api, _path: &Path) -> Result<LocalCode, Error> {
    Err(retired_error())
}

const COPIES: usize = 64;
const UNUSED: Duration = Duration::from_secs(24 * 60 * 60);

pub(crate) fn materialize(
    home: &Home,
    tree: &Digest,
    members: &BTreeMap<String, api::tree::Member>,
    from: impl Fn(&Digest) -> Option<PathBuf>,
) -> Result<(), Error> {
    let root = copies(home)?;
    let dir = root.join(hex(tree));
    let failed = |e: std::io::Error| refuse("code_unwritable", format!("{}: {e}", root.display()));
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let part = root.join(format!("{}.part-{}-{nanos}", hex(tree), std::process::id()));
    durable::private_dir(&root)
        .map_err(|e| refuse("code_unwritable", format!("{}: {e}", root.display())))?;
    for (name, member) in members {
        let to = part.join("tree").join(name);
        let digest = format!("sha256:{}", member.sha256)
            .parse()
            .expect("a tree names sha256 hex");
        let source = from(&digest)
            .ok_or_else(|| refuse("code_unreadable", format!("Cozy no longer has the contents of {name}.")))?;
        fs::create_dir_all(to.parent().expect("a member's folder")).map_err(failed)?;
        fs::copy(source, &to).map_err(failed)?;
        mode(&to, member.executable).map_err(failed)?;
    }
    fs::create_dir_all(part.join("tree")).map_err(failed)?;
    match fs::rename(&part, &dir) {
        Ok(()) => {}
        Err(_) if dir.join("tree").is_dir() => {
            let _ = fs::remove_dir_all(&part);
        }
        Err(e) => {
            let _ = fs::remove_dir_all(&part);
            return Err(failed(e));
        }
    }
    sweep(&root);
    Ok(())
}

#[cfg(unix)]
fn mode(path: &Path, executable: bool) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;
    fs::set_permissions(
        path,
        fs::Permissions::from_mode(if executable { 0o700 } else { 0o600 }),
    )
}

#[cfg(not(unix))]
fn mode(_path: &Path, _executable: bool) -> std::io::Result<()> {
    Ok(())
}

fn sweep(root: &Path) {
    let mut kept: Vec<(SystemTime, PathBuf)> = fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    kept.sort_by_key(|(at, _)| std::cmp::Reverse(*at));
    for (at, path) in kept.into_iter().skip(COPIES) {
        if at.elapsed().is_ok_and(|age| age > UNUSED) {
            let _ = fs::remove_dir_all(path);
        }
    }
}

pub(crate) async fn source(
    _home: &Home,
    _code: &LocalCode,
    _hubs: &Hubs,
    _hub: &Origin,
) -> Result<Source, Error> {
    Err(retired_error())
}

pub(crate) fn benchmarks_of(_manifest: &str) -> Option<Vec<api::estimate::Benchmark>> {
    None
}

pub(crate) fn made(_home: &Home, _code: &LocalCode, _hub: &Origin) -> Option<String> {
    None
}

pub(crate) fn keep(_home: &Home, _filed: &Filed, _runtime: &str, _interface: &Value) -> bool {
    false
}

fn interface(document: &Value) -> bool {
    let fmt = api::interface::format(document);
    fmt == api::package_manifest::FORMAT || fmt.starts_with("cozy.package.interface/")
}

pub(crate) fn install_run(_home: &Home, hub: &str, on: On, source: &Source) -> SubmitRun {
    let spec = v1::RunSpec {
        kind: v1::RunKind::Warm,
        source: Some(v1::Source::Local(source.source.clone())),
        ..Default::default()
    };
    SubmitRun {
        project: crate::private_io::current().map(|scope| scope.storage.project_id),
        agreed: None,
        stays: vec![],
        placed: false,
        on,
        hub: hub.to_owned(),
        kind: RunKind::Warm,
        target: format!("install {}", source.package),
        spec,
        inputs: source.inputs.clone(),
        held: vec![],
        out: crate::private_io::current()
            .map(|scope| crate::project::landing(&crate::project::vault::logical(&scope.storage.view_root))),
        warnings: vec![],
    }
}

/// The package a run of local code installs or calls.
pub(crate) fn package_of(target: &str) -> &str {
    if let Some(package) = target.strip_prefix("install ") {
        return package;
    }
    if let Some(package) = target
        .strip_prefix("sync ")
        .and_then(|rest| rest.strip_suffix(" (source changed)"))
    {
        return package;
    }
    target.rsplit_once('/').map_or(target, |(package, _)| package)
}

/// What a settled install answered, or why it installed nothing (always naming the specific machine).
pub(crate) fn installed(run: Run) -> Result<Installed, Error> {
    let machine_label = run.machine.as_deref().unwrap_or("the machine");
    if run.status != Status::Completed {
        let (code, message, next) = run.reason.map_or_else(
            || {
                (
                    "local_install_unfinished".to_owned(),
                    format!("the install was {}", format!("{:?}", run.status).to_lowercase()),
                    vec![],
                )
            },
            |r| (r.code, r.message, r.next),
        );
        let lost = code == ::api::calcifer::MACHINE_LOST;
        let failed = match lost {
            true => Error::new(
                Kind::Unavailable,
                "machine_ended",
                format!("{machine_label} ended before it installed this code: {message}"),
            ),
            false => Error::new(
                Kind::Unavailable,
                "local_install_failed",
                format!("{machine_label} couldn't install this code: {message}"),
            ),
        }
        .cause(code);
        return Err(next
            .into_iter()
            .chain([format!("cozy run watch {}", run.number)])
            .fold(failed, Error::next));
    }
    let mut result = run.result.unwrap_or_default();
    if !interface(&result["interface"]) {
        return Err(Error::new(
            Kind::Unavailable,
            "local_interface_unreadable",
            format!("{machine_label}'s description of this code isn't a package interface Cozy can read."),
        ));
    }
    let installation = result["installation"].as_str().map(str::to_owned);
    let machine = run.machine.ok_or_else(|| {
        Error::new(
            Kind::Internal,
            "local_install_unplaced",
            "The install didn't run on any machine.",
        )
    })?;
    Ok(Installed {
        interface: result["interface"].take(),
        installation,
        machine: Some(machine),
    })
}

pub(crate) struct Prepared {
    pub package: String,
    pub source: v1::LocalSource,
    pub files: Vec<StagedInput>,
    pub interface: Option<Value>,
    pub installation: Option<String>,
    pub machine: Option<String>,
    pub install: Option<Run>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn prepare(
    _api: &Arc<Api>,
    _local: &LocalCode,
    _on: &On,
    _hub: &str,
    _warm: bool,
    _key: &str,
    _agreed: Option<api::calcifer::Agreed>,
    _again: &(dyn Fn(&api::ids::RunId) -> bool + Sync),
) -> Result<Prepared, Error> {
    Err(retired_error())
}

pub(crate) async fn foreseen(
    _api: &Arc<Api>,
    _local: &LocalCode,
    _on: &On,
    _hub: &str,
) -> Result<Prepared, Error> {
    Err(retired_error())
}

/// Cache key for a machine's own interface reading: `strassen:<engine-version>`.
pub(crate) fn runtime_cache_key(_executor_backend: &str, version: &str, _runtime: &str) -> Option<String> {
    (!version.is_empty()).then(|| format!("strassen:{version}"))
}

pub(crate) fn forget_readings(_project: &str) {}

pub(crate) async fn describe(
    _api: &Arc<Api>,
    _code: &LocalCode,
    _on: &On,
    _hub: &str,
) -> Result<(String, Value), Error> {
    Err(retired_error())
}

pub(crate) async fn read_source(
    _api: &Arc<Api>,
    _code: &LocalCode,
    _hub: &str,
) -> Result<(String, Value), Error> {
    Err(retired_error())
}

#[cfg(all(test, unix))]
#[path = "local_code_tests.rs"]
mod tests;
