//! Retired legacy Python `[calcifer] packages` checkout surface (`PR-CUTOVER-1`).
//!
//! Configuring `[calcifer] packages` in `~/.cozy/config.toml` now fails loudly at config load
//! (`config_retired` in `api::config`). `.wasm` packages live in `~/.cozy/packages/<sha256>/`
//! via `crate::packages_store::PackagesStore`.
use std::path::{Path, PathBuf};

use api::{
    code::{LocalCode, Staged},
    config::Config,
    error::{Error, Kind},
};

pub(crate) fn start(_config: &Config) {}

pub(crate) fn root() -> Option<&'static Path> {
    None
}

pub(crate) fn moved() {}

pub(crate) fn configured() -> bool {
    false
}

pub(crate) fn packages() -> Vec<(String, PathBuf)> {
    vec![]
}

pub(crate) fn holds(_package: &str) -> bool {
    false
}

pub(crate) fn description(_dir: &Path) -> String {
    String::new()
}

pub(crate) fn named(_text: &str) -> Option<(PathBuf, Option<String>)> {
    None
}

pub(crate) fn unchanged(_dir: &Path) -> Option<LocalCode> {
    None
}

pub(crate) fn admitted(_dir: &Path, _code: &LocalCode) {}

#[derive(Clone, Debug)]
pub(crate) struct From {
    pub package: String,
    pub summary: String,
}

impl From {
    pub(crate) fn said(&self) -> String {
        String::new()
    }

    pub(crate) fn line(&self) -> String {
        self.package.clone()
    }
}

pub(crate) fn of(_code: &LocalCode) -> Option<From> {
    None
}

pub(crate) fn stage(_dir: &Path, _memo: Option<&Path>) -> Result<Staged, Error> {
    Err(Error::new(
        Kind::Validation,
        "legacy_python_local_code_retired",
        "legacy Python package checkouts (`[calcifer] packages` / `pyproject.toml`) are retired; use published Strassen packages or installed `.wasm` packages instead",
    ))
}
