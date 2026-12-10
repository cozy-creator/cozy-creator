//! Retired legacy Python package authoring (`cozy/package_lock` and `cozy/package_publish`) (`PR-CUTOVER-1`).
use std::sync::Arc;

use api::{
    calcifer::hub::{Locked, PackageLock, PackagePublish, Published},
    code::LocalCode,
    config::Origin,
    error::{Error, Kind},
};

use crate::{Here, api::Api};

/// A package's optional benchmarks file (`benchmarks.json`).
pub(crate) const BENCHMARKS: &str = "benchmarks.json";

fn retired() -> Error {
    Error::new(
        Kind::Validation,
        "legacy_python_local_code_retired",
        "legacy Python package authoring (`pyproject.toml`/`uv.lock`) is retired; publish `.wasm` packages instead",
    )
}

pub(super) async fn lock(
    _api: &Arc<Api>,
    _hub: &Origin,
    _code: &LocalCode,
    _ask: &PackageLock,
    _work: &Here,
) -> Result<Locked, Error> {
    Err(retired())
}

pub(super) async fn publish(
    _api: &Arc<Api>,
    _hub: &Origin,
    _code: &LocalCode,
    _ask: &PackagePublish,
    _work: &Here,
) -> Result<Published, Error> {
    Err(retired())
}
