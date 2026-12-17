//! Legacy local Python source execution is retired (`PR-CUTOVER-1`).
//!
//! Any attempt to submit or install a local Python (`pyproject.toml` / `uv.lock`) source manifest
//! on this machine fails loudly with `legacy_python_local_code_retired`.
use std::{
    collections::HashSet,
    path::Path,
    sync::Arc,
};

use tensorfs::{format::ObjectRef, sha256};

use crate::{
    journal::Installation,
    objects::{Objects, Refused},
    published::{self, Publisher},
    service::Service,
    stop::Stop,
};

pub(crate) struct LocalSources {
    pub objects: Arc<Objects>,
}

fn retired() -> Refused {
    Refused {
        code: "legacy_python_local_code_retired",
        message: "legacy Python local-code execution (`pyproject.toml`/`uv.lock`) is retired; use published Strassen packages or installed `.wasm` packages instead".into(),
        locked: None,
    }
}

impl LocalSources {
    pub(crate) fn new(objects: Arc<Objects>, _publisher: Arc<Publisher>, _generations: &Path) -> Self {
        Self { objects }
    }

    pub(crate) fn written(&self, _actor: &str, _digest: &str) -> Result<Vec<ObjectRef>, Refused> {
        Err(retired())
    }

    pub(crate) fn prepared(&self, _run: &str) {}

    pub(crate) fn preparing(&self) -> HashSet<String> {
        HashSet::new()
    }

    pub(crate) fn collect(&self, _actor: &str, _package: &str) {}

    pub(crate) fn named(&self, _actor: &str, _digest: &str) -> Option<(String, String)> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn install(
        &self,
        _service: &Service,
        _actor: &str,
        _digest: &str,
        _stop: Option<&Stop>,
        _run: &str,
        _order: u64,
        _observer: published::Observer,
    ) -> Result<Installation, Refused> {
        Err(retired())
    }
}

pub(crate) fn alias(_publisher: &Publisher, digest: &str) -> String {
    format!("local-{}", &sha256::hex_digest(digest.as_bytes())[..32])
}
