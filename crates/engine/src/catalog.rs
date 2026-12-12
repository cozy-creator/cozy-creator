//! Trusted immutable environment selection, independent of request-supplied paths.
use crate::journal::Invocation;
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File, OpenOptions},
    io,
    path::{Path, PathBuf},
    sync::Arc,
    time::SystemTime,
};

/// The package a Runtime's built-in operations run as: every environment holds them.
pub(crate) const BUILTIN_PACKAGE: &str = "runtime/operations";

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Dependency {
    pub name: String,
    pub version: String,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Generation {
    pub identity: String,
    pub package: String,
    pub version: String,
    pub application: String,
    #[serde(default)]
    pub python: PathBuf,
    /// Native Rust executor (`cozy-runtime` / `cozy-llm`) when this generation runs with zero
    /// Python and zero `uv` (`xs-235`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_executor: Option<crate::native_executor::NativeExecutor>,
    #[serde(default)]
    pub dependencies: Vec<Dependency>,
    pub interface: serde_json::Value,
    /// The package's own installed files, hashed; empty when its installer recorded none.
    #[serde(default)]
    pub source_digest: String,
    /// Other packages' Apps this environment holds as dependencies: a call calls them here.
    #[serde(default)]
    pub callees: Vec<Callee>,
    /// Its own App's memoized functions' code closures (`module:export` -> identity), as this
    /// machine's Runtime read them: what keys their memo; one without keys on `source_digest`.
    #[serde(default)]
    pub closures: std::collections::BTreeMap<String, String>,
    /// What every run of it is told of the Runtime pair it holds (one of this machine's it did not
    /// take, and why; uv's findings): empty for nothing.
    #[serde(default)]
    pub sdk_fallback: String,
    /// The machine's development Runtime build this environment holds (`0.24.6+e9baf7a4`);
    /// empty for a published Runtime.
    #[serde(default)]
    pub runtime_build: String,
    /// The environment's identity: its lock, project, local dependencies and Runtime/TensorFS
    /// pair (a release's generation is its environment). Memoized results key on it.
    #[serde(default)]
    pub environment: String,
}
/// Another package's App installed in an environment: its calls run as child runs of its own
/// package, from the caller's environment.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Callee {
    pub distribution: String,
    pub version: String,
    pub application: String,
    pub interface: serde_json::Value,
    #[serde(default)]
    pub source_digest: String,
    pub package: String,
}
impl Generation {
    /// True when this generation executes directly via a native Rust executor binary rather than
    /// a Python virtual environment.
    pub(crate) fn is_native(&self) -> bool {
        self.native_executor.is_some()
    }

    /// True when this generation's executor supports multi-GPU distributed groups (`degree > 1`
    /// with follower rank processes reporting `follower_pids` in `Start`).
    pub(crate) fn supports_multi_gpu_group(&self) -> bool {
        self.native_executor
            .as_ref()
            .is_none_or(crate::native_executor::NativeExecutor::supports_multi_gpu_group)
    }

    pub(crate) fn owns(&self, application: &str, package: &str) -> bool {
        self.app(application).is_some_and(|(expected, ..)| expected == package)
    }

    /// The GPU groups the constructing entrypoints of this environment (its own App's and its
    /// callees') run on `available` GPUs, smallest first: a workflow's allocation widths. None: no GPU.
    pub(crate) fn groups(&self, available: usize) -> Vec<u32> {
        let available = if self.supports_multi_gpu_group() {
            available
        } else {
            available.min(1)
        };
        self.groups_for_available(available)
    }

    /// Like [`Self::groups`], using an explicit pool-negotiated `available` GPU count (e.g.
    /// unlocked to `N` when a live node-wide `cozy-runtime` daemon advertises `Hello::multi_lane > 0`).
    pub(crate) fn groups_for_available(&self, available: usize) -> Vec<u32> {
        let mut groups: Vec<u32> = std::iter::once(&self.interface)
            .chain(self.callees.iter().map(|callee| &callee.interface))
            .flat_map(api::interface::entrypoints)
            .map(api::interface::models)
            .filter(|models| models.iter().any(crate::gpu_service::constructed))
            .flat_map(|models| crate::gpu_service::group_degrees(models, 0, available))
            .collect();
        groups.sort_unstable();
        groups.dedup();
        groups
    }
    /// The widest of `groups`. 0: none.
    pub(crate) fn widest_group(&self, available: usize) -> u32 {
        self.groups(available).last().copied().unwrap_or(0)
    }
    /// The package an application of this environment belongs to (the root's or a callee's),
    /// its release and its interface.
    pub(crate) fn app(&self, application: &str) -> Option<(&str, &str, &serde_json::Value)> {
        if application.is_empty() || application == self.application {
            return Some((&self.package, &self.version, &self.interface));
        }
        self.callees
            .iter()
            .find(|c| c.application == application)
            .map(|c| (c.package.as_str(), c.version.as_str(), &c.interface))
    }
}
#[derive(Clone)]
pub(crate) struct HeldGeneration {
    pub record: Generation,
    hold: Arc<File>,
}
#[derive(Clone)]
pub(crate) struct Catalog {
    root: PathBuf,
}
fn invalid(detail: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, detail)
}

pub(crate) fn normalized(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars().map(|c| c.to_ascii_lowercase()) {
        let c = if matches!(c, '_' | '.') { '-' } else { c };
        if !(c == '-' && out.ends_with('-')) {
            out.push(c);
        }
    }
    out
}
impl Catalog {
    pub(crate) fn new(root: &Path) -> io::Result<Self> {
        fs::create_dir_all(root)?;
        Ok(Self {
            root: platform::durable::canonical(root)?,
        })
    }
    pub(crate) fn resolve(&self, identity: &str) -> io::Result<HeldGeneration> {
        let directory = self.directory(identity)?;
        if directory.symlink_metadata()?.file_type().is_symlink()
            || platform::durable::canonical(&directory)? != directory
        {
            return Err(invalid(
                "generation directory must not be an alias or symlink",
            ));
        }
        let hold = platform::durable::open_nofollow(&directory.join(".hold"), OpenOptions::new().read(true))?;
        hold.lock_shared()?;
        // Last use, for least-recently-used eviction of unheld generations.
        let now = SystemTime::now();
        let times = fs::FileTimes::new().set_accessed(now).set_modified(now);
        let _ = platform::durable::set_times(&directory.join(".hold"), times);
        let record = self.read(&directory, identity)?;
        let Some(native) = &record.native_executor else {
            return Err(invalid(
                "legacy_python_executor_retired: generation has no native Strassen/LLM executor",
            ));
        };
        let binary = native.binary();
        if !crate::native_executor::is_executable_file(binary) {
            return Err(invalid(&format!(
                "native generation executor {} is not an executable file",
                binary.display()
            )));
        }
        if let Some((wasm_path, _)) = native.wasm_module() {
            let meta = fs::symlink_metadata(wasm_path).map_err(|_| {
                invalid(&format!(
                    "wasm generation module {} is missing",
                    wasm_path.display()
                ))
            })?;
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err(invalid(&format!(
                    "wasm generation module {} must be a regular non-symlink file",
                    wasm_path.display()
                )));
            }
        }
        Ok(HeldGeneration {
            record,
            hold: Arc::new(hold),
        })
    }
    /// The generation's record, read only: no hold is taken and it is not marked used.
    pub(crate) fn record(&self, identity: &str) -> io::Result<Generation> {
        self.read(&self.directory(identity)?, identity)
    }
    fn directory(&self, identity: &str) -> io::Result<PathBuf> {
        if identity.len() != 32
            || !identity
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
        {
            return Err(invalid(
                "generation must name a published 32-hex installation",
            ));
        }
        Ok(crate::private_io::generation_path(identity)?.unwrap_or_else(|| self.root.join(identity)))
    }
    fn read(&self, directory: &Path, identity: &str) -> io::Result<Generation> {
        let manifest = platform::durable::open_nofollow(&directory.join("generation.json"), OpenOptions::new().read(true))?;
        let record: Generation =
            serde_json::from_reader(io::BufReader::new(manifest)).map_err(io::Error::other)?;
        if record.identity != identity {
            return Err(invalid("generation identity differs from its installation"));
        }
        Ok(record)
    }
    pub(crate) fn root(&self) -> &Path {
        &self.root
    }
    /// `identities`, the most recently used first (their `.hold`'s time, which `resolve` sets).
    /// They resolve least recent first, so the times this sets keep that order.
    pub(crate) fn recent(&self, identities: impl IntoIterator<Item = String>) -> Vec<HeldGeneration> {
        let used = |identity: &str| {
            let hold = self.directory(identity).ok()?.join(".hold");
            hold.metadata().ok()?.modified().ok()
        };
        let mut found: Vec<_> = identities.into_iter().filter_map(|i| Some((used(&i)?, i))).collect();
        found.sort();
        let mut held: Vec<_> = found.iter().filter_map(|(_, identity)| self.resolve(identity).ok()).collect();
        held.reverse();
        held
    }
}
impl HeldGeneration {
    /// One App's executor view, with the environment and lifetime hold unchanged.
    pub(crate) fn application(&self, application: &str) -> io::Result<Self> {
        if application.is_empty() || application == self.record.application {
            return Ok(self.clone());
        }
        let callee = self.record.callees.iter().find(|c| c.application == application)
            .ok_or_else(|| invalid("this environment holds no such application"))?;
        let mut held = self.clone();
        held.record.package = callee.package.clone();
        held.record.version = callee.version.clone();
        held.record.application = callee.application.clone();
        held.record.interface = callee.interface.clone();
        held.record.source_digest = callee.source_digest.clone();
        held.record.closures.clear();
        Ok(held)
    }
    pub(crate) fn retention(&self) -> Arc<File> {
        self.hold.clone()
    }
    /// A call of `application` (empty: the root's; else a callee's) in this environment.
    pub(crate) fn invocation_of(
        &self,
        application: &str,
        entrypoint: &str,
        input: serde_json::Value,
    ) -> io::Result<Invocation> {
        if entrypoint.is_empty() || entrypoint.starts_with('_') || entrypoint.contains('/') {
            return Err(invalid(
                "entrypoint must name a public package registration",
            ));
        }
        let (package, _, _) = self
            .record
            .app(application)
            .ok_or_else(|| invalid("this environment holds no such application"))?;
        Ok(Invocation {
            package: package.into(),
            generation: self.record.identity.clone(),
            module: match application {
                "" => self.record.application.clone(),
                callee => callee.into(),
            },
            entrypoint: entrypoint.into(),
            input,
            attention_kernel: String::new(),
            inputs: vec![],
            ..Default::default()
        })
    }
}
