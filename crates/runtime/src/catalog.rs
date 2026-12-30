//! Trusted immutable environment selection, independent of request-supplied paths.
use crate::journal::Invocation;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    fs::{self, File, OpenOptions},
    io,
    path::{Path, PathBuf},
    sync::Arc,
    time::SystemTime,
};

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
    /// Native Rust executor (`cozy-runtime`) when this generation runs with zero
    /// Python and zero `uv` (`xs-235`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_executor: Option<crate::native_executor::NativeExecutor>,
    #[serde(default)]
    pub dependencies: Vec<Dependency>,
    pub interface: serde_json::Value,
    /// The package's own installed files, hashed; empty when its installer recorded none.
    #[serde(default)]
    pub source_digest: String,
    /// The environment's identity (a release's generation is its environment). Memoized results
    /// key on it.
    #[serde(default)]
    pub environment: String,
}
impl Generation {
    /// The one in `directory`, as its files say it.
    pub(crate) fn read(directory: &Path, identity: &str) -> io::Result<Self> {
        let manifest = platform::durable::open_nofollow(&directory.join("generation.json"), OpenOptions::new().read(true))?;
        let mut record: Self =
            serde_json::from_reader(io::BufReader::new(manifest)).map_err(io::Error::other)?;
        if record.identity != identity {
            return Err(invalid("generation identity differs from its installation"));
        }
        if let Some(module) = record.native_executor.as_mut().and_then(|native| native.wasm_module_mut()) {
            *module = directory.join(&*module);
        }
        Ok(record)
    }

    /// Whether it's one of Cozy's built-ins, not a `.wasm` package under such a name. Its number is this Cozy's, whichever one
    /// installed it.
    pub(crate) fn builtin(&self) -> bool {
        api::builtins::is_builtin(&self.package) && !self.native_executor.as_ref().is_some_and(|native| native.is_wasm())
    }

    pub(crate) fn owns(&self, application: &str, package: &str) -> bool {
        self.app(application).is_some_and(|(expected, ..)| expected == package)
    }

    /// The single-GPU group widths the constructing entrypoints of this generation run on
    /// without node-daemon `Hello::multi_lane` negotiation. None: no GPU.
    #[cfg(test)]
    pub(crate) fn groups(&self, available: usize) -> Vec<u32> {
        self.groups_for_available(available.min(1))
    }

    /// The GPU groups the constructing entrypoints of this generation run on `available` GPUs,
    /// smallest first (unlocked to `N` when a live node-wide `cozy-runtime` daemon advertises
    /// `Hello::multi_lane > 0`). None: no GPU.
    pub(crate) fn groups_for_available(&self, available: usize) -> Vec<u32> {
        let mut groups: Vec<u32> = api::interface::entrypoints(&self.interface)
            .map(api::interface::models)
            .filter(|models| models.iter().any(crate::gpu_service::constructed))
            .flat_map(|models| crate::gpu_service::group_degrees(models, 0, available))
            .collect();
        groups.sort_unstable();
        groups.dedup();
        groups
    }

    /// The package this generation's application belongs to, its release and its interface.
    pub(crate) fn app(&self, application: &str) -> Option<(&str, &str, &serde_json::Value)> {
        (application.is_empty() || application == self.application)
            .then_some((&self.package, &self.version, &self.interface))
    }
}
#[derive(Clone)]
pub(crate) struct HeldGeneration {
    pub record: Arc<Generation>,
    /// The project whose folder it's in. None: it's with all others.
    pub project: Option<String>,
    directory: PathBuf,
    hold: Arc<File>,
}
#[derive(Clone)]
pub(crate) struct Catalog {
    root: PathBuf,
    /// Where a rental keeps encrypted projects' packages: in memory. On this computer each has its own (`private_io::packages`).
    private: Option<PathBuf>,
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
            private: None,
        })
    }
    pub(crate) fn with_private(self, private: Option<PathBuf>) -> Self {
        Self { private, ..self }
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
                "This cached package installation uses the retired Python runtime and can no longer run. Retry the run to reinstall the native version.",
            ));
        };
        if !native.is_in_process_wasm() {
            let binary = native.binary();
            if !crate::native_executor::is_executable_file(binary) {
                return Err(invalid(&format!(
                    "native generation executor {} is not an executable file",
                    binary.display()
                )));
            }
        }
        if !crate::published::as_released(&directory, &record) {
            return Err(invalid("Cozy checks each package against its release before using it, and this one doesn't fit it. Retry the run to install it again."));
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
            record: Arc::new(record),
            project: crate::private_io::current().filter(|_| !directory.starts_with(&self.root)).map(|project| project.project_id),
            directory,
            hold: Arc::new(hold),
        })
    }
    /// The generation's record, read only: no hold is taken and it is not marked used.
    pub(crate) fn record(&self, identity: &str) -> io::Result<Generation> {
        self.read(&self.directory(identity)?, identity)
    }
    /// Where it is: with all others, else with the current scope's encrypted project.
    pub(crate) fn directory(&self, identity: &str) -> io::Result<PathBuf> {
        if identity.len() != 32
            || !identity
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
        {
            return Err(invalid(
                "generation must name a published 32-hex installation",
            ));
        }
        let shared = self.root.join(identity);
        if shared.is_dir() {
            return Ok(shared);
        }
        let private = crate::private_io::packages()?.or_else(|| self.private.clone());
        Ok(private.map(|packages| packages.join(identity)).filter(|path| path.is_dir()).unwrap_or(shared))
    }
    fn read(&self, directory: &Path, identity: &str) -> io::Result<Generation> {
        Generation::read(directory, identity)
    }
    /// The projects' own packages among those of all.
    pub(crate) fn of_projects(&self) -> io::Result<HashSet<String>> {
        let named = fs::read_dir(&self.root)?.filter_map(|entry| entry.ok()?.file_name().into_string().ok());
        Ok(named.filter(|name| name.len() == 32 && self.read(&self.root.join(name), name).is_ok_and(|record| record.package.starts_with("local/"))).collect())
    }
    /// Copies package `identity` from where all packages are to `packages`, a project's own.
    pub(crate) fn copy_into(&self, packages: &Path, identity: &str) -> io::Result<()> {
        let (from, to) = (self.root.join(identity), packages.join(identity));
        if to.join("generation.json").is_file() {
            return Ok(());
        }
        if to.exists() {
            fs::remove_dir_all(&to)?;
        }
        let mut record = self.read(&from, identity)?;
        platform::durable::create_dir_below(packages.parent().unwrap_or(packages), &to)?;
        for file in fs::read_dir(&from)? {
            let file = file?;
            if file.file_type()?.is_file() && file.file_name() != "generation.json" {
                let mut copy = File::create(to.join(file.file_name()))?;
                io::copy(&mut File::open(file.path())?, &mut copy)?;
                copy.sync_all()?;
            }
        }
        if let Some(module) = record.native_executor.as_mut().and_then(|native| native.wasm_module_mut()) {
            *module = module.file_name().unwrap_or_default().into();
        }
        crate::published::publish_generation(&to, &serde_json::to_value(&record)?).map_err(|(_, why)| io::Error::other(why))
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
    /// Its interface in a file of its own folder, for its workers.
    pub(crate) fn interface_file(&self) -> io::Result<PathBuf> {
        let path = self.directory.join(crate::published::INTERFACE);
        if !path.is_file() {
            let staged = path.with_extension(crate::uuid::simple().to_string());
            fs::write(&staged, serde_json::to_vec(&self.record.interface)?)?;
            fs::rename(&staged, &path)?;
        }
        Ok(path)
    }
    /// One App's executor view, with the environment and lifetime hold unchanged.
    pub(crate) fn application(&self, application: &str) -> io::Result<Self> {
        if application.is_empty() || application == self.record.application {
            return Ok(self.clone());
        }
        Err(invalid("this environment holds no such application"))
    }
    /// Whether `other` is this same install.
    pub(crate) fn is(&self, other: &Self) -> bool {
        self.record.identity == other.record.identity && self.directory == other.directory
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_generation_json_with_retired_python_fields_deserializes() {
        let raw = serde_json::json!({
            "identity": "0123456789abcdef0123456789abcdef",
            "package": "_/flux.3-klein",
            "version": "0.1.0",
            "application": "flux_3_klein:app",
            "python": "",
            "dependencies": [],
            "interface": {},
            "sdk": "native",
            "sdk_fallback": "legacy fallback note",
            "runtime_build": "0.24.6+deadbeef",
            "environment": "0123456789abcdef0123456789abcdef",
            "source_digest": "sha256:abc",
            "callees": [],
            "closures": {"m:f": "sha256:def"},
        });
        let record: Generation = serde_json::from_value(raw).expect("legacy generation.json must deserialize");
        assert_eq!(record.identity, "0123456789abcdef0123456789abcdef");
        assert_eq!(record.package, "_/flux.3-klein");
        assert_eq!(record.application, "flux_3_klein:app");
        assert_eq!(record.source_digest, "sha256:abc");
    }
}
