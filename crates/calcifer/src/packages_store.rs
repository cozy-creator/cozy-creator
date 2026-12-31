//! Content-addressed local `.wasm` package store under `~/.cozy/packages/`.
//!
//! Layout:
//! - `~/.cozy/packages/installed.json`: atomic JSON index mapping canonical `org/name` to its
//!   installed release metadata and content `sha256`.
//! - `~/.cozy/packages/<sha256>/`: content-addressed blob directory (strict 64-hex):
//!   - `module.wasm` (immutable; verified `\0asm` magic, `<= 32 MiB`, SHA-256 == `<sha256>`)
//!   - `packages/<org>/<name>/`: per-package metadata isolated even when multiple packages share
//!     identical `module.wasm` bytes:
//!     - `release.json` (its release: its list of files and its `cozy.package/1` manifest, `hub::release`)
//!     - `manifest.json` (package metadata)
//!     - `signature.json` (optional publisher signature document)
//!
//! All reads use `platform::durable::open_nofollow` and reject symlinks; all writes stage to
//! `.part` files/directories with `sync_all` + atomic rename + `sync_dir`.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, OpenOptions},
    io::{self, Read as _, Write as _},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use api::{
    builtins,
    calcifer::{
        StagedInput, node,
        tool::{self, InstalledPackage, PackageSource, Tool, UninstalledPackage},
    },
    error::Error,
    hub::{cards::{self, Card}, release::{Checked, Module, Release}},
    ids::Digest,
    interface::Interface,
    names::{ROOT, shown},
    target::Published,
};
use platform::durable;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest as _, Sha256};

/// Maximum permitted size of a single `.wasm` package module (32 MiB).
pub(crate) const MAX_WASM_BYTES: usize = 32 * 1024 * 1024;
/// Maximum permitted size of `release.json`, `manifest.json`, or `signature.json` (4 MiB).
const MAX_META_BYTES: usize = 4 * 1024 * 1024;
/// Standard WebAssembly binary magic header (`\0asm`).
const WASM_MAGIC: &[u8; 4] = b"\0asm";
/// Default WIT contract version recorded when none is explicitly provided.
pub(crate) const DEFAULT_WIT_VERSION: &str = "cozy:package@0.3.0";

const INDEX_FILE: &str = "installed.json";
const MODULE_FILE: &str = "module.wasm";
const PACKAGES_SUBDIR: &str = "packages";
const RELEASE_FILE: &str = "release.json";
const MANIFEST_FILE: &str = "manifest.json";
const SIGNATURE_FILE: &str = "signature.json";

/// Of a package that was installed before each one was checked, or whose files have changed since.
const UNCHECKED: &str = "Cozy checks each package against its release before using it, and can't check this one. Install it again.";

static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// Serialized top-level index (`~/.cozy/packages/installed.json`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct InstalledIndex {
    #[serde(default = "default_index_version")]
    version: u32,
    #[serde(default)]
    packages: BTreeMap<String, InstalledRecord>,
}

fn default_index_version() -> u32 {
    1
}

/// One installed `.wasm` package entry in `installed.json` and `<sha256>/manifest.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct InstalledRecord {
    package: String,
    version: String,
    #[serde(default)]
    summary: String,
    sha256: String,
    size_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wit_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    origin: Option<String>,
    installed_at_ms: u64,
    #[serde(default)]
    tools: Vec<String>,
}

/// Resolved `.wasm` package artifact ready to be staged and dispatched to a local or remote machine.
#[derive(Debug)]
pub(crate) struct InstalledWasm {
    pub package: String,
    pub version: String,
    pub summary: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub wit_version: String,
    pub wasm_path: PathBuf,
    /// What it's sent as, and its digest.
    pub release: Release,
    pub digest: String,
    pub interface_doc: Value,
    pub interface: Interface,
}

impl InstalledWasm {
    /// Build a synthetic [`Card`] suitable for Calcifer binding and description.
    pub(crate) fn card(&self) -> Card {
        let interface = Interface::parse(&self.interface_doc)
            .expect("InstalledWasm holds a validated cozy.package/1 document");
        Card::from_wasm(
            self.version.clone(),
            &self.summary,
            &self.digest,
            self.interface_doc.clone(),
            interface,
        )
    }

    /// Hold Engine's install card JSON in Calcifer's local store and return `(card_digest, inputs)`
    /// containing BOTH the card object and `module.wasm` for `CarriedObject` / `PUT /v1/objects`
    /// delivery to local or remote machines.
    pub(crate) fn stage_card(&self) -> Result<(String, Vec<StagedInput>), Error> {
        let card_bytes = serde_json::to_vec(&self.release)
            .map_err(|e| Error::internal("wasm_card_encode", e.to_string()))?;
        // A project's own package is held with that project's files, and so is what it says of itself.
        let project = crate::private_io::current().filter(|_| self.package.starts_with("local/")).map(|project| project.storage);
        let card_digest = match &project {
            Some(project) => crate::runs::files::hold_for(&project.project_id, &project.view_root, &card_bytes)?,
            None => crate::runs::files::hold(&card_bytes)?,
        };
        let card_path = match &project {
            Some(project) => crate::runs::files::held_for(&project.view_root, &card_digest),
            None => crate::runs::files::held(&card_digest),
        }
        .ok_or_else(|| Error::internal("wasm_card_unheld", "held wasm install card disappeared".to_owned()))?;
        let wasm_digest: Digest = format!("sha256:{}", self.sha256)
            .parse()
            .map_err(|e: &str| Error::validation("wasm_sha256_invalid", e.to_owned()))?;
        Ok((
            card_digest.to_string(),
            vec![
                StagedInput {
                    path: card_path,
                    digest: card_digest,
                    length: card_bytes.len() as u64,
                },
                StagedInput {
                    path: self.wasm_path.clone(),
                    digest: wasm_digest,
                    length: self.size_bytes,
                },
            ],
        ))
    }

    /// Resolve a direct local `.wasm` file (`cozy run ./my-pkg.wasm[/fn]`), reading an optional
    /// sibling `<stem>.interface.json` or `interface.json`, or synthesizing a default
    /// `cozy.package/1` document if none is supplied alongside the `.wasm`.
    pub(crate) fn from_local_wasm_file(
        wasm_path: &Path,
        sibling_interface: Option<&Path>,
        requested_function: Option<&str>,
    ) -> Result<Self, Error> {
        let stem = wasm_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("plugin");
        Self::from_local_wasm_blob(wasm_path, stem, None, sibling_interface, requested_function)
    }

    /// Resolve a `.wasm` blob (for example a content-addressed file from `runs::files::held`)
    /// using an explicit logical package `stem`, verifying optional `expected_sha256`.
    pub(crate) fn from_local_wasm_blob(
        wasm_path: &Path,
        stem: &str,
        expected_sha256: Option<&str>,
        sibling_interface: Option<&Path>,
        requested_function: Option<&str>,
    ) -> Result<Self, Error> {
        let bytes = PackagesStore::read_local_wasm(wasm_path)?;
        let sha256 = validate_wasm_bytes(&bytes, expected_sha256)?;
        let size_bytes = bytes.len() as u64;
        let sanitized_name: String = stem
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                    c.to_ascii_lowercase()
                } else {
                    '-'
                }
            })
            .collect();
        let pkg_name = if sanitized_name.is_empty() {
            "plugin".to_owned()
        } else {
            sanitized_name
        };
        let package = format!("local/{pkg_name}");
        let doc = match sibling_interface {
            Some(path) => {
                let mut doc = PackagesStore::read_local_interface(path)?;
                default_weightless_wasm_accelerator(&mut doc);
                doc
            }
            None => describe_local_wasm(&bytes, &sha256, &pkg_name, size_bytes)?.unwrap_or_else(|| {
                let fn_name = requested_function.map(str::trim).filter(|s| !s.is_empty()).unwrap_or("run");
                synthesize_local_wasm_interface(&pkg_name, fn_name, &sha256, size_bytes)
            }),
        };
        let release = Release::own(&doc, Some(&Module { sha256: sha256.clone(), length: size_bytes }));
        let Checked { digest, interface: interface_doc, .. } = checked(&release, &package, "local", &sha256)?;
        let interface = validate_interface(&interface_doc)?;
        Ok(Self {
            package,
            version: "local".to_owned(),
            summary: format!("Local .wasm package ({stem}.wasm)"),
            sha256,
            size_bytes,
            wit_version: DEFAULT_WIT_VERSION.to_owned(),
            wasm_path: wasm_path.to_path_buf(),
            release,
            digest,
            interface_doc,
            interface,
        })
    }
}

/// What `release` of `package` says, held to its list of files, with `sha256` its module.
fn checked(release: &Release, package: &str, version: &str, sha256: &str) -> Result<Checked, Error> {
    let unfit = |why: &str| cards::unfit(&shown(package), version, why);
    let checked = release.check("").map_err(|why| unfit(&why))?;
    match &checked.module {
        Some(module) if module.sha256 == sha256 => Ok(checked),
        _ => Err(unfit("its module.wasm isn't the one in its list of files")),
    }
}

fn default_weightless_wasm_accelerator(doc: &mut Value) {
    if api::interface::uses_custom_gpu_kernels(doc) {
        return;
    }
    for key in ["functions", "entrypoints"] {
        if let Some(list) = doc.get_mut(key).and_then(Value::as_array_mut) {
            for func in list {
                let Some(obj) = func.as_object_mut() else {
                    continue;
                };
                if obj.contains_key("accelerator") {
                    continue;
                }
                let has_models = obj
                    .get("models")
                    .and_then(Value::as_array)
                    .is_some_and(|m| !m.is_empty());
                if !has_models {
                    obj.insert("accelerator".into(), Value::Bool(false));
                }
            }
        }
    }
}

fn describe_local_wasm(
    bytes: &[u8],
    sha256: &str,
    pkg_name: &str,
    size_bytes: u64,
) -> Result<Option<Value>, Error> {
    let compiled = match cozy_wasm_host::CompiledPackage::from_bytes(
        bytes,
        Some(sha256),
        cozy_wasm_host::WasmSandboxConfig::default(),
    ) {
        Ok(pkg) => pkg,
        // Minimal test stubs or builds without the `wasm` feature fall back to the synthesized
        // open-params interface; real execution still strictly compiles and validates in Engine.
        Err(_) => return Ok(None),
    };
    let Some(raw) = compiled.describe().map_err(|err| {
        Error::validation(
            "wasm_describe_failed",
            format!("Local .wasm package describe() failed: {err}"),
        )
    })?
    else {
        return Ok(None);
    };
    let mut doc: Value = serde_json::from_str(&raw).map_err(|err| {
        Error::validation(
            "wasm_describe_invalid",
            format!("Local .wasm package describe() returned invalid JSON: {err}"),
        )
    })?;
    let Some(obj) = doc.as_object_mut() else {
        return Err(Error::validation(
            "wasm_describe_invalid",
            "Local .wasm package describe() must return a JSON object.",
        ));
    };
    if obj.get("format").is_none_or(Value::is_null) {
        obj.insert("format".into(), Value::String("cozy.package/1".into()));
    }
    if obj.get("package").is_none_or(Value::is_null) {
        obj.insert("package".into(), Value::String(format!("local/{pkg_name}")));
    }
    if obj.get("release").is_none_or(Value::is_null) {
        obj.insert("release".into(), Value::String("0.0.0".into()));
    }
    let module_entry = obj
        .entry("module")
        .or_insert_with(|| serde_json::json!({}));
    if let Some(m) = module_entry.as_object_mut() {
        m.insert("sha256".into(), Value::String(sha256.to_owned()));
        m.insert("length".into(), Value::from(size_bytes));
        if m.get("world").is_none_or(Value::is_null) {
            m.insert("world".into(), Value::String(DEFAULT_WIT_VERSION.into()));
        }
    }
    default_weightless_wasm_accelerator(&mut doc);
    Ok(Some(doc))
}

fn synthesize_local_wasm_interface(pkg_name: &str, entrypoint: &str, sha256: &str, length: u64) -> Value {
    let module = pkg_name.replace(['-', '.'], "_");
    serde_json::json!({
        "format": "cozy.package/1",
        "package": format!("local/{pkg_name}"),
        "release": "0.0.0",
        "module": { "sha256": sha256, "length": length, "world": DEFAULT_WIT_VERSION },
        "functions": [{
            "name": entrypoint,
            "description": format!("Execute {entrypoint} in local .wasm package {pkg_name}"),
            "tool": { "label": pkg_name, "named": entrypoint },
            "accelerator": false,
            "module": module,
            "export": entrypoint,
            "request": {
                "open": true,
                "fields": [
                    { "name": "prompt", "type": "str", "wire": "optional", "default": "" },
                    { "name": "input", "type": "str", "wire": "optional", "default": "" }
                ]
            },
            "result": {
                "fields": [
                    { "name": "text", "type": "str" }
                ]
            },
            "models": []
        }]
    })
}

/// Input payload for installing a validated `.wasm` package into [`PackagesStore`].
pub(crate) struct InstallInput {
    pub package: String,
    pub version: String,
    pub summary: String,
    pub wasm_bytes: Vec<u8>,
    pub expected_sha256: Option<String>,
    pub interface_doc: Value,
    pub wit_version: Option<String>,
    pub signature: Option<Value>,
    pub origin: Option<String>,
}

type IndexStamp = Option<(Option<SystemTime>, u64)>;

#[derive(Debug)]
struct CachedManifests {
    stamp: IndexStamp,
    entries: Arc<BTreeMap<String, (String, Arc<Interface>)>>,
}

/// Atomic content-addressed store for locally installed `.wasm` packages under `~/.cozy/packages/`.
#[derive(Debug)]
pub(crate) struct PackagesStore {
    root: PathBuf,
    write_lock: Mutex<()>,
    manifest_cache: RwLock<Option<CachedManifests>>,
}

impl PackagesStore {
    pub(crate) fn new(root: PathBuf) -> Self {
        Self {
            root,
            write_lock: Mutex::new(()),
            manifest_cache: RwLock::new(None),
        }
    }

    fn index_stamp(&self) -> IndexStamp {
        let meta = fs::symlink_metadata(self.root.join(INDEX_FILE)).ok()?;
        if !meta.is_file() {
            return None;
        }
        Some((meta.modified().ok(), meta.len()))
    }

    fn invalidate_manifest_cache(&self) {
        *self
            .manifest_cache
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Cached snapshot of installed `.wasm` package titles and parsed [`Interface`] documents,
    /// keyed by `installed.json` `(mtime, len)` and explicitly invalidated on `install`/`uninstall`.
    pub(crate) fn installed_manifests(&self) -> Arc<BTreeMap<String, (String, Arc<Interface>)>> {
        let stamp = self.index_stamp();
        {
            let guard = self
                .manifest_cache
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(cached) = guard.as_ref()
                && cached.stamp == stamp
            {
                return Arc::clone(&cached.entries);
            }
        }
        let mut guard = self
            .manifest_cache
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = guard.as_ref()
            && cached.stamp == stamp
        {
            return Arc::clone(&cached.entries);
        }
        let mut map = BTreeMap::new();
        if let Ok(index) = self.named() {
            for record in index.packages.values() {
                if let Some(interface) = self.load_interface(record) {
                    map.insert(
                        record.package.clone(),
                        (tool::title(&record.package, &record.summary), Arc::new(interface)),
                    );
                }
            }
        }
        let entries = Arc::new(map);
        *guard = Some(CachedManifests {
            stamp,
            entries: Arc::clone(&entries),
        });
        entries
    }

    /// Look up one installed `.wasm` package's `(canonical_name, human_title, interface)` from
    /// the in-memory manifest cache without disk reads or `Interface` cloning.
    pub(crate) fn cached_package(&self, package: &str) -> Option<(String, String, Arc<Interface>)> {
        let canonical = validate_package_name(package).ok()?;
        let manifests = self.installed_manifests();
        let (title, iface) = manifests.get(&canonical)?;
        Some((canonical, title.clone(), Arc::clone(iface)))
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    /// Validate and atomically install one's own `.wasm` package under `~/.cozy/packages/<sha256>/`.
    pub(crate) fn install(&self, input: InstallInput) -> Result<InstalledPackage, Error> {
        let sha256 = validate_wasm_bytes(&input.wasm_bytes, input.expected_sha256.as_deref())?;
        let release = Release::own(&input.interface_doc, Some(&Module { sha256, length: input.wasm_bytes.len() as u64 }));
        self.install_release(input, release)
    }

    /// The same for one as it was published, `release`.
    pub(crate) fn install_release(&self, input: InstallInput, release: Release) -> Result<InstalledPackage, Error> {
        let package = validate_package_name(&input.package)?;
        if builtins::is_builtin(&package) {
            return Err(Error::conflict(
                "builtin_package_cannot_overwrite",
                format!(
                    "Built-in package {} ships with Cozy and cannot be overwritten by a .wasm install.",
                    shown(&package)
                ),
            ));
        }
        refuse_taken(&package)?;

        let version = normalize_version(&input.version)?;
        let sha256 = validate_wasm_bytes(&input.wasm_bytes, input.expected_sha256.as_deref())?;
        let interface_doc = checked(&release, &package, &version, &sha256)?.interface;
        let interface = validate_interface(&interface_doc)?;
        fits_this_cozy(&package, &version, &interface_doc)?;
        let tools: Vec<String> = tool::tools_of(&package, &version, &interface, &input.summary)
            .into_iter()
            .map(|t| t.id)
            .collect();
        if tools.is_empty() {
            return Err(Error::validation(
                "package_has_no_tools",
                format!(
                    "Package {} declares no @app.tool entrypoints that produce media or text.",
                    shown(&package)
                ),
            ));
        }

        let release_bytes = serde_json::to_vec(&release)
            .map_err(|e| Error::internal("package_interface_encode", e.to_string()))?;
        if release_bytes.len() > MAX_META_BYTES {
            return Err(Error::validation(
                "package_interface_too_large",
                format!("package interface exceeds {} bytes", MAX_META_BYTES),
            ));
        }
        let signature_bytes = match &input.signature {
            Some(sig) => {
                let bytes = serde_json::to_vec_pretty(sig)
                    .map_err(|e| Error::internal("package_signature_encode", e.to_string()))?;
                if bytes.len() > MAX_META_BYTES {
                    return Err(Error::validation(
                        "package_signature_too_large",
                        format!("package signature exceeds {} bytes", MAX_META_BYTES),
                    ));
                }
                Some(bytes)
            }
            None => None,
        };

        let installed_at_ms = now_ms();
        let wit_version = input
            .wit_version
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .or_else(|| Some(DEFAULT_WIT_VERSION.to_owned()));
        let record = InstalledRecord {
            package: package.clone(),
            version: version.clone(),
            summary: input.summary.trim().to_owned(),
            sha256: sha256.clone(),
            size_bytes: input.wasm_bytes.len() as u64,
            wit_version,
            origin: input.origin,
            installed_at_ms,
            tools,
        };
        let manifest_bytes = serde_json::to_vec_pretty(&record)
            .map_err(|e| Error::internal("package_manifest_encode", e.to_string()))?;

        let _guard = self
            .write_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        ensure_private_store_root(&self.root)?;
        let blob_dir = self.blob_dir(&sha256)?;
        check_not_symlink(&blob_dir)?;

        let reuse_existing = if blob_dir.exists() {
            // Verify existing immutable content-addressed module matches its SHA-256 before reusing.
            // If missing, unreadable, or hash-mismatched (partial/corrupt cache dir), remove it
            // and fall through to atomic stage-and-rename with the already-verified `input.wasm_bytes`.
            match read_bounded_nofollow(&blob_dir.join(MODULE_FILE), MAX_WASM_BYTES) {
                Ok(existing) => {
                    let existing_sha = compute_sha256(&existing);
                    if existing_sha == sha256 {
                        true
                    } else {
                        tracing::warn!(
                            sha256 = %sha256,
                            existing_sha = %existing_sha,
                            "existing package blob failed integrity check; removing and reinstalling"
                        );
                        if blob_dir.is_dir() {
                            fs::remove_dir_all(&blob_dir)
                        } else {
                            fs::remove_file(&blob_dir)
                        }
                        .map_err(|e| Error::unavailable("package_store_io", e.to_string()))?;
                        let _ = durable::sync_dir(&self.root);
                        false
                    }
                }
                Err(error) => {
                    tracing::warn!(
                        sha256 = %sha256,
                        %error,
                        "existing package blob is missing or unreadable; removing and reinstalling"
                    );
                    if blob_dir.is_dir() {
                        fs::remove_dir_all(&blob_dir)
                    } else {
                        fs::remove_file(&blob_dir)
                    }
                    .map_err(|e| Error::unavailable("package_store_io", e.to_string()))?;
                    let _ = durable::sync_dir(&self.root);
                    false
                }
            }
        } else {
            false
        };

        if reuse_existing {
            self.write_package_metadata(
                &blob_dir,
                &package,
                &release_bytes,
                &manifest_bytes,
                signature_bytes.as_deref(),
            )?;
        } else {
            let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
            let staging = self
                .root
                .join(format!(".part-{sha256}-{}-{seq}", std::process::id()));
            let staged = (|| -> Result<(), Error> {
                durable::private_dir(&staging)
                    .map_err(|e| Error::unavailable("package_store_io", e.to_string()))?;
                write_part_file(&staging, MODULE_FILE, &input.wasm_bytes)?;
                self.write_package_metadata(
                    &staging,
                    &package,
                    &release_bytes,
                    &manifest_bytes,
                    signature_bytes.as_deref(),
                )?;
                durable::sync_dir(&staging)
                    .map_err(|e| Error::unavailable("package_store_io", e.to_string()))?;
                durable::rename_over(&staging, &blob_dir)
                    .map_err(|e| Error::unavailable("package_store_io", e.to_string()))?;
                durable::sync_dir(&self.root)
                    .map_err(|e| Error::unavailable("package_store_io", e.to_string()))?;
                Ok(())
            })();
            if staged.is_err() {
                let _ = fs::remove_dir_all(&staging);
                staged?;
            }
        }

        let mut index = self.read_index()?;
        let previous_sha = index
            .packages
            .insert(package.clone(), record.clone())
            .map(|prev| prev.sha256);
        self.write_index(&index)?;

        // If this package upgraded to a new blob, clean up its per-package metadata under the old
        // blob and GC the old blob directory if nothing else references it.
        if let Some(old_sha) = previous_sha
            && old_sha != sha256
        {
            if !index.packages.values().any(|entry| entry.sha256 == old_sha) {
                let _ = self.remove_blob_dir(&old_sha);
            } else {
                let _ = self.remove_package_metadata(&old_sha, &package);
            }
        }

        Ok(record.to_installed_package())
    }

    /// Remove an installed `.wasm` package and GC its `<sha256>/` directory if unreferenced.
    /// Built-in packages are loudly refused with `409 Conflict` (`builtin_package_cannot_uninstall`).
    pub(crate) fn uninstall(&self, org: &str, name: &str) -> Result<UninstalledPackage, Error> {
        let package = validate_package_name(&format!("{org}/{name}"))?;
        let _guard = self
            .write_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let mut index = self.read_index()?;
        if builtins::is_builtin(&package) && !index.packages.contains_key(&package) {
            return Err(Error::conflict(
                "builtin_package_cannot_uninstall",
                format!(
                    "Built-in package {} ships with Cozy and cannot be uninstalled.",
                    shown(&package)
                ),
            ));
        }
        let Some(removed) = index.packages.remove(&package) else {
            return Err(Error::not_found(
                "package_not_installed",
                format!("Package {} is not installed.", shown(&package)),
            ));
        };

        self.write_index(&index)?;

        let still_referenced = index
            .packages
            .values()
            .any(|entry| entry.sha256 == removed.sha256);
        let removed_blob = if !still_referenced {
            self.remove_blob_dir(&removed.sha256).is_ok()
        } else {
            let _ = self.remove_package_metadata(&removed.sha256, &removed.package);
            false
        };

        Ok(UninstalledPackage {
            package: removed.package,
            sha256: removed.sha256,
            removed_blob,
        })
    }

    /// List every installed package: all embedded built-in Strassen/LLM packages first, followed by
    /// locally installed `.wasm` packages from `~/.cozy/packages/installed.json`.
    pub(crate) fn list_installed(&self) -> Result<Vec<InstalledPackage>, Error> {
        let mut out: Vec<InstalledPackage> = builtins::all()
            .iter()
            .map(builtin_to_installed)
            .collect();

        let index = self.read_index()?;
        for record in index.packages.values() {
            if self.verify_entry_present(record) {
                let mut held = record.to_installed_package();
                if self.load(record).is_none() {
                    held.tools.clear();
                    held.summary = UNCHECKED.into();
                }
                if builtins::is_own(&record.package) {
                    held.tools.clear();
                    held.summary = "It doesn't run any more: its name belongs to a package of Cozy's own now. Install it under another name.".into();
                }
                out.push(held);
            }
        }
        Ok(out)
    }

    /// Snapshot the set of canonical `org/name` package names currently installed as `.wasm`
    /// packages (read once for callers like `GET /v1/tools/browse`).
    pub(crate) fn installed_package_names(&self) -> BTreeSet<String> {
        let Ok(index) = self.read_index() else {
            return BTreeSet::new();
        };
        index
            .packages
            .values()
            .filter(|record| self.verify_entry_present(record))
            .map(|record| record.package.clone())
            .collect()
    }

    /// Every canvas tool declared by locally installed `.wasm` packages.
    pub(crate) fn tools(&self) -> Vec<Tool> {
        let Ok(index) = self.named() else {
            return vec![];
        };
        let mut tools = vec![];
        for record in index.packages.values() {
            let Some(interface) = self.load_interface(record) else {
                continue;
            };
            tools.extend(tool::tools_of(
                &record.package,
                &record.version,
                &interface,
                &record.summary,
            ));
        }
        tools
    }

    /// Look up one tool declared by an installed `.wasm` package.
    pub(crate) fn tool_of(&self, tool_id: &str) -> Option<Tool> {
        let plain = node::plain(tool_id.trim());
        let parsed = Published::parse(plain).ok()?;
        let canonical = validate_package_name(&parsed.package).ok()?;
        let index = self.named().ok()?;
        let record = index.packages.get(&canonical)?;
        let interface = self.load_interface(record)?;
        let tools = tool::tools_of(&record.package, &record.version, &interface, &record.summary);
        tool::named_in(tools, parsed.function.as_deref())
    }

    /// Look up an installed `.wasm` package's parsed [`Interface`] and canonical package name.
    pub(crate) fn interface_of(&self, package: &str) -> Option<(String, Interface)> {
        let canonical = validate_package_name(package).ok()?;
        let index = self.named().ok()?;
        let record = index.packages.get(&canonical)?;
        let interface = self.load_interface(record)?;
        Some((record.package.clone(), interface))
    }

    /// Human-readable title for an installed `.wasm` package, served from the in-memory manifest cache.
    pub(crate) fn installed_title(&self, package: &str) -> Option<String> {
        let canonical = validate_package_name(package).ok()?;
        let manifests = self.installed_manifests();
        manifests.get(&canonical).map(|(title, _)| title.clone())
    }

    /// The version of `package` installed here from a person's own file. None: it isn't, or it came from a Hub.
    pub(crate) fn own_version(&self, package: &str) -> Option<String> {
        let index = self.named().ok()?;
        let record = index.packages.get(&validate_package_name(package).ok()?)?;
        matches!(record.origin.as_deref(), Some("local" | "inline")).then(|| record.version.clone())
    }

    /// Resolve a locally installed `.wasm` package (`~/.cozy/packages/<sha256>/`) with its verified
    /// `module.wasm` path and its release for execution.
    pub(crate) fn resolve_installed(&self, package: &str) -> Option<InstalledWasm> {
        let canonical = validate_package_name(package).ok()?;
        let index = self.named().ok()?;
        let record = index.packages.get(&canonical)?;
        if !self.verify_entry_present(record) {
            return None;
        }
        let (release, Checked { digest, interface: interface_doc, .. }) = self.load(record)?;
        let interface = Interface::parse(&interface_doc).ok()?;
        let wasm_path = self.blob_dir(&record.sha256).ok()?.join(MODULE_FILE);
        let actual_size = fs::symlink_metadata(&wasm_path).ok()?.len();
        Some(InstalledWasm {
            package: record.package.clone(),
            version: record.version.clone(),
            summary: record.summary.clone(),
            sha256: record.sha256.clone(),
            size_bytes: actual_size,
            wit_version: record
                .wit_version
                .clone()
                .unwrap_or_else(|| DEFAULT_WIT_VERSION.to_owned()),
            wasm_path,
            release,
            digest,
            interface_doc,
            interface,
        })
    }

    /// `package` as it's installed here, if that's `release`. One's own is whatever version it's at.
    pub(crate) fn installed_as(&self, package: &str, release: &str) -> Option<InstalledWasm> {
        self.resolve_installed(package).filter(|installed| installed.version == release || self.own_version(package).is_some())
    }

    /// Why `package`, installed here, isn't used. None: it is, or it isn't installed.
    pub(crate) fn refused(&self, package: &str) -> Option<Error> {
        let canonical = validate_package_name(package).ok()?;
        let index = self.named().ok()?;
        let record = index.packages.get(&canonical)?;
        (self.verify_entry_present(record) && self.load(record).is_none())
            .then(|| Error::conflict("package_unchecked", format!("{}: {UNCHECKED}", shown(&canonical))).remedy("Install it again."))
    }

    /// Read a local `.wasm` file from `path` safely (never following symlinks, capped at 32 MiB).
    pub(crate) fn read_local_wasm(path: &Path) -> Result<Vec<u8>, Error> {
        check_not_symlink(path)?;
        read_bounded_nofollow(path, MAX_WASM_BYTES).map_err(|e| match e.kind() {
            io::ErrorKind::NotFound => Error::not_found(
                "wasm_file_not_found",
                format!("Wasm file not found: {}", path.display()),
            ),
            io::ErrorKind::InvalidData => Error::validation(
                "wasm_too_large",
                format!(
                    "Wasm file {} exceeds the {} MiB limit.",
                    path.display(),
                    MAX_WASM_BYTES / (1024 * 1024)
                ),
            ),
            _ if is_symlink_or_non_regular(&e) => Error::forbidden(
                "package_store_symlink",
                format!("Refusing to read symlink or non-regular file: {}", path.display()),
            ),
            _ => Error::unavailable(
                "wasm_file_unreadable",
                format!("Could not read Wasm file {}: {e}", path.display()),
            ),
        })
    }

    /// Read a bounded file safely without following symlinks (used for uploaded tree manifests).
    pub(crate) fn read_local_bytes_bounded(path: &Path, max_bytes: usize) -> Result<Vec<u8>, Error> {
        check_not_symlink(path)?;
        read_bounded_nofollow(path, max_bytes).map_err(|e| match e.kind() {
            io::ErrorKind::NotFound => Error::not_found(
                "file_not_found",
                format!("File not found: {}", path.display()),
            ),
            io::ErrorKind::InvalidData => Error::validation(
                "file_too_large",
                format!("File {} exceeds the {} byte limit.", path.display(), max_bytes),
            ),
            _ if is_symlink_or_non_regular(&e) => Error::forbidden(
                "package_store_symlink",
                format!("Refusing to read symlink or non-regular file: {}", path.display()),
            ),
            _ => Error::unavailable(
                "file_unreadable",
                format!("Could not read {}: {e}", path.display()),
            ),
        })
    }

    /// Read a local `cozy.package/1` JSON file safely (never following symlinks, capped at 4 MiB).
    pub(crate) fn read_local_interface(path: &Path) -> Result<Value, Error> {
        check_not_symlink(path)?;
        let bytes = read_bounded_nofollow(path, MAX_META_BYTES).map_err(|e| match e.kind() {
            io::ErrorKind::NotFound => Error::not_found(
                "package_interface_not_found",
                format!("Package interface file not found: {}", path.display()),
            ),
            io::ErrorKind::InvalidData => Error::validation(
                "package_interface_too_large",
                format!(
                    "Package interface {} exceeds the {} MiB limit.",
                    path.display(),
                    MAX_META_BYTES / (1024 * 1024)
                ),
            ),
            _ if is_symlink_or_non_regular(&e) => Error::forbidden(
                "package_store_symlink",
                format!("Refusing to read symlink or non-regular file: {}", path.display()),
            ),
            _ => Error::unavailable(
                "package_interface_unreadable",
                format!("Could not read package interface {}: {e}", path.display()),
            ),
        })?;
        serde_json::from_slice(&bytes).map_err(|e| {
            Error::validation(
                "package_interface_invalid",
                format!("Invalid JSON in {}: {e}", path.display()),
            )
        })
    }

    fn blob_dir(&self, sha256: &str) -> Result<PathBuf, Error> {
        if !is_valid_sha256(sha256) {
            return Err(Error::validation(
                "wasm_sha256_invalid",
                format!("Invalid SHA-256 digest: {sha256:?} (expected 64 lowercase hex chars)."),
            ));
        }
        Ok(self.root.join(sha256))
    }

    fn package_meta_dir(&self, blob_dir: &Path, canonical_package: &str) -> Result<PathBuf, Error> {
        let canonical = validate_package_name(canonical_package)?;
        let (org, name) = canonical
            .split_once('/')
            .expect("validated package name always contains /");
        Ok(blob_dir.join(PACKAGES_SUBDIR).join(org).join(name))
    }

    fn write_package_metadata(
        &self,
        blob_dir: &Path,
        canonical_package: &str,
        release_bytes: &[u8],
        manifest_bytes: &[u8],
        signature_bytes: Option<&[u8]>,
    ) -> Result<(), Error> {
        let (org, name) = canonical_package
            .split_once('/')
            .expect("validated package name always contains /");
        let pkgs_dir = blob_dir.join(PACKAGES_SUBDIR);
        let org_dir = pkgs_dir.join(org);
        let meta_dir = org_dir.join(name);
        check_not_symlink(&pkgs_dir)?;
        check_not_symlink(&org_dir)?;
        check_not_symlink(&meta_dir)?;
        durable::private_dir(&meta_dir)
            .map_err(|e| Error::unavailable("package_store_io", e.to_string()))?;
        check_not_symlink(&pkgs_dir)?;
        check_not_symlink(&org_dir)?;
        check_not_symlink(&meta_dir)?;
        write_atomic_file(&meta_dir.join(RELEASE_FILE), release_bytes)?;
        write_atomic_file(&meta_dir.join(MANIFEST_FILE), manifest_bytes)?;
        let sig_path = meta_dir.join(SIGNATURE_FILE);
        match signature_bytes {
            Some(sig) => write_atomic_file(&sig_path, sig)?,
            None => {
                check_not_symlink(&sig_path)?;
                if sig_path.exists() {
                    let _ = fs::remove_file(&sig_path);
                }
            }
        }
        durable::sync_dir(&meta_dir)
            .map_err(|e| Error::unavailable("package_store_io", e.to_string()))?;
        Ok(())
    }

    fn remove_package_metadata(&self, sha256: &str, canonical_package: &str) -> Result<(), Error> {
        let blob_dir = self.blob_dir(sha256)?;
        check_not_symlink(&blob_dir)?;
        let pkgs_dir = blob_dir.join(PACKAGES_SUBDIR);
        check_not_symlink(&pkgs_dir)?;
        let canonical = validate_package_name(canonical_package)?;
        let (org, name) = canonical
            .split_once('/')
            .expect("validated package name always contains /");
        let org_dir = pkgs_dir.join(org);
        check_not_symlink(&org_dir)?;
        let meta_dir = org_dir.join(name);
        check_not_symlink(&meta_dir)?;
        if meta_dir.exists() {
            fs::remove_dir_all(&meta_dir)
                .map_err(|e| Error::unavailable("package_store_io", e.to_string()))?;
            let _ = durable::sync_dir(&org_dir);
        }
        // Best-effort prune empty org dir.
        let _ = fs::remove_dir(&org_dir);
        Ok(())
    }

    fn verify_entry_present(&self, record: &InstalledRecord) -> bool {
        let Ok(dir) = self.blob_dir(&record.sha256) else {
            return false;
        };
        let Ok(meta_dir) = self.package_meta_dir(&dir, &record.package) else {
            return false;
        };
        let Some(org_dir) = meta_dir.parent() else {
            return false;
        };
        let pkgs_dir = dir.join(PACKAGES_SUBDIR);
        if check_not_symlink(&self.root).is_err()
            || check_not_symlink(&dir).is_err()
            || check_not_symlink(&pkgs_dir).is_err()
            || check_not_symlink(org_dir).is_err()
            || check_not_symlink(&meta_dir).is_err()
        {
            return false;
        }
        let module = dir.join(MODULE_FILE);
        is_regular_nofollow(&module) && is_regular_nofollow(&meta_dir.join(MANIFEST_FILE))
    }

    /// `record`'s release, if it's what its digest says and has this module.
    fn load(&self, record: &InstalledRecord) -> Option<(Release, Checked)> {
        let meta_dir = self.package_meta_dir(&self.blob_dir(&record.sha256).ok()?, &record.package).ok()?;
        let bytes = read_bounded_nofollow(&meta_dir.join(RELEASE_FILE), MAX_META_BYTES).ok()?;
        let release: Release = serde_json::from_slice(&bytes).ok()?;
        let checked = checked(&release, &record.package, &record.version, &record.sha256).ok()?;
        Some((release, checked))
    }

    fn load_interface(&self, record: &InstalledRecord) -> Option<Interface> {
        if !self.verify_entry_present(record) {
            tracing::warn!(
                package = %record.package,
                sha256 = %record.sha256,
                "skipping installed .wasm package with missing or symlinked store files"
            );
            return None;
        }
        Interface::parse(&self.load(record)?.1.interface).ok()
    }

    /// The installed packages that a name finds: one from before its name was a package of Cozy's own isn't any more.
    fn named(&self) -> Result<InstalledIndex, Error> {
        let mut index = self.read_index()?;
        index.packages.retain(|package, _| !builtins::is_own(package));
        Ok(index)
    }

    fn read_index(&self) -> Result<InstalledIndex, Error> {
        check_not_symlink(&self.root)?;
        if !self.root.exists() {
            return Ok(InstalledIndex::default());
        }
        let path = self.root.join(INDEX_FILE);
        check_not_symlink(&path)?;
        if !path.exists() {
            return Ok(InstalledIndex::default());
        }
        let bytes = read_bounded_nofollow(&path, MAX_META_BYTES).map_err(|e| {
            Error::unavailable(
                "package_store_io",
                format!("Could not read {}: {e}", path.display()),
            )
        })?;
        serde_json::from_slice(&bytes).map_err(|e| {
            Error::unavailable(
                "package_store_corrupt",
                format!("Corrupt {}: {e}", path.display()),
            )
        })
    }

    fn write_index(&self, index: &InstalledIndex) -> Result<(), Error> {
        ensure_private_store_root(&self.root)?;
        let path = self.root.join(INDEX_FILE);
        check_not_symlink(&path)?;
        let bytes = serde_json::to_vec_pretty(index)
            .map_err(|e| Error::internal("package_index_encode", e.to_string()))?;
        durable::replace(&path, &bytes, 0o600)
            .map_err(|e| Error::unavailable("package_store_io", e.to_string()))?;
        self.invalidate_manifest_cache();
        Ok(())
    }

    fn remove_blob_dir(&self, sha256: &str) -> Result<(), Error> {
        let dir = self.blob_dir(sha256)?;
        check_not_symlink(&dir)?;
        if dir.exists() {
            fs::remove_dir_all(&dir)
                .map_err(|e| Error::unavailable("package_store_io", e.to_string()))?;
            let _ = durable::sync_dir(&self.root);
        }
        Ok(())
    }
}

impl InstalledRecord {
    fn to_installed_package(&self) -> InstalledPackage {
        let name = shown(&self.package);
        InstalledPackage {
            package: self.package.clone(),
            title: tool::title(&name, &self.summary),
            name,
            summary: self.summary.clone(),
            source: PackageSource::Wasm,
            runtime: Some("wasm".to_owned()),
            version: self.version.clone(),
            sha256: Some(self.sha256.clone()),
            size_bytes: Some(self.size_bytes),
            wit_version: self.wit_version.clone(),
            installed_at_ms: Some(self.installed_at_ms),
            tools: self.tools.clone(),
            removable: true,
            note: None,
        }
    }
}

fn builtin_to_installed(builtin: &builtins::BuiltinPackage) -> InstalledPackage {
    InstalledPackage {
        package: builtin.package.to_owned(),
        name: builtin.shown(),
        title: builtin.title(),
        summary: builtin.summary.to_owned(),
        source: PackageSource::Builtin,
        runtime: Some(builtin.runtime.as_str().to_owned()),
        version: api::release().to_owned(),
        sha256: None,
        size_bytes: None,
        wit_version: None,
        installed_at_ms: None,
        tools: builtin.tools().into_iter().map(|t| t.id).collect(),
        removable: false,
        note: None,
    }
}

/// Strict lowercase 64-hex SHA-256 check.
pub(crate) fn is_valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Refuses a package under the name of a model that left the catalog, or of an account named as a package of Cozy's own.
pub(crate) fn refuse_taken(package: &str) -> Result<(), Error> {
    let taken = match (builtins::removed(package), package.split_once('/')) {
        (Some(model), _) => format!("{} is the name of {}, a model Cozy had built in.", shown(package), model.title),
        (None, Some((org, _))) if org != ROOT && builtins::is_own(org) => format!("{org} is the name of a package of Cozy's own."),
        _ => return Ok(()),
    };
    Err(Error::conflict("package_name_taken", taken).remedy("Install it under another name."))
}

/// Validate a package name (`org/name` or bare `name` normalized to `_/name`).
pub(crate) fn validate_package_name(raw: &str) -> Result<String, Error> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(Error::validation(
            "package_name_invalid",
            "Package name cannot be empty.",
        ));
    }
    let (org, name) = match trimmed.split_once('/') {
        Some((org, name)) => (org, name),
        None => (ROOT, trimmed),
    };
    if !is_valid_segment(org, true) || !is_valid_segment(name, false) {
        return Err(Error::validation(
            "package_name_invalid",
            format!(
                "Invalid package name {raw:?}: expected org/name using letters, digits, '.', '_' or '-'."
            ),
        ));
    }
    Ok(format!(
        "{}/{}",
        org.to_ascii_lowercase(),
        name.to_ascii_lowercase()
    ))
}

fn is_valid_segment(segment: &str, allow_root: bool) -> bool {
    if segment.is_empty() || segment.len() > 128 {
        return false;
    }
    if allow_root && segment == ROOT {
        return true;
    }
    if segment == "." || segment == ".." || segment.starts_with('.') {
        return false;
    }
    segment
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn normalize_version(raw: &str) -> Result<String, Error> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok("0.1.0".to_owned());
    }
    if trimmed.len() > 64
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'+'))
    {
        return Err(Error::validation(
            "package_version_invalid",
            format!("Invalid package version {raw:?}."),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Verify `.wasm` bytes: non-empty, `<= 32 MiB`, `\0asm` magic header, and SHA-256 match.
pub(crate) fn validate_wasm_bytes(
    bytes: &[u8],
    expected_sha256: Option<&str>,
) -> Result<String, Error> {
    if bytes.is_empty() {
        return Err(Error::validation(
            "wasm_empty",
            "Wasm module is empty.",
        ));
    }
    if bytes.len() > MAX_WASM_BYTES {
        return Err(Error::validation(
            "wasm_too_large",
            format!(
                "Wasm module is {} bytes, exceeding the {} MiB maximum.",
                bytes.len(),
                MAX_WASM_BYTES / (1024 * 1024)
            ),
        ));
    }
    if bytes.len() < WASM_MAGIC.len() || &bytes[..4] != WASM_MAGIC {
        return Err(Error::validation(
            "wasm_invalid_magic",
            "File is not a valid WebAssembly binary (missing \\0asm magic header).",
        ));
    }
    let actual = compute_sha256(bytes);
    if let Some(expected) = expected_sha256.map(str::trim).filter(|s| !s.is_empty()) {
        if !is_valid_sha256(expected) {
            return Err(Error::validation(
                "wasm_sha256_invalid",
                format!(
                    "Expected SHA-256 {expected:?} is not a valid 64-character lowercase hex digest."
                ),
            ));
        }
        if actual != expected {
            return Err(Error::validation(
                "wasm_sha256_mismatch",
                format!("Wasm SHA-256 mismatch: expected {expected}, computed {actual}."),
            ));
        }
    }
    Ok(actual)
}

/// Whether this cozy is one that `package`'s `release` says it needs. An install of another isn't done; what's installed already runs, whatever it
/// says (Paul: "It should be a standing rule that we allow version skew").
pub(crate) fn fits_this_cozy(package: &str, release: &str, interface: &Value) -> Result<(), Error> {
    let Some(cozy) = api::interface::lacked_cozy(interface) else { return Ok(()) };
    let error = Error::conflict(crate::cozy::LACKING, format!("{}.", api::interface::uninstallable(package, release, &cozy)));
    let error = error.with_metadata(Some(serde_json::json!({ "cozy": api::interface::cozy_req(interface) })));
    Err(error.remedy("Update Cozy, then install it again.").next("cozy update"))
}

fn validate_interface(doc: &Value) -> Result<Interface, Error> {
    let invalid = |why: String| Error::validation("package_interface_invalid", format!("Invalid cozy.package/1 document: {why}"));
    let interface = Interface::parse(doc).map_err(|why| invalid(why.to_string()))?;
    match ::api::workflow::fault(&interface) {
        Some(fault) => Err(invalid(format!("workflows: {fault}"))),
        None => Ok(interface),
    }
}

fn compute_sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn ensure_private_store_root(root: &Path) -> Result<(), Error> {
    check_not_symlink(root)?;
    durable::private_dir(root)
        .map_err(|e| Error::unavailable("package_store_io", e.to_string()))?;
    check_not_symlink(root)?;
    Ok(())
}

fn is_symlink_or_non_regular(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::InvalidInput {
        return true;
    }
    #[cfg(unix)]
    if err.raw_os_error() == Some(rustix::io::Errno::LOOP.raw_os_error()) {
        return true;
    }
    false
}

fn check_not_symlink(path: &Path) -> Result<(), Error> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(Error::forbidden(
            "package_store_symlink",
            format!("Refusing symlink in package store: {}", path.display()),
        )),
        Ok(_) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(Error::unavailable(
            "package_store_io",
            format!("Could not inspect {}: {err}", path.display()),
        )),
    }
}

fn is_regular_nofollow(path: &Path) -> bool {
    let mut opts = OpenOptions::new();
    opts.read(true);
    durable::open_nofollow(path, &opts)
        .and_then(|file| Ok(file.metadata()?.is_file()))
        .unwrap_or(false)
}

fn read_bounded_nofollow(path: &Path, max_bytes: usize) -> io::Result<Vec<u8>> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    let file = durable::open_nofollow(path, &opts).map_err(io::Error::from)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
    if meta.len() > max_bytes as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file exceeds maximum allowed size",
        ));
    }
    let mut buf = Vec::with_capacity(meta.len().min(max_bytes as u64) as usize);
    let mut limited = file.take((max_bytes as u64).saturating_add(1));
    limited.read_to_end(&mut buf)?;
    if buf.len() > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file grew past maximum allowed size while reading",
        ));
    }
    Ok(buf)
}

fn write_atomic_file(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    check_not_symlink(path)?;
    durable::replace(path, bytes, 0o600)
        .map_err(|e| Error::unavailable("package_store_io", e.to_string()))
}

/// Write `bytes` to `dir/.<name>.part`, fsync, set mode 0600, and atomically rename to `dir/<name>`.
fn write_part_file(dir: &Path, name: &str, bytes: &[u8]) -> Result<(), Error> {
    let part = dir.join(format!(".{name}.part"));
    let dest = dir.join(name);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&part)
        .map_err(|e| Error::unavailable("package_store_io", e.to_string()))?;
    let written = file
        .write_all(bytes)
        .and_then(|()| {
            durable::set_file_mode(&file, 0o600)
                .map_err(|e| io::Error::other(e.to_string()))
        })
        .and_then(|()| file.sync_all());
    drop(file);
    if let Err(err) = written {
        let _ = fs::remove_file(&part);
        return Err(Error::unavailable("package_store_io", err.to_string()));
    }
    if let Err(err) = durable::rename_over(&part, &dest) {
        let _ = fs::remove_file(&part);
        return Err(Error::unavailable("package_store_io", err.to_string()));
    }
    Ok(())
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use api::error::Kind;
    use serde_json::json;

    fn sample_wasm() -> Vec<u8> {
        // Minimal valid Wasm module header (\0asm version 1).
        vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]
    }

    fn sample_interface() -> Value {
        json!({
            "format": "cozy.package/1",
            "package": "acme/demo-filter",
            "release": "0.2.0",
            "functions": [{
                "name": "apply",
                "tool": { "label": "Demo Filter", "named": "filter" },
                "description": "Apply a demo Wasm image filter",
                "module": "demo_filter",
                "export": "apply",
                "request": {
                    "fields": [
                        { "name": "prompt", "type": "str", "wire": "required" }
                    ]
                },
                "result": {
                    "fields": [
                        { "name": "image", "type": { "asset": "image" } }
                    ]
                }
            }]
        })
    }

    /// One that says it needs a newer cozy isn't installed. One that's here already stays, and its tool says so.
    #[test]
    fn a_package_for_a_newer_cozy_isnt_installed_and_an_installed_one_stays() {
        let dir = tempfile::tempdir().unwrap();
        let store = PackagesStore::new(dir.path().join("packages"));
        let needs = |cozy: &str| {
            let mut interface = sample_interface();
            interface["cozy"] = json!(cozy);
            InstallInput {
                package: "acme/lantern".into(), version: "1.0.0".into(), summary: "Lantern".into(), wasm_bytes: sample_wasm(), expected_sha256: None,
                interface_doc: interface, wit_version: None, signature: None, origin: Some("local".into()),
            }
        };
        let refused = store.install(needs(">=99.0.0")).unwrap_err();
        assert_eq!(refused.code, "cozy_version_incompatible");
        assert!(refused.message.starts_with("acme/lantern 1.0.0 needs Cozy 99.0.0 or newer, and this is Cozy ") && refused.next.contains(&"cozy update".to_owned()), "{refused:?}");
        assert!(store.tools().is_empty());

        store.install(needs(">=0.1.0")).unwrap();
        assert_eq!(store.tools()[0].lacks_cozy, None);
        let at = walkdir(store.root()).into_iter().find(|path| path.ends_with(RELEASE_FILE)).unwrap();
        let written = fs::read_to_string(&at).unwrap();
        let after = |text: String| {
            fs::write(&at, text).unwrap();
            PackagesStore::new(dir.path().join("packages"))
        };
        // Its manifest was changed, or it was installed before each package was checked: it's listed with why, and not used.
        for text in [written.replace(">=0.1.0", ">=0.2.0"), "{}".into()] {
            let store = after(text);
            assert!(store.tools().is_empty() && store.resolve_installed("acme/lantern").is_none() && store.interface_of("acme/lantern").is_none());
            assert_eq!(store.refused("acme/lantern").unwrap().code, "package_unchecked");
            assert!(store.list_installed().unwrap().iter().any(|held| held.package == "acme/lantern" && held.summary == UNCHECKED && held.tools.is_empty()));
        }
        // As after going back to an older cozy than the one it was installed with.
        let module = Module { sha256: compute_sha256(&sample_wasm()), length: sample_wasm().len() as u64 };
        let store = after(serde_json::to_string(&Release::own(&needs(">=99.0.0").interface_doc, Some(&module))).unwrap());
        assert!(store.refused("acme/lantern").is_none());
        assert_eq!(store.tools()[0].lacks_cozy.as_deref(), Some("Cozy 99.0.0 or newer"));
        assert!(store.resolve_installed("acme/lantern").is_some());
    }

    fn walkdir(root: &Path) -> Vec<PathBuf> {
        fs::read_dir(root).into_iter().flatten().flatten().flat_map(|entry| if entry.path().is_dir() { walkdir(&entry.path()) } else { vec![entry.path()] }).collect()
    }

    #[test]
    fn install_list_tools_and_uninstall_with_gc() {
        let dir = tempfile::tempdir().unwrap();
        let store = PackagesStore::new(dir.path().join("packages"));

        // Initially lists all built-ins and zero wasm tools.
        let initial = store.list_installed().unwrap();
        assert_eq!(initial.len(), builtins::all().len());
        assert!(initial.iter().all(|p| p.source == PackageSource::Builtin && !p.removable));
        assert!(store.tools().is_empty());

        let wasm = sample_wasm();
        let expected_sha = compute_sha256(&wasm);
        let installed = store
            .install(InstallInput {
                package: "acme/demo-filter".into(),
                version: "0.2.0".into(),
                summary: "Acme Demo Filter".into(),
                wasm_bytes: wasm.clone(),
                expected_sha256: Some(expected_sha.clone()),
                interface_doc: sample_interface(),
                wit_version: Some("cozy:package@0.3.0".into()),
                signature: Some(json!({ "alg": "ml-dsa-65", "sig": "deadbeef" })),
                origin: Some("local".into()),
            })
            .unwrap();

        assert_eq!(installed.package, "acme/demo-filter");
        assert_eq!(installed.source, PackageSource::Wasm);
        assert_eq!(installed.sha256.as_deref(), Some(expected_sha.as_str()));
        assert_eq!(installed.tools, vec!["acme/demo-filter/apply", "acme/demo-filter"]);
        assert!(installed.removable);

        let blob_dir = store.root().join(&expected_sha);
        let meta_dir = blob_dir.join(PACKAGES_SUBDIR).join("acme").join("demo-filter");
        assert!(blob_dir.join(MODULE_FILE).is_file());
        assert!(meta_dir.join(RELEASE_FILE).is_file());
        assert!(meta_dir.join(MANIFEST_FILE).is_file());
        assert!(meta_dir.join(SIGNATURE_FILE).is_file());

        let tools = store.tools();
        assert_eq!(tools.iter().map(|tool| tool.id.as_str()).collect::<Vec<_>>(), ["acme/demo-filter/apply", "acme/demo-filter"]);
        assert_eq!(tools[0].makes, "image");
        assert!(store.tool_of("acme/demo-filter/apply").is_some());

        // Uninstall removes entry and GCs unreferenced blob directory.
        let removed = store.uninstall("acme", "demo-filter").unwrap();
        assert_eq!(removed.package, "acme/demo-filter");
        assert_eq!(removed.sha256, expected_sha);
        assert!(removed.removed_blob);
        assert!(!blob_dir.exists());
        assert!(store.tools().is_empty());
    }

    fn named_interface(_app: &str, fn_name: &str, label: &str) -> Value {
        json!({
            "format": "cozy.package/1",
            "package": format!("acme/{fn_name}"),
            "release": "0.1.0",
            "functions": [{
                "name": fn_name,
                "tool": { "label": label, "named": fn_name },
                "description": format!("Tool {label}"),
                "module": fn_name,
                "export": fn_name,
                "request": {
                    "fields": [
                        { "name": "prompt", "type": "str", "wire": "required" }
                    ]
                },
                "result": {
                    "fields": [
                        { "name": "image", "type": { "asset": "image" } }
                    ]
                }
            }]
        })
    }

    #[test]
    fn shared_blob_isolates_per_package_interfaces_and_survives_until_last_uninstalled() {
        let dir = tempfile::tempdir().unwrap();
        let store = PackagesStore::new(dir.path().join("packages"));
        let wasm = sample_wasm();
        let sha = compute_sha256(&wasm);

        store
            .install(InstallInput {
                package: "acme/alpha".into(),
                version: "0.1.0".into(),
                summary: "Alpha Filter".into(),
                wasm_bytes: wasm.clone(),
                expected_sha256: None,
                interface_doc: named_interface("alpha:app", "alpha_fn", "Alpha"),
                wit_version: None,
                signature: Some(json!({ "pkg": "alpha" })),
                origin: None,
            })
            .unwrap();
        store
            .install(InstallInput {
                package: "acme/beta".into(),
                version: "0.2.0".into(),
                summary: "Beta Filter".into(),
                wasm_bytes: wasm.clone(),
                expected_sha256: None,
                interface_doc: named_interface("beta:app", "beta_fn", "Beta"),
                wit_version: None,
                signature: Some(json!({ "pkg": "beta" })),
                origin: None,
            })
            .unwrap();

        // Both packages retain their distinct interfaces and tools despite sharing module.wasm.
        let tool_ids: BTreeSet<String> = store.tools().into_iter().map(|t| t.id).collect();
        assert_eq!(
            tool_ids,
            BTreeSet::from(["acme/alpha", "acme/alpha/alpha_fn", "acme/beta", "acme/beta/beta_fn"].map(str::to_owned))
        );
        assert!(store.tool_of("acme/alpha/alpha_fn").is_some());
        assert!(store.tool_of("acme/beta/beta_fn").is_some());
        assert!(store.tool_of("acme/alpha/beta_fn").is_none());

        // Uninstalling alpha removes only alpha's metadata and leaves beta + shared module.wasm intact.
        let r1 = store.uninstall("acme", "alpha").unwrap();
        assert!(!r1.removed_blob);
        assert!(store.root().join(&sha).join(MODULE_FILE).is_file());
        assert!(!store.root().join(&sha).join(PACKAGES_SUBDIR).join("acme").join("alpha").exists());
        assert!(store.tool_of("acme/alpha/alpha_fn").is_none());
        assert!(store.tool_of("acme/beta/beta_fn").is_some());
        assert_eq!(store.tools().iter().map(|tool| tool.id.as_str()).collect::<Vec<_>>(), ["acme/beta/beta_fn", "acme/beta"]);

        let r2 = store.uninstall("acme", "beta").unwrap();
        assert!(r2.removed_blob);
        assert!(!store.root().join(&sha).exists());
    }

    #[test]
    fn one_from_a_hub_serves_only_as_the_release_it_is() {
        let dir = tempfile::tempdir().unwrap();
        let store = PackagesStore::new(dir.path().join("packages"));
        for (package, origin) in [("acme/from-a-hub", None), ("acme/my-own", Some("local".to_owned()))] {
            let mut interface_doc = sample_interface();
            interface_doc["package"] = package.into();
            store.install(InstallInput {
                package: package.into(), version: "0.2.0".into(), summary: String::new(), wasm_bytes: sample_wasm(), expected_sha256: None,
                interface_doc, wit_version: None, signature: None, origin,
            }).unwrap();
        }
        let serves = |package: &str, release: &str| store.installed_as(package, release).map(|installed| installed.version);
        assert_eq!((serves("acme/from-a-hub", "0.2.0").as_deref(), serves("acme/from-a-hub", "0.1.0")), (Some("0.2.0"), None));
        assert_eq!(serves("acme/my-own", "0.1.0").as_deref(), Some("0.2.0"));
    }

    #[test]
    fn refuses_builtin_uninstall_and_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let store = PackagesStore::new(dir.path().join("packages"));

        let err = store.uninstall("_", "flux.3-klein").unwrap_err();
        assert_eq!(err.kind, Kind::Conflict);
        assert_eq!(err.code, "builtin_package_cannot_uninstall");

        for (package, code) in [("_/flux.3-klein", "builtin_package_cannot_overwrite"), ("sdxl", "package_name_taken")] {
            let err = store
                .install(InstallInput {
                    package: package.into(),
                    version: "1.0.0".into(),
                    summary: "Spoof".into(),
                    wasm_bytes: sample_wasm(),
                    expected_sha256: None,
                    interface_doc: sample_interface(),
                    wit_version: None,
                    signature: None,
                    origin: None,
                })
                .unwrap_err();
            assert_eq!((err.kind, err.code.as_str()), (Kind::Conflict, code));
        }
    }

    #[test]
    fn validates_magic_size_cap_and_sha256() {
        let err = validate_wasm_bytes(b"not wasm bytes", None).unwrap_err();
        assert_eq!(err.code, "wasm_invalid_magic");

        let err = validate_wasm_bytes(&[], None).unwrap_err();
        assert_eq!(err.code, "wasm_empty");

        let mut oversized = vec![0u8; MAX_WASM_BYTES + 1];
        oversized[..4].copy_from_slice(WASM_MAGIC);
        let err = validate_wasm_bytes(&oversized, None).unwrap_err();
        assert_eq!(err.code, "wasm_too_large");

        let wasm = sample_wasm();
        let err = validate_wasm_bytes(&wasm, Some("not-hex")).unwrap_err();
        assert_eq!(err.code, "wasm_sha256_invalid");

        let wrong = "0".repeat(64);
        let err = validate_wasm_bytes(&wasm, Some(&wrong)).unwrap_err();
        assert_eq!(err.code, "wasm_sha256_mismatch");
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlinks_in_store_and_local_wasm_read() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real.wasm");
        fs::write(&real, sample_wasm()).unwrap();
        let link = dir.path().join("link.wasm");
        std::os::unix::fs::symlink(&real, &link).unwrap();

        let err = PackagesStore::read_local_wasm(&link).unwrap_err();
        assert_eq!(err.code, "package_store_symlink");

        // Symlinked packages root is also refused.
        let real_root = dir.path().join("real-root");
        fs::create_dir_all(&real_root).unwrap();
        let link_root = dir.path().join("packages-link");
        std::os::unix::fs::symlink(&real_root, &link_root).unwrap();
        let store = PackagesStore::new(link_root);
        let err = store
            .install(InstallInput {
                package: "acme/sym".into(),
                version: "0.1.0".into(),
                summary: "Sym".into(),
                wasm_bytes: sample_wasm(),
                expected_sha256: None,
                interface_doc: sample_interface(),
                wit_version: None,
                signature: None,
                origin: None,
            })
            .unwrap_err();
        assert_eq!(err.code, "package_store_symlink");

        // Dangling symlink at installed.json must also fail loudly with package_store_symlink.
        let dangling_root = dir.path().join("dangling-root");
        fs::create_dir_all(&dangling_root).unwrap();
        std::os::unix::fs::symlink(
            dir.path().join("does-not-exist.json"),
            dangling_root.join(INDEX_FILE),
        )
        .unwrap();
        let dangling_store = PackagesStore::new(dangling_root);
        let err = dangling_store.list_installed().unwrap_err();
        assert_eq!(err.code, "package_store_symlink");

        // Oversized interface.json fails cleanly with package_interface_too_large.
        let big_iface = dir.path().join("huge-interface.json");
        fs::write(&big_iface, vec![b' '; MAX_META_BYTES + 1]).unwrap();
        let err = PackagesStore::read_local_interface(&big_iface).unwrap_err();
        assert_eq!(err.code, "package_interface_too_large");
    }

    /// A package had its name before a built-in did: the name is the built-in's now wherever it's looked up, and the package is still
    /// listed and uninstalled as any other.
    #[test]
    fn a_name_that_became_a_built_ins_is_only_that() {
        let dir = tempfile::tempdir().unwrap();
        let store = PackagesStore::new(dir.path().join("packages"));
        let install = |package: &str| {
            store.install(InstallInput {
                package: package.into(), version: "0.2.0".into(), summary: "Mine".into(), wasm_bytes: sample_wasm(), expected_sha256: None,
                interface_doc: sample_interface(), wit_version: None, signature: None, origin: None,
            }).unwrap()
        };
        let module = store.root().join(install("klein").sha256.unwrap()).join(MODULE_FILE);
        assert!(store.resolve_installed("klein").is_some());
        // As an earlier Cozy left it.
        let index = store.root().join(INDEX_FILE);
        fs::write(&index, fs::read_to_string(&index).unwrap().replace("_/klein", "_/flux.3-klein")).unwrap();
        let kept = module.with_file_name(PACKAGES_SUBDIR);
        fs::rename(kept.join("_/klein"), kept.join("_/flux.3-klein")).unwrap();
        let looked_up = || (store.resolve_installed("flux.3-klein").is_some(), store.interface_of("flux.3-klein").is_some(), store.installed_title("flux.3-klein"), store.tools().len());
        assert_eq!(looked_up(), (false, false, None, 0));

        // The same module under another name, and that one gone again.
        install("acme/other");
        store.uninstall("acme", "other").unwrap();
        let listed: Vec<_> = store.list_installed().unwrap().into_iter().filter(|held| held.source == PackageSource::Wasm).collect();
        let [held] = &listed[..] else { panic!("{listed:?}") };
        assert!(held.removable && held.tools.is_empty() && held.summary.contains("its name belongs to a package of Cozy's own"), "{held:?}");
        assert!(module.is_file());
        assert!(store.uninstall("_", "flux.3-klein").unwrap().removed_blob && !module.exists());
        assert_eq!(store.uninstall("_", "flux.3-klein").unwrap_err().code, "builtin_package_cannot_uninstall");
    }

    #[test]
    fn resolve_installed_and_local_wasm_file_stage_engine_card() {
        let dir = tempfile::tempdir().unwrap();
        let store = PackagesStore::new(dir.path().join("packages"));
        let installed = store
            .install(InstallInput {
                package: "acme/filter".into(),
                version: "0.2.0".into(),
                summary: "Filter plugin".into(),
                wasm_bytes: sample_wasm(),
                expected_sha256: None,
                interface_doc: sample_interface(),
                wit_version: Some("cozy:package@0.3.0".into()),
                signature: None,
                origin: Some("local".into()),
            })
            .unwrap();

        let resolved = store
            .resolve_installed("acme/filter")
            .expect("installed wasm package resolves");
        assert_eq!(resolved.package, "acme/filter");
        assert_eq!(resolved.version, "0.2.0");
        assert_eq!(Some(resolved.sha256.as_str()), installed.sha256.as_deref());
        assert!(resolved.wasm_path.is_file());
        let card = resolved.card();
        assert!(card.has_wasm_artifact());
        assert_eq!(card.release, "0.2.0");

        // Direct local .wasm file resolution works both without and with sibling interface.json.
        let local_wasm = dir.path().join("my-pkg.wasm");
        fs::write(&local_wasm, sample_wasm()).unwrap();
        let bare = InstalledWasm::from_local_wasm_file(&local_wasm, None, Some("invert")).unwrap();
        assert_eq!(bare.package, "local/my-pkg");
        assert_eq!(bare.interface.public(), vec!["invert"]);
        assert_eq!(api::code::split(&local_wasm), Some((local_wasm.clone(), None)));
        assert_eq!(
            api::code::split(&local_wasm.join("invert")),
            Some((local_wasm.clone(), Some("invert".into())))
        );
        let plan = api::code::plan(&local_wasm).unwrap();
        assert_eq!(plan.files().count(), 1);

        let sibling_iface = dir.path().join("my-pkg.interface.json");
        fs::write(
            &sibling_iface,
            serde_json::to_vec(&sample_interface()).unwrap(),
        )
        .unwrap();
        let plan_with_iface = api::code::plan(&local_wasm).unwrap();
        assert_eq!(plan_with_iface.files().count(), 2);
        let with_iface =
            InstalledWasm::from_local_wasm_file(&local_wasm, Some(&sibling_iface), None).unwrap();
        assert_eq!(with_iface.interface.public(), vec!["apply"]);
    }

    #[cfg(feature = "wasm")]
    #[tokio::test]
    async fn bare_local_wasm_uses_describe_export_or_allows_open_json_inputs() {
        let dir = tempfile::tempdir().unwrap();

        // 1. Bare `.wasm` component WITH `describe()` export exposing custom fields.
        let describe_json = serde_json::json!({
            "format": "cozy.package/1",
            "package": "acme/hero-shot",
            "release": "0.1.0",
            "functions": [{
                "name": "hero_shot",
                "accelerator": false,
                "request": {
                    "fields": [
                        { "name": "concept", "type": "str", "wire": "required" },
                        { "name": "candidates", "type": "int", "wire": "optional", "default": 3 }
                    ]
                },
                "result": { "fields": [{ "name": "text", "type": "str" }] },
                "models": []
            }]
        })
        .to_string();
        let desc_len = describe_json.len();
        let desc_escaped = describe_json.replace('\\', "\\\\").replace('"', "\\\"");
        let described_wasm = wat::parse_str(&format!(
            r#"
(component
  (import "cozy:package/host@0.3.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
  ))
  (alias export $host "error" (type $herr))
  (core module $m
    (memory (export "memory") 2)
    (data (i32.const 1024) "{desc_escaped}")
    (data (i32.const 8192) "{{}}")
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 16384))
    (func (export "describe") (result i32)
      (i32.store (i32.const 64) (i32.const 1024))
      (i32.store (i32.const 68) (i32.const {desc_len}))
      (i32.const 64)
    )
    (func (export "invoke") (param i32 i32 i32 i32) (result i32)
      (i32.store8 (i32.const 128) (i32.const 0))
      (i32.store (i32.const 132) (i32.const 8192))
      (i32.store (i32.const 136) (i32.const 2))
      (i32.const 128)
    )
  )
  (core instance $mi (instantiate $m))
  (alias core export $mi "memory" (core memory $mem))
  (alias core export $mi "cabi_realloc" (core func $realloc))
  (alias core export $mi "describe" (core func $c_desc))
  (alias core export $mi "invoke" (core func $c_inv))
  (func (export "describe") (result string)
    (canon lift (core func $c_desc) (memory $mem) (realloc $realloc))
  )
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $herr)))
    (canon lift (core func $c_inv) (memory $mem) (realloc $realloc))
  )
)
"#
        ))
        .expect("valid described component");
        let described_path = dir.path().join("hero-described.wasm");
        fs::write(&described_path, &described_wasm).unwrap();
        let described =
            InstalledWasm::from_local_wasm_file(&described_path, None, None).unwrap();
        assert_eq!(described.interface.public(), vec!["hero_shot"]);
        let callable_desc = described
            .interface
            .callables
            .iter()
            .find(|c| c.name == "hero_shot")
            .unwrap();
        assert!(!callable_desc.request.open);

        let terms_desc = crate::runs::bind::Terms {
            input: Some(
                serde_json::json!({ "concept": "studio watch", "candidates": 4 })
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
            inputs: vec![],
            input_text: None,
            assets: vec![],
            fidelities: vec![],
            loras: vec![],
            key: "k-desc".into(),
            paths: Default::default(),
            digests: None,
            clips: crate::runs::clip::Clips {
                dir: dir.path().join("clips"),
                home: platform::paths::Home::under(dir.path()),
            },
            project: None,
            artifacts: Default::default(),
        };
        let bound_desc = crate::runs::bind::bind(
            "local/hero-described/hero_shot",
            None,
            "",
            &described.interface,
            callable_desc,
            &terms_desc,
        )
        .await
        .expect("described bare .wasm must bind its declared custom inputs");
        assert_eq!(bound_desc.payload["concept"], "studio watch");
        assert_eq!(bound_desc.payload["candidates"], 4);

        // Undeclared fields on a self-describing `.wasm` still fail closed.
        let mut bad_terms = terms_desc;
        bad_terms.input = Some(
            serde_json::json!({ "concept": "studio watch", "bogus": true })
                .as_object()
                .unwrap()
                .clone(),
        );
        let err = crate::runs::bind::bind(
            "local/hero-described/hero_shot",
            None,
            "",
            &described.interface,
            callable_desc,
            &bad_terms,
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, "request_payload_invalid");

        // 2. Bare `.wasm` component WITHOUT `describe()` export allows open custom JSON params.
        let open_wasm = wat::parse_str(
            r#"
(component
  (import "cozy:package/host@0.3.0" (instance $host
    (type $err_t (record (field "code" string) (field "message" string) (field "retryable" bool)))
    (export "error" (type $err (eq $err_t)))
  ))
  (alias export $host "error" (type $herr))
  (core module $m
    (memory (export "memory") 1)
    (data (i32.const 1024) "{}")
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 2048))
    (func (export "invoke") (param i32 i32 i32 i32) (result i32)
      (i32.store8 (i32.const 64) (i32.const 0))
      (i32.store (i32.const 68) (i32.const 1024))
      (i32.store (i32.const 72) (i32.const 2))
      (i32.const 64)
    )
  )
  (core instance $mi (instantiate $m))
  (alias core export $mi "memory" (core memory $mem))
  (alias core export $mi "cabi_realloc" (core func $realloc))
  (alias core export $mi "invoke" (core func $c_inv))
  (func (export "invoke") (param "entrypoint" string) (param "request-json" string) (result (result string (error $herr)))
    (canon lift (core func $c_inv) (memory $mem) (realloc $realloc))
  )
)
"#,
        )
        .expect("valid bare component without describe");
        let open_path = dir.path().join("bare-open.wasm");
        fs::write(&open_path, &open_wasm).unwrap();
        let open_pkg = InstalledWasm::from_local_wasm_file(&open_path, None, None).unwrap();
        assert_eq!(open_pkg.interface.public(), vec!["run"]);
        let callable_open = open_pkg
            .interface
            .callables
            .iter()
            .find(|c| c.name == "run")
            .unwrap();
        assert!(callable_open.request.open);

        let terms_open = crate::runs::bind::Terms {
            input: Some(
                serde_json::json!({ "concept": "ceramic mug", "candidates": 3, "nested": { "seed": 7 } })
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
            inputs: vec!["style=editorial".into()],
            input_text: None,
            assets: vec![],
            fidelities: vec![],
            loras: vec![],
            key: "k-open".into(),
            paths: Default::default(),
            digests: None,
            clips: crate::runs::clip::Clips {
                dir: dir.path().join("clips2"),
                home: platform::paths::Home::under(dir.path()),
            },
            project: None,
            artifacts: Default::default(),
        };
        let bound_open = crate::runs::bind::bind(
            "local/bare-open/run",
            None,
            "",
            &open_pkg.interface,
            callable_open,
            &terms_open,
        )
        .await
        .expect("bare .wasm without describe() must accept arbitrary custom inputs");
        assert_eq!(bound_open.payload["concept"], "ceramic mug");
        assert_eq!(bound_open.payload["candidates"], 3);
        assert_eq!(bound_open.payload["style"], "editorial");
        assert_eq!(bound_open.payload["nested"]["seed"], 7);
    }
}
