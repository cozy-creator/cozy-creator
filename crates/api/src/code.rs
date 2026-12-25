//! Local code as it travels (cl-819): a `cozy.package/1` package folder (`manifest.json` /
//! `cozy.toml`) or a compiled `.wasm` component module, packed as one tree (`api::tree`). Whoever
//! holds the folder reads it here, and Calcifer works from its copy of the tree by digest: it
//! reads no client's disk.
use std::{
    collections::BTreeMap,
    fs,
    io::Read as _,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{
    calcifer::StagedInput,
    error::{Error, Kind},
    ids::Digest,
    tree::{self, Member},
};

/// Maximum prefix read per text source file during credential content scanning (4 MiB).
const CREDENTIAL_SCAN_LIMIT: u64 = 4 * 1024 * 1024;

/// Local code by content: its tree document's digest, each file and then the document sent first (`PUT /v1/files`), and
/// where the package is in the tree.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct LocalCode {
    pub tree: Digest,
    /// The package's folder or `.wasm` module in the tree, `/`-separated; empty: the tree itself.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub at: String,
}

/// Local code read from its folder: its tree's document and files, the package's place in it, and what never goes.
pub struct Staged {
    pub document: Vec<u8>,
    pub files: Vec<StagedInput>,
    pub at: String,
}

/// Source ownership can be checked before hashing, a digest memo, or any upload.
pub struct SourcePlan {
    roots: Vec<PathBuf>,
    files: Vec<PathBuf>,
    root: PathBuf,
    package: PathBuf,
    left: Vec<String>,
}

impl SourcePlan {
    /// The canonical package root.
    pub fn roots(&self) -> impl Iterator<Item = &Path> {
        self.roots.iter().map(PathBuf::as_path)
    }

    /// What never goes, as people read it (`source_files`).
    pub fn left(&self) -> &[String] {
        &self.left
    }

    /// Every file that would be sent, without reading or hashing its content.
    pub fn files(&self) -> impl Iterator<Item = &Path> {
        self.files.iter().map(PathBuf::as_path)
    }

    /// Materialize a reviewed plan. `memo` must belong to the admitted source owner.
    pub fn stage(self, memo: Option<&Path>) -> Result<Staged, Error> {
        let named = |path: &Path| -> Result<String, Error> {
            let parts: Option<Vec<&str>> = path
                .strip_prefix(&self.root)
                .unwrap_or(path)
                .iter()
                .map(|p| p.to_str())
                .collect();
            parts.map(|parts| parts.join("/")).ok_or_else(|| {
                refuse(
                    "project_unreadable",
                    format!("{} is not a name every OS can hold", path.display()),
                )
            })
        };
        let (mut files, mut members) = (vec![], BTreeMap::new());
        for file in &self.files {
            let rel = named(file)?;
            if is_sensitive_path(&rel) {
                return Err(refuse(
                    "source_credentials_detected",
                    format!("Refusing possible credential file {rel}."),
                ));
            }
            let length = fs::metadata(file)
                .map_err(|e| refuse("project_unreadable", format!("{}: {e}", file.display())))?
                .len();
            let is_binary_artifact = file
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| {
                    matches!(
                        ext.to_ascii_lowercase().as_str(),
                        "wasm" | "cubin" | "fatbin" | "metallib"
                    )
                });
            if !is_binary_artifact && length > 0 {
                let mut sample = Vec::new();
                fs::File::open(file)
                    .map_err(|e| refuse("project_unreadable", format!("{}: {e}", file.display())))?
                    .take(CREDENTIAL_SCAN_LIMIT)
                    .read_to_end(&mut sample)
                    .map_err(|e| refuse("project_unreadable", format!("{}: {e}", file.display())))?;
                if contains_key(&sample) {
                    return Err(refuse(
                        "source_credentials_detected",
                        format!("Refusing possible credentials in {rel}."),
                    ));
                }
            }
            let digest = crate::digests::of(memo, file)?;
            members.insert(
                rel,
                Member {
                    length,
                    sha256: hex::encode(digest.bytes()),
                    executable: executable(file),
                },
            );
            files.push(StagedInput {
                path: file.clone(),
                digest,
                length,
            });
        }
        let at = if self.package == self.root {
            String::new()
        } else {
            named(&self.package)?
        };
        let document = tree::document(&members);
        tree::parse(&document).map_err(|e| refuse("project_unreadable", e))?;
        Ok(Staged {
            document,
            files,
            at,
        })
    }
}

impl Staged {
    pub fn code(&self) -> LocalCode {
        LocalCode {
            tree: Digest::of(&self.document),
            at: self.at.clone(),
        }
    }
}

fn refuse(code: &str, detail: impl std::fmt::Display) -> Error {
    Error::new(Kind::Validation, code, detail.to_string())
}

/// Whether `path` names a credential/key file or directory that must never leave a package or
/// source checkout (CL-5: single shared filter used by both local-code staging and `--source`).
pub fn is_sensitive_path(path: &str) -> bool {
    let mut parts = path.split(['/', '\\']).peekable();
    while let Some(part) = parts.next() {
        let is_last = parts.peek().is_none();
        let lower = part.to_ascii_lowercase();
        let stem = lower
            .trim_start_matches('.')
            .split('.')
            .next()
            .unwrap_or_default();
        // Refuse bare leaf `env` files and non-dot `env.*` config files (e.g. `env.local`,
        // `env.prod`, `env.json`, `env.yaml`, `env.toml`, `env.sh`, `env.ini`) while allowing
        // source/doc modules such as `crates/api/src/env.rs`, `env/mod.rs`, `env.ts`, `env.md`.
        let is_env_config = (is_last && lower == "env")
            || (lower.starts_with("env.")
                && !lower.rsplit_once('.').is_some_and(|(_, ext)| {
                    matches!(
                        ext,
                        "rs" | "ts"
                            | "tsx"
                            | "js"
                            | "jsx"
                            | "mjs"
                            | "cjs"
                            | "py"
                            | "go"
                            | "c"
                            | "h"
                            | "cc"
                            | "cpp"
                            | "hpp"
                            | "cu"
                            | "cuh"
                            | "md"
                    )
                }));
        let blocked = is_env_config
            || matches!(
                stem,
                "envrc"
                    | "credentials"
                    | "credential"
                    | "secrets"
                    | "secret"
                    | "password"
                    | "passwd"
                    | "id_rsa"
                    | "id_dsa"
                    | "id_ed25519"
                    | "id_ecdsa"
                    | "netrc"
                    | "npmrc"
                    | "pypirc"
                    | "dockerconfigjson"
                    | "git-credentials"
                    | "kubeconfig"
                    | "service-account"
                    | "service_account"
            )
            || matches!(
                lower.as_str(),
                ".ssh" | ".aws" | ".direnv" | ".docker" | ".kube" | ".env"
            )
            || lower.starts_with(".env.")
            || lower.ends_with(".env")
            || lower.starts_with("id_rsa")
            || lower.starts_with("id_dsa")
            || lower.starts_with("id_ed25519")
            || lower.starts_with("id_ecdsa")
            || lower.rsplit_once('.').is_some_and(|(_, ext)| {
                matches!(ext, "pem" | "key" | "p12" | "pfx" | "jks" | "kdbx")
            });
        if blocked {
            return true;
        }
    }
    false
}

/// Catch embedded private keys and provider tokens without including their value in refusals.
/// Token prefixes are matched only at full identifier/token boundaries (Rule #6).
pub fn contains_key(bytes: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    if text.contains(concat!("PRIVATE ", "KEY-----")) && text.contains("-----BEGIN ") {
        return true;
    }
    if text.lines().any(|line| {
        let Some((key, value)) = line.split_once(['=', ':']) else {
            return false;
        };
        let key = key
            .trim()
            .trim_start_matches("export ")
            .trim_matches(['\'', '"']);
        let value = value.trim().trim_start_matches(['\'', '"']);
        if !matches!(
            key,
            "API_KEY"
                | "AWS_SECRET_ACCESS_KEY"
                | "GITHUB_TOKEN"
                | "HF_TOKEN"
                | "PASSWORD"
                | "PRIVATE_KEY"
                | "api_key"
                | "password"
                | "secret_key"
                | "client_secret"
        ) {
            return false;
        }
        value
            .bytes()
            .take_while(|v| v.is_ascii_alphanumeric() || b"_+=-/".contains(v))
            .count()
            >= 12
    }) {
        return true;
    }
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
        .any(|s| {
            s.len() >= 20
                && (s.starts_with("ghp_")
                    || s.starts_with("github_pat_")
                    || s.starts_with("sk-")
                    || s.starts_with("xoxb-")
                    || (s.starts_with("AKIA")
                        && s.len() == 20
                        && s[4..]
                            .bytes()
                            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit()))
                    || s.strip_prefix("hf_")
                        .is_some_and(|token| token.bytes().all(|b| b.is_ascii_alphanumeric())))
        })
}

/// Whether `path` or `bytes` looks like credentials/private keys (CL-5 unified entry point).
pub fn sensitive(path: &str, bytes: &[u8]) -> bool {
    is_sensitive_path(path) || contains_key(bytes)
}

/// The package (a folder or a `.wasm` module) and the function `path` names:
/// `./dir`, `./dir/fn`, `./pkg.wasm`, `./pkg.wasm/fn`.
/// None: it names none of these here.
pub fn split(path: &Path) -> Option<(PathBuf, Option<String>)> {
    let package = |path: &Path| {
        path.is_dir()
            || (path.is_file() && path.extension().is_some_and(|e| e == "wasm"))
    };
    if package(path) {
        return Some((path.to_owned(), None));
    }
    let function = path.file_name()?.to_string_lossy().into_owned();
    path.parent()
        .filter(|parent| package(parent))
        .map(|parent| (parent.to_owned(), Some(function)))
}

/// The package at `path` (a `cozy.package/1` folder or `.wasm` module) as one tree, each file's
/// digest remembered in `memo` as an input file's is.
pub fn stage(path: &Path, memo: Option<&Path>) -> Result<Staged, Error> {
    plan(path)?.stage(memo)
}

/// Enumerate source paths without hashing or writing a digest memo.
/// Accepts only a `cozy.package/1` folder (`manifest.json` / `cozy.toml`) or a `.wasm` file.
pub fn plan(path: &Path) -> Result<SourcePlan, Error> {
    let unreadable =
        |e: std::io::Error| refuse("project_unreadable", format!("{}: {e}", path.display()));
    if !path.exists() {
        return Err(Error::new(
            Kind::NotFound,
            "target_not_found",
            format!("{} does not exist", path.display()),
        ));
    }
    let package = fs::canonicalize(path).map_err(unreadable)?;
    let is_wasm = package.is_file() && package.extension().is_some_and(|e| e == "wasm");
    if is_wasm {
        let beside = package.parent().unwrap_or(&package).to_owned();
        let mut names = vec![package.clone()];
        if let Some(stem) = package.file_stem().and_then(|s| s.to_str()) {
            let sibling_named = beside.join(format!("{stem}.interface.json"));
            if sibling_named.is_file() {
                names.push(sibling_named);
            }
        }
        for candidate in ["manifest.json", "interface.json"] {
            let sibling_default = beside.join(candidate);
            if sibling_default.is_file() {
                names.push(sibling_default);
            }
        }
        names.sort();
        names.dedup();
        return Ok(SourcePlan {
            roots: vec![package.clone()],
            files: names,
            root: beside,
            package,
            left: vec![],
        });
    }
    if package.is_file() {
        return Err(Error::new(
            Kind::Validation,
            "legacy_python_local_code_retired",
            format!(
                "{} is not a `.wasm` module or `cozy.package/1` directory",
                path.display()
            ),
        )
        .remedy("Run `cozy package build` to build a `cozy.package/1` package directory."));
    }
    let is_cozy_pkg_dir =
        package.join("manifest.json").is_file() || package.join("cozy.toml").is_file();
    if !is_cozy_pkg_dir {
        if package.join("pyproject.toml").is_file() {
            return Err(Error::new(
                Kind::Validation,
                "legacy_python_local_code_retired",
                format!(
                    "{}: legacy Python packages (`pyproject.toml`) are retired",
                    path.display()
                ),
            )
            .remedy("Run `cozy package build` to build a `cozy.package/1` package directory."));
        }
        return Err(Error::new(
            Kind::NotFound,
            "package_manifest_missing",
            format!("{}: missing `manifest.json` or `cozy.toml`", path.display()),
        )
        .remedy("Run `cozy package build` in a `cozy.package/1` package directory."));
    }
    let mut left = vec![];
    let mut names: Vec<PathBuf> = source_files(&package, &mut left)?
        .into_iter()
        .map(|f| package.join(f))
        .collect();
    names.sort();
    names.dedup();
    Ok(SourcePlan {
        roots: vec![package.clone()],
        files: names,
        root: package.clone(),
        package,
        left,
    })
}

/// The files a package's source is, relative to `root`, sorted: what publication and local code send.
/// Projects, Cozy-owned project storage, credentials, keys, weights, bytecode and symlinks stay out and are said in `left`.
pub fn source_files(root: &Path, left: &mut Vec<String>) -> Result<Vec<PathBuf>, Error> {
    let mut files = vec![];
    walk(root, Path::new(""), &mut files, left)?;
    files.sort();
    Ok(files)
}

fn walk(
    root: &Path,
    rel: &Path,
    files: &mut Vec<PathBuf>,
    left: &mut Vec<String>,
) -> Result<(), Error> {
    const SKIP: &str = ".git .hg .svn .jj __pycache__ .mypy_cache .ruff_cache .pytest_cache .tox";
    const SKIP_AT_ROOT: &str = ".venv venv node_modules .idea .vscode build dist";
    const PROJECT_DIRS: &str = ".cozy .vault-machine .vault-calcifer .vault-inputs .vault-journal .vault-runtime project.vault.data";
    const PROJECT_FILES: &str = ".vault-local-execution.json .cozy-apfs-v1 project.vault.keys.json project.vault.journal-pending .vault-transition.json .vault-transition.verify.json .vault-kept.json";
    const REFUSED_SUFFIXES: &str = ".pyc .pyo .pickle .pkl .pt .ckpt .safetensors .onnx .gguf";
    let listed = |list: &str, name: &str| list.split(' ').any(|item| item == name);
    let unreadable = |e: std::io::Error| refuse("project_unreadable", e);
    let directory = root.join(rel);
    let native = ["project.db", "project.vault.keys.json", ".vault-transition.json", crate::machine::LOCAL_PRIVATE_MARKER]
        .iter().any(|name| directory.join(name).is_file());
    // A project in the package's folder, or a copy of one, is no part of its source. A package that is itself a project's folder is.
    if native && !rel.as_os_str().is_empty() {
        left.push(format!("{} (a Cozy project)", rel.display()));
        return Ok(());
    }
    let project = native || (directory.join("project.yaml").is_file() && directory.join("project.lock").is_file());
    for entry in fs::read_dir(&directory).map_err(unreadable)? {
        let entry = entry.map_err(unreadable)?;
        let name = entry.file_name().to_string_lossy().to_lowercase();
        let path = rel.join(entry.file_name());
        let kind = entry.file_type().map_err(unreadable)?;
        if kind.is_symlink() {
            left.push(format!("{} (a symlink)", path.display()));
            continue;
        }
        let project_storage = if kind.is_dir() {
            listed(PROJECT_DIRS, &name)
                || name.starts_with(".cozy-vault-stage-")
                || name.starts_with(".cozy-project-source-")
        } else {
            listed(PROJECT_FILES, &name)
                || name == "project.db"
                || name.starts_with("project.db-")
                || name.starts_with("project.db.")
                || (name.starts_with(".cozy-vault-") && name.ends_with(".transaction.json"))
                || (project
                    && (name == "project.yaml"
                        || name == "project.lock"
                        || name.starts_with("project.yaml.v")
                        || name.starts_with("project.lock.v")))
        };
        if project_storage {
            left.push(format!("{} (project storage)", path.display()));
            continue;
        }
        if kind.is_dir() {
            // Pass trailing `/` so directory names like `src/env/` are treated as directories
            // rather than bare leaf `env` files, while `.ssh/`, `.aws/`, `secrets/` stay blocked.
            if is_sensitive_path(&format!("{name}/")) {
                left.push(format!("{} (holds credentials)", path.display()));
                continue;
            }
            let at_root = rel.as_os_str().is_empty() && listed(SKIP_AT_ROOT, &name);
            if !listed(SKIP, &name) && !name.ends_with(".egg-info") && !at_root {
                walk(root, &path, files, left)?;
            }
            continue;
        }
        if is_sensitive_path(&name)
            || REFUSED_SUFFIXES
                .split(' ')
                .any(|suffix| name.ends_with(suffix))
        {
            // Bytecode is a build's litter, not worth a word.
            if !(name.ends_with(".pyc") || name.ends_with(".pyo")) {
                left.push(path.display().to_string());
            }
            continue;
        }
        let scratch = name.ends_with(".swp")
            || name.ends_with('~')
            || name.starts_with(".#")
            || name == ".ds_store";
        if !scratch && name != "package-interface.json" {
            files.push(path);
        }
    }
    Ok(())
}

/// Whether `path` exists with any execute bit set.
#[cfg(unix)]
fn executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt as _;
    fs::metadata(path).is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn executable(_path: &Path) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensitive_path_allows_rust_env_source_and_refuses_dotenv_and_keys() {
        // cl-1472: source/doc modules named `env.<code_ext>` or under `env/` are code, not secrets.
        for allowed in [
            "crates/api/src/env.rs",
            "crates/api/src/env/mod.rs",
            "src/env.rs",
            "web/app/src/env.ts",
            "web/app/src/env.d.ts",
            "scripts/env.js",
            "tools/env.py",
            "pkg/env.go",
            "docs/env.md",
            "env/",
        ] {
            assert!(!is_sensitive_path(allowed), "expected {allowed} to be allowed");
        }

        // Actual dotenv, non-dot env config files, keys, and credential files stay refused.
        for blocked in [
            ".env",
            "crates/.env",
            ".env.local",
            "deploy/.env.production",
            "local.env",
            ".envrc",
            "env",
            "deploy/env",
            "env.local",
            "deploy/env.prod",
            "config/env.json",
            "config/env.yaml",
            "config/env.yml",
            "config/env.toml",
            "scripts/env.sh",
            "config/env.ini",
            "crates/credentials.rs",
            ".ssh/id_rsa",
            "certs/server.pem",
            "certs/private.key",
            ".aws/credentials",
            "service_account.json",
        ] {
            assert!(is_sensitive_path(blocked), "expected {blocked} to be refused");
        }
    }
}
