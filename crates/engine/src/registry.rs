//! Single Engine package registry and `--describe` runner/cache (`cr-426`).
//!
//! Queries `<runtime> [__cozy_runtime] --describe` once per binary, parses the output through the single
//! [`api::registry::Registry::from_describe`] parser, and refreshes whenever the binary on disk changes (including hot-swap):
//! its file's [`Stamp`] says so. Every job asks, so the binary (hundreds of MB) is hashed only when its stamp moved (cl-1481).

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    fs,
    io::Read as _,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, Mutex, OnceLock},
};

use api::registry::Registry;
use platform::durable::Stamp;

use crate::native_executor::{
    NativeDiscovery, NativeExecutor, RUNTIME_SUBCOMMAND, ResolvedRuntime, is_executable_file,
};

#[derive(Clone)]
struct CachedDescribe {
    stamp: Stamp,
    registry: Arc<Registry>,
}

struct BuiltinsState {
    override_target: Option<ResolvedRuntime>,
    by_target: BTreeMap<(PathBuf, bool), CachedDescribe>,
}

/// Engine's built-in package discovery cache, each binary's while its file is the one described.
#[derive(Clone)]
pub(crate) struct Builtins {
    state: Arc<Mutex<BuiltinsState>>,
    publish_hashes: bool,
}

impl Default for Builtins {
    fn default() -> Self {
        Self::new()
    }
}

impl Builtins {
    /// Construct an isolated registry cache (does not mutate process-global `api::builtins`).
    pub(crate) fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(BuiltinsState {
                override_target: None,
                by_target: BTreeMap::new(),
            })),
            publish_hashes: false,
        }
    }

    /// Construct an isolated registry pinned to a specific runtime executable (used by tests).
    #[cfg(test)]
    pub(crate) fn for_binary(binary: PathBuf, multi_call: bool) -> Self {
        Self {
            state: Arc::new(Mutex::new(BuiltinsState {
                override_target: Some(ResolvedRuntime { binary, multi_call }),
                by_target: BTreeMap::new(),
            })),
            publish_hashes: false,
        }
    }

    /// Process-wide Engine built-in registry shared across startup, `GET /v1/packages`, and
    /// `Engine::calls` (`invocables`).
    pub(crate) fn shared() -> &'static Self {
        static SHARED: OnceLock<Builtins> = OnceLock::new();
        SHARED.get_or_init(|| Self {
            state: Arc::new(Mutex::new(BuiltinsState {
                override_target: None,
                by_target: BTreeMap::new(),
            })),
            publish_hashes: true,
        })
    }

    /// Resolve and describe the configured runtime binary (or the discovered embedded `cozy`
    /// runtime when no explicit override is set).
    pub(crate) fn packages(&self) -> Result<Arc<Registry>, String> {
        let override_target = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .override_target
            .clone();
        match override_target {
            Some(target) => self.describe_runtime(&target, false),
            None => self.describe_default(),
        }
    }

    /// Describe the discovered embedded runtime (`NativeDiscovery::from_env()`).
    pub(crate) fn describe_default(&self) -> Result<Arc<Registry>, String> {
        let target = NativeDiscovery::from_env()
            .runtime_bin
            .map_err(|e| e.to_string())?
            .ok_or_else(|| {
                "native runtime binary is unavailable for package discovery".to_owned()
            })?;
        self.describe_runtime(&target, self.publish_hashes)
    }

    /// Describe the exact runtime binary bound to `native` (or the discovered runtime when
    /// `native` is `None`), guaranteeing describe and invoke share one resolved binary digest.
    pub(crate) fn for_executor(
        &self,
        native: Option<&NativeExecutor>,
    ) -> Result<Arc<Registry>, String> {
        let target = match native {
            Some(NativeExecutor::Strassen(path)) => ResolvedRuntime {
                binary: path.clone(),
                multi_call: false,
            },
            Some(NativeExecutor::StrassenMultiCall(path)) => ResolvedRuntime {
                binary: path.clone(),
                multi_call: true,
            },
            Some(NativeExecutor::StrassenWasm {
                binary,
                multi_call,
                ..
            }) => ResolvedRuntime {
                binary: binary.clone(),
                multi_call: *multi_call,
            },
            None => return self.describe_default(),
        };
        self.describe_runtime(&target, false)
    }

    /// Describe `runtime` with its on-disk SHA-256 content digest, hitting the cache while the
    /// file is unchanged and re-running `--describe` automatically when the binary changes on disk.
    pub(crate) fn describe_runtime(
        &self,
        runtime: &ResolvedRuntime,
        publish: bool,
    ) -> Result<Arc<Registry>, String> {
        self.describe_binary_inner(&runtime.binary, runtime.multi_call, publish)
    }

    /// Describe `binary` directly (`<binary> [__cozy_runtime] --describe`), cached while it's unchanged.
    #[cfg(test)]
    pub(crate) fn describe_binary(
        &self,
        binary: &Path,
        multi_call: bool,
    ) -> Result<Arc<Registry>, String> {
        self.describe_binary_inner(binary, multi_call, false)
    }

    fn describe_binary_inner(
        &self,
        binary: &Path,
        multi_call: bool,
        publish: bool,
    ) -> Result<Arc<Registry>, String> {
        if !is_executable_file(binary) {
            return Err(format!(
                "runtime binary {} does not exist or is not executable",
                binary.display()
            ));
        }
        let stamp = Stamp::at(binary).map_err(|e| format!("cannot read runtime binary {}: {e}", binary.display()))?;
        let key = (binary.to_path_buf(), multi_call);
        if let Some(cached) = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .by_target
            .get(&key)
            .filter(|entry| entry.stamp == stamp)
            .map(|entry| Arc::clone(&entry.registry))
        {
            return Ok(cached);
        }
        let digest = sha256_file(binary)?;

        let mut cmd = Command::new(binary);
        if multi_call {
            cmd.arg(RUNTIME_SUBCOMMAND);
        }
        cmd.arg("--describe")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let output = cmd.output().map_err(|e| {
            format!(
                "failed to execute {} --describe: {e}",
                binary.display()
            )
        })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let detail = stderr.trim();
            return Err(if detail.is_empty() {
                format!(
                    "{} --describe exited with {}",
                    binary.display(),
                    output.status
                )
            } else {
                format!(
                    "{} --describe exited with {}: {detail}",
                    binary.display(),
                    output.status
                )
            });
        }
        let stdout = String::from_utf8(output.stdout).map_err(|e| {
            format!(
                "{} --describe emitted non-UTF-8 output: {e}",
                binary.display()
            )
        })?;
        let registry = Arc::new(Registry::from_describe(&stdout, &digest)?);

        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .by_target
            .insert(
                key,
                CachedDescribe {
                    stamp,
                    registry: Arc::clone(&registry),
                },
            );
        if publish {
            let entries = registry.schema_hashes();
            if !entries.is_empty() {
                api::builtins::register_schema_hashes(entries);
            }
        }
        Ok(registry)
    }
}

/// Compute `sha256:<64 lowercase hex>` for a file on disk using hardware-accelerated SHA-256.
pub(crate) fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = fs::File::open(path)
        .map_err(|e| format!("cannot open runtime binary {}: {e}", path.display()))?;
    let mut ctx = aws_lc_rs::digest::Context::new(&aws_lc_rs::digest::SHA256);
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("cannot read runtime binary {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        ctx.update(&buf[..n]);
    }
    let digest = ctx.finish();
    let mut out = String::with_capacity(7 + 64);
    out.push_str("sha256:");
    for byte in digest.as_ref() {
        let _ = write!(&mut out, "{byte:02x}");
    }
    Ok(out)
}

/// Warm Engine's shared built-in registry at startup and publish verified `schema_hash` values
/// into [`api::builtins`] (`cr-426`, `GEMINI-NEXT-11` §4 #6).
pub(crate) fn publish_discovered_runtime_schema_hashes() -> usize {
    let Ok(registry) = Builtins::shared().describe_default() else {
        return api::builtins::registered_schema_hash_count();
    };
    let entries = registry.schema_hashes();
    if entries.is_empty() {
        return api::builtins::registered_schema_hash_count();
    }
    api::builtins::register_schema_hashes(entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use api::registry::Source;
    use serde_json::json;

    #[cfg(unix)]
    fn write_describe_script(path: &Path, counter_path: &Path, expect_multi_call: bool, payload: &str) {
        use std::os::unix::fs::PermissionsExt;
        let check = if expect_multi_call {
            format!(
                "[ \"$1\" = \"{RUNTIME_SUBCOMMAND}\" ] && [ \"$2\" = \"--describe\" ]"
            )
        } else {
            "[ \"$1\" = \"--describe\" ]".to_owned()
        };
        let script = format!(
            "#!/bin/sh\n\
             if {check}; then\n\
               printf 'x' >> '{}'\n\
               printf '%s\\n' '{}'\n\
               exit 0\n\
             fi\n\
             exit 1\n",
            counter_path.display(),
            payload.replace('\'', "'\\''"),
        );
        fs::write(path, script).expect("write mock describe binary");
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod 755");
    }

    #[cfg(unix)]
    fn invocation_count(counter_path: &Path) -> usize {
        fs::read(counter_path).map_or(0, |b| b.len())
    }

    #[cfg(unix)]
    #[test]
    fn builtins_caches_by_sha256_shares_digest_with_invoke_and_refreshes_on_binary_swap() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("cozy");
        let counter = dir.path().join("count");

        let v1_doc = json!({
            "format": "cozy.describe/1",
            "packages": [
                {
                    "aliases": ["_/flux-3-klein"],
                    "application": "flux_3_klein:app",
                    "revision": 1,
                    "updated_at": "2026-12-22T00:00:00Z",
                    "interface": {
                        "format": "cozy.package/1",
                        "package": "_/flux.3-klein",
                        "release": "0.1.0",
                        "family": "flux3-klein",
                        "functions": [
                            { "name": "generate", "schema_hash": "1111222233334444" }
                        ]
                    }
                }
            ]
        })
        .to_string();
        write_describe_script(&bin, &counter, true, &v1_doc);

        let digest_v1 = sha256_file(&bin).unwrap();
        let resolved = ResolvedRuntime::multi_call(bin.clone());
        let builtins = Builtins::new();

        // 1. First describe runs subprocess once and stamps exact binary SHA-256.
        let r1 = builtins.describe_runtime(&resolved, false).unwrap();
        assert_eq!(invocation_count(&counter), 1);
        assert_eq!(r1.packages.len(), 1);
        assert_eq!(
            r1.packages[0].source,
            Source::Builtin {
                digest: digest_v1.clone()
            }
        );
        assert_eq!(r1.schema_hash("flux-3-klein", "generate"), Some("1111222233334444"));

        // 2. Second describe via the exact NativeExecutor created for invoke hits cache (count stays 1)
        //    and proves describe and invoke share one resolved binary digest.
        let invoke_exec = resolved.clone().into_strassen_executor();
        assert_eq!(invoke_exec.binary(), bin.as_path());
        assert_eq!(sha256_file(invoke_exec.binary()).unwrap(), digest_v1);
        let r2 = builtins.for_executor(Some(&invoke_exec)).unwrap();
        assert_eq!(invocation_count(&counter), 1);
        assert_eq!(
            serde_json::to_string(r1.as_ref()).unwrap(),
            serde_json::to_string(r2.as_ref()).unwrap()
        );

        // 3. Fresh Builtins instance produces byte-identical discovery JSON.
        let fresh = Builtins::new().describe_runtime(&resolved, false).unwrap();
        assert_eq!(
            serde_json::to_string(r1.as_ref()).unwrap(),
            serde_json::to_string(fresh.as_ref()).unwrap()
        );
        assert_eq!(invocation_count(&counter), 2);

        // 4. Hot-swap binary on disk -> new SHA-256 forces refresh and returns updated release/hash.
        let v2_doc = json!({
            "format": "cozy.describe/1",
            "packages": [
                {
                    "aliases": ["_/flux-3-klein"],
                    "application": "flux_3_klein:app",
                    "revision": 2,
                    "updated_at": "2026-12-23T00:00:00Z",
                    "interface": {
                        "format": "cozy.package/1",
                        "package": "_/flux.3-klein",
                        "release": "0.2.0",
                        "family": "flux3-klein",
                        "functions": [
                            { "name": "generate", "schema_hash": "aaaabbbbccccdddd" }
                        ]
                    }
                }
            ]
        })
        .to_string();
        write_describe_script(&bin, &counter, true, &v2_doc);
        let digest_v2 = sha256_file(&bin).unwrap();
        assert_ne!(digest_v1, digest_v2);

        let r3 = builtins.describe_runtime(&resolved, false).unwrap();
        assert_eq!(invocation_count(&counter), 3);
        assert_eq!(
            r3.packages[0].source,
            Source::Builtin {
                digest: digest_v2
            }
        );
        assert_eq!(r3.packages[0].release(), "0.2.0");
        assert_eq!(r3.schema_hash("flux.3-klein", "generate"), Some("aaaabbbbccccdddd"));
    }

    #[cfg(unix)]
    #[test]
    fn builtins_rejects_single_invalid_sibling_without_caching_failure() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("cozy-runtime");
        let counter = dir.path().join("count");

        let bad_doc = json!({
            "format": "cozy.describe/1",
            "packages": [
                {
                    "interface": {
                        "package": "_/birefnet",
                        "functions": [{ "name": "remove_background", "schema_hash": "1234567890abcdef" }]
                    }
                },
                {
                    "interface": {
                        "package": "_/corrupt",
                        "functions": [{ "name": "run", "schema_hash": "0000000000000000" }]
                    }
                }
            ]
        })
        .to_string();
        write_describe_script(&bin, &counter, false, &bad_doc);

        let builtins = Builtins::new();
        assert!(builtins.describe_binary(&bin, false).is_err());
        assert_eq!(invocation_count(&counter), 1);

        // Failed runs are never cached: fixing the binary immediately succeeds.
        let good_doc = json!({
            "format": "cozy.describe/1",
            "packages": [
                {
                    "interface": {
                        "package": "_/birefnet",
                        "functions": [{ "name": "remove_background", "schema_hash": "1234567890abcdef" }]
                    }
                }
            ]
        })
        .to_string();
        write_describe_script(&bin, &counter, false, &good_doc);
        let ok = builtins.describe_binary(&bin, false).unwrap();
        assert_eq!(invocation_count(&counter), 2);
        assert_eq!(ok.packages.len(), 1);
    }
}
