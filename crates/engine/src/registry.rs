//! This machine's package registry (cr-426). The runtime binary describes its own built-ins once
//! per sha256; the description is kept in `<dir>/<sha256>.json` with the previous binary's, for rollback.

use std::{
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, Mutex},
    time::SystemTime,
};

use api::registry::Registry;
use sha2::{Digest as _, Sha256};

use crate::native_executor::{ResolvedRuntime, RUNTIME_SUBCOMMAND};

/// Today's description is about 440 KB.
const MAX_DESCRIBE_BYTES: u64 = 64 << 20;

pub(crate) struct Builtins {
    dir: PathBuf,
    held: Mutex<Option<Held>>,
}

struct Held {
    binary: PathBuf,
    stamp: Stamp,
    registry: Arc<Registry>,
}

/// Unchanged file metadata skips re-hashing the binary; the sha256 is what keys a description.
#[derive(PartialEq, Eq)]
struct Stamp {
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    inode: (u64, u64),
}

impl Stamp {
    fn of(path: &Path) -> io::Result<Self> {
        let meta = fs::metadata(path)?;
        #[cfg(unix)]
        let inode = {
            use std::os::unix::fs::MetadataExt as _;
            (meta.dev(), meta.ino())
        };
        Ok(Self {
            len: meta.len(),
            modified: meta.modified().ok(),
            #[cfg(unix)]
            inode,
        })
    }
}

impl Builtins {
    pub(crate) fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            held: Mutex::new(None),
        }
    }

    /// The packages `runtime` describes, asking it again only when its sha256 changes.
    pub(crate) fn current(&self, runtime: &ResolvedRuntime) -> io::Result<Arc<Registry>> {
        let binary = fs::canonicalize(&runtime.binary)?;
        let stamp = Stamp::of(&binary)?;
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(current) = held.as_ref() {
            if current.binary == binary && current.stamp == stamp {
                return Ok(current.registry.clone());
            }
        }
        let sha256 = sha256_file(&binary)?;
        let kept = self.dir.join(format!("{sha256}.json"));
        let cached = fs::read_to_string(&kept)
            .ok()
            .and_then(|document| Registry::from_describe(&document, &sha256).ok());
        let registry = match cached {
            Some(registry) => registry,
            None => {
                let document = describe(&binary, runtime.multi_call)?;
                let registry = Registry::from_describe(&document, &sha256).map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("{}: {e}", binary.display()),
                    )
                })?;
                self.keep(&kept, document.as_bytes())?;
                registry
            }
        };
        let registry = Arc::new(registry);
        *held = Some(Held {
            binary,
            stamp,
            registry: registry.clone(),
        });
        Ok(registry)
    }

    /// Writes `kept` and leaves only it and the newest other description.
    fn keep(&self, kept: &Path, document: &[u8]) -> io::Result<()> {
        fs::create_dir_all(&self.dir)?;
        platform::durable::replace(kept, document, 0o644)?;
        let mut others: Vec<(SystemTime, PathBuf)> = fs::read_dir(&self.dir)?
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path != kept && path.extension().is_some_and(|ext| ext == "json"))
            .filter_map(|path| Some((fs::metadata(&path).ok()?.modified().ok()?, path)))
            .collect();
        others.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, stale) in others.into_iter().skip(1) {
            let _ = fs::remove_file(stale);
        }
        Ok(())
    }
}

/// Every package this machine can run, as `GET /v1/packages` answers it.
pub(crate) fn packages(
    service: &crate::service::Service,
) -> Result<Arc<Registry>, api::error::Error> {
    use api::error::Error;
    let runtime = crate::native_executor::NativeDiscovery::from_env()
        .runtime_bin
        .map_err(|refusal| Error::unavailable(refusal.code, refusal.detail))?
        .ok_or_else(|| {
            Error::unavailable(
                "runtime_unavailable",
                "this process has no runtime binary to describe",
            )
        })?;
    service
        .registry
        .current(&runtime)
        .map_err(|e| Error::internal("describe_failed", e.to_string()))
}

fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Runs `<binary> [__cozy_runtime] --describe`, supervised on progress, never on a clock.
fn describe(binary: &Path, multi_call: bool) -> io::Result<String> {
    let mut cmd = Command::new(binary);
    if multi_call {
        cmd.arg(RUNTIME_SUBCOMMAND);
    }
    cmd.arg("--describe")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = platform::process::spawn_staged_command(&mut cmd)?;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let (status, out, err) = std::thread::scope(|scope| -> io::Result<_> {
        let out = scope.spawn(move || read_capped(stdout, MAX_DESCRIBE_BYTES + 1));
        let err = scope.spawn(move || read_capped(stderr, 64 << 10));
        let status = match platform::liveness::supervise_progressing(
            &mut child,
            None,
            None,
            platform::liveness::DEFAULT_FLOOR,
        )? {
            platform::liveness::Supervised::Exited(status) => status,
            platform::liveness::Supervised::Stalled(report) => {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!("describe stalled ({})", report.summary()),
                ));
            }
            platform::liveness::Supervised::Canceled => {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "describe canceled",
                ));
            }
        };
        Ok((
            status,
            out.join().unwrap_or_default(),
            err.join().unwrap_or_default(),
        ))
    })?;
    if !status.success() {
        return Err(io::Error::other(format!(
            "{} --describe exited {status}: {}",
            binary.display(),
            String::from_utf8_lossy(&err).trim()
        )));
    }
    if out.len() as u64 > MAX_DESCRIBE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "describe output exceeds 64 MiB",
        ));
    }
    let text = String::from_utf8(out).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(text.trim_end().to_owned())
}

fn read_capped(pipe: Option<impl Read>, cap: u64) -> Vec<u8> {
    let mut buf = Vec::new();
    if let Some(pipe) = pipe {
        let _ = pipe.take(cap).read_to_end(&mut buf);
    }
    buf
}

#[cfg(all(test, unix))]
mod tests {
    use std::os::unix::fs::PermissionsExt as _;

    use api::registry::Source;

    use super::*;

    /// Prints today's built-in description, which the runtime's own test proves `--describe`
    /// prints byte for byte, and counts its runs. `salt` changes the binary's digest.
    fn runtime(dir: &Path, salt: &str) -> ResolvedRuntime {
        let document = dir.join("described.json");
        fs::write(&document, api::builtins::described()).unwrap();
        let binary = dir.join("cozy-runtime");
        let script = format!(
            "#!/bin/sh\n# {salt}\n[ \"$1\" = --describe ] || exit 2\necho run >> '{}'\ncat '{}'\necho\n",
            dir.join("runs").display(),
            document.display()
        );
        fs::write(&binary, script).unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).unwrap();
        ResolvedRuntime {
            binary,
            multi_call: false,
        }
    }

    fn count(path: &Path) -> usize {
        match fs::metadata(path) {
            Ok(meta) if meta.is_dir() => fs::read_dir(path).map_or(0, |dir| dir.flatten().count()),
            _ => fs::read_to_string(path).map_or(0, |runs| runs.lines().count()),
        }
    }

    #[test]
    fn describes_once_per_binary_digest_and_keeps_the_previous() {
        let tmp = tempfile::tempdir().unwrap();
        let (cache, runs) = (tmp.path().join("registry"), tmp.path().join("runs"));
        let runtime_a = runtime(tmp.path(), "a");
        let builtins = Builtins::new(cache.clone());

        let registry = builtins.current(&runtime_a).unwrap();
        assert_eq!(registry.packages.len(), api::builtins::all().len());
        let found = |name: &str| registry.find(name).map(|e| e.package.clone());
        assert_eq!(found("flux-3-klein").as_deref(), Some("_/flux.3-klein"));
        let sha256 = sha256_file(&runtime_a.binary).unwrap();
        for entry in &registry.packages {
            let Source::Builtin { runtime_sha256, .. } = &entry.source;
            assert_eq!(runtime_sha256, &sha256);
        }
        let kept = fs::read_to_string(cache.join(format!("{sha256}.json"))).unwrap();
        assert_eq!(kept, api::builtins::described());
        assert_eq!(count(&runs), 1);

        assert!(Arc::ptr_eq(
            &registry,
            &builtins.current(&runtime_a).unwrap()
        ));
        assert_eq!(
            Builtins::new(cache.clone()).current(&runtime_a).unwrap(),
            registry
        );
        assert_eq!(count(&runs), 1, "a restart reads the kept description");

        for salt in ["bb", "ccc"] {
            let swapped = runtime(tmp.path(), salt);
            let digest = sha256_file(&swapped.binary).unwrap();
            let fresh = builtins.current(&swapped).unwrap();
            assert_eq!(fresh.packages.len(), registry.packages.len());
            assert!(fresh.packages.iter().all(|e| matches!(
                &e.source,
                Source::Builtin { runtime_sha256, .. } if *runtime_sha256 == digest
            )));
        }
        assert_eq!(count(&runs), 3, "each new binary is described once");
        assert_eq!(
            count(&cache),
            2,
            "the current description and the previous one"
        );
    }

    #[test]
    fn a_failing_runtime_is_reported_and_nothing_is_kept() {
        let tmp = tempfile::tempdir().unwrap();
        let binary = tmp.path().join("cozy-runtime");
        fs::write(&binary, "#!/bin/sh\necho 'no describe here' >&2\nexit 3\n").unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).unwrap();
        let cache = tmp.path().join("registry");
        let runtime = ResolvedRuntime {
            binary,
            multi_call: false,
        };
        let err = Builtins::new(cache.clone()).current(&runtime).unwrap_err();
        assert!(err.to_string().contains("no describe here"), "{err}");
        assert!(!cache.exists());
    }
}
