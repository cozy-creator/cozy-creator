//! A dev build is a preparation step of an ordinary owner update. The updater
//! serializes compiles and keeps both the source mtimes and the Cargo cache warm.
use super::{BINARY, BuildReceipt, Choice, Coded, Request, Updates};
use crate::stop::Stop;
use api::machine::{DEV_SOURCE, DevTarget};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
    process::{Command, Stdio},
    time::Duration,
};

fn failed(message: impl Into<String>) -> io::Error {
    io::Error::other(Coded {
        code: "remote_build_failed",
        message: message.into(),
    })
}

fn allowed(name: &str) -> bool {
    name == "COZY_COMMIT" || api::machine::dev_source_file(name)
}

// Keep a stable source path. Extract into an empty sibling so a deletion on
// the workstation cannot leave a stale source file behind on the next build.
fn unpack(file: &Path, root: &Path) -> io::Result<(String, usize)> {
    let mut zip = zip::ZipArchive::new(File::open(file)?)?;
    if zip.len() > 10_000 {
        return Err(failed("too many source entries"));
    }
    let src = root.join("src");
    let next = tempfile::tempdir_in(root)?;
    let mut names = BTreeSet::new();
    let mut remaining = 192u64 << 20;
    let mut changed = 0;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        let name = entry.name()?.into_owned();
        if !allowed(&name)
            || !names.insert(name.clone())
            || !entry.is_file()
            || entry.is_symlink()
            || entry.size() > remaining
        {
            return Err(failed("invalid or oversized source archive member"));
        }
        let mut bytes = Vec::new();
        let bound = entry.size().saturating_add(1);
        let n = entry.by_ref().take(bound).read_to_end(&mut bytes)? as u64;
        if n != entry.size() {
            return Err(failed("incorrect source file length"));
        }
        remaining -= n;
        let new = next.path().join(&name);
        fs::create_dir_all(new.parent().expect("member has a parent"))?;
        let old = src.join(&name);
        let mode = if entry.unix_mode().unwrap_or(0) & 0o111 != 0 {
            0o755
        } else {
            0o644
        };
        #[cfg(unix)]
        use std::os::unix::fs::PermissionsExt;
        #[cfg(unix)]
        if old
            .symlink_metadata()
            .is_ok_and(|m| m.is_file() && m.len() == n && m.permissions().mode() & 0o777 == mode)
            && old.canonicalize().is_ok_and(|path| path.starts_with(&src))
            && fs::read(&old).is_ok_and(|prior| prior == bytes)
            && fs::hard_link(&old, &new).is_ok()
        {
            continue;
        }
        changed += 1;
        File::create_new(&new)?.write_all(&bytes)?;
        #[cfg(unix)]
        fs::set_permissions(&new, fs::Permissions::from_mode(mode))?;
    }
    if ![
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "crates/cozy/Cargo.toml",
        "COZY_COMMIT",
    ]
    .iter()
    .all(|name| names.contains(*name))
    {
        return Err(failed("incomplete Cozy workspace"));
    }
    let commit = fs::read_to_string(next.path().join("COZY_COMMIT"))?;
    if !matches!(commit.len(), 40 | 64) || !commit.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(failed("invalid source commit"));
    }
    let retired = tempfile::tempdir_in(root)?;
    if src.exists() {
        fs::rename(&src, retired.path().join("old"))?;
    }
    fs::rename(next.path(), &src)?;
    Ok((commit, changed))
}

// Compiler output can be large. Report a bounded diagnostic tail, keep it
// outside stdout and do not inherit the service's credentials.
fn execute(mut cmd: Command, stop: &Stop) -> io::Result<()> {
    if stop.is_cancelled() {
        return Err(io::Error::new(io::ErrorKind::Interrupted, "build canceled"));
    }
    let mut log = tempfile::tempfile()?;
    cmd.stdin(Stdio::null())
        .stdout(Stdio::from(log.try_clone()?))
        .stderr(Stdio::from(log.try_clone()?));
    platform::process::own_group(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| {
        failed(format!(
            "cannot start {:?} on this worker: {e}",
            cmd.get_program()
        ))
    })?;
    let status = loop {
        if let Some(done) = child.try_wait()? {
            break done;
        }
        if !stop.sleep(Duration::from_millis(200)) {
            #[cfg(unix)]
            if let Some(pid) = rustix::process::Pid::from_raw(child.id() as i32) {
                let _ = rustix::process::kill_process_group(pid, rustix::process::Signal::KILL);
            }
            let _ = child.kill();
            let _ = child.wait();
            return Err(io::Error::new(io::ErrorKind::Interrupted, "build canceled"));
        }
    };
    if !status.success() {
        let mut buf = Vec::new();
        log.seek(SeekFrom::Start(log.metadata()?.len().saturating_sub(4096)))?;
        log.read_to_end(&mut buf)?;
        return Err(failed(format!(
            "{:?} on the worker exited {status}: {}",
            cmd.get_program(),
            String::from_utf8_lossy(&buf).trim()
        )));
    }
    Ok(())
}

fn command(program: &str, root: &Path, commit: &str) -> io::Result<Command> {
    let home = std::env::home_dir().ok_or_else(|| failed("no worker home directory"))?;
    let mut cmd = Command::new(program);
    let mut path = home.join(".cargo/bin").into_os_string();
    path.push(":/usr/local/cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin");
    cmd.current_dir(root.join("src"))
        .env_clear()
        .env("PATH", path)
        .env("HOME", home)
        .env("CARGO_TARGET_DIR", root.join("target"))
        .env("COZY_COMMIT", commit)
        .env("CARGO_PROFILE_DEV_DEBUG", "0")
        .env("CARGO_PROFILE_DEV_STRIP", "debuginfo")
        .env("CARGO_INCREMENTAL", "1")
        .env(
            "CARGO_BUILD_JOBS",
            std::thread::available_parallelism()
                .map_or(4, |n| n.get().min(16))
                .to_string(),
        );
    for var in [
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "RUSTUP_HOME",
        "CARGO_HOME",
        "SSL_CERT_FILE",
    ] {
        if let Some(value) = std::env::var_os(var) {
            cmd.env(var, value);
        }
    }
    Ok(cmd)
}

pub(super) fn digest(path: &Path) -> io::Result<String> {
    let mut hash = tensorfs::sha256::Sha256::new();
    io::copy(&mut File::open(path)?, &mut hash)?;
    Ok(super::hex(&hash.finish()))
}

// The compiler already produced a stable file. Resolve and validate it just
// like an upload, without retaining a separate binary for every edit.
fn product(name: &str, path: &Path) -> io::Result<Choice> {
    let meta = path.symlink_metadata()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > super::MAX_BINARY_BYTES {
        return Err(failed(format!("invalid build product: {name}")));
    }
    Ok(Choice {
        file: name.into(),
        sha256: digest(path)?,
        from_workspace: true,
        ..Default::default()
    })
}

/// The selected executable can differ from the last uploaded bundle. In
/// particular the unified Engine can win over a stale standalone sibling.
pub(super) struct ExecutorImage {
    id: platform::durable::FileId,
    modified: std::time::SystemTime,
    size: u64,
    sha256: String,
}

impl Updates {
    pub(crate) fn engine_digest(&self) -> String {
        static RUNNING: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        RUNNING
            .get_or_init(|| digest(Path::new("/proc/self/exe")).unwrap_or_default())
            .clone()
    }

    pub(crate) fn executor_digest(&self) -> String {
        let mut cache = self.executor_image.lock().unwrap();
        let Ok(Some(runtime)) = crate::native_executor::NativeDiscovery::from_env().runtime_bin
        else {
            return String::new();
        };
        let path = runtime.binary;
        let Ok(id) = platform::durable::FileId::at(&path) else {
            return String::new();
        };
        let Ok(metadata) = path.metadata() else {
            return String::new();
        };
        let Ok(modified) = metadata.modified() else {
            return String::new();
        };
        let size = metadata.len();
        if let Some(previous) = cache
            .as_ref()
            .filter(|e| e.id == id && e.modified == modified && e.size == size)
        {
            return previous.sha256.clone();
        }
        let Ok(sha256) = digest(&path) else {
            return String::new();
        };
        *cache = Some(ExecutorImage {
            id,
            modified,
            size,
            sha256: sha256.clone(),
        });
        sha256
    }

    fn reuse_build(&self, target: DevTarget, receipt: &BuildReceipt) -> bool {
        let engine = &receipt.previous_engine_sha256;
        let executor = &receipt.previous_executor_sha256;
        self.ended
            .lock()
            .unwrap()
            .iter()
            .rev()
            .filter(|previous| previous.state == "succeeded")
            .filter_map(|previous| previous.build.as_ref())
            .any(|built| {
                built.source_sha256 == receipt.source_sha256
                    && (target == DevTarget::Strassen
                        || !engine.is_empty() && engine == &built.engine_sha256)
                    && (target == DevTarget::Engine
                        || !executor.is_empty() && executor == &built.executor_sha256)
            })
    }

    pub(crate) fn accepts_source(&self) -> bool {
        cfg!(target_os = "linux")
            && self.lifecycle.as_ref().is_some_and(|l| !l.is_local())
            && self.dev()
            && api::prerelease::dev(api::VERSION)
    }

    pub(super) fn build_source(
        &self,
        request: &Request,
        target: DevTarget,
        archive: &Choice,
    ) -> io::Result<Request> {
        if !self.accepts_source() || archive.file != DEV_SOURCE {
            return Err(failed(
                "source builds require a Linux worker running a development engine",
            ));
        }
        let mut built = request.clone();
        built.source = None;
        let mut receipt = BuildReceipt {
            source_sha256: archive.sha256.clone(),
            previous_engine_sha256: self.engine_digest(),
            previous_executor_sha256: self.executor_digest(),
            ..Default::default()
        };
        if self.reuse_build(target, &receipt) {
            receipt.reused = true;
            if target != DevTarget::Strassen {
                receipt.engine_sha256 = receipt.previous_engine_sha256.clone();
            }
            if target != DevTarget::Engine {
                receipt.executor_sha256 = receipt.previous_executor_sha256.clone();
            }
            self.set(|status| status.build = Some(receipt))?;
            return Ok(built);
        }
        self.set(|s| s.build = Some(receipt.clone()))?;
        // Unlike an automatic release refresh, an explicit compile has a user
        // waiting to run their code. Restart the rental idle clock at completion.
        if let Some(lifecycle) = &self.lifecycle {
            lifecycle.renew().map_err(|err| failed(err.to_string()))?;
        }
        let stop = self.stop.lock().unwrap().clone();
        self.set(|status| status.enter("syncing source"))?;
        let root = self.paths.update("dev-build");
        fs::create_dir_all(&root)?;
        let (commit, changed) = unpack(&self.resolve("source", archive)?, &root)?;
        self.set(|s| {
            s.notes.push(format!(
                "source {} at {commit}, {changed} files written",
                archive.sha256
            ));
            s.enter("preparing compiler")
        })?;
        let mut setup = command("/bin/sh", &root, &commit)?;
        setup.args(["-c", include_str!("dev-toolchain.sh")]);
        execute(setup, &stop)?;
        self.set(|status| status.enter("compiling"))?;
        let mut cmd = command("cargo", &root, &commit)?;
        // Even a CUDA runtime converts some quantized weights to BF16 on the
        // host. Keep the other workspace crates incremental and quick to edit.
        // This override is confined to builds on dev rentals.
        cmd.args([
            "build",
            "--locked",
            "--config",
            "profile.dev.package.tensorfs.opt-level=2",
        ]);
        if target != DevTarget::Strassen {
            cmd.args(["-p", "cozy", "--bin", "cozy"]);
        }
        if target != DevTarget::Engine {
            cmd.args([
                "-p",
                "cozy-runtime",
                "--bin",
                "cozy-runtime",
                "--features",
                "cozy-runtime/cuda",
            ]);
        }
        let compiling = std::time::Instant::now();
        let result = execute(cmd, &stop);
        receipt.compile_ms = compiling.elapsed().as_millis() as u64;
        self.set(|s| s.build = Some(receipt.clone()))?;
        result?;
        self.set(|s| s.enter("checking build"))?;
        let bin = root.join("target/debug");
        if target != DevTarget::Strassen {
            let engine = product(BINARY, &bin.join("cozy"))?;
            receipt.engine_sha256 = engine.sha256.clone();
            if self.engine_digest() != engine.sha256 {
                built.binary = Some(engine);
            }
        }
        if target != DevTarget::Engine {
            let executor = product("cozy-runtime", &bin.join("cozy-runtime"))?;
            receipt.executor_sha256 = executor.sha256.clone();
            built.strassen = Some(executor);
        }
        self.set(|s| s.build = Some(receipt))?;
        Ok(built)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use zip::{ZipWriter, write::SimpleFileOptions};

    fn snapshot(root: &Path, extra: &[(&str, &str)]) -> PathBuf {
        let path = root.join("test.zip");
        let mut zip = ZipWriter::new(File::create(&path).unwrap());
        for (name, contents) in [
            ("Cargo.toml", "[workspace]"),
            ("Cargo.lock", ""),
            ("rust-toolchain.toml", ""),
            ("crates/cozy/Cargo.toml", ""),
            ("COZY_COMMIT", "1234567890123456789012345678901234567890"),
        ]
        .into_iter()
        .chain(extra.iter().copied())
        {
            zip.start_file(name, SimpleFileOptions::default()).unwrap();
            zip.write_all(contents.as_bytes()).unwrap();
        }
        zip.finish().unwrap();
        path
    }

    #[test]
    fn only_build_inputs() {
        for name in [
            "../test",
            "/secret",
            "crates/../../passwd",
            "crates/.git/config",
            "scripts/a\\b",
            "web//foo",
            ".env",
            "crates/foo/target/output",
        ] {
            assert!(!allowed(name), "{name}");
        }
        assert!(allowed("crates/engine/src/machine/update.rs"));
        assert!(allowed("crates/tensorfs/keeps.json"));
        assert!(allowed("crates/tensorfs/spec/selection.json"));
    }

    #[test]
    fn changed_files_are_fresh_and_deleted_files_disappear() {
        let root = tempfile::tempdir().unwrap();
        let r = root.path();
        let snap = snapshot(r, &[("crates/foo.rs", "old"), ("crates/bar.rs", "deleted")]);
        assert_eq!(unpack(&snap, r).unwrap().1, 7);
        #[cfg(unix)]
        assert_eq!(unpack(&snap, r).unwrap().1, 0);
        let snap = snapshot(r, &[("crates/foo.rs", "new")]);
        let (_, changed) = unpack(&snap, r).unwrap();
        if cfg!(unix) {
            assert_eq!(changed, 1);
        }
        assert_eq!(fs::read(r.join("src/crates/foo.rs")).unwrap(), b"new");
        assert!(!r.join("src/crates/bar.rs").exists());
        let invalid = snapshot(r, &[("other/outside", "invalid")]);
        assert!(unpack(&invalid, r).is_err());
        assert_eq!(fs::read(r.join("src/crates/foo.rs")).unwrap(), b"new");
    }
}
