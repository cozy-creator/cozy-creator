//! Linux FUSE / `fusermount3` / `/proc/self/mountinfo` backend for `project-mount`.
use super::{NativeDetachedRequest, NativeServeRequest, unix_common};
use crate::{
    APFS_MARKER, CONTROL_ACK, Error, Missing, MountOptions, Provider, Result, SessionControl,
    clean_command, control_status, io_error, requirements,
};
use std::{
    ffi::OsString,
    fs::{self, OpenOptions},
    io,
    os::unix::ffi::{OsStrExt, OsStringExt},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Output, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

pub(crate) use unix_common::{
    HELPER_NAME, ViewGuard, helper_view, install_commit, install_permissions, protect_socket,
    verify_socket_dir, view_path,
};

pub(crate) const REQUIREMENTS: &str = "FUSE (/dev/fuse and fusermount3 or fusermount)";

/// FUSE as a Linux computer provides it to the bundled provider, which links libfuse 2.9.9 in.
const FUSE: &str = "FUSE (/dev/fuse and fusermount3)";

#[derive(Clone, Debug, Default)]
pub(crate) struct ProviderExt {
    /// The PATH its securefs processes get, where it differs from this process's (`fusermount_path`).
    path: Option<OsString>,
}

pub(crate) fn install_command(missing: Missing) -> Option<String> {
    // Each manager's install verb, then FUSE (fusermount3) and the FUSE 2 library alone.
    const MANAGERS: [(&str, &str, &str, &str); 4] = [
        ("apt-get", "sudo apt install", "fuse3", "libfuse2"),
        ("dnf", "sudo dnf install", "fuse3", "fuse-libs"),
        ("pacman", "sudo pacman -S", "fuse3", "fuse2"),
        ("zypper", "sudo zypper install", "fuse3", "libfuse2"),
    ];
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|path| std::env::split_paths(&path).collect())
        .unwrap_or_default();
    dirs.extend(["/usr/bin", "/bin", "/usr/sbin", "/sbin"].map(PathBuf::from));
    MANAGERS
        .iter()
        .find(|(program, ..)| dirs.iter().any(|dir| dir.join(program).is_file()))
        .map(|(_, install, fuse, library)| {
            format!(
                "{install} {}",
                if missing == Missing::Fuse {
                    fuse
                } else {
                    library
                }
            )
        })
}

/// Whether this process may open `/dev/fuse` to serve a filesystem (Linux).
fn fuse_device() -> bool {
    OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/fuse")
        .is_ok()
}

/// Where libfuse 2 looks for its mount helper: `/bin`, then this process's PATH, which securefs inherits.
/// Relative PATH entries name nothing stable and are skipped.
fn fuse_program(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    std::iter::once(PathBuf::from("/bin"))
        .chain(std::env::split_paths(&path).filter(|dir| dir.is_absolute()))
        .map(|dir| dir.join(name))
        .find(|program| program.is_file())
}

/// The PATH every securefs process gets, or None for this process's own. libfuse 2 runs `fusermount`;
/// a computer with FUSE 3 alone has only `fusermount3`, which takes the same arguments (Debian's fuse3
/// links one to the other). There, `shims` (a private folder of cozy's tools) holds a `fusermount`
/// link to it and leads the PATH.
fn fusermount_path(shims: &Path) -> Result<Option<OsString>> {
    if fuse_program("fusermount").is_some() {
        return Ok(None);
    }
    let Some(target) = fuse_program("fusermount3").and_then(|found| fs::canonicalize(found).ok())
    else {
        return Ok(None);
    };
    platform::durable::private_dir(shims)?;
    let link = shims.join("fusermount");
    if fs::read_link(&link).ok().as_ref() != Some(&target) {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let staged = shims.join(format!(
            ".fusermount-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_file(&staged);
        std::os::unix::fs::symlink(&target, &staged)
            .map_err(io_error("link fusermount to fusermount3"))?;
        fs::rename(&staged, &link).map_err(io_error("link fusermount to fusermount3"))?;
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    std::env::join_paths(std::iter::once(shims.to_path_buf()).chain(std::env::split_paths(&path)))
        .map(Some)
        .map_err(|_| Error::Invalid("cozy's tools folder path cannot lead PATH"))
}

pub(crate) fn configure_discovered(directory: &Path, ext: &mut ProviderExt) -> Result<()> {
    ext.path = fusermount_path(&directory.join("bin"))?;
    Ok(())
}

pub(crate) fn locate_native() -> Option<PathBuf> {
    None
}

pub(crate) fn native_ext_for_path(_executable: &Path) -> Option<ProviderExt> {
    None
}

pub(crate) fn is_native(_ext: &ProviderExt) -> bool {
    false
}

pub(crate) fn check_version_output(output: &Output) -> Result<()> {
    // A custom dynamically linked provider (COZY_SECUREFS_PROVIDER) that can't load its FUSE
    // library never starts: the loader says so and exits 127. With no FUSE at all, that's what
    // to install. The bundled one links libfuse in.
    if output.status.code() == Some(127)
        && String::from_utf8_lossy(&output.stderr).contains("libfuse")
    {
        return Err(match fuse_device() {
            true => Error::DependencyMissing {
                needs: "the FUSE 2 library (libfuse.so.2)",
                install: install_command(Missing::Library),
            },
            false => Error::DependencyMissing {
                needs: FUSE,
                install: install_command(Missing::Fuse),
            },
        });
    }
    Ok(())
}

pub(crate) fn storage_format(_ext: &ProviderExt) -> &'static str {
    "securefs-lite-v4"
}

pub(crate) fn apply_provider_env(ext: &ProviderExt, command: &mut Command) {
    if let Some(path) = &ext.path {
        command.env("PATH", path);
    }
}

pub(crate) fn validate_create(_ext: &ProviderExt) -> Result<()> {
    Ok(())
}

pub(crate) fn create_native(_provider: &Provider, _backing: &Path, _secret: &[u8]) -> Result<()> {
    Err(Error::Unsupported(
        "native encrypted APFS is only available on macOS",
    ))
}

pub(crate) fn validate_mount_pre_driver(_ext: &ProviderExt, backing: &Path) -> Result<()> {
    if backing.join(APFS_MARKER).exists() {
        return Err(Error::Unsupported(
            "this raw encrypted APFS vault requires macOS; use a decrypted logical export for another operating system",
        ));
    }
    Ok(())
}

pub(crate) fn validate_mount_post_driver(
    _ext: &ProviderExt,
    backing: &Path,
    _options: &MountOptions,
) -> Result<()> {
    if !backing.join(".config.pb").is_file() {
        return Err(Error::Invalid(
            "the encrypted backing storage has no supported filesystem format marker",
        ));
    }
    Ok(())
}

pub(crate) fn check_driver(_ext: &ProviderExt) -> Result<()> {
    if !fuse_device()
        || (fuse_program("fusermount3").is_none() && fuse_program("fusermount").is_none())
    {
        return Err(Error::DependencyMissing {
            needs: FUSE,
            install: install_command(Missing::Fuse),
        });
    }
    Ok(())
}

pub(crate) fn configure_supervisor_command(ext: &ProviderExt, command: &mut Command) {
    apply_provider_env(ext, command);
    unix_common::configure_unix_supervisor(command);
}

pub(crate) fn try_spawn_detached_scoped(
    ext: &ProviderExt,
    session: &SessionControl,
    args: &[OsString],
) -> Result<Option<Child>> {
    if session.systemd_scope
        && let Some(real_exe) = systemd_exe_path()
        && let Some(systemd_run) = find_in_path("systemd-run")
    {
        let mut command = clean_command(&systemd_run);
        apply_provider_env(ext, &mut command);
        // Preserve user-session bus variables ONLY for the outer `systemd-run` wrapper.
        for var in ["XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"] {
            if let Some(val) = std::env::var_os(var) {
                command.env(var, val);
            }
        }
        command
            .args([
                "--user",
                "--scope",
                "--quiet",
                "--collect",
                "--description=Cozy encrypted vault",
                "--",
            ])
            .arg(&real_exe)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        match platform::process::spawn_detached_piped(&mut command) {
            Ok(child) => return Ok(Some(child)),
            Err(platform::Error::Os { source, .. }) if source.kind() == io::ErrorKind::NotFound => {
            }
            Err(error) => return Err(Error::Platform(error)),
        }
    }
    Ok(None)
}

pub(crate) fn configure_detached_command(ext: &ProviderExt, command: &mut Command) {
    apply_provider_env(ext, command);
    unix_common::configure_unix_arg0(command);
}

pub(crate) fn configure_securefs_mount(_command: &mut Command) -> Result<()> {
    Ok(())
}

pub(crate) fn debug_readiness(_view: &Path, _supervisor: u32) {}

pub(crate) fn shutdown_ack(_ext: &ProviderExt) -> Duration {
    CONTROL_ACK
}

pub(crate) fn is_mounted(_provider: &Provider, view: &Path) -> Result<bool> {
    mounted(view)
}

pub(crate) fn mounted(view: &Path) -> Result<bool> {
    Ok(linux_identity(view)?.is_some())
}

pub(crate) fn unmount_with_budget(
    provider: &Provider,
    view: &Path,
    budget: Duration,
) -> Result<()> {
    // securefs may detach a live Unix mount. Normal locking instead lets the kernel refuse
    // open handles; a missing acknowledgment never authorizes killing a live provider.
    let status = linux_unmount(view, false, budget)?;
    if is_mounted(provider, view)? {
        return Err(Error::Busy(view.to_path_buf()));
    }
    if !status.success() {
        return Err(provider.failure("unmount", status));
    }
    Ok(())
}

pub(crate) fn detach_stale(view: &Path) {
    if linux_identity(view).is_ok_and(|identity| identity.is_some()) {
        let _ = linux_unmount(view, true, CONTROL_ACK);
    }
}

pub(crate) fn detach_moved(view: &Path) {
    // Its runtime folder's name is its own, so the end of its path finds it wherever its project's folder is.
    let named: PathBuf = view.components().rev().take(3).collect::<Vec<_>>().into_iter().rev().collect();
    let Ok(table) = fs::read("/proc/self/mountinfo") else { return };
    for line in table.split(|byte| *byte == b'\n') {
        let fields: Vec<_> = line.split(|byte| *byte == b' ').collect();
        let Some(separator) = fields.iter().position(|field| *field == b"-") else { continue };
        if fields.get(separator + 1) != Some(&b"fuse.securefs".as_slice()) { continue }
        let Some(at) = fields.get(4).map(|at| PathBuf::from(OsString::from_vec(unescape_mount_path(at)))) else { continue };
        if at.ends_with(&named) {
            let _ = linux_unmount(&at, true, CONTROL_ACK);
        }
    }
}

pub(crate) fn ender_cleanup(view: &Path, _live: bool) {
    if linux_identity(view).is_ok_and(|identity| identity.is_some()) {
        let _ = linux_unmount(view, true, Duration::from_secs(2));
    }
}

pub(crate) fn serve_native(_request: NativeServeRequest) -> Result<()> {
    Err(Error::Unsupported(
        "native encrypted APFS is only available on macOS",
    ))
}

pub(crate) fn serve_detached_native(_request: NativeDetachedRequest) -> Result<()> {
    Err(Error::Unsupported(
        "native encrypted APFS is only available on macOS",
    ))
}

fn discover_helpers(supervisor_pid: u32) -> Vec<platform::process::Exact> {
    let mut helpers = Vec::new();
    for process in platform::process::tree(supervisor_pid) {
        if process.birth().pid == supervisor_pid {
            continue;
        }
        // The provider is the supervisor's own child. Read at its acknowledgment, the tree can
        // still hold the fusermount that mounted the view, exiting: its exit is no unmount.
        if platform::process::parent_of(process.birth().pid).ok() != Some(supervisor_pid) {
            continue;
        }
        helpers.push(process);
    }
    helpers
}

#[derive(Default)]
pub(crate) struct MountState {
    identity: Option<String>,
}

impl MountState {
    pub(crate) fn empty() -> Self {
        Self { identity: None }
    }

    pub(crate) fn capture(
        _provider: &Provider,
        _backing: &Path,
        view: &Path,
        supervisor_pid: u32,
        missing_msg: &'static str,
    ) -> Result<(Self, Vec<platform::process::Exact>)> {
        let identity = linux_identity(view)?;
        let helpers = discover_helpers(supervisor_pid);
        if identity.is_none() || helpers.is_empty() {
            return Err(Error::Invalid(missing_msg));
        }
        Ok((Self { identity }, helpers))
    }

    pub(crate) fn view_now(&self, guard: Option<&ViewGuard>) -> Option<PathBuf> {
        if let Some(guard) = guard {
            return guard.path_now();
        }
        self.identity.as_deref().and_then(linux_mounted_at)
    }

    pub(crate) fn disarm(&mut self) {}

    pub(crate) fn is_current(&self, _provider: &Provider, view: &Path) -> Result<bool> {
        Ok(self.identity.is_some() && linux_identity(view)? == self.identity)
    }

    pub(crate) fn reconcile_dead(&mut self, _provider: &Provider, view: &Path) -> Result<()> {
        cleanup_dead_identity(view, &self.identity);
        if self.identity.is_some() && linux_identity(view)? == self.identity {
            return Err(Error::StillRunning);
        }
        Ok(())
    }

    pub(crate) fn on_drop(&self) {
        // A view whose folder moved (cl-1124: dragged to the Trash) is unmounted nowhere it was:
        // detached where it is now.
        if let Some(at) = self.identity.as_deref().and_then(linux_mounted_at) {
            let _ = linux_unmount(&at, true, CONTROL_ACK);
        }
    }
}

#[derive(Default)]
pub(crate) struct ChildIdentity {
    identity: Option<String>,
}

impl ChildIdentity {
    pub(crate) fn capture(&mut self, _provider: &Provider, view: &Path) -> Result<()> {
        self.identity = linux_identity(view)?;
        Ok(())
    }

    pub(crate) fn is_current(&self, _provider: &Provider, view: &Path) -> Result<bool> {
        Ok(self.identity.is_some() && linux_identity(view)? == self.identity)
    }

    pub(crate) fn unmount_if_current(&self, provider: &Provider, view: &Path, budget: Duration) {
        if self.identity.is_some() && linux_identity(view).ok().as_ref() == Some(&self.identity) {
            let _ = unmount_with_budget(provider, view, budget);
        }
    }

    pub(crate) fn cleanup_dead(&self, view: &Path) {
        cleanup_dead_identity(view, &self.identity);
    }
}

fn cleanup_dead_identity(view: &Path, identity: &Option<String>) {
    if identity.is_some() && linux_identity(view).ok().as_ref() == Some(identity) {
        // Only after waiting for the key-holding provider to exit: remove stale kernel state.
        let _ = linux_unmount(view, true, Duration::from_secs(2));
    }
}

/// Where the mount `identity` names (`linux_identity`) is now, wherever its folder moved: None once it's gone.
fn linux_mounted_at(identity: &str) -> Option<PathBuf> {
    let table = fs::read("/proc/self/mountinfo").ok()?;
    table.split(|byte| *byte == b'\n').find_map(|line| {
        let fields: Vec<_> = line.split(|byte| *byte == b' ').collect();
        let separator = fields.iter().position(|field| *field == b"-")?;
        let named = format!(
            "{}:{}",
            String::from_utf8_lossy(fields.first()?),
            String::from_utf8_lossy(fields.get(2)?)
        );
        let at = fields.get(4)?;
        (named == identity && fields.get(separator + 1) == Some(&b"fuse.securefs".as_slice()))
            .then(|| PathBuf::from(OsString::from_vec(unescape_mount_path(at))))
    })
}

/// A mountinfo path as written, its octal escapes (`\\040` for a space) undone.
fn unescape_mount_path(encoded: &[u8]) -> Vec<u8> {
    let mut decoded = Vec::new();
    let mut at = 0;
    while at < encoded.len() {
        if encoded[at] == b'\\'
            && at + 3 < encoded.len()
            && encoded[at + 1..at + 4]
                .iter()
                .all(|byte| (b'0'..=b'7').contains(byte))
        {
            decoded.push(
                (encoded[at + 1] - b'0') * 64 + (encoded[at + 2] - b'0') * 8 + encoded[at + 3]
                    - b'0',
            );
            at += 4;
        } else {
            decoded.push(encoded[at]);
            at += 1;
        }
    }
    decoded
}

fn linux_identity(view: &Path) -> Result<Option<String>> {
    // Canonicalize only the parent: probing the mounted root can issue FUSE operations and
    // accidentally renew its idle timeout. The parent remains the private ordinary directory.
    let view = view
        .parent()
        .and_then(|parent| fs::canonicalize(parent).ok())
        .zip(view.file_name())
        .map_or_else(|| view.to_path_buf(), |(parent, name)| parent.join(name));
    let table = fs::read("/proc/self/mountinfo").map_err(io_error("read kernel mount state"))?;
    for line in table.split(|byte| *byte == b'\n') {
        let fields: Vec<_> = line.split(|byte| *byte == b' ').collect();
        let Some(separator) = fields.iter().position(|field| *field == b"-") else {
            continue;
        };
        if fields.get(separator + 1) != Some(&b"fuse.securefs".as_slice()) {
            continue;
        }
        let Some(encoded) = fields.get(4) else {
            continue;
        };
        if unescape_mount_path(encoded) == view.as_os_str().as_bytes() {
            return Ok(Some(format!(
                "{}:{}",
                String::from_utf8_lossy(fields[0]),
                String::from_utf8_lossy(fields[2])
            )));
        }
    }
    Ok(None)
}

fn linux_unmount(view: &Path, dead_provider: bool, budget: Duration) -> Result<ExitStatus> {
    for program in ["fusermount3", "fusermount"] {
        let mut command = clean_command(Path::new(program));
        command.arg("-u");
        if dead_provider {
            command.arg("-z");
        }
        command.arg(view);
        match control_status(command, "unmount", budget) {
            Ok(status) => return Ok(status),
            Err(Error::Io { source, .. }) if source.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Err(Error::DriverMissing(requirements()))
}

fn systemd_exe_path() -> Option<PathBuf> {
    if let Some(launch) = platform::exe::launch() {
        if !launch.swapped() && launch.path.is_file() {
            return Some(launch.path.clone());
        }
        return None;
    }
    let target = fs::read_link("/proc/self/exe").ok()?;
    if target.to_string_lossy().ends_with(" (deleted)") || !target.is_file() {
        return None;
    }
    Some(target)
}

fn find_in_path(name: &str) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|p| {
            std::env::split_paths(&p)
                .filter(|d| d.is_absolute())
                .collect()
        })
        .unwrap_or_default();
    for fallback in ["/usr/bin", "/bin"] {
        let dir = PathBuf::from(fallback);
        if !dirs.contains(&dir) {
            dirs.push(dir);
        }
    }
    dirs.into_iter()
        .map(|dir| dir.join(name))
        .find(|candidate| candidate.is_file())
}
