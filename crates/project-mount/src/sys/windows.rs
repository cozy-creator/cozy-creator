//! Windows WinFsp / drive-letter backend for `project-mount`.
use super::{NativeDetachedRequest, NativeServeRequest};
use crate::{
    APFS_MARKER, CONTROL_ACK, Error, Missing, MountOptions, Provider, Result, SessionControl,
    control_status, io_error,
};
use std::{
    ffi::OsString,
    fs::{self, File},
    path::{Path, PathBuf},
    process::{Child, Command, Output},
    time::Duration,
};

pub(crate) const REQUIREMENTS: &str = "WinFsp and the Microsoft Visual C++ x64 runtime";
pub(crate) const HELPER_NAME: &str = "securefs.exe";

#[derive(Clone, Debug, Default)]
pub(crate) struct ProviderExt {}

pub(crate) struct ViewGuard {}

impl ViewGuard {
    pub(crate) fn prepare(view: &Path) -> Result<Self> {
        let text = view.as_os_str().to_string_lossy();
        let bytes = text.as_bytes();
        if bytes.len() != 3
            || !bytes[0].is_ascii_alphabetic()
            || bytes[1] != b':'
            || !matches!(bytes[2], b'\\' | b'/')
            || view.exists()
        {
            return Err(Error::Invalid(
                "an encrypted Windows project needs an unused drive root",
            ));
        }
        Ok(Self {})
    }

    pub(crate) fn seal(&self) -> Result<()> {
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn for_test(_view: &Path) -> Result<Self> {
        Ok(Self {})
    }
}

impl Drop for ViewGuard {
    fn drop(&mut self) {
        let _ = self.seal();
    }
}

pub(crate) fn install_command(_missing: Missing) -> Option<String> {
    None
}

pub(crate) fn configure_discovered(_directory: &Path, _ext: &mut ProviderExt) -> Result<()> {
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

pub(crate) fn check_version_output(_output: &Output) -> Result<()> {
    Ok(())
}

pub(crate) fn storage_format(_ext: &ProviderExt) -> &'static str {
    "securefs-lite-v4"
}

pub(crate) fn apply_provider_env(_ext: &ProviderExt, _command: &mut Command) {}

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
    options: &MountOptions,
) -> Result<()> {
    if options.read_only {
        return Err(Error::Unsupported(
            "read-only mounts are not supported by the Windows securefs provider",
        ));
    }
    if !backing.join(".config.pb").is_file() {
        return Err(Error::Invalid(
            "the encrypted backing storage has no supported filesystem format marker",
        ));
    }
    Ok(())
}

pub(crate) fn check_driver(_ext: &ProviderExt) -> Result<()> {
    Ok(())
}

pub(crate) fn configure_supervisor_command(_ext: &ProviderExt, _command: &mut Command) {}

pub(crate) fn try_spawn_detached_scoped(
    _ext: &ProviderExt,
    _session: &SessionControl,
    _args: &[OsString],
) -> Result<Option<Child>> {
    Ok(None)
}

pub(crate) fn configure_detached_command(_ext: &ProviderExt, _command: &mut Command) {}

pub(crate) fn configure_securefs_mount(command: &mut Command) -> Result<()> {
    // Bundled `securefs` v2.0.0 (`sources/commands.cpp:865`) hardcodes `-ouid=-1,gid=-1,umask=0`
    // on Windows, which makes WinFsp report mode 0777 (granting `Everyone` full access) on every
    // file in an unlocked encrypted project. Override with owner-only `umask=0077` AND an explicit
    // protected DACL (`FileSecurity=O:<sid>G:<sid>D:P(A;;FA;;;<sid>)`) so only the mounting
    // Windows account can read or write the decrypted vault (`cl-1384`). Fail closed if the
    // current user SID cannot be determined.
    let sid = platform::ipc::this_user()
        .map_err(io_error("determine Windows account SID for encrypted mount"))?;
    for arg in crate::windows_securefs_isolation_args(&sid)? {
        command.arg(arg);
    }
    Ok(())
}

pub(crate) fn debug_readiness(_view: &Path, _supervisor: u32) {}

pub(crate) fn shutdown_ack(_ext: &ProviderExt) -> Duration {
    CONTROL_ACK
}

pub(crate) fn helper_view(view: &Path) -> OsString {
    view.as_os_str()
        .to_string_lossy()
        .trim_end_matches(['\\', '/'])
        .into()
}

pub(crate) fn view_path(_runtime: &Path) -> Result<PathBuf> {
    for letter in (b'D'..=b'Z').rev() {
        let path = PathBuf::from(format!("{}:\\", letter as char));
        if !path.exists() {
            return Ok(path);
        }
    }
    Err(Error::Invalid(
        "no unused Windows drive letter is available for the encrypted project",
    ))
}

pub(crate) fn is_mounted(provider: &Provider, view: &Path) -> Result<bool> {
    let mut command = provider.command("ismount");
    command.arg(helper_view(view));
    let status = control_status(command, "status", Duration::from_secs(5))?;
    match status.code() {
        Some(0) => Ok(true),
        Some(1) => Ok(false),
        _ => Err(provider.failure("ismount", status)),
    }
}

/// Takes a live view away. Says whether what was `serving` it had to be ended for that: never here.
pub(crate) fn unmount_live(
    provider: &Provider,
    view: &Path,
    _serving: Option<&mut Child>,
) -> Result<bool> {
    unmount_with_budget(provider, view, CONTROL_ACK).map(|()| false)
}

pub(crate) fn in_use(_view: &Path, _serving: u32) -> bool {
    false
}

pub(crate) fn unmount_with_budget(
    provider: &Provider,
    view: &Path,
    budget: Duration,
) -> Result<()> {
    let mut command = provider.command("unmount");
    command.arg(helper_view(view));
    let status = control_status(command, "unmount", budget)?;
    if is_mounted(provider, view)? {
        return Err(Error::Busy(view.to_path_buf()));
    }
    if !status.success() {
        return Err(provider.failure("unmount", status));
    }
    Ok(())
}

pub(crate) fn mounted(_view: &Path) -> Result<bool> {
    Ok(true)
}

pub(crate) fn detach_stale(_view: &Path) {}

pub(crate) fn end_left(_view: &Path) -> Result<()> {
    Err(Error::Unsupported(
        "a view that isn't known by whom it's served can't be ended on Windows",
    ))
}

pub(crate) fn detach_moved(_view: &Path) {}

pub(crate) fn ender_cleanup(_view: &Path, _live: bool) {}

pub(crate) fn install_permissions(_file: &File, _executable: bool) -> Result<()> {
    Ok(())
}

pub(crate) fn install_commit(temporary: &Path, path: &Path) -> Result<()> {
    platform::durable::replace_program(path, temporary)
        .map_err(io_error("install bundled filesystem provider"))?;
    let _ = fs::remove_file(temporary);
    Ok(())
}

pub(crate) fn verify_socket_dir(_socket_dir: &Path) -> Result<()> {
    Ok(())
}

pub(crate) fn protect_socket(_socket_path: &Path) {}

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

fn discover_helpers(provider: &Provider, supervisor_pid: u32) -> Vec<platform::process::Exact> {
    let mut helpers = Vec::new();
    for process in platform::process::tree(supervisor_pid) {
        if process.birth().pid == supervisor_pid {
            continue;
        }
        if !process
            .executable()
            .ok()
            .and_then(|path| fs::canonicalize(path).ok())
            .is_some_and(|path| matches_provider_executable(&path, provider.executable()))
        {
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
        provider: &Provider,
        _backing: &Path,
        view: &Path,
        supervisor_pid: u32,
        missing_msg: &'static str,
    ) -> Result<(Self, Vec<platform::process::Exact>)> {
        let identity = platform::durable::drive_identity(view)?;
        let helpers = discover_helpers(provider, supervisor_pid);
        if identity.is_none() || helpers.is_empty() {
            return Err(Error::Invalid(missing_msg));
        }
        Ok((Self { identity }, helpers))
    }

    pub(crate) fn view_now(&self, _guard: Option<&ViewGuard>) -> Option<PathBuf> {
        None
    }

    pub(crate) fn disarm(&mut self) {}

    pub(crate) fn is_current(&self, _provider: &Provider, view: &Path) -> Result<bool> {
        Ok(self.identity.is_some() && platform::durable::drive_identity(view)? == self.identity)
    }

    pub(crate) fn reconcile_dead(&mut self, _provider: &Provider, view: &Path) -> Result<()> {
        if self.identity.is_some() && platform::durable::drive_identity(view)? == self.identity {
            return Err(Error::StillRunning);
        }
        Ok(())
    }

    pub(crate) fn on_drop(&self) {}
}

#[derive(Default)]
pub(crate) struct ChildIdentity {
    identity: Option<String>,
}

impl ChildIdentity {
    pub(crate) fn capture(&mut self, _provider: &Provider, view: &Path) -> Result<()> {
        self.identity = platform::durable::drive_identity(view)?;
        Ok(())
    }

    pub(crate) fn is_current(&self, _provider: &Provider, view: &Path) -> Result<bool> {
        Ok(self.identity.is_some() && platform::durable::drive_identity(view)? == self.identity)
    }

    pub(crate) fn unmount_if_current(&self, provider: &Provider, view: &Path, budget: Duration) {
        if self.identity.is_some()
            && platform::durable::drive_identity(view).ok().as_ref() == Some(&self.identity)
        {
            let _ = unmount_with_budget(provider, view, budget);
        }
    }

    pub(crate) fn cleanup_dead(&self, _view: &Path) {
        // WinFsp destroys its volume when the provider exits. Do not unmount a newly assigned
        // drive letter after the old provider is gone.
    }
}

fn matches_provider_executable(actual: &Path, expected: &Path) -> bool {
    if actual == expected {
        return true;
    }
    let (Some(actual_dir), Some(expected_dir)) = (actual.parent(), expected.parent()) else {
        return false;
    };
    if actual_dir != expected_dir {
        return false;
    }
    let Some(expected_name) = expected.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let Some(actual_name) = actual.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    // Accept `.securefs.exe.<pid>.<n>.old` left by `platform::durable::replace_program`.
    let prefix = format!(".{expected_name}.");
    actual_name.len() >= prefix.len() + 3
        && actual_name[..prefix.len()].eq_ignore_ascii_case(&prefix)
        && actual_name[actual_name.len() - 4..].eq_ignore_ascii_case(".old")
}
