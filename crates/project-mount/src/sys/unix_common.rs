//! Shared Unix helpers used by both `sys/linux.rs` and `sys/macos.rs`.
use crate::{Error, Result, io_error};
use std::{
    fs::{self, File},
    io,
    os::unix::{
        fs::{MetadataExt, PermissionsExt},
        process::CommandExt,
    },
    path::{Path, PathBuf},
    process::Command,
};

pub(crate) const HELPER_NAME: &str = "securefs";

pub(crate) struct ViewGuard {
    directory: File,
}

impl ViewGuard {
    pub(crate) fn prepare(view: &Path) -> Result<Self> {
        if !view.is_absolute() {
            return Err(Error::Invalid("the private mount path must be absolute"));
        }
        if let Some(parent) = view.parent() {
            platform::durable::private_dir(parent)?;
        }
        match fs::symlink_metadata(view) {
            Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_dir() => {
                return Err(Error::Invalid(
                    "the private mount path must be a real empty directory",
                ));
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                fs::create_dir(view).map_err(io_error("create private mount path"))?
            }
            Err(error) => return Err(io_error("read private mount path")(error)),
        }
        fs::set_permissions(view, fs::Permissions::from_mode(0o700))
            .map_err(io_error("prepare private mount path"))?;
        if fs::read_dir(view)
            .map_err(io_error("read private mount path"))?
            .next()
            .is_some()
        {
            return Err(Error::Invalid("the private mount path must be empty"));
        }
        let directory = File::open(view).map_err(io_error("hold private mount path"))?;
        Ok(Self { directory })
    }

    pub(crate) fn seal(&self) -> Result<()> {
        // This descriptor names the original directory inode below the mount, not the
        // mounted filesystem root. After crash/unmount, normal writes receive EACCES.
        self.directory
            .set_permissions(fs::Permissions::from_mode(0o0))
            .map_err(io_error("seal private mount underlay"))
    }

    pub(crate) fn path_now(&self) -> Option<PathBuf> {
        platform::durable::path_now(&self.directory)
    }

    #[cfg(test)]
    pub(crate) fn for_test(view: &Path) -> Result<Self> {
        Self::prepare(view)
    }
}

impl Drop for ViewGuard {
    fn drop(&mut self) {
        let _ = self.seal();
    }
}

pub(crate) fn view_path(runtime: &Path) -> Result<PathBuf> {
    Ok(runtime.join("view"))
}

pub(crate) fn helper_view(view: &Path) -> std::ffi::OsString {
    view.as_os_str().to_owned()
}

pub(crate) fn configure_unix_supervisor(command: &mut Command) {
    // launchd kills a finished job's remaining process group. This owned guardian
    // must survive that cleanup long enough to close its exact mount/image.
    command.process_group(0);
    if let Some(launch) = platform::exe::launch() {
        command.arg0(&launch.path);
    }
}

pub(crate) fn configure_unix_arg0(command: &mut Command) {
    if let Some(launch) = platform::exe::launch() {
        command.arg0(&launch.path);
    }
}

pub(crate) fn install_permissions(file: &File, executable: bool) -> Result<()> {
    file.set_permissions(fs::Permissions::from_mode(if executable {
        0o755
    } else {
        0o600
    }))
    .map_err(io_error("protect bundled filesystem provider"))
}

pub(crate) fn install_commit(temporary: &Path, path: &Path) -> Result<()> {
    fs::rename(temporary, path).map_err(io_error("install bundled filesystem provider"))
}

pub(crate) fn verify_socket_dir(socket_dir: &Path) -> Result<()> {
    let meta =
        fs::symlink_metadata(socket_dir).map_err(io_error("verify supervisor socket directory"))?;
    let euid = platform::process::effective_uid();
    if meta.file_type().is_symlink() || !meta.is_dir() || meta.uid() != euid {
        return Err(Error::Invalid(
            "supervisor socket directory failed ownership or symlink check",
        ));
    }
    Ok(())
}

pub(crate) fn protect_socket(socket_path: &Path) {
    let _ = platform::durable::set_mode(socket_path, 0o600);
}
