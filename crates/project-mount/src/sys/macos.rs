//! macOS native encrypted APFS (`hdiutil`) backend for `project-mount` (absorbs `apfs.rs`).
use super::{NativeDetachedRequest, NativeServeRequest, unix_common};
use crate::{
    APFS_MARKER, CONTROL_ACK, Error, Heard, Missing, MountOptions, Provider, Result,
    SessionControl, acknowledge, clean_command, control_process, control_status, detached,
    io_error, listen, requirements, tail_of,
};
use plist::Value;
use std::{
    ffi::OsString,
    fs::{self, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Output, Stdio},
    thread,
    time::Duration,
};

pub(crate) use unix_common::{
    HELPER_NAME, ViewGuard, helper_view, install_commit, install_permissions, protect_socket,
    verify_socket_dir, view_path,
};

pub(crate) const REQUIREMENTS: &str = "macOS with its built-in hdiutil encrypted APFS support";

const MAGIC: &[u8] = b"cozy-encrypted-apfs-sparsebundle-v1\n";
const IMAGE: &str = "project.sparsebundle";
// EOF can arrive during a control probe. A detach pass can then use its initial
// probe, confirmation probe, forced detach and final probe (cl-1377: normal detach waits on hdiutil's exit).
const SHUTDOWN_ACK: Duration = CONTROL_ACK.saturating_mul(5);

#[derive(Clone, Debug, Default)]
pub(crate) struct ProviderExt {
    native: bool,
}

pub(crate) fn install_command(_missing: Missing) -> Option<String> {
    None
}

pub(crate) fn configure_discovered(_directory: &Path, _ext: &mut ProviderExt) -> Result<()> {
    Ok(())
}

pub(crate) fn locate_native() -> Option<PathBuf> {
    let hdiutil = Path::new("/usr/bin/hdiutil");
    hdiutil.is_file().then(|| hdiutil.to_path_buf())
}

pub(crate) fn native_ext_for_path(executable: &Path) -> Option<ProviderExt> {
    fs::canonicalize("/usr/bin/hdiutil")
        .is_ok_and(|native| executable == native)
        .then_some(ProviderExt { native: true })
}

pub(crate) fn is_native(ext: &ProviderExt) -> bool {
    ext.native
}

pub(crate) fn check_version_output(_output: &Output) -> Result<()> {
    Ok(())
}

pub(crate) fn storage_format(ext: &ProviderExt) -> &'static str {
    if ext.native {
        "apple-apfs-encrypted-sparsebundle-v1"
    } else {
        "securefs-lite-v4"
    }
}

pub(crate) fn apply_provider_env(_ext: &ProviderExt, _command: &mut Command) {}

pub(crate) fn validate_create(ext: &ProviderExt) -> Result<()> {
    if !ext.native {
        return Err(Error::Unsupported(
            "macOS project storage requires the native encrypted APFS provider",
        ));
    }
    Ok(())
}

pub(crate) fn create_native(provider: &Provider, backing: &Path, secret: &[u8]) -> Result<()> {
    let image = backing.join(IMAGE);
    let mut command = provider.command("create");
    command
        .args([
            "-size",
            "16t",
            "-type",
            "SPARSEBUNDLE",
            "-fs",
            "Case-sensitive APFS",
            "-nospotlight",
            "-volname",
            "Cozy Project",
            "-encryption",
            "AES-256",
            "-stdinpass",
        ])
        .arg(&image);
    run(
        provider,
        command,
        "create native encrypted image",
        Some(secret),
        None,
    )?;
    encrypted(provider, &image)?;
    let mut marker = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(backing.join(APFS_MARKER))
        .map_err(io_error("write native vault format"))?;
    marker
        .write_all(MAGIC)
        .map_err(io_error("write native vault format"))?;
    marker
        .sync_all()
        .map_err(io_error("persist native vault format"))
}

pub(crate) fn validate_mount_pre_driver(ext: &ProviderExt, _backing: &Path) -> Result<()> {
    if !ext.native {
        return Err(Error::Unsupported(
            "macOS project storage requires the native encrypted APFS provider",
        ));
    }
    Ok(())
}

pub(crate) fn validate_mount_post_driver(
    ext: &ProviderExt,
    backing: &Path,
    options: &MountOptions,
) -> Result<()> {
    if ext.native {
        apfs_validate(backing)?;
        if options.idle_timeout.is_some() {
            return Err(Error::Unsupported(
                "Calcifer manages native APFS idle locking; provider idle timers are not supported",
            ));
        }
        return Ok(());
    }
    if backing.join(APFS_MARKER).exists() {
        return Err(Error::Unsupported(
            "this vault uses native encrypted APFS; select the default macOS provider",
        ));
    }
    if options.read_only && macos_version() < (26, 4) {
        return Err(Error::Unsupported(
            "read-only encrypted views with FSKit require macOS 26.4 or newer",
        ));
    }
    if !backing.join(".config.pb").is_file() {
        return Err(Error::Invalid(
            "the encrypted backing storage has no supported filesystem format marker",
        ));
    }
    Ok(())
}

pub(crate) fn check_driver(ext: &ProviderExt) -> Result<()> {
    if ext.native {
        return Ok(());
    }
    if macos_version() < (15, 4)
        || (!Path::new("/Library/Filesystems/macfuse.fs").exists()
            && !Path::new("/Library/Filesystems/osxfuse.fs").exists())
        || macfuse_version() < (5, 5)
    {
        return Err(Error::DriverMissing(requirements()));
    }
    Ok(())
}

pub(crate) fn configure_supervisor_command(_ext: &ProviderExt, command: &mut Command) {
    unix_common::configure_unix_supervisor(command);
}

pub(crate) fn try_spawn_detached_scoped(
    _ext: &ProviderExt,
    _session: &SessionControl,
    _args: &[OsString],
) -> Result<Option<Child>> {
    Ok(None)
}

pub(crate) fn configure_detached_command(_ext: &ProviderExt, command: &mut Command) {
    unix_common::configure_unix_arg0(command);
}

pub(crate) fn configure_securefs_mount(command: &mut Command) -> Result<()> {
    // FSKit avoids requiring Apple Silicon users to weaken boot policy for a kernel extension.
    command.args(["-o", "backend=fskit"]);
    Ok(())
}

#[cfg(debug_assertions)]
pub(crate) fn debug_readiness(view: &Path, supervisor: u32) {
    let Some(path) = crate::diagnostics_log() else {
        return;
    };
    let Ok(mut file) = OpenOptions::new().append(true).create(true).open(path) else {
        return;
    };
    let _ = writeln!(file, "Unready requested view: {}", view.display());
    if let Ok(bytes) = control_output(clean_command(Path::new("/sbin/mount")), "diagnostic status")
    {
        let _ = file.write_all(&bytes);
    }
    for process in platform::process::tree(supervisor) {
        let mut command = clean_command(Path::new("/bin/ps"));
        command.args([
            "-p",
            &process.birth().pid.to_string(),
            "-o",
            "pid=,pcpu=,state=,wchan=,comm=",
        ]);
        if let Ok(bytes) = control_output(command, "diagnostic process") {
            let _ = file.write_all(&bytes);
        }
    }
}

#[cfg(not(debug_assertions))]
pub(crate) fn debug_readiness(_view: &Path, _supervisor: u32) {}

#[cfg(debug_assertions)]
fn control_output(mut command: Command, operation: &'static str) -> Result<Vec<u8>> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(io_error("read filesystem control output"))?;
    let mut output = child
        .stdout
        .take()
        .ok_or(Error::Invalid("filesystem control output is unavailable"))?;
    let reader = thread::spawn(move || {
        let mut bytes = Vec::new();
        output.read_to_end(&mut bytes).map(|_| bytes)
    });
    let (status, _) = control_process(child, operation, Duration::from_secs(5))?;
    if !status.success() {
        return Err(Error::Invalid("filesystem control output is unavailable"));
    }
    reader
        .join()
        .map_err(|_| Error::Invalid("filesystem control output reader failed"))?
        .map_err(io_error("read filesystem control output"))
}

pub(crate) fn shutdown_ack(ext: &ProviderExt) -> Duration {
    if ext.native {
        SHUTDOWN_ACK
    } else {
        CONTROL_ACK
    }
}

pub(crate) fn is_mounted(_provider: &Provider, view: &Path) -> Result<bool> {
    mounted(view)
}

pub(crate) fn mounted(view: &Path) -> Result<bool> {
    Ok(macos_source(view)?.is_some())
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
    if provider.ext.native {
        return apfs_unmount(provider, view, budget);
    }
    let status = macos_umount(view, false, budget)?;
    if is_mounted(provider, view)? {
        return Err(Error::Busy(view.to_path_buf()));
    }
    if !status.success() {
        return Err(provider.failure("unmount", status));
    }
    Ok(())
}

pub(crate) fn detach_stale(_view: &Path) {}

pub(crate) fn end_left(view: &Path) -> Result<()> {
    macos_umount(view, false, CONTROL_ACK)?;
    if mounted(view)? {
        return Err(Error::Busy(view.to_path_buf()));
    }
    Ok(())
}

pub(crate) fn detach_moved(_view: &Path) {}

pub(crate) fn ender_cleanup(view: &Path, live: bool) {
    if live {
        let _ = macos_umount(view, true, Duration::from_secs(2));
    }
}

#[derive(Default)]
pub(crate) struct MountState {
    native_lease: Option<Lease>,
}

impl MountState {
    pub(crate) fn empty() -> Self {
        Self { native_lease: None }
    }

    pub(crate) fn capture(
        provider: &Provider,
        backing: &Path,
        view: &Path,
        _supervisor_pid: u32,
        _missing_msg: &'static str,
    ) -> Result<(Self, Vec<platform::process::Exact>)> {
        let native_lease = if provider.ext.native {
            Some(Lease::capture(provider, backing, view)?)
        } else {
            None
        };
        Ok((Self { native_lease }, Vec::new()))
    }

    pub(crate) fn view_now(&self, guard: Option<&ViewGuard>) -> Option<PathBuf> {
        guard.and_then(ViewGuard::path_now)
    }

    pub(crate) fn disarm(&mut self) {
        if let Some(lease) = &mut self.native_lease {
            lease.disarm();
        }
    }

    pub(crate) fn is_current(&self, _provider: &Provider, _view: &Path) -> Result<bool> {
        self.native_lease
            .as_ref()
            .map_or(Ok(false), Lease::is_current)
    }

    pub(crate) fn reconcile_dead(&mut self, _provider: &Provider, _view: &Path) -> Result<()> {
        if let Some(lease) = &mut self.native_lease
            && !lease.finish()?
        {
            return Err(Error::StillRunning);
        }
        Ok(())
    }

    pub(crate) fn on_drop(&self) {}
}

#[derive(Default)]
pub(crate) struct ChildIdentity;

impl ChildIdentity {
    pub(crate) fn capture(&mut self, _provider: &Provider, _view: &Path) -> Result<()> {
        Ok(())
    }

    pub(crate) fn is_current(&self, provider: &Provider, view: &Path) -> Result<bool> {
        provider.is_mounted(view)
    }

    pub(crate) fn unmount_if_current(&self, _provider: &Provider, _view: &Path, _budget: Duration) {
    }

    pub(crate) fn cleanup_dead(&self, _view: &Path) {}
}

fn macos_source(view: &Path) -> Result<Option<String>> {
    let view = view
        .parent()
        .and_then(|parent| fs::canonicalize(parent).ok())
        .zip(view.file_name())
        .map_or_else(|| view.to_path_buf(), |(parent, name)| parent.join(name));
    // One `statfs`, not `/sbin/mount`: each request into an encrypted project checks its volume
    // (cl-1111: two processes a request, ~1 s a thumbnail on a Mac).
    Ok(platform::mounts::mount_of(&view)
        .filter(|(on, _)| *on == view)
        .map(|(_, source)| source))
}

fn macos_umount(view: &Path, dead_provider: bool, budget: Duration) -> Result<ExitStatus> {
    let mut command = clean_command(Path::new("/sbin/umount"));
    if dead_provider {
        command.arg("-f");
    }
    command.arg(view);
    control_status(command, "unmount", budget)
}

fn macos_version() -> (u64, u64) {
    static VERSION: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *VERSION.get_or_init(|| {
        let Ok(output) = Command::new("/usr/bin/sw_vers")
            .arg("-productVersion")
            .output()
        else {
            return (0, 0);
        };
        let text = String::from_utf8_lossy(&output.stdout);
        let mut parts = text.trim().split('.').filter_map(|part| part.parse().ok());
        (parts.next().unwrap_or(0), parts.next().unwrap_or(0))
    })
}

fn macfuse_version() -> (u64, u64) {
    let plist = "/Library/Filesystems/macfuse.fs/Contents/Info.plist";
    for key in ["CFBundleShortVersionString", "CFBundleVersion"] {
        let Ok(output) = Command::new("/usr/libexec/PlistBuddy")
            .args(["-c", &format!("Print :{key}"), plist])
            .output()
        else {
            continue;
        };
        if !output.status.success() {
            continue;
        }
        let text = String::from_utf8_lossy(&output.stdout);
        let mut parts = text.trim().split('.').filter_map(|part| part.parse().ok());
        if let Some(major) = parts.next() {
            return (major, parts.next().unwrap_or(0));
        }
    }
    (0, 0)
}

fn apfs_validate(backing: &Path) -> Result<PathBuf> {
    let marker = backing.join(APFS_MARKER);
    if !marker.exists() && backing.join(".config.pb").exists() {
        return Err(Error::Unsupported(
            "this raw securefs vault needs a compatible securefs provider; export decoded project data before changing local storage formats",
        ));
    }

    if fs::metadata(&marker)
        .map_err(io_error("read native vault format"))?
        .len()
        != MAGIC.len() as u64
        || fs::read(marker).map_err(io_error("read native vault format"))? != MAGIC
    {
        return Err(Error::Unsupported(
            "this vault is not a supported native macOS APFS format",
        ));
    }
    let image = backing.join(IMAGE);
    let metadata = fs::symlink_metadata(&image).map_err(io_error("read native encrypted image"))?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(Error::Invalid(
            "the native encrypted image must be a real sparsebundle directory",
        ));
    }
    fs::canonicalize(image).map_err(io_error("find native encrypted image"))
}

fn encrypted(provider: &Provider, image: &Path) -> Result<()> {
    let mut command = provider.command("isencrypted");
    command.arg("-plist").arg(image);
    let value = decode(run(
        provider,
        command,
        "verify image encryption",
        None,
        Some(CONTROL_ACK),
    )?)?;
    let encrypted = value.as_boolean().unwrap_or(false)
        || value.as_dictionary().is_some_and(|dictionary| {
            ["encrypted", "Encrypted", "image-encrypted"]
                .iter()
                .any(|key| dictionary.get(*key).and_then(Value::as_boolean) == Some(true))
        });
    if !encrypted {
        return Err(Error::Invalid(
            "the native image is not encrypted; refusing to expose it as a vault",
        ));
    }
    Ok(())
}

fn decode(bytes: Vec<u8>) -> Result<Value> {
    Value::from_reader(io::Cursor::new(bytes))
        .map_err(|_| Error::Invalid("the native disk-image tool returned an invalid property list"))
}

fn run(
    provider: &Provider,
    mut command: Command,
    operation: &'static str,
    secret: Option<&[u8]>,
    budget: Option<Duration>,
) -> Result<Vec<u8>> {
    // Ensure hdiutil helpers spawned from a detached supervisor never inherit a blocked signal mask.
    platform::process::reset_child_signals(&mut command);
    let mut child = command
        .stdin(if secret.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(io_error("start native disk-image tool"))?;
    // hdiutil's words on a failure, its cause (cl-1049): about the image and its mount point, never a project's file.
    let said = child.stderr.take().map(tail_of);
    if let Some(secret) = secret {
        let mut input = child
            .stdin
            .take()
            .ok_or(Error::Invalid("native image stdin is unavailable"))?;
        // hdiutil's -stdinpass consumes a NUL-terminated single password. In particular,
        // securefs's newline/confirmation framing must never enter this password.
        if let Err(error) = input.write_all(secret).and_then(|_| input.write_all(&[0])) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(io_error("send native image unlock material")(error));
        }
        drop(input);
    }
    let mut output = child
        .stdout
        .take()
        .ok_or(Error::Invalid("native image output is unavailable"))?;
    let reader = thread::spawn(move || {
        let mut bytes = Vec::new();
        output.read_to_end(&mut bytes).map(|_| bytes)
    });
    let status = match (secret.is_some(), budget) {
        (true, _) | (false, None) => {
            // Creating/attaching/normal-detaching sends an OS mutation. Killing its client on a
            // timer can leave a late attachment behind or cut off a flush to a slow external disk
            // (cl-1377); wait on hdiutil's own exit.
            child
                .wait()
                .map_err(io_error("wait for native image mutation"))?
        }
        (false, Some(budget)) => control_process(child, operation, budget)?.0,
    };
    let said = said
        .map(|said| said.join().unwrap_or_default())
        .unwrap_or_default();
    if !status.success() {
        return Err(provider.failure_said(operation, status, &said));
    }
    reader
        .join()
        .map_err(|_| Error::Invalid("native image output reader failed"))?
        .map_err(io_error("read native image output"))
}

fn base_device(value: &Value) -> Option<String> {
    value
        .as_dictionary()?
        .get("system-entities")?
        .as_array()?
        .iter()
        .filter_map(Value::as_dictionary)
        .filter(|entity| {
            entity.get("content-hint").and_then(Value::as_string) == Some("GUID_partition_scheme")
        })
        .filter_map(|entity| entity.get("dev-entry")?.as_string())
        .find(|device| {
            device.strip_prefix("/dev/disk").is_some_and(|suffix| {
                !suffix.is_empty() && suffix.bytes().all(|byte| byte.is_ascii_digit())
            })
        })
        .map(str::to_owned)
}

fn current_device(provider: &Provider, image: &Path) -> Result<Option<String>> {
    let mut command = provider.command("info");
    command.arg("-plist");
    let info = decode(run(
        provider,
        command,
        "read attached native images",
        None,
        Some(CONTROL_ACK),
    )?)?;
    let images = info
        .as_dictionary()
        .and_then(|dictionary| dictionary.get("images"))
        .and_then(Value::as_array)
        .ok_or(Error::Invalid("the native image registry is unavailable"))?;
    for candidate in images {
        let Some(path) = candidate
            .as_dictionary()
            .and_then(|dictionary| dictionary.get("image-path"))
            .and_then(Value::as_string)
        else {
            continue;
        };
        let path = fs::canonicalize(path).unwrap_or_else(|_| PathBuf::from(path));
        if path == image {
            return base_device(candidate).map(Some).ok_or(Error::Invalid(
                "an attached native image has no valid owned device identity",
            ));
        }
    }
    Ok(None)
}

/// Where the image attached as `device` has its volumes mounted now, as the image registry says (it follows
/// a mount point that moved). Picked by the device this lease attached, never by path: another image
/// unlocked at the same folder since is not this one.
fn mount_points(provider: &Provider, device: &str) -> Result<Vec<PathBuf>> {
    let mut command = provider.command("info");
    command.arg("-plist");
    let info = decode(run(
        provider,
        command,
        "read attached native images",
        None,
        Some(CONTROL_ACK),
    )?)?;
    let images = info
        .as_dictionary()
        .and_then(|dictionary| dictionary.get("images"))
        .and_then(Value::as_array)
        .ok_or(Error::Invalid("the native image registry is unavailable"))?;
    let ours = images
        .iter()
        .find(|candidate| base_device(candidate).as_deref() == Some(device));
    Ok(ours
        .and_then(|candidate| {
            candidate
                .as_dictionary()?
                .get("system-entities")?
                .as_array()
        })
        .into_iter()
        .flatten()
        .filter_map(|entity| entity.as_dictionary()?.get("mount-point")?.as_string())
        .map(PathBuf::from)
        .collect())
}

fn apfs_unmount(provider: &Provider, view: &Path, budget: Duration) -> Result<()> {
    // Disk Arbitration can reject an image eject solely because mds monitors its root.
    // A normal kernel unmount releases the volume without forcing an editor's open files.
    // The owned supervisor then detaches the exact image and its key before lock completes.
    let status = macos_umount(view, false, budget)?;
    if provider.is_mounted(view)? {
        return Err(Error::Busy(view.to_path_buf()));
    }
    if !status.success() {
        return Err(provider.failure("unmount encrypted volume", status));
    }
    Ok(())
}

struct Lease {
    provider: Provider,
    image: PathBuf,
    device: Option<String>,
    view: PathBuf,
    volume: Option<String>,
    attached: bool,
}

impl Lease {
    /// Its image's device is read once, as it's attached (`capture`); it can change only with the volume
    /// coming off the view, which the volume's own `statfs` shows. So a check, made on each request into
    /// the project, is that one call: never `hdiutil`, never a process (cl-1111: ~1 s a thumbnail on a Mac).
    fn is_current(&self) -> Result<bool> {
        Ok(self.attached
            && self.device.is_some()
            && self.volume.is_some()
            && macos_source(&self.view)? == self.volume)
    }

    fn capture(provider: &Provider, backing: &Path, view: &Path) -> Result<Self> {
        let image = apfs_validate(backing)?;
        let device = current_device(provider, &image)?.ok_or(Error::Invalid(
            "the mounted image has no owned backing-device identity",
        ))?;
        Ok(Self {
            provider: provider.clone(),
            image,
            device: Some(device),
            view: view.to_owned(),
            volume: Some(macos_source(view)?.ok_or(Error::Invalid(
                "the native image has no mounted volume identity",
            ))?),
            attached: true,
        })
    }

    /// Disarms this lease so dropping it leaves the detached APFS attachment alive (Calcifer
    /// shutdown/restart while the detached supervisor owns the image).
    fn disarm(&mut self) {
        self.attached = false;
    }

    fn finish(&mut self) -> Result<bool> {
        if !self.attached {
            return Ok(true);
        }
        let Some(current) = current_device(&self.provider, &self.image)? else {
            self.attached = false;
            return Ok(true);
        };
        if self
            .device
            .as_ref()
            .is_some_and(|expected| *expected != current)
        {
            self.attached = false;
            return Ok(true);
        }
        // Wait for normal `hdiutil detach` to flush and exit on its own (cl-1377: never replace a
        // slow flush with `umount -f` / `detach -force` after 2 s); only escalate when hdiutil
        // itself exits with an error (e.g. busy or moved mountpoint).
        let mut normal = self.provider.command("detach");
        normal.arg(&current);
        if run(
            &self.provider,
            normal,
            "close owned encrypted image",
            None,
            None,
        )
        .is_err()
            && current_device(&self.provider, &self.image)?.as_deref() == Some(current.as_str())
        {
            // A volume whose mount point moved with its folder (cl-1124: dragged to the Trash) refuses a
            // detach, which unmounts it by Disk Arbitration: the kernel unmounts it where it is now, then
            // the image detaches.
            for point in mount_points(&self.provider, &current)? {
                let _ = macos_umount(&point, true, CONTROL_ACK);
            }
            let mut forced = self.provider.command("detach");
            forced.arg("-force").arg(&current);
            let _ = run(
                &self.provider,
                forced,
                "abort owned encrypted image",
                None,
                Some(CONTROL_ACK),
            );
        }
        let remains =
            current_device(&self.provider, &self.image)?.as_deref() == Some(current.as_str());
        if !remains {
            self.attached = false;
        }
        Ok(!remains)
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        // Device/key release, not elapsed time, completes shutdown. A live native attachment
        // must not survive a successful supervisor exit after its owner has disappeared.
        while !matches!(self.finish(), Ok(true)) {
            thread::sleep(Duration::from_secs(1));
        }
    }
}

fn attach_apfs(
    provider: &Provider,
    backing: &Path,
    view: &Path,
    secret: crate::Zeroizing<Vec<u8>>,
    guard: &ViewGuard,
    read_only: bool,
) -> Result<Lease> {
    let image = apfs_validate(backing)?;
    encrypted(provider, &image)?;
    if current_device(provider, &image)?.is_some() {
        return Err(Error::Invalid(
            "the encrypted image is already attached; close that attachment before unlocking it here",
        ));
    }
    let mut lease = Lease {
        provider: provider.clone(),
        image: image.clone(),
        device: None,
        view: view.to_path_buf(),
        volume: None,
        attached: true,
    };
    let mut command = provider.command("attach");
    command
        .args(["-stdinpass", "-nobrowse", "-noautoopen", "-mountpoint"])
        .arg(view)
        .arg("-plist");
    if read_only {
        command.arg("-readonly");
    }
    command.arg(&image);
    run(
        provider,
        command,
        "attach encrypted image",
        Some(&secret[..43]),
        None,
    )?;
    drop(secret);
    // APFS attach output may name its synthesized container rather than the backing disk.
    // Record identity from the same image registry used for every later ownership check;
    // comparing those two different device identities would skip controller-death cleanup.
    let device = current_device(provider, &image)?.ok_or(Error::Invalid(
        "the native image attached without an owned device identity",
    ))?;
    lease.device = Some(device);
    lease.volume = Some(macos_source(view)?.ok_or(Error::Invalid(
        "the native image has no mounted volume identity",
    ))?);
    guard.seal()?;
    acknowledge()?;
    Ok(lease)
}

pub(crate) fn serve_native(request: NativeServeRequest) -> Result<()> {
    let NativeServeRequest {
        provider,
        backing,
        view,
        secret,
        parent,
        input,
        guard,
        read_only,
    } = request;
    let mut lease = attach_apfs(&provider, &backing, &view, secret, &guard, read_only)?;
    let (heard, _) = listen(input, parent, None)?;
    loop {
        // A volume mounting or unmounting asks whether this one is still mounted: an external eject must
        // also release the image's unlocked kernel attachment.
        match heard.recv() {
            Ok(Heard::Mounts | Heard::Child) if provider.is_mounted(&view)? => continue,
            _ => {}
        }
        while !lease.finish()? {
            thread::sleep(Duration::from_secs(1));
        }
        return Ok(());
    }
}

struct ApfsBackend {
    lease: Lease,
    provider: Provider,
    view: PathBuf,
}

impl detached::DetachedBackend for ApfsBackend {
    fn is_mounted(&mut self) -> Result<bool> {
        self.lease.is_current()
    }

    fn try_unmount(&mut self) -> Result<()> {
        if self.provider.is_mounted(&self.view)? {
            apfs_unmount(&self.provider, &self.view, CONTROL_ACK)?;
        }
        while !self.lease.finish()? {
            thread::sleep(Duration::from_secs(1));
        }
        Ok(())
    }

    fn force_teardown(&mut self) {
        while !matches!(self.lease.finish(), Ok(true)) {
            thread::sleep(Duration::from_secs(1));
        }
    }

    fn check_exited(&mut self) -> Result<bool> {
        Ok(!self.provider.is_mounted(&self.view)?)
    }
}

pub(crate) fn serve_detached_native(request: NativeDetachedRequest) -> Result<()> {
    let NativeDetachedRequest {
        provider,
        backing,
        view,
        secret,
        parent,
        guard,
        read_only,
        listener,
        token_digest,
        idle_timeout_s,
        idle_deadline_ms,
        hard_deadline_ms,
        socket_path,
        record_path,
    } = request;
    let lease = attach_apfs(&provider, &backing, &view, secret, &guard, read_only)?;
    let mut backend = ApfsBackend {
        lease,
        provider,
        view,
    };
    detached::run_detached_loop(
        detached::DetachedLoopConfig {
            listener,
            token_digest,
            parent,
            child_pid: None,
            idle_timeout_s,
            idle_deadline_ms,
            hard_deadline_ms,
            guard,
            socket_path,
            record_path,
            watch_os_exit: true,
        },
        &mut backend,
    )
}
