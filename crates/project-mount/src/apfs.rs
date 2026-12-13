//! Native encrypted macOS storage. Logical project bytes remain the same; the physical image
//! is deliberately Mac-specific and never represented as a portable securefs archive.
use super::*;
use plist::Value;

pub(super) const MARKER: &str = ".cozy-apfs-v1";
const MAGIC: &[u8] = b"cozy-encrypted-apfs-sparsebundle-v1\n";
const IMAGE: &str = "project.sparsebundle";
const NORMAL_DETACH_ACK: Duration = Duration::from_secs(2);
// EOF can arrive during a control probe. A detach pass can then use its initial
// probe, normal detach, confirmation probe, forced detach and final probe.
pub(super) const SHUTDOWN_ACK: Duration = CONTROL_ACK
    .saturating_mul(5)
    .saturating_add(NORMAL_DETACH_ACK);

pub(super) fn validate(backing: &Path) -> Result<PathBuf> {
    let marker = backing.join(MARKER);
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

pub(super) fn create(provider: &Provider, backing: &Path, secret: &[u8]) -> Result<()> {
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
        Duration::from_secs(300),
    )?;
    encrypted(provider, &image)?;
    let mut marker = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(backing.join(MARKER))
        .map_err(io_error("write native vault format"))?;
    marker
        .write_all(MAGIC)
        .map_err(io_error("write native vault format"))?;
    marker
        .sync_all()
        .map_err(io_error("persist native vault format"))
}

fn encrypted(provider: &Provider, image: &Path) -> Result<()> {
    let mut command = provider.command("isencrypted");
    command.arg("-plist").arg(image);
    let value = decode(run(
        provider,
        command,
        "verify image encryption",
        None,
        CONTROL_ACK,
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
    budget: Duration,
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
    let status = if secret.is_some() {
        // Creating/attaching sends an OS mutation. Killing its client on a timer can leave a
        // late attachment behind; retain ownership until it actually completes, then cleanup.
        child
            .wait()
            .map_err(io_error("wait for native image mutation"))?
    } else {
        control_process(child, operation, budget)?.0
    };
    let said = said.map(|said| said.join().unwrap_or_default()).unwrap_or_default();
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
        CONTROL_ACK,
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

/// Where the image attached as `device` has its volumes mounted now, as the image registry says (it follows a mount point that
/// moved). Picked by the device this lease attached, never by path: another image unlocked at the same folder since is not this one.
fn mount_points(provider: &Provider, device: &str) -> Result<Vec<PathBuf>> {
    let mut command = provider.command("info");
    command.arg("-plist");
    let info = decode(run(provider, command, "read attached native images", None, CONTROL_ACK)?)?;
    let images = info
        .as_dictionary()
        .and_then(|dictionary| dictionary.get("images"))
        .and_then(Value::as_array)
        .ok_or(Error::Invalid("the native image registry is unavailable"))?;
    let ours = images.iter().find(|candidate| base_device(candidate).as_deref() == Some(device));
    Ok(ours
        .and_then(|candidate| candidate.as_dictionary()?.get("system-entities")?.as_array())
        .into_iter()
        .flatten()
        .filter_map(|entity| entity.as_dictionary()?.get("mount-point")?.as_string())
        .map(PathBuf::from)
        .collect())
}

pub(super) fn unmount(provider: &Provider, view: &Path, budget: Duration) -> Result<()> {
    // Disk Arbitration can reject an image eject solely because mds monitors its root.
    // A normal kernel unmount releases the volume without forcing an editor's open files.
    // The owned supervisor then detaches the exact image and its key before lock completes.
    let status = unix_unmount(view, false, budget)?;
    if provider.is_mounted(view)? {
        return Err(Error::Busy(view.to_path_buf()));
    }
    if !status.success() {
        return Err(provider.failure("unmount encrypted volume", status));
    }
    Ok(())
}

pub(super) struct Lease {
    provider: Provider,
    image: PathBuf,
    device: Option<String>,
    view: PathBuf,
    volume: Option<String>,
    attached: bool,
}
impl Lease {
    /// Its image's device is read once, as it's attached (`capture`); it can change only with the volume coming off the view, which the
    /// volume's own `statfs` shows. So a check, made on each request into the project, is that one call: never `hdiutil`, never a process
    /// (cl-1111: ~1 s a thumbnail on a Mac).
    pub(super) fn is_current(&self) -> Result<bool> {
        Ok(self.attached
            && self.device.is_some()
            && self.volume.is_some()
            && macos_source(&self.view)? == self.volume)
    }

    pub(super) fn capture(provider: &Provider, backing: &Path, view: &Path) -> Result<Self> {
        let image = validate(backing)?;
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
    pub(super) fn disarm(&mut self) {
        self.attached = false;
    }

    pub(super) fn finish(&mut self) -> Result<bool> {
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
        let mut normal = self.provider.command("detach");
        normal.arg(&current);
        if run(
            &self.provider,
            normal,
            "close owned encrypted image",
            None,
            NORMAL_DETACH_ACK,
        )
        .is_err()
            && current_device(&self.provider, &self.image)?.as_deref() == Some(current.as_str())
        {
            // A volume whose mount point moved with its folder (cl-1124: dragged to the Trash) refuses a detach, which unmounts it by
            // Disk Arbitration: the kernel unmounts it where it is now, then the image detaches.
            for point in mount_points(&self.provider, &current)? {
                let _ = unix_unmount(&point, true, CONTROL_ACK);
            }
            let mut forced = self.provider.command("detach");
            forced.arg("-force").arg(&current);
            let _ = run(
                &self.provider,
                forced,
                "abort owned encrypted image",
                None,
                CONTROL_ACK,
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

pub(super) struct Request {
    pub(super) provider: Provider,
    pub(super) backing: PathBuf,
    pub(super) view: PathBuf,
    pub(super) secret: Zeroizing<Vec<u8>>,
    pub(super) parent: platform::process::Exact,
    pub(super) input: io::Stdin,
    pub(super) guard: ViewGuard,
    pub(super) read_only: bool,
}

pub(super) fn serve(request: Request) -> Result<()> {
    let Request {
        provider,
        backing,
        view,
        secret,
        parent,
        input,
        guard,
        read_only,
    } = request;
    let image = validate(&backing)?;
    encrypted(&provider, &image)?;
    if current_device(&provider, &image)?.is_some() {
        return Err(Error::Invalid(
            "the encrypted image is already attached; close that attachment before unlocking it here",
        ));
    }
    let mut lease = Lease {
        provider: provider.clone(),
        image: image.clone(),
        device: None,
        view: view.clone(),
        volume: None,
        attached: true,
    };
    let mut command = provider.command("attach");
    command
        .args(["-stdinpass", "-nobrowse", "-noautoopen", "-mountpoint"])
        .arg(&view)
        .arg("-plist");
    if read_only {
        command.arg("-readonly");
    }
    command.arg(&image);
    run(
        &provider,
        command,
        "attach encrypted image",
        Some(&secret[..43]),
        STARTUP,
    )?;
    drop(secret);
    // APFS attach output may name its synthesized container rather than the backing disk.
    // Record identity from the same image registry used for every later ownership check;
    // comparing those two different device identities would skip controller-death cleanup.
    let device = current_device(&provider, &image)?.ok_or(Error::Invalid(
        "the native image attached without an owned device identity",
    ))?;
    lease.device = Some(device);
    lease.volume = Some(macos_source(&view)?.ok_or(Error::Invalid(
        "the native image has no mounted volume identity",
    ))?);
    guard.seal()?;
    acknowledge()?;
    let (heard, _) = listen(input, parent, None)?;
    loop {
        // A volume mounting or unmounting asks whether this one is still mounted: an external eject must also release the image's
        // unlocked kernel attachment.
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

pub(super) struct DetachedRequest {
    pub(super) provider: Provider,
    pub(super) backing: PathBuf,
    pub(super) view: PathBuf,
    pub(super) secret: Zeroizing<Vec<u8>>,
    pub(super) parent: platform::process::Exact,
    pub(super) guard: ViewGuard,
    pub(super) read_only: bool,
    pub(super) listener: platform::ipc::LocalListener,
    pub(super) token_digest: [u8; 32],
    pub(super) idle_timeout_s: u64,
    pub(super) idle_deadline_ms: Option<i64>,
    pub(super) hard_deadline_ms: Option<i64>,
    pub(super) socket_path: PathBuf,
    pub(super) record_path: PathBuf,
}

struct ApfsBackend {
    lease: Lease,
    provider: Provider,
    view: PathBuf,
}

impl super::detached::DetachedBackend for ApfsBackend {
    fn is_mounted(&mut self) -> Result<bool> {
        self.lease.is_current()
    }

    fn try_unmount(&mut self) -> Result<()> {
        if self.provider.is_mounted(&self.view)? {
            unmount(&self.provider, &self.view, CONTROL_ACK)?;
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

pub(super) fn serve_detached(request: DetachedRequest) -> Result<()> {
    let DetachedRequest {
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
    let image = validate(&backing)?;
    encrypted(&provider, &image)?;
    if current_device(&provider, &image)?.is_some() {
        return Err(Error::Invalid(
            "the encrypted image is already attached; close that attachment before unlocking it here",
        ));
    }
    let mut lease = Lease {
        provider: provider.clone(),
        image: image.clone(),
        device: None,
        view: view.clone(),
        volume: None,
        attached: true,
    };
    let mut command = provider.command("attach");
    command
        .args(["-stdinpass", "-nobrowse", "-noautoopen", "-mountpoint"])
        .arg(&view)
        .arg("-plist");
    if read_only {
        command.arg("-readonly");
    }
    command.arg(&image);
    run(
        &provider,
        command,
        "attach encrypted image",
        Some(&secret[..43]),
        STARTUP,
    )?;
    drop(secret);
    let device = current_device(&provider, &image)?.ok_or(Error::Invalid(
        "the native image attached without an owned device identity",
    ))?;
    lease.device = Some(device);
    lease.volume = Some(macos_source(&view)?.ok_or(Error::Invalid(
        "the native image has no mounted volume identity",
    ))?);
    guard.seal()?;
    acknowledge()?;
    let mut backend = ApfsBackend {
        lease,
        provider,
        view,
    };
    super::detached::run_detached_loop(
        super::detached::DetachedLoopConfig {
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
