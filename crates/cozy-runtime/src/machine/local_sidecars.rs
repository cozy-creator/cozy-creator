//! Automatic on-demand local GPU sidecar provisioning (`cr-404`, two orthogonal tracks).
//!
//! Regular users install one `cozy` binary and run it. When a local GPU is present
//! (`!gpus.is_empty()`), this module provisions native GPU assets matching **only this host**
//! across two completely independent tracks:
//!
//! 1. **Kernel Sidecars Track (100% `KERNEL_PINS`-driven):**
//!    - Linux / Windows NVIDIA: per-SM CUDA kernel sidecar (`libstrassen_kernels_sm{arch}.so` /
//!      `strassen_kernels_sm{arch}.dll` for the detected local GPU SM arch only).
//!    - macOS Apple Silicon: universal `strassen_kernels_apple.metallib` (`sm = "apple"`).
//!    - Pinned by exact compiled-in `(sha256, schema_hash, url)` inside `strassen_kernels::pins`.
//!      Warm matches (`file_sha256 == pin.sha256` and passing ABI/header probe) perform zero
//!      network calls. Missing or mismatched blobs fetch directly from `pin.url` (honoring
//!      `COZY_DOWNLOAD_URL` mirror override if set), verify `actual_sha256 == pin.sha256`,
//!      validate native/metallib header + `--check-sidecar-abi`, and atomically swap.
//!    - Manual `--strassen` dev overrides are verified for presence + ABI and never overwritten.
//!    - Unpinned local `cargo build` binaries (`!KERNEL_PINS_STRICT`) check presence + ABI only
//!      without hitting GitHub releases, emitting an actionable `cmake --preset sm<SM>` hint.
//!
//! 2. **CUDA Runtime Track:**
//!    - CUDA runtime, cuBLAS, NVRTC and cuDNN libraries from the compiled-in
//!      `(target, "cuda-runtime")` `KERNEL_PINS` bundle, isolated inside `provision_cuda_runtime`. Each package has a folder
//!      named by its digest, which every version of Cozy here uses (`Home::cuda_runtimes`, cr-583).
//!    - NEVER touches `libstrassen_kernels_sm*` or `strassen_kernels_apple.metallib`.
//!
//! - CPU-only hosts: zero downloads and zero network traffic.
//! - Offline / rate-limit / verification failure at boot: logs a clear actionable warning and lets the
//!   machine continue booting. No executor starts on kernels or a cuDNN that then can't work.

use std::{
    collections::BTreeMap,
    fmt, fs, io,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, TryLockError,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant, SystemTime},
};

/// Process-local flag mirroring whether the running Engine permits dev-only unpinned kernel
/// sidecars (`--allow-unpinned-kernels` or an active manual `--strassen` hot-swap), consulted by
/// `device_executor` when deciding whether to fail closed on missing `--sidecar` or pass
/// `--allow-unpinned-kernels` to spawned `gpu-worker` children (`cl-1446`).
static ALLOW_UNPINNED_KERNELS_FOR_EXECUTORS: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_allow_unpinned_kernels_for_executors(allow: bool) {
    ALLOW_UNPINNED_KERNELS_FOR_EXECUTORS.store(allow, Ordering::Release);
}

pub(crate) fn allow_unpinned_kernels_for_executors() -> bool {
    ALLOW_UNPINNED_KERNELS_FOR_EXECUTORS.load(Ordering::Acquire)
}

use platform::{
    paths::Home,
    release::{self, StrassenFileKind, STRASSEN_APPLE_METALLIB},
};

use super::{
    rc_autoupdate::file_sha256,
    receipt::Gpu,
    update::{Paths, Updates},
};

/// Maximum size of a single archive or sidecar download (2 GiB safety cap).
const MAX_DOWNLOAD_BYTES: u64 = 2 << 30;

pub(crate) use ::api::sidecars::{CompletenessReport, GpuBackend, SidecarDirs};
use ::api::sidecars::{
    CUDA_RUNTIME_PIN_SM, ProvisionOptions, ProvisionOutcome, ProvisionStatus, classify_gpu_capabilities,
    cozys_alone, cuda_runtime, cuda_runtimes, kernel_pin_targets_for_backend, kernel_set, pinned_sha, missing_cuda_libs, missing_cuda_runtime,
    parse_schema_hash_hex, resolve_pin_download_url, sidecar_asset_and_local_name,
};
#[cfg(test)]
use ::api::sidecars::parse_sm_arch;
use strassen_kernels::pins::{KernelPinsReport, OwnedKernelPin, current_pins_report, is_valid_sha256_hex};

/// Acquires the single cross-process exclusive file lock (`~/.cozy/sidecars/.install.lock`)
/// serializing all GPU sidecar installs across Engine boot, `SidecarHealer`,
/// `cozy doctor --install-gpu`, and `cozy update --sidecars` (`cl-1370`).
pub(crate) fn acquire_sidecars_lock(home: &Home) -> io::Result<platform::lock::Held> {
    let sidecars_root = home.sidecars();
    fs::create_dir_all(&sidecars_root)?;
    platform::lock::LockFile::new(sidecars_root.join(".install.lock"))
        .lock(platform::lock::Kind::Exclusive)
        .map_err(io::Error::from)
}

/// Machine-readable error returned by local sidecar provisioning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProvisionError {
    pub(crate) code: &'static str,
    pub(crate) message: String,
}

impl ProvisionError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl fmt::Display for ProvisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for ProvisionError {}

/// Summary of a completed local sidecar provisioning pass.
/// Resolved sidecar directory & GPU backend handed to executor environment setup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProvisionedEnv {
    pub(crate) lib_dir: PathBuf,
    /// The package of NVIDIA's libraries, if there is one.
    pub(crate) cuda_runtime: Option<PathBuf>,
    pub(crate) backend: GpuBackend,
    pub(crate) target_os: &'static str,
}

impl ProvisionedEnv {
    /// What an executor of this build starts on. A package in the home stays while this process runs ([`tidy_cuda_runtimes`]).
    fn of(home: &Home, dirs: &SidecarDirs, backend: &GpuBackend, pins: &KernelPinsReport) -> Self {
        let cuda_runtime = cuda_runtime(dirs, release::TARGET, cuda_runtime_pin(pins, release::TARGET).map(|pin| pin.sha256.as_str()));
        if let Some(package) = cuda_runtime.as_ref().filter(|package| package.starts_with(home.cuda_runtimes())) {
            uses(package);
        }
        let kernels = folder_of_kernels(&dirs.all_lib_dirs(), release::TARGET, backend, pins).filter(|_| !allow_unpinned_kernels_for_executors());
        let lib_dir = kernels.map_or_else(|| resolve_active_lib_dir(dirs, release::TARGET, backend), Path::to_path_buf);
        if lib_dir.starts_with(home.kernel_sets()) { uses(&lib_dir); }
        Self { lib_dir, cuda_runtime, backend: backend.clone(), target_os: std::env::consts::OS }
    }
}

/// `package` stays while this process runs ([`tidy`]).
pub(super) fn uses(package: &Path) {
    static USED: Mutex<BTreeMap<PathBuf, platform::lock::Held>> = Mutex::new(BTreeMap::new());
    let mut used = USED.lock().unwrap_or_else(|e| e.into_inner());
    if !used.contains_key(package) {
        match in_use(package).lock(platform::lock::Kind::Shared) {
            Ok(held) => drop(used.insert(package.to_owned(), held)),
            Err(err) => tracing::warn!(target: crate::config::MACHINE, "can't mark {} as used: {err}", package.display()),
        }
    }
}

/// Shared by every engine that uses `package`.
fn in_use(package: &Path) -> platform::lock::LockFile {
    platform::lock::LockFile::new(package.join(::api::sidecars::IN_USE))
}

/// Real on-disk identity of the active local GPU kernel sidecar library (`cl-1446`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ActiveSidecarIdentity {
    pub(crate) path: PathBuf,
    pub(crate) sha256: String,
    pub(crate) schema_hash: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ActiveSidecarStamp {
    path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    ino: u64,
}

impl ActiveSidecarStamp {
    fn read(path: &Path) -> Option<Self> {
        let meta = fs::metadata(path).ok()?;
        #[cfg(unix)]
        let ino = std::os::unix::fs::MetadataExt::ino(&meta);
        Some(Self { path: path.to_path_buf(), len: meta.len(), modified: meta.modified().ok(), #[cfg(unix)] ino })
    }
}

/// Locate the active on-disk kernel sidecar file inside `sidecar_dir` matching `gpus` for `target`.
pub(crate) fn resolve_active_sidecar_file(
    sidecar_dir: &Path,
    gpus: &[Gpu],
    target: &str,
) -> Option<(PathBuf, Option<String>)> {
    if sidecar_dir.as_os_str().is_empty() {
        return None;
    }
    if sidecar_dir.is_file() {
        let sm = strassen_kernels::expected_arch_from_sidecar_filename(sidecar_dir)
            .map(|a| a.as_str().to_owned())
            .or_else(|| (sidecar_dir.file_name().and_then(|n| n.to_str()) == Some(STRASSEN_APPLE_METALLIB)).then(|| "apple".to_owned()));
        return Some((sidecar_dir.to_path_buf(), sm));
    }
    if !sidecar_dir.is_dir() {
        return None;
    }
    let os = if target.contains("windows") { "windows" } else if target.contains("apple") || target.contains("darwin") { "macos" } else { "linux" };
    match detect_gpu_backend(gpus, os)? {
        GpuBackend::Metal => {
            let p = sidecar_dir.join(STRASSEN_APPLE_METALLIB);
            p.is_file().then(|| (p, Some("apple".to_owned())))
        }
        GpuBackend::Cuda(sms) => sms.into_iter().find_map(|sm| {
            let p = sidecar_dir.join(sidecar_asset_and_local_name(target, &sm)?.1);
            p.is_file().then_some((p, Some(sm)))
        }),
    }
}

/// Stamp-keyed cache (`(path, len, mtime, ino)`) for inspecting the active on-disk GPU sidecar.
#[derive(Default)]
pub(crate) struct ActiveSidecarCache {
    cached: Mutex<Option<(ActiveSidecarStamp, ActiveSidecarIdentity)>>,
}

impl ActiveSidecarCache {
    pub(crate) fn clear(&self) {
        *self.cached.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub(crate) fn inspect(&self, sidecar_dir: &Path, gpus: &[Gpu], target: &str) -> Option<ActiveSidecarIdentity> {
        self.inspect_with(
            sidecar_dir, gpus, target,
            strassen_kernels::pins::strict_kernel_pins_enabled(),
            allow_unpinned_kernels_for_executors() || strassen_kernels::pins::allow_unpinned_kernels_active(),
            |sm| strassen_kernels::pins::expected_sha256(target, sm),
            super::binary::probe_strassen_sidecar_schema_hash,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn inspect_with<P, E>(
        &self,
        sidecar_dir: &Path,
        gpus: &[Gpu],
        target: &str,
        strict_pins: bool,
        allow_unpinned: bool,
        expected_pin_sha: E,
        probe_schema: P,
    ) -> Option<ActiveSidecarIdentity>
    where
        E: FnOnce(&str) -> Option<&'static str>,
        P: FnOnce(&Path, &[&Path]) -> Result<Option<String>, String>,
    {
        let (path, sm) = resolve_active_sidecar_file(sidecar_dir, gpus, target)?;
        let stamp = ActiveSidecarStamp::read(&path)?;
        if let Some((cached_stamp, cached_id)) = self.cached.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            if *cached_stamp == stamp {
                return Some(cached_id.clone());
            }
        }
        let sha256 = strassen_kernels::pins::sha256_file(&path).ok()?;
        let is_metal = sm.as_deref() == Some("apple")
            || path.file_name().and_then(|n| n.to_str()) == Some(STRASSEN_APPLE_METALLIB);
        let safe_to_probe = !is_metal
            && (allow_unpinned
                || match sm.as_deref().and_then(expected_pin_sha) {
                    Some(exp) => sha256.eq_ignore_ascii_case(exp),
                    None => !strict_pins,
                });
        let schema_hash = if safe_to_probe {
            probe_schema(&path, &[path.parent().unwrap_or(sidecar_dir)]).ok().flatten()
        } else {
            None
        };
        let id = ActiveSidecarIdentity { path, sha256, schema_hash };
        *self.cached.lock().unwrap_or_else(|e| e.into_inner()) = Some((stamp, id.clone()));
        Some(id)
    }
}

/// What is downloaded for the graphics card, and how far that is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForTheCard {
    pub part: CardPart,
    pub done: u64,
    pub total: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CardPart {
    /// Cozy's own code for this card.
    Kernels,
    /// NVIDIA's libraries, and why they're downloaded.
    Libraries { why: &'static str },
}

impl ForTheCard {
    /// Its row's name, and what it's for, as a person reads them (cl-1761): nobody knows what a kernel is.
    pub fn said(&self) -> (&'static str, &'static str) {
        match self.part {
            CardPart::Kernels => ("Cozy's code for this graphics card", "needed so that this version of Cozy can use this computer's graphics card"),
            CardPart::Libraries { .. } => ("NVIDIA's libraries", "needed once so that this computer's graphics card can be used"),
        }
    }
}

/// In one line, as `cozy machine ls` and a waiting box say it.
impl fmt::Display for ForTheCard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let moved = megabytes(self.done, self.total);
        match &self.part {
            CardPart::Kernels => write!(f, "downloading Cozy's kernels, {moved}"),
            CardPart::Libraries { why } => write!(f, "downloading NVIDIA's libraries, {moved}, because {why}"),
        }
    }
}

/// Told what is downloaded for the graphics card as it moves; None once it's over.
pub(crate) type Downloads = Arc<dyn Fn(Option<ForTheCard>) + Send + Sync>;

/// Abstraction over HTTP fetching for deterministic offline unit tests.
pub(crate) trait Transport {
    /// Brings `url` into `dest`, from the bytes it holds, returning the lowercase hex SHA-256 digest of the whole file.
    fn download_to_file(&self, url: &str, dest: &Path) -> Result<String, ProvisionError>;
}

/// Production HTTP transport: `tensorfs::fetch` on Engine's tokio runtime handle.
struct HttpTransport<'a> {
    runtime: tokio::runtime::Handle,
    /// Told the bytes that are here, of how many, each hundredth of them.
    moved: &'a (dyn Fn(u64, u64) + Sync),
}

impl HttpTransport<'_> {
    fn run_async<F, T>(&self, fut: F) -> Result<T, ProvisionError>
    where
        F: std::future::Future<Output = Result<T, ProvisionError>> + Send,
        T: Send,
    {
        let use_multi_handle = matches!(
            self.runtime.runtime_flavor(),
            tokio::runtime::RuntimeFlavor::MultiThread
        );
        if let Ok(current) = tokio::runtime::Handle::try_current() {
            if use_multi_handle
                && matches!(
                    current.runtime_flavor(),
                    tokio::runtime::RuntimeFlavor::MultiThread
                )
            {
                tokio::task::block_in_place(|| self.runtime.block_on(fut))
            } else {
                std::thread::scope(|s| {
                    s.spawn(|| {
                        let rt = tokio::runtime::Builder::new_current_thread()
                            .enable_all()
                            .build()
                            .map_err(|e| ProvisionError::new("runtime_error", e.to_string()))?;
                        rt.block_on(fut)
                    })
                    .join()
                    .map_err(|_| {
                        ProvisionError::new("runtime_error", "sidecar HTTP thread panicked")
                    })?
                })
            }
        } else if use_multi_handle {
            self.runtime.block_on(fut)
        } else {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| ProvisionError::new("runtime_error", e.to_string()))?;
            rt.block_on(fut)
        }
    }
}

impl Transport for HttpTransport<'_> {
    fn download_to_file(&self, url: &str, dest: &Path) -> Result<String, ProvisionError> {
        let moved = self.moved;
        self.run_async(async move {
            let network = |why: String| ProvisionError::new("network_error", why);
            // Asked once: without a network the machine starts on what it has. The download itself is asked again.
            let total = tensorfs::fetch::length_pinned_now(url).await.map_err(|e| network(e.to_string()))?;
            if total > MAX_DOWNLOAD_BYTES {
                return Err(ProvisionError::new("download_too_large", format!("{url}: {total} of at most {MAX_DOWNLOAD_BYTES} bytes")));
            }
            room(dest, total)?;
            let (step, mut told) = (total.div_ceil(100).max(1), None);
            let (file, sha256) = tensorfs::fetch::get_pinned_into(url, dest, &mut |at| {
                if told.replace(at / step) != Some(at / step) {
                    moved(at, total);
                }
            })
            .await
            .map_err(|why| room(dest, total).err().unwrap_or_else(|| network(why)))?;
            moved(total, total);
            file.sync_all().map_err(|e| {
                // It looks whole until it leaves memory: the next try starts from nothing.
                let _ = fs::remove_file(dest);
                ProvisionError::new("io_error", format!("{}: {e}", dest.display()))
            })?;
            Ok(sha256)
        })
    }
}

/// Refuses a file of `total` bytes that this disk has no room to install: packed, then unpacked, at most 1.75 times that. What is
/// here of it goes, so a full disk isn't kept full.
fn room(part: &Path, total: u64) -> Result<(), ProvisionError> {
    let here = fs::metadata(part).map_or(0, |file| file.len());
    let Some(space) = part.parent().and_then(|dir| platform::durable::space(dir).ok()) else { return Ok(()) };
    let (needed, free) = (total.saturating_mul(11) / 4, space.free.saturating_add(here));
    if free >= needed {
        return Ok(());
    }
    let _ = fs::remove_file(part);
    let gb = |bytes: u64| bytes as f64 / 1e9;
    Err(ProvisionError::new(
        "machine_disk_full",
        format!("this needs {:.1} GB of free disk, and {:.1} GB are free", gb(needed), gb(free)),
    ))
}

/// `pin`'s file, held to its digest. What arrives is kept in `staging_parent` under that digest, so the next try, after a
/// restart too, asks for the rest only.
fn fetch_pin(
    transport: &dyn Transport,
    url: &str,
    pin: &OwnedKernelPin,
    staging_parent: &Path,
) -> Result<PathBuf, ProvisionError> {
    fs::create_dir_all(staging_parent)
        .map_err(|e| ProvisionError::new("io_error", format!("cannot create {}: {e}", staging_parent.display())))?;
    let part = staging_parent.join(part_name(pin));
    let actual_sha = transport.download_to_file(url, &part)?;
    if actual_sha.eq_ignore_ascii_case(&pin.sha256) {
        return Ok(part);
    }
    let _ = fs::remove_file(&part);
    Err(ProvisionError::new(
        "sha256_mismatch",
        format!("{}: downloaded sha256 {actual_sha} does not match compiled-in pin {}", pin.local_name, pin.sha256),
    ))
}

fn part_name(pin: &OwnedKernelPin) -> String {
    format!("{}.part", pin.sha256)
}

/// Where the engine and the doctor stage, each holding the sidecars lock. What a killed start left there goes, but for the
/// bytes of a download this build wants. A build without pins wants none and leaves them to the next one with pins.
fn staging_parent(home: &Home, pins: &KernelPinsReport) -> PathBuf {
    let parent = home.tmp_dir().join("sidecars");
    let pinned: Vec<_> = pins.pins.iter().filter(|pin| is_valid_sha256_hex(&pin.sha256)).map(part_name).collect();
    for entry in fs::read_dir(&parent).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !pinned.contains(&name) && !(pinned.is_empty() && name.ends_with(".part")) {
            let path = entry.path();
            let _ = if path.is_dir() { fs::remove_dir_all(&path) } else { fs::remove_file(&path) };
        }
    }
    parent
}

/// Use the same published targets as manual provisioning.
pub(crate) fn detect_gpu_backend(gpus: &[Gpu], target_os: &str) -> Option<GpuBackend> {
    classify_gpu_capabilities(gpus.iter().map(|g| g.compute_cap.as_str()), target_os).0
}

/// Checks whether all required native sidecars for `(target, backend)` are already installed.
///
/// Splits cleanly into two orthogonal checks:
/// - **CUDA Runtime (`missing_runtime_items`):** Cozy's package of NVIDIA's CUDA and cuDNN libraries.
/// - **Kernel Sidecars (`missing_sm_arches`):** per-SM CUDA sidecars (`sm*`) and macOS
///   `strassen_kernels_apple.metallib` (`apple`), verified against compiled-in `KERNEL_PINS`
///   SHA-256 (when pinned and `!manual_strassen_override`) + ABI/header probes.
pub(crate) fn check_completeness(
    dirs: &SidecarDirs,
    target: &str,
    backend: &GpuBackend,
) -> CompletenessReport {
    check_completeness_for_host(dirs, target, backend, false)
}

pub(crate) fn check_completeness_for_host(
    dirs: &SidecarDirs,
    target: &str,
    backend: &GpuBackend,
    manual_strassen_override: bool,
) -> CompletenessReport {
    let pins = current_pins_report();
    check_completeness_with_pins(
        dirs,
        target,
        backend,
        &pins,
        manual_strassen_override,
        super::binary::check_strassen_sidecar_abi,
        super::binary::check_metallib_header,
    )
}

/// Checks sidecar completeness without running out-of-process ABI probes (used by
/// deterministic offline unit tests with synthetic files).
#[cfg(test)]
pub(crate) fn check_completeness_with(
    dirs: &SidecarDirs,
    target: &str,
    backend: &GpuBackend,
) -> CompletenessReport {
    check_completeness_with_probe(dirs, target, backend, |_, _| Ok(()))
}

/// Checks sidecar completeness with an injectable per-SM CUDA sidecar ABI prober
/// `probe_sidecar_abi(sidecar_path, lib_dirs)`.
pub(crate) fn check_completeness_with_probe<F>(
    dirs: &SidecarDirs,
    target: &str,
    backend: &GpuBackend,
    probe_sidecar_abi: F,
) -> CompletenessReport
where
    F: Fn(&Path, &[&Path]) -> Result<(), String>,
{
    let pins = current_pins_report();
    check_completeness_with_pins(dirs, target, backend, &pins, false, probe_sidecar_abi, |_| Ok(()))
}

/// Full injectable completeness check parameterized by [`KernelPinsReport`],
/// `manual_strassen_override`, and ABI/metallib probes.
pub(crate) fn check_completeness_with_pins<F, M>(
    dirs: &SidecarDirs,
    target: &str,
    backend: &GpuBackend,
    pins: &KernelPinsReport,
    manual_strassen_override: bool,
    probe_sidecar_abi: F,
    check_metallib: M,
) -> CompletenessReport
where
    F: Fn(&Path, &[&Path]) -> Result<(), String>,
    M: Fn(&Path) -> Result<(), String>,
{
    let lib_dirs = dirs.all_lib_dirs();
    let mut missing_sm = Vec::new();

    // Kernel Sidecars Track (CUDA `.so`/`.dll` + macOS `.metallib`), driven by `KERNEL_PINS`.
    let expected_schema_hash = parse_schema_hash_hex(&pins.schema_hash);
    for sm in kernel_pin_targets_for_backend(target, backend) {
        let pin = pins.pins.iter().find(|p| p.target == target && p.sm == sm);
        let local_name = pin
            .map(|p| p.local_name.clone())
            .or_else(|| sidecar_asset_and_local_name(target, &sm).map(|(_, local)| local));
        let Some(local_name) = local_name else {
            continue;
        };
        let is_metal = local_name == STRASSEN_APPLE_METALLIB;
        match find_kernel(&lib_dirs, &local_name, pinned_sha(pins, pin).filter(|_| !manual_strassen_override)) {
            None => missing_sm.push(sm),
            Some(existing_path) => {
                if !manual_strassen_override {
                    let valid_pin = pin.filter(|p| {
                        is_valid_sha256_hex(&p.sha256)
                            && expected_schema_hash == Some(p.schema_hash)
                    });
                    if let Some(pin) = valid_pin {
                        let digest_matches = file_sha256(&existing_path)
                            .ok()
                            .flatten()
                            .is_some_and(|sha| sha.eq_ignore_ascii_case(&pin.sha256));
                        if !digest_matches {
                            tracing::warn!(
                                target: crate::config::MACHINE,
                                sm = %sm,
                                path = %existing_path.display(),
                                "installed kernel sidecar digest does not match compiled-in pin and will be replaced"
                            );
                            missing_sm.push(sm);
                            continue;
                        }
                    } else if pins.strict {
                        tracing::warn!(
                            target: crate::config::MACHINE,
                            sm = %sm,
                            path = %existing_path.display(),
                            "compiled-in strict KERNEL_PINS has no valid pin for required GPU target"
                        );
                        missing_sm.push(sm);
                        continue;
                    }
                }
                let probe_res = if is_metal {
                    check_metallib(&existing_path)
                } else {
                    probe_sidecar_abi(&existing_path, &lib_dirs)
                };
                if let Err(why) = probe_res {
                    tracing::warn!(
                        target: crate::config::MACHINE,
                        sm = %sm,
                        path = %existing_path.display(),
                        "installed kernel sidecar failed verification and will be replaced: {why}"
                    );
                    missing_sm.push(sm);
                }
            }
        }
    }

    // A worker gets one folder, so its kernels lie in one.
    if missing_sm.is_empty() && !manual_strassen_override && kernel_set(pins, target).is_some() && folder_of_kernels(&lib_dirs, target, backend, pins).is_none() {
        missing_sm = kernel_pin_targets_for_backend(target, backend);
    }

    CompletenessReport {
        missing_runtime_items: missing_cuda_runtime(dirs, target),
        missing_sm_arches: missing_sm,
    }
}

/// The first of `dirs` that holds all kernels `backend` needs of `pins`' build, by their digests.
fn folder_of_kernels<'a>(dirs: &[&'a Path], target: &str, backend: &GpuBackend, pins: &KernelPinsReport) -> Option<&'a Path> {
    let sms = kernel_pin_targets_for_backend(target, backend);
    let needed: Option<Vec<_>> = sms.iter().map(|sm| {
        let pin = pins.pins.iter().find(|pin| pin.target == target && pin.sm == *sm)?;
        Some((&pin.local_name, pinned_sha(pins, Some(pin))?))
    }).collect();
    let needed = needed.filter(|needed| !needed.is_empty())?;
    let holds = |dir: &Path| needed.iter().all(|(name, sha256)| file_sha256(&dir.join(name)).ok().flatten().is_some_and(|found| found.eq_ignore_ascii_case(sha256)));
    dirs.iter().copied().find(|dir| holds(dir))
}

/// Whether the CUDA runtime here is another bundle of ours than this build's. It works, so it counts as complete and no job waits for
/// its successor's 0.8 GB: [`provision_local`] fetches that, and the start of a machine without jobs.
fn is_earlier_cuda_runtime(dirs: &SidecarDirs, target: &str, pins: &KernelPinsReport) -> bool {
    let Some(pin) = cuda_runtime_pin(pins, target) else { return false };
    cuda_runtime(dirs, target, Some(&pin.sha256)).is_some_and(|package| !package.ends_with(&pin.sha256))
}

/// The CUDA runtime this build downloads. A build without pins has none.
fn cuda_runtime_pin<'a>(pins: &'a KernelPinsReport, target: &str) -> Option<&'a strassen_kernels::pins::OwnedKernelPin> {
    pins.pins.iter().find(|p| p.target == target && p.sm == CUDA_RUNTIME_PIN_SM && is_valid_sha256_hex(&p.sha256))
}

/// `name` in `dirs`: the file with digest `sha256` where there is one, else the first.
fn find_kernel(dirs: &[&Path], name: &str, sha256: Option<&str>) -> Option<PathBuf> {
    let is = |path: &PathBuf| sha256.is_some_and(|sha256| file_sha256(path).ok().flatten().is_some_and(|found| found.eq_ignore_ascii_case(sha256)));
    dirs.iter().map(|dir| dir.join(name)).find(is).or_else(|| find_existing_file(dirs, name))
}

fn find_existing_file(dirs: &[&Path], name: &str) -> Option<PathBuf> {
    for dir in dirs {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// **Track 1 — Kernel Sidecars (`cr-404`, 100% `KERNEL_PINS`-driven):**
/// Provisions precompiled per-SM CUDA kernel sidecars (`libstrassen_kernels_sm*.so` / `.dll`) and
/// macOS Apple Silicon Metal shader libraries (`strassen_kernels_apple.metallib`) exclusively from
/// the compiled-in content-addressed `KERNEL_PINS` table:
/// - If `manual_strassen_override` is active: checks file presence + ABI/header probe and never
///   overwrites a valid dev hot-swap.
/// - If `kernel_pin(target, sm)` has a valid 64-hex `sha256` and matching `schema_hash`:
///   - Warm match (`file_sha256 == pin.sha256` AND passing ABI/header probe) -> **0 network calls**.
///   - Missing or mismatched -> direct HTTPS GET from `pin.url` (honoring `COZY_DOWNLOAD_URL`
///     mirror override if set), verify `actual_sha256 == pin.sha256`, `chmod 0755`, verify
///     native/metallib header + `check_strassen_sidecar_abi`, backup + atomic swap + cleanup.
/// - Offline / unpinned local `cargo build` (`!pins.strict` or empty `pin.sha256`):
///   checks file presence + ABI/header probe only (never lists or fetches arbitrary GitHub
///   releases; emits an actionable hint to build locally via `cmake --preset sm<SM>`).
#[allow(clippy::too_many_arguments)]
pub(super) fn provision_pinned_kernels_with<PA, CH>(
    target: &str,
    backend: &GpuBackend,
    pins: &KernelPinsReport,
    manual_strassen_override: bool,
    download_url_override: Option<&str>,
    allow_http_loopback: bool,
    dirs: &SidecarDirs,
    staging_parent: &Path,
    transport: &dyn Transport,
    probe_sidecar_abi: PA,
    check_header: CH,
) -> Result<Vec<String>, ProvisionError>
where
    PA: Fn(&Path, &[&Path]) -> Result<(), String>,
    CH: Fn(&Path, &str) -> Result<(), String>,
{
    let required_sms = kernel_pin_targets_for_backend(target, backend);
    if required_sms.is_empty() {
        return Ok(Vec::new());
    }

    let expected_schema_hash = parse_schema_hash_hex(&pins.schema_hash).ok_or_else(|| {
        ProvisionError::new(
            "kernel_pin_invalid",
            format!("unparseable compiled-in schema_hash {:?}", pins.schema_hash),
        )
    })?;
    let all_lib_dirs = dirs.all_lib_dirs();
    let validate_installed = |path: &Path, local_name: &str| -> Result<(), String> {
        if local_name == STRASSEN_APPLE_METALLIB {
            check_header(path, local_name)
        } else {
            probe_sidecar_abi(path, &all_lib_dirs)
        }
    };

    // What lies elsewhere comes from there, so that they're all in one folder.
    let mut pending: Vec<(&OwnedKernelPin, Option<PathBuf>)> = Vec::new();
    for sm in &required_sms {
        let pin = pins.pins.iter().find(|p| p.target == target && p.sm == *sm);
        let local_name = pin
            .map(|p| p.local_name.clone())
            .or_else(|| sidecar_asset_and_local_name(target, sm).map(|(_, local)| local))
            .ok_or_else(|| {
                ProvisionError::new(
                    "unsupported_target",
                    format!("no kernel sidecar mapping for ({target}, {sm})"),
                )
            })?;
        let existing = find_kernel(&all_lib_dirs, &local_name, pinned_sha(pins, pin).filter(|_| !manual_strassen_override));

        if manual_strassen_override {
            match existing {
                Some(path) => {
                    validate_installed(&path, &local_name).map_err(|why| {
                        ProvisionError::new(
                            "sidecar_abi_mismatch",
                            format!(
                                "manual --strassen override is active, but installed {} failed ABI check ({why}); push a matching sidecar via `cozy machine update --strassen <path>`",
                                path.display()
                            ),
                        )
                    })?;
                    continue;
                }
                None => {
                    return Err(ProvisionError::new(
                        "sidecar_abi_mismatch",
                        format!(
                            "manual --strassen override is active, but required kernel sidecar {local_name} is missing"
                        ),
                    ));
                }
            }
        }

        let valid_pin = pin.filter(|p| {
            is_valid_sha256_hex(&p.sha256) && p.schema_hash == expected_schema_hash
        });
        if let Some(pin) = valid_pin {
            let is_metal = pin.local_name == STRASSEN_APPLE_METALLIB;
            if !is_metal && !release::is_exact_cuda_sidecar_filename(&pin.local_name) {
                return Err(ProvisionError::new(
                    "strassen_sidecar_protected",
                    format!("refusing unsafe pinned kernel filename {:?}", pin.local_name),
                ));
            }
            if let Some(ref existing_path) = existing {
                let sha_ok = file_sha256(existing_path)
                    .map_err(|e| {
                        ProvisionError::new(
                            "local_hash_error",
                            format!("cannot hash {}: {e}", existing_path.display()),
                        )
                    })?
                    .is_some_and(|sha| sha.eq_ignore_ascii_case(&pin.sha256));
                if sha_ok && validate_installed(existing_path, &pin.local_name).is_ok() {
                    if existing_path.parent() != Some(dirs.lib_dir.as_path()) {
                        pending.push((pin, Some(existing_path.clone())));
                    }
                    continue;
                }
            }
            pending.push((pin, None));
        } else if pins.strict {
            return Err(ProvisionError::new(
                "kernel_pin_invalid",
                format!(
                    "compiled-in KERNEL_PINS is missing a valid strict pin for ({target}, {sm}) (schema_hash {})",
                    pins.schema_hash
                ),
            ));
        } else {
            // Unpinned local `cargo build`: check file presence + ABI/header only; never hit GitHub.
            let build_hint = if sm == "apple" {
                "build strassen_kernels_apple.metallib locally in crates/strassen-kernels, or install a release `cozy` binary".to_owned()
            } else {
                format!(
                    "build locally via `cmake --preset {sm} && cmake --build --preset {sm}` in crates/strassen-kernels, or install a release `cozy` binary"
                )
            };
            match existing {
                Some(path) => {
                    validate_installed(&path, &local_name).map_err(|why| {
                        ProvisionError::new(
                            "sidecar_abi_mismatch",
                            format!(
                                "unpinned local build: {} failed ABI verification ({why}); {build_hint}",
                                path.display()
                            ),
                        )
                    })?;
                }
                None => {
                    return Err(ProvisionError::new(
                        "unpinned_kernel_missing",
                        format!(
                            "unpinned local build: {local_name} not found in {:?}; {build_hint}",
                            all_lib_dirs
                        ),
                    ));
                }
            }
        }
    }

    if pending.is_empty() || pending.iter().all(|(_, from)| from.is_some()) && folder_of_kernels(&all_lib_dirs, target, backend, pins).is_some() {
        return Ok(Vec::new());
    }

    let staging_dir = create_staging_dir(staging_parent, "pinned-kernels")?;
    let _cleanup = StagingCleanup(staging_dir.clone());

    let mut lib_dir_bufs = vec![staging_dir.clone()];
    for dir in &all_lib_dirs {
        let p = dir.to_path_buf();
        if !lib_dir_bufs.contains(&p) {
            lib_dir_bufs.push(p);
        }
    }
    let probe_lib_dirs: Vec<&Path> = lib_dir_bufs.iter().map(PathBuf::as_path).collect();

    fs::create_dir_all(&dirs.lib_dir).map_err(|e| ProvisionError::new("io_error", format!("{}: {e}", dirs.lib_dir.display())))?;
    let mut laid = Vec::with_capacity(pending.len());
    for (pin, from) in pending {
        let staged = staging_dir.join(&pin.local_name);
        if let Some(from) = from {
            // No link: whoever writes over the other file would change this one.
            fs::copy(&from, &staged).map_err(|e| ProvisionError::new("io_error", format!("{}: {e}", staged.display())))?;
        } else {
        let url = resolve_pin_download_url(pin, download_url_override);
        let loopback_ok = allow_http_loopback
            && (url.starts_with("http://127.0.0.1:")
                || url.starts_with("http://127.0.0.1/")
                || url.starts_with("http://localhost:")
                || url.starts_with("http://localhost/"));
        if !(url.starts_with("https://") || loopback_ok) {
            return Err(ProvisionError::new(
                "kernel_pin_invalid",
                format!("pinned kernel {} URL must use https:// (got {url:?})", pin.local_name),
            ));
        }

        let part = fetch_pin(transport, &url, pin, staging_parent)?;
        fs::rename(&part, &staged)
            .map_err(|e| ProvisionError::new("io_error", format!("{}: {e}", staged.display())))?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            fs::set_permissions(&staged, fs::Permissions::from_mode(0o755)).map_err(|e| {
                ProvisionError::new("io_error", format!("chmod {}: {e}", staged.display()))
            })?;
        }
        check_header(&staged, &pin.local_name).map_err(|why| {
            ProvisionError::new("binary_incompatible", format!("{}: {why}", pin.local_name))
        })?;
        if pin.local_name != STRASSEN_APPLE_METALLIB {
            probe_sidecar_abi(&staged, &probe_lib_dirs).map_err(|why| {
                ProvisionError::new("sidecar_abi_mismatch", format!("{}: {why}", pin.local_name))
            })?;
        }
        laid.push((pin.local_name.clone(), staged));
    }
    for (name, staged) in &laid {
        let target = dirs.lib_dir.join(name);
        platform::durable::place_program(&target, staged).map_err(|e| ProvisionError::new("io_error", format!("{}: {e}", target.display())))?;
    }
    Ok(laid.into_iter().map(|(name, _)| name).collect())
}

/// Verifies that every required GPU kernel sidecar on disk in `dirs` satisfies the active
/// `KERNEL_PINS` contract (exact `sha256` + `schema_hash` when pinned or `pins.strict` and not
/// under an explicit `manual_strassen_override`, plus native/metallib header and ABI check).
/// Fails closed with an explicit [`ProvisionError`] if ANY required GPU kernel is missing,
/// digest-mismatched, or fails verification.
pub(super) fn verify_pinned_kernels_on_disk_with<PA, CH>(
    dirs: &SidecarDirs,
    target: &str,
    backend: &GpuBackend,
    pins: &KernelPinsReport,
    manual_strassen_override: bool,
    probe_sidecar_abi: PA,
    check_header: CH,
) -> Result<(), ProvisionError>
where
    PA: Fn(&Path, &[&Path]) -> Result<(), String>,
    CH: Fn(&Path, &str) -> Result<(), String>,
{
    let required_sms = kernel_pin_targets_for_backend(target, backend);
    if required_sms.is_empty() {
        return Ok(());
    }
    let expected_schema_hash = parse_schema_hash_hex(&pins.schema_hash);
    let lib_dirs = dirs.all_lib_dirs();
    for sm in required_sms {
        let pin = pins.pins.iter().find(|p| p.target == target && p.sm == sm);
        let local_name = pin
            .map(|p| p.local_name.clone())
            .or_else(|| sidecar_asset_and_local_name(target, &sm).map(|(_, local)| local))
            .ok_or_else(|| {
                ProvisionError::new(
                    "unsupported_target",
                    format!("no kernel sidecar mapping for ({target}, {sm})"),
                )
            })?;
        let Some(existing_path) = find_kernel(&lib_dirs, &local_name, pinned_sha(pins, pin).filter(|_| !manual_strassen_override)) else {
            return Err(ProvisionError::new(
                "sidecar_abi_mismatch",
                format!("required kernel sidecar {local_name} for ({target}, {sm}) is missing"),
            ));
        };
        if !manual_strassen_override {
            let valid_pin = pin.filter(|p| {
                is_valid_sha256_hex(&p.sha256) && expected_schema_hash == Some(p.schema_hash)
            });
            if let Some(pin) = valid_pin {
                let actual_sha = file_sha256(&existing_path)
                    .map_err(|e| {
                        ProvisionError::new(
                            "local_hash_error",
                            format!("cannot hash {}: {e}", existing_path.display()),
                        )
                    })?
                    .unwrap_or_default();
                if !actual_sha.eq_ignore_ascii_case(&pin.sha256) {
                    return Err(ProvisionError::new(
                        "sha256_mismatch",
                        format!(
                            "refusing to expose {}: installed {} sha256 {actual_sha} does not match compiled-in pin {}",
                            existing_path.parent().unwrap_or(dirs.lib_dir.as_path()).display(),
                            local_name,
                            pin.sha256
                        ),
                    ));
                }
            } else if pins.strict {
                return Err(ProvisionError::new(
                    "kernel_pin_invalid",
                    format!(
                        "compiled-in strict KERNEL_PINS has no valid pin for ({target}, {sm}) (schema_hash {})",
                        pins.schema_hash
                    ),
                ));
            }
        }
        check_header(&existing_path, &local_name).map_err(|why| {
            ProvisionError::new(
                "binary_incompatible",
                format!("{}: {why}", existing_path.display()),
            )
        })?;
        if local_name != STRASSEN_APPLE_METALLIB {
            probe_sidecar_abi(&existing_path, &lib_dirs).map_err(|why| {
                ProvisionError::new(
                    "sidecar_abi_mismatch",
                    format!("{}: {why}", existing_path.display()),
                )
            })?;
        }
    }
    Ok(())
}

/// Provisions missing/mismatched pinned GPU kernels and verifies the resulting sidecar directory
/// fail-closed: returns `Ok((ProvisionedEnv, installed))` ONLY when every required GPU kernel
/// passes strict digest + header + ABI verification; never returns a directory containing a
/// digest-mismatched pinned blob on failed replacement.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn ensure_boot_pinned_kernels_env_with<PA, CH>(
    target: &str,
    target_os: &'static str,
    backend: &GpuBackend,
    pins: &KernelPinsReport,
    manual_strassen_override: bool,
    download_url_override: Option<&str>,
    allow_http_loopback: bool,
    dirs: &SidecarDirs,
    staging_parent: &Path,
    transport: &dyn Transport,
    probe_sidecar_abi: PA,
    check_header: CH,
) -> Result<(ProvisionedEnv, Vec<String>), ProvisionError>
where
    PA: Fn(&Path, &[&Path]) -> Result<(), String> + Copy,
    CH: Fn(&Path, &str) -> Result<(), String> + Copy,
{
    let installed = if verify_pinned_kernels_on_disk_with(
        dirs,
        target,
        backend,
        pins,
        manual_strassen_override,
        probe_sidecar_abi,
        check_header,
    )
    .is_ok()
    {
        Vec::new()
    } else {
        provision_pinned_kernels_with(
            target,
            backend,
            pins,
            manual_strassen_override,
            download_url_override,
            allow_http_loopback,
            dirs,
            staging_parent,
            transport,
            probe_sidecar_abi,
            check_header,
        )?
    };
    verify_pinned_kernels_on_disk_with(
        dirs,
        target,
        backend,
        pins,
        manual_strassen_override,
        probe_sidecar_abi,
        check_header,
    )?;
    Ok((
        ProvisionedEnv {
            lib_dir: resolve_active_lib_dir(dirs, target, backend),
            cuda_runtime: None,
            backend: backend.clone(),
            target_os,
        },
        installed,
    ))
}

/// Validates a staged kernel file header (`check_metallib_header` for `.metallib`, else
/// `check_native_header`).
pub(super) fn check_kernel_file_header(path: &Path, name: &str) -> Result<(), String> {
    if name == STRASSEN_APPLE_METALLIB {
        super::binary::check_metallib_header(path)
    } else {
        super::binary::check_native_header(path)
    }
}

/// **Track 2 — CUDA runtime libraries:** installs the compiled-in `(target, "cuda-runtime")`
/// `KERNEL_PINS` bundle (CUDA runtime, cuBLAS, NVRTC and cuDNN libraries the kernel sidecars load)
/// into the first of `dirs.cuda_runtimes` when there is none, or when `force` and there is only
/// another bundle. Downloads from `pin.url` (honoring the `COZY_DOWNLOAD_URL` mirror override),
/// verifies `actual_sha256 == pin.sha256`, unpacks with the Strassen archive allowlist beside the
/// bundle's folder, validates each library, then gives it that name. Killed before, it isn't there (cr-583).
///
/// Invariant: NEVER touches `libstrassen_kernels_sm*`, `strassen_kernels_sm*`, or
/// `strassen_kernels_apple.metallib` — those are owned exclusively by Track 1.
#[allow(clippy::too_many_arguments)]
pub(super) fn provision_cuda_runtime<CH>(
    target: &str,
    pins: &KernelPinsReport,
    force: bool,
    download_url_override: Option<&str>,
    allow_http_loopback: bool,
    dirs: &SidecarDirs,
    staging_parent: &Path,
    transport: &dyn Transport,
    check_header: CH,
) -> Result<Vec<String>, ProvisionError>
where
    CH: Fn(&Path, &str) -> Result<(), String>,
{
    let missing = !missing_cuda_runtime(dirs, target).is_empty();
    if !missing && !force {
        return Ok(Vec::new());
    }
    let Some(pin) = pins.pins.iter().find(|p| p.target == target && p.sm == CUDA_RUNTIME_PIN_SM) else {
        if missing {
            return Err(ProvisionError::new(
                "unsupported_target",
                format!("no pinned CUDA runtime bundle exists for target {target:?}"),
            ));
        }
        return Ok(Vec::new());
    };
    if !is_valid_sha256_hex(&pin.sha256) {
        if pins.strict {
            return Err(ProvisionError::new(
                "kernel_pin_invalid",
                format!("compiled-in KERNEL_PINS is missing a valid strict pin for ({target}, {CUDA_RUNTIME_PIN_SM})"),
            ));
        }
        return Err(ProvisionError::new(
            "unpinned_kernel_missing",
            "unpinned local build, which downloads none: install a build of GitHub's (`cozy update --rc`)",
        ));
    }
    if !missing && !is_earlier_cuda_runtime(dirs, target, pins) {
        return Ok(Vec::new());
    }

    let url = resolve_pin_download_url(pin, download_url_override);
    let loopback_ok = allow_http_loopback
        && (url.starts_with("http://127.0.0.1:")
            || url.starts_with("http://127.0.0.1/")
            || url.starts_with("http://localhost:")
            || url.starts_with("http://localhost/"));
    if !(url.starts_with("https://") || loopback_ok) {
        return Err(ProvisionError::new(
            "kernel_pin_invalid",
            format!("pinned CUDA runtime bundle URL must use https:// (got {url:?})"),
        ));
    }

    let archive = fetch_pin(transport, &url, pin, staging_parent)?;
    let place = &dirs.cuda_runtimes[0];
    let io_error = |e: io::Error| ProvisionError::new("io_error", format!("{}: {e}", place.display()));
    let staged = create_staging_dir(place, ".new")?;
    let _cleanup = StagingCleanup(staged.clone());
    let files = release::extract_strassen_archive(&archive, &staged, true).map_err(|e| ProvisionError::new(e.code, e.message))?;
    for file in &files {
        if file.kind == StrassenFileKind::Executable || file.name == STRASSEN_APPLE_METALLIB {
            return Err(ProvisionError::new("binary_incompatible", format!("{}: {} is none of NVIDIA's libraries", pin.local_name, file.name)));
        }
        if file.kind == StrassenFileKind::Library && file.symlink_target.is_none() {
            check_header(&file.path, &file.name).map_err(|why| ProvisionError::new("binary_incompatible", format!("{}: {why}", file.name)))?;
        }
    }
    let lacks = missing_cuda_libs(&staged, target);
    if !lacks.is_empty() {
        return Err(ProvisionError::new("binary_incompatible", format!("{} holds no {}", pin.local_name, lacks.join(", "))));
    }
    put_cuda_runtime(&staged, &place.join(&pin.sha256)).map_err(io_error)?;
    remove_flat_leftovers(dirs, target);
    let _ = fs::remove_file(&archive);
    Ok(files.into_iter().map(|file| file.name).collect())
}

/// Gives the package at `staged`, whose files are all written, the name that makes it count.
fn put_cuda_runtime(staged: &Path, package: &Path) -> io::Result<()> {
    platform::durable::sync_dir(staged)?;
    // It lacks a file, or it would have been used.
    if package.exists() {
        fs::remove_dir_all(package)?;
    }
    fs::rename(staged, package)?;
    Ok(platform::durable::sync_dir(package.parent().unwrap_or(package))?)
}

/// Removes what no start needs, under the sidecars lock: a package that was never finished, and once `pin`'s is here each other one that
/// no engine uses. Not while an update may still be taken back: the earlier program needs its own.
fn tidy_cuda_runtimes(dirs: &SidecarDirs, target: &str, pin: Option<&str>) {
    let ours = pin.filter(|pin| dirs.cuda_runtimes.iter().any(|place| missing_cuda_libs(&place.join(pin), target).is_empty()));
    tidy(&dirs.cuda_runtimes[0], ours);
}

/// The same of the folders in `place`, `ours` being the one that's needed.
fn tidy(place: &Path, ours: Option<&str>) {
    for entry in fs::read_dir(place).into_iter().flatten().flatten() {
        let (path, name) = (entry.path(), entry.file_name().to_string_lossy().into_owned());
        let unfinished = name.starts_with('.');
        let unused = || ours.is_some_and(|ours| name != ours) && matches!(in_use(&path).try_lock(platform::lock::Kind::Exclusive), Ok(Some(_)));
        if !unfinished && !unused() {
            continue;
        }
        // Renamed first, so none is ever there in part.
        let gone = path.with_file_name(format!(".gone-{}", name.trim_start_matches('.')));
        if let Err(err) = fs::rename(&path, &gone).and_then(|()| fs::remove_dir_all(&gone)) {
            tracing::warn!(target: crate::config::MACHINE, "can't remove {}: {err}", path.display());
        }
    }
}

/// What becomes of the package beside this version's kernels, which take cuDNN from there before any other folder.
#[derive(Clone, Copy, PartialEq)]
enum Flat {
    Stays,
    /// This build's own stays for the start that moves it, so an update that is taken back finds it. Another one goes at once:
    /// beside a newer package's folder a process would open libraries of both.
    GoesNext,
    Goes,
}

/// NVIDIA's files beside a version's kernels, where a package lay up to 25 December 2026. A file with its digest came last.
struct Beside {
    dir: PathBuf,
    files: Vec<String>,
    /// If it's whole. Backups only stay from a replacement that was killed: then the files are of two packages.
    digest: Option<String>,
}

impl Beside {
    fn of(dir: &Path, target: &str) -> Self {
        let nvidias = |name: &str| release::classify_strassen_file(name, true).is_ok() && release::classify_strassen_file(name, false).is_err();
        let backup = |name: &str| name.strip_prefix('.').and_then(|name| name.split_once(".prev-")).is_some_and(|(name, _)| nvidias(name));
        let here = fs::read_dir(dir).into_iter().flatten().flatten().map(|entry| entry.file_name().to_string_lossy().into_owned());
        let files: Vec<_> = here.filter(|name| nvidias(name) || backup(name)).collect();
        let digest = fs::read_to_string(dir.join(".cuda-runtime.sha256")).unwrap_or_default().trim().to_owned();
        let whole = is_valid_sha256_hex(&digest) && !files.iter().any(|name| backup(name)) && missing_cuda_libs(dir, target).is_empty();
        Self { dir: dir.to_path_buf(), files, digest: whole.then_some(digest) }
    }

    fn remove(&self) {
        for name in std::iter::once(".cuda-runtime.sha256").chain(self.files.iter().map(String::as_str)) {
            let _ = fs::remove_file(self.dir.join(name));
        }
    }
}

/// A whole package beside the kernels gets its folder here, as links where that's possible, and is never fetched again.
fn move_flat_cuda_runtime(dirs: &SidecarDirs, target: &str, pin: Option<&str>, flat: Flat) {
    let place = &dirs.cuda_runtimes[0];
    let versions = place.parent().and_then(|versions| fs::read_dir(versions).ok()).into_iter().flatten().flatten().map(|entry| entry.path());
    for from in std::iter::once(dirs.lib_dir.clone()).chain(versions.filter(|version| *version != dirs.lib_dir)) {
        let (ours, beside) = (from == dirs.lib_dir, Beside::of(&from, target));
        let Some(digest) = beside.digest.as_deref() else { continue };
        let package = place.join(digest);
        let mut goes = ours && flat != Flat::Stays;
        if (ours || pin == Some(digest) || cuda_runtime(dirs, target, None).is_none()) && !package.exists() {
            let moved = create_staging_dir(place, ".new").map_err(io::Error::other).and_then(|staged| {
                let _cleanup = StagingCleanup(staged.clone());
                beside.files.iter().try_for_each(|name| link_or_copy(&from.join(name), &staged.join(name)))?;
                put_cuda_runtime(&staged, &package)
            });
            if let Err(err) = moved {
                tracing::warn!(target: crate::config::MACHINE, "NVIDIA's libraries can't move to {}: {err}", package.display());
                continue;
            }
            goes &= flat == Flat::Goes || pin != Some(digest);
        }
        if goes {
            beside.remove();
        }
    }
    remove_flat_leftovers(dirs, target);
}

/// Once there is a package, what lies beside the kernels without a folder of its own goes, since they'd take cuDNN from there. Before
/// that it stays, so that every start that can't download one refuses ([`refused_runtime`]).
fn remove_flat_leftovers(dirs: &SidecarDirs, target: &str) {
    let beside = Beside::of(&dirs.lib_dir, target);
    let has_folder = beside.digest.as_ref().is_some_and(|digest| dirs.cuda_runtimes[0].join(digest).exists());
    if !has_folder && cuda_runtime(dirs, target, None).is_some() {
        beside.remove();
    }
}

/// Why no executor may start: a part of a package lies beside the kernels, which would use it, and the whole one can't be downloaded.
/// With none there they look for the computer's own.
fn refused_runtime(dirs: &SidecarDirs, target: &str, pins: &KernelPinsReport, failed: &ProvisionError) -> Option<String> {
    cuda_runtime_pin(pins, target)?;
    let beside = Beside::of(&dirs.lib_dir, target);
    (beside.digest.is_none() && !beside.files.is_empty()).then(|| {
        format!("NVIDIA's libraries on this machine are incomplete, and downloading them failed ({failed}). Run `cozy doctor --install-gpu`.")
    })
}

fn link_or_copy(from: &Path, to: &Path) -> io::Result<()> {
    fs::hard_link(from, to).or_else(|_| match fs::read_link(from) {
        Ok(target) => Ok(platform::durable::symlink(&target, to)?),
        Err(_) => {
            let mut file = fs::File::create_new(to)?;
            io::copy(&mut fs::File::open(from)?, &mut file)?;
            file.sync_all()
        }
    })
}

/// Resolves writable install directories plus read-only search directories for this host.
///
/// Reserves `~/.cozy/sidecars/v<ver>/` strictly for native GPU sidecars on standard user installs
/// (`~/.local/bin/cozy`, legacy `~/.cozy/bin/cozy`, or read-only system directories such as
/// `/usr/local/bin`, `/opt/homebrew/bin`, `Program Files`). Dedicated writable pod/custom prefixes
/// keep `paths.strassen_bin_dir()` / `paths.strassen_lib_dir()`.
pub(super) fn resolve_dirs(paths: &Paths, home: &Home) -> io::Result<SidecarDirs> {
    resolve_dirs_for_version(paths, home, env!("CARGO_PKG_VERSION"))
}

/// Like [`resolve_dirs`], targeting `version` (normalized via `api::sidecars::sidecar_dir_version`
/// so both `0.29.0-dev+g<sha>` and `0.29.0-rc.<N>+g<sha>` map to `v0.29.0-dev`) so engine
/// upgrades stage pinned kernels directly into the candidate binary's versioned sidecar directory.
pub(super) fn resolve_dirs_for_version(
    paths: &Paths,
    home: &Home,
    version: &str,
) -> io::Result<SidecarDirs> {
    if paths.is_fixed() {
        return installed_dirs(paths, home);
    }
    let pkg_version = ::api::sidecars::sidecar_dir_version(version);
    let sidecars_dir = home.sidecars_versioned(&pkg_version);
    let legacy_user_bin = home.root().join("bin");
    let canonical_user_bin = home.binary().parent().map(Path::to_path_buf);
    let primary_bin = paths.strassen_bin_dir();
    let primary_lib = paths.strassen_lib_dir();

    let is_user_bin = primary_bin.as_ref().is_some_and(|bin| {
        *bin == legacy_user_bin
            || canonical_user_bin
                .as_ref()
                .is_some_and(|local| local == bin)
    });
    let primary_writable = !is_user_bin
        && match (&primary_bin, &primary_lib) {
            (Some(bin), Some(lib)) => cozys_alone(lib) && is_dir_writable(bin) && is_dir_writable(lib),
            _ => false,
        };

    let (bin_dir, lib_dir) = if primary_writable {
        (
            primary_bin.clone().unwrap_or_else(|| sidecars_dir.clone()),
            primary_lib.clone().unwrap_or_else(|| sidecars_dir.clone()),
        )
    } else {
        fs::create_dir_all(&sidecars_dir)?;
        (sidecars_dir.clone(), sidecars_dir.clone())
    };

    let mut extra_bin_dirs = Vec::new();
    let mut push_bin = |dir: PathBuf| {
        if dir != bin_dir && !extra_bin_dirs.contains(&dir) && dir.is_dir() {
            extra_bin_dirs.push(dir);
        }
    };
    if let Some(dir) = primary_bin {
        push_bin(dir);
    }
    push_bin(sidecars_dir.clone());
    push_bin(legacy_user_bin.clone());

    let mut extra_lib_dirs = Vec::new();
    let mut push_lib = |dir: PathBuf| {
        if dir != lib_dir && dir != bin_dir && !extra_lib_dirs.contains(&dir) && dir.is_dir() {
            extra_lib_dirs.push(dir);
        }
    };
    if let Some(dir) = primary_lib {
        push_lib(dir);
    }
    push_lib(sidecars_dir);
    push_lib(legacy_user_bin);
    #[cfg(unix)]
    {
        push_lib(PathBuf::from("/usr/local/lib/cozy/strassen"));
        push_lib(PathBuf::from("/usr/local/lib"));
    }
    push_lib(home.root().join("runtime").join("strassen"));

    Ok(SidecarDirs {
        bin_dir,
        lib_dir,
        extra_bin_dirs,
        extra_lib_dirs,
        cuda_runtimes: cuda_runtimes(home),
    })
}

/// The folders beside the program and the image's, none in the home: what a machine that runs as it was started uses (`--fixed-build`).
fn installed_dirs(paths: &Paths, home: &Home) -> io::Result<SidecarDirs> {
    let nowhere = || io::Error::new(io::ErrorKind::NotFound, "this program doesn't know where it's installed");
    Ok(SidecarDirs {
        bin_dir: paths.strassen_bin_dir().ok_or_else(nowhere)?,
        lib_dir: paths.strassen_lib_dir().ok_or_else(nowhere)?,
        extra_bin_dirs: vec![],
        extra_lib_dirs: vec![],
        cuda_runtimes: cuda_runtimes(home).into_iter().filter(|place| *place != home.cuda_runtimes()).collect(),
    })
}

/// What the card needs, all of it installed with the program. Nothing is downloaded, and what lacks is named.
fn installed_env(home: &Home, dirs: &SidecarDirs, backend: &GpuBackend) -> Result<Option<ProvisionedEnv>, String> {
    let found = check_completeness_for_host(dirs, release::TARGET, backend, false);
    if !found.is_complete() || dirs.cuda_runtimes.is_empty() {
        let lacks: Vec<String> = found.missing_sm_arches.iter().map(|sm| format!("kernels for {sm}")).chain(found.missing_runtime_items).collect();
        return Err(format!("this machine was started with --fixed-build, and what it was started from lacks {}", lacks.join(", ")));
    }
    let pins = current_pins_report();
    verify_pinned_kernels_on_disk_with(dirs, release::TARGET, backend, &pins, false, super::binary::check_strassen_sidecar_abi, check_kernel_file_header)
        .map_err(|why| format!("the kernels this machine was started with don't fit it: {why}"))?;
    Ok(Some(ProvisionedEnv::of(home, dirs, backend, &pins)))
}

fn is_dir_writable(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let rand = super::identity::random::<6>()
        .map(|bytes| hex_lower(&bytes))
        .unwrap_or_else(|_| "0".to_owned());
    let probe = dir.join(format!(".cozy-write-probe-{}-{rand}", std::process::id()));
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(file) => {
            drop(file);
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// Finds the best directory holding installed sidecars so executors can locate them reliably.
fn resolve_active_lib_dir(dirs: &SidecarDirs, target: &str, backend: &GpuBackend) -> PathBuf {
    let probe_names: Vec<String> = match backend {
        GpuBackend::Metal => vec![STRASSEN_APPLE_METALLIB.to_owned()],
        GpuBackend::Cuda(sms) => {
            let mut names: Vec<String> = sms
                .iter()
                .filter_map(|sm| sidecar_asset_and_local_name(target, sm).map(|(_, local)| local))
                .collect();
            if target == "x86_64-pc-windows-msvc" {
                names.push("varena.dll".to_owned());
            } else {
                names.push("libvarena.so".to_owned());
            }
            names
        }
    };
    for dir in dirs.all_lib_dirs() {
        if probe_names.iter().any(|name| dir.join(name).is_file()) {
            return dir.to_path_buf();
        }
    }
    dirs.lib_dir.clone()
}

/// `312 of 858 MB`.
fn megabytes(done: u64, total: u64) -> String {
    format!("{} of {} MB", done / 1_000_000, total / 1_000_000)
}

/// Why NVIDIA's libraries are downloaded.
fn why_runtime(missing: &[String]) -> &'static str {
    if missing.is_empty() { "there are newer ones" } else { "they aren't here yet" }
}

/// Entrypoint called during Engine boot after GPU discovery (both local machines and remote rentals).
///
/// - CPU-only hosts (`gpus.is_empty()`): immediate no-op returning `None`.
/// - Acquires the cross-process lock on `~/.cozy/sidecars/.install.lock` (`cl-1370`) so Engine
///   boot, `SidecarHealer`, `cozy doctor --install-gpu`, and `cozy update --sidecars` never race
///   on sidecar swaps.
/// - Warm boot when all required sidecars are already present AND pass ABI checks:
///   returns immediately with zero network calls.
/// - Cold boot or ABI-mismatched boot (missing or ABI-stale per-SM sidecar on local OR rental):
///   downloads, verifies (Sigstore + SHA-256 + `check_strassen_sidecar_abi`),
///   and atomically swaps ONLY missing/incompatible items, invalidating `updates`'s
///   Strassen digest cache on swap.
/// - With `replace_earlier_runtime` an earlier CUDA runtime of ours is replaced too. If that fails it stays, and the next
///   start tries again.
/// - Refuses when only a part of the runtime is here and its download failed ([`refused_runtime`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ensure_on_boot(
    paths: &Paths,
    home: &Home,
    updates: &Arc<Updates>,
    gpus: &[Gpu],
    runtime: &tokio::runtime::Handle,
    rental: bool,
    allow_unpinned_kernels: bool,
    replace_earlier_runtime: bool,
    downloads: &Downloads,
) -> Result<Option<ProvisionedEnv>, String> {
    let Some(backend) = detect_gpu_backend(gpus, std::env::consts::OS) else { return Ok(None) };
    let dirs = match resolve_dirs(paths, home) {
        Ok(dirs) => dirs,
        Err(err) => {
            tracing::warn!(
                target: crate::config::MACHINE,
                "GPU sidecar provisioning skipped (cannot prepare sidecar directory): {err}"
            );
            return Ok(None);
        }
    };

    if paths.is_fixed() {
        set_allow_unpinned_kernels_for_executors(false);
        return installed_env(home, &dirs, &backend);
    }
    let manual_override = updates.has_manual_strassen_override() || allow_unpinned_kernels;
    set_allow_unpinned_kernels_for_executors(manual_override);
    let pins = current_pins_report();
    let dirs = if manual_override { dirs } else { dirs.with_kernels_of(&pins, release::TARGET, home) };

    let _lock = match acquire_sidecars_lock(home) {
        Ok(lock) => lock,
        Err(err) => {
            tracing::warn!(
                target: crate::config::MACHINE,
                "GPU sidecar provisioning skipped (could not acquire sidecars lock): {err}"
            );
            if let Err(verify_err) = verify_pinned_kernels_on_disk_with(
                &dirs,
                release::TARGET,
                &backend,
                &pins,
                manual_override,
                super::binary::check_strassen_sidecar_abi,
                check_kernel_file_header,
            ) {
                tracing::error!(
                    target: crate::config::MACHINE,
                    "failing closed on GPU sidecars after lock failure: {verify_err}"
                );
                return Ok(None);
            }
            return Ok(Some(ProvisionedEnv::of(home, &dirs, &backend, &pins)));
        }
    };

    // Staged there up to 25 December 2026, and what a killed start left stayed.
    let _ = fs::remove_dir_all(paths.update("local-sidecars"));
    let staging_parent = staging_parent(home, &pins);
    let pin = cuda_runtime_pin(&pins, release::TARGET).map(|pin| pin.sha256.as_str());
    if !updates.may_be_taken_back() {
        tidy_cuda_runtimes(&dirs, release::TARGET, pin);
        let set = kernel_set(&pins, release::TARGET).filter(|_| folder_of_kernels(&[&dirs.lib_dir], release::TARGET, &backend, &pins).is_some());
        tidy(&home.kernel_sets(), set.as_deref());
    }
    // A build without pins can't fetch them again. A rental's folder is in the loader's path for every program there.
    let flat = if pin.is_none() { Flat::Stays } else if rental { Flat::Goes } else { Flat::GoesNext };
    move_flat_cuda_runtime(&dirs, release::TARGET, pin, flat);
    let download_url_override = ::api::env::environment()
        .get("COZY_DOWNLOAD_URL")
        .map(String::as_str);

    let initial = check_completeness_for_host(&dirs, release::TARGET, &backend, manual_override);
    let earlier_runtime = is_earlier_cuda_runtime(&dirs, release::TARGET, &pins);
    let replace_runtime = earlier_runtime && replace_earlier_runtime;
    if initial.is_complete() && !replace_runtime {
        if earlier_runtime {
            tracing::info!(
                target: crate::config::MACHINE,
                "an earlier CUDA runtime stays, since a job may wait; `cozy doctor --install-gpu` replaces it"
            );
        }
        return Ok(Some(ProvisionedEnv::of(home, &dirs, &backend, &pins)));
    }

    tracing::info!(
        target: crate::config::MACHINE,
        rental,
        missing_runtime = ?initial.missing_runtime_items,
        missing_sm = ?initial.missing_sm_arches,
        replace_runtime,
        "provisioning missing or incompatible GPU sidecars on demand"
    );

    let mut swapped_any = false;
    let mut kernel_provision_err: Option<ProvisionError> = None;
    let mut refused = None;

    // Track 1: Kernel Sidecars (CUDA `.so`/`.dll` + macOS `.metallib`), 100% `KERNEL_PINS`-driven.
    if !initial.missing_sm_arches.is_empty() {
        let transport = HttpTransport {
            runtime: runtime.clone(),
            moved: &|done, total| downloads(Some(ForTheCard { part: CardPart::Kernels, done, total })),
        };
        match provision_pinned_kernels_with(
            release::TARGET,
            &backend,
            &pins,
            manual_override,
            download_url_override,
            false,
            &dirs,
            &staging_parent,
            &transport,
            super::binary::check_strassen_sidecar_abi,
            check_kernel_file_header,
        ) {
            Ok(installed) if !installed.is_empty() => {
                swapped_any = true;
                tracing::info!(
                    target: crate::config::MACHINE,
                    lib_dir = %dirs.lib_dir.display(),
                    kernel_input_hash = %pins.kernel_input_hash,
                    "provisioned pinned GPU kernel sidecars [{}]",
                    installed.join(", ")
                );
            }
            Ok(_) => {}
            Err(err) => {
                tracing::error!(
                    target: crate::config::MACHINE,
                    "pinned GPU kernel sidecar provisioning failed: {err}"
                );
                kernel_provision_err = Some(err);
            }
        }
    }

    // Track 2: CUDA runtime libraries from the pinned `cuda-runtime` bundle.
    if !initial.missing_runtime_items.is_empty() || replace_runtime {
        let why = why_runtime(&initial.missing_runtime_items);
        let transport = HttpTransport {
            runtime: runtime.clone(),
            moved: &|done, total| {
                downloads(Some(ForTheCard { part: CardPart::Libraries { why }, done, total }));
            },
        };
        match provision_cuda_runtime(
            release::TARGET,
            &pins,
            replace_runtime,
            download_url_override,
            false,
            &dirs,
            &staging_parent,
            &transport,
            check_kernel_file_header,
        ) {
            Ok(installed) if !installed.is_empty() => {
                swapped_any = true;
                tracing::info!(
                    target: crate::config::MACHINE,
                    lib_dir = %dirs.lib_dir.display(),
                    "provisioned pinned CUDA runtime libraries [{}]",
                    installed.join(", ")
                );
            }
            Ok(_) => {}
            Err(err) if initial.missing_runtime_items.is_empty() => {
                tracing::warn!(
                    target: crate::config::MACHINE,
                    "keeping the earlier CUDA runtime until the next start: {err}"
                );
            }
            Err(err) => {
                tracing::warn!(
                    target: crate::config::MACHINE,
                    "NVIDIA's libraries aren't here and can't be downloaded: {err}"
                );
                refused = refused_runtime(&dirs, release::TARGET, &pins, &err);
            }
        }
    }
    downloads(None);

    if swapped_any {
        updates.invalidate_strassen_sha256();
    }
    if let Some(why) = refused {
        return Err(why);
    }

    // Fail closed: NEVER return a sidecar directory containing a missing, digest-mismatched,
    // or unverified pinned kernel sidecar when replacement failed.
    if let Some(err) = kernel_provision_err {
        tracing::error!(
            target: crate::config::MACHINE,
            "refusing to expose unverified GPU sidecar directory {}: {err}",
            dirs.lib_dir.display()
        );
        return Ok(None);
    }
    if let Err(err) = verify_pinned_kernels_on_disk_with(
        &dirs,
        release::TARGET,
        &backend,
        &pins,
        manual_override,
        super::binary::check_strassen_sidecar_abi,
        check_kernel_file_header,
    ) {
        tracing::error!(
            target: crate::config::MACHINE,
            "refusing to expose unverified GPU sidecar directory {}: {err}",
            dirs.lib_dir.display()
        );
        return Ok(None);
    }

    Ok(Some(ProvisionedEnv::of(home, &dirs, &backend, &pins)))
}

/// Explicit on-demand GPU sidecar installer entrypoint called by Calcifer (`POST /v1/sidecars/provision`)
/// on behalf of `cozy doctor --install-gpu`, `cozy doctor --fix`, and `cozy update --sidecars` (`cl-1370`).
///
/// Shares the exact same installer logic, Sigstore + SHA-256 + ABI validation, and exclusive cross-process lock (`~/.cozy/sidecars/.install.lock`) as Engine boot.
pub async fn provision_local(
    home: &Home,
    installed_exe: Option<&Path>,
    opts: &ProvisionOptions,
) -> Result<ProvisionOutcome, ::api::error::Error> {
    let home = home.clone();
    let installed_exe = installed_exe.map(Path::to_path_buf);
    let opts = opts.clone();
    let runtime = tokio::runtime::Handle::current();
    tokio::task::spawn_blocking(move || {
        provision_local_blocking(&home, installed_exe.as_deref(), &opts, runtime)
    })
    .await
    .map_err(|e| {
        ::api::error::Error::new(
            ::api::error::Kind::Internal,
            "sidecar_provision_panicked",
            format!("GPU sidecar provisioning worker failed: {e}"),
        )
    })?
}

fn provision_local_blocking(
    home: &Home,
    installed_exe: Option<&Path>,
    opts: &ProvisionOptions,
    runtime: tokio::runtime::Handle,
) -> Result<ProvisionOutcome, ::api::error::Error> {
    use ::api::error::{Error, Kind};

    let probe = ::api::sidecars::detect_local_gpus();
    let Some(backend) = probe.backend.clone() else {
        if !probe.unsupported_sm_arches.is_empty() {
            return Err(Error::new(
                Kind::Validation,
                "unsupported_gpu_arch",
                format!(
                    "Detected NVIDIA GPU architecture(s) [{}] are not supported by prebuilt Strassen CUDA sidecars (supported: {}).",
                    probe.unsupported_sm_arches.join(", "),
                    ::api::sidecars::published_sms(std::env::consts::OS).join(", ")
                ),
            )
            .remedy("Choose a GPU with a published sidecar for this platform, or use a remote machine.")
            .next("cozy machine rent"));
        }
        return Ok(ProvisionOutcome {
            status: ProvisionStatus::NoGpu,
            backend: None,
            bin_dir: None,
            lib_dir: None,
            installed_items: Vec::new(),
            unavailable_sm_arches: Vec::new(),
            unsupported_sm_arches: Vec::new(),
            note: probe.note.or_else(|| {
                Some(
                    "no local NVIDIA or Apple Silicon GPU detected; GPU sidecars are not needed on CPU-only machines"
                        .to_owned(),
                )
            }),
        });
    };

    let dirs = ::api::sidecars::resolve_dirs(home, installed_exe).map_err(|e| {
        Error::new(
            Kind::Internal,
            "sidecar_dir_unwritable",
            format!("Cannot prepare local GPU sidecar directory: {e}"),
        )
    })?;

    let _lock = acquire_sidecars_lock(home).map_err(|e| {
        Error::new(
            Kind::Internal,
            "sidecar_lock_failed",
            format!("Cannot acquire local GPU sidecar lock: {e}"),
        )
    })?;

    let pins = current_pins_report();
    let dirs = dirs.with_kernels_of(&pins, release::TARGET, home);
    tidy_cuda_runtimes(&dirs, release::TARGET, None);
    // An engine from before the move may still use them there.
    move_flat_cuda_runtime(&dirs, release::TARGET, cuda_runtime_pin(&pins, release::TARGET).map(|pin| pin.sha256.as_str()), Flat::Stays);
    let completeness = check_completeness(&dirs, release::TARGET, &backend);
    let replace_runtime = opts.force || is_earlier_cuda_runtime(&dirs, release::TARGET, &pins);
    if completeness.is_complete() && !replace_runtime {
        return Ok(ProvisionOutcome {
            status: ProvisionStatus::UpToDate,
            backend: Some(backend),
            bin_dir: Some(dirs.bin_dir),
            lib_dir: Some(dirs.lib_dir),
            installed_items: Vec::new(),
            unavailable_sm_arches: Vec::new(),
            unsupported_sm_arches: probe.unsupported_sm_arches,
            note: None,
        });
    }

    let staging_parent = staging_parent(home, &pins);
    let transport = HttpTransport { runtime, moved: &|_, _| {} };
    let download_url_override = ::api::env::environment()
        .get("COZY_DOWNLOAD_URL")
        .map(String::as_str);

    // Track 1: Kernel Sidecars (100% `KERNEL_PINS`-driven).
    let kernel_installed = provision_pinned_kernels_with(
        release::TARGET,
        &backend,
        &pins,
        false,
        download_url_override,
        false,
        &dirs,
        &staging_parent,
        &transport,
        super::binary::check_strassen_sidecar_abi,
        check_kernel_file_header,
    )
    .map_err(provision_error_to_api)?;

    // Track 2: CUDA runtime libraries from the pinned `cuda-runtime` bundle.
    let runtime_installed = provision_cuda_runtime(
        release::TARGET,
        &pins,
        replace_runtime,
        download_url_override,
        false,
        &dirs,
        &staging_parent,
        &transport,
        check_kernel_file_header,
    )
    .map_err(provision_error_to_api)?;

    let mut installed_items = kernel_installed;
    installed_items.extend(runtime_installed);
    let status = if installed_items.is_empty() {
        ProvisionStatus::UpToDate
    } else {
        ProvisionStatus::Installed
    };
    Ok(ProvisionOutcome {
        status,
        backend: Some(backend),
        bin_dir: Some(dirs.bin_dir),
        lib_dir: Some(dirs.lib_dir),
        installed_items,
        unavailable_sm_arches: Vec::new(),
        unsupported_sm_arches: probe.unsupported_sm_arches,
        note: None,
    })
}

fn provision_error_to_api(err: ProvisionError) -> ::api::error::Error {
    use ::api::error::{Error, Kind};
    let kind = match err.code {
        "unsupported_target" | "unpinned_kernel_missing" => Kind::NotFound,
        "unattested"
        | "sha256_mismatch"
        | "binary_incompatible"
        | "sidecar_abi_mismatch"
        | "kernel_pin_invalid"
        | "strassen_sidecar_protected"
        | "strassen_file_refused" => Kind::Validation,
        "io_error" | "swap_backup_failed" | "swap_failed" | "local_hash_error" => Kind::Internal,
        "machine_disk_full" => Kind::Capacity,
        _ => Kind::Unavailable,
    };
    let mut out = Error::new(kind, err.code, err.message);
    if kind == Kind::Unavailable {
        out = out
            .remedy("Check your network connection and try again, or run `cozy doctor --install-gpu` to retry GPU sidecar setup.")
            .next("cozy doctor --install-gpu");
    }
    out
}

/// Cooldown after a failed on-demand sidecar recovery attempt so offline/firewalled hosts do not
/// stall every run against GitHub.
const ON_DEMAND_FAILURE_COOLDOWN: Duration = Duration::from_secs(60);

/// Returns `true` when an executor/runtime error string indicates a missing or ABI-incompatible
/// per-SM CUDA kernel sidecar that can be recovered on demand.
pub(crate) fn is_sidecar_error(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    lower.contains("cozy_kernels_abi_version")
        || lower.contains("kernel_table")
        || lower.contains("sidecar_abi_mismatch")
        || lower.contains("sidecar sha-256 digest mismatch")
        || ((lower.contains("libstrassen_kernels_sm") || lower.contains("strassen_kernels_sm"))
            && (lower.contains("missing")
                || lower.contains("not found")
                || lower.contains("no such file")
                || lower.contains("cannot open")
                || lower.contains("abi")
                || lower.contains("failed to load")))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FileStamp {
    path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
}

#[derive(Default)]
struct HealerState {
    verified_stamps: Vec<FileStamp>,
    last_failed: Option<Instant>,
    last_env: Option<ProvisionedEnv>,
    /// Why the last attempt left nothing an executor can start on ([`ensure_on_boot`]).
    refused: Option<String>,
}

/// Single-flight on-demand / JIT sidecar self-healer used by `gpu_service::Pool` right before
/// spawning a native GPU executor or after a sidecar ABI/missing failure.
pub(crate) struct SidecarHealer {
    paths: Paths,
    home: Home,
    updates: Arc<Updates>,
    gpus: Vec<Gpu>,
    backend: GpuBackend,
    runtime: tokio::runtime::Handle,
    rental: bool,
    allow_unpinned_kernels: bool,
    downloads: Downloads,
    state: Mutex<HealerState>,
}

impl SidecarHealer {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        paths: Paths,
        home: Home,
        updates: Arc<Updates>,
        gpus: Vec<Gpu>,
        runtime: tokio::runtime::Handle,
        rental: bool,
        allow_unpinned_kernels: bool,
        downloads: Downloads,
        refused: Option<String>,
    ) -> Option<Self> {
        let backend = detect_gpu_backend(&gpus, std::env::consts::OS)?;
        Some(Self {
            paths,
            home,
            updates,
            gpus,
            backend,
            runtime,
            rental,
            allow_unpinned_kernels,
            downloads,
            // What the boot just failed to download isn't fetched again at once.
            state: Mutex::new(HealerState { last_failed: refused.as_ref().map(|_| Instant::now()), refused, ..Default::default() }),
        })
    }

    /// Non-blocking read of the last verified sidecar library directory, if any: None while a download holds the state.
    pub(crate) fn cached_lib_dir(&self) -> Option<PathBuf> {
        let guard = match self.state.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        guard.last_env.as_ref().map(|env| env.lib_dir.clone())
    }

    /// Ensures the host's required GPU sidecars are present and ABI-compatible before spawning
    /// a native executor. Fast-paths via `fs::metadata` (~10 µs) when the previously verified
    /// sidecar files on disk are unchanged; otherwise acquires the single-flight lock to probe
    /// and heal on demand.
    ///
    /// Refuses, saying why to the person, where [`ensure_on_boot`] does.
    pub(crate) fn ensure_ready(&self) -> Result<Option<ProvisionedEnv>, String> {
        self.ensure_ready_inner(false).0
    }

    /// Invoked after an executor fails with a sidecar missing/ABI error: invalidates the cached
    /// verification stamps and attempts an immediate single-flight recovery.
    ///
    /// Returns `true` ONLY when missing or ABI-mismatched sidecars were actually healed and now
    /// pass `check_completeness` (returns `false` when offline/failed or nothing needed healing).
    pub(crate) fn heal_after_error(&self, error: &str) -> bool {
        if !is_sidecar_error(error) {
            return false;
        }
        tracing::warn!(
            target: crate::config::MACHINE,
            "detected runtime sidecar failure; attempting on-demand sidecar self-heal: {error}"
        );
        self.ensure_ready_inner(true).1
    }

    fn ensure_ready_inner(&self, force: bool) -> (Result<Option<ProvisionedEnv>, String>, bool) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let manual_override =
            self.updates.has_manual_strassen_override() || self.allow_unpinned_kernels;
        set_allow_unpinned_kernels_for_executors(manual_override);
        let Ok(dirs) = resolve_dirs(&self.paths, &self.home) else {
            return (Ok(None), false);
        };
        let dirs = if manual_override { dirs } else { dirs.with_kernels_of(&current_pins_report(), release::TARGET, &self.home) };
        let current_stamps = collect_sidecar_stamps(&dirs, release::TARGET, &self.backend);

        if !force
            && current_stamps.is_some()
            && !guard.verified_stamps.is_empty()
            && current_stamps.as_deref() == Some(guard.verified_stamps.as_slice())
        {
            return (Ok(guard.last_env.clone()), false);
        }

        if force {
            guard.verified_stamps.clear();
            guard.last_failed = None;
        }

        // Fast check without network if completeness + ABI probe already pass.
        if check_completeness_for_host(&dirs, release::TARGET, &self.backend, manual_override)
            .is_complete()
        {
            if let Some(stamps) = collect_sidecar_stamps(&dirs, release::TARGET, &self.backend) {
                guard.verified_stamps = stamps;
            }
            guard.last_failed = None;
            guard.last_env = Some(ProvisionedEnv::of(&self.home, &dirs, &self.backend, &current_pins_report()));
            return (Ok(guard.last_env.clone()), false);
        }

        if guard.last_failed.is_some_and(|failed_at| failed_at.elapsed() < ON_DEMAND_FAILURE_COOLDOWN) {
            return (guard.refused.clone().map_or_else(|| Ok(guard.last_env.clone()), Err), false);
        }

        // Missing or ABI-mismatched: run full verified download + atomic swap on demand.
        let env = ensure_on_boot(
            &self.paths,
            &self.home,
            &self.updates,
            &self.gpus,
            &self.runtime,
            self.rental,
            self.allow_unpinned_kernels,
            false,
            &self.downloads,
        );
        let post = check_completeness_for_host(
            &dirs,
            release::TARGET,
            &self.backend,
            manual_override,
        );
        let healed = if post.is_complete() {
            if let Some(stamps) = collect_sidecar_stamps(&dirs, release::TARGET, &self.backend) {
                guard.verified_stamps = stamps;
            }
            guard.last_failed = None;
            true
        } else {
            guard.verified_stamps.clear();
            guard.last_failed = Some(Instant::now());
            false
        };
        guard.refused = env.as_ref().err().cloned();
        let safe_env = if post.missing_sm_arches.is_empty() {
            env
        } else {
            // Fail closed: never return or cache a sidecar directory containing a missing,
            // digest-mismatched, or ABI-mismatched kernel sidecar.
            env.map(|_| None)
        };
        guard.last_env = safe_env.clone().ok().flatten();
        (safe_env, healed)
    }
}

fn collect_sidecar_stamps(
    dirs: &SidecarDirs,
    target: &str,
    backend: &GpuBackend,
) -> Option<Vec<FileStamp>> {
    let lib_dirs = dirs.all_lib_dirs();
    let names: Vec<String> = match backend {
        GpuBackend::Metal => vec![STRASSEN_APPLE_METALLIB.to_owned()],
        GpuBackend::Cuda(arches) => arches
            .iter()
            .filter_map(|sm| sidecar_asset_and_local_name(target, sm).map(|(_, local)| local))
            .collect(),
    };
    if names.is_empty() {
        return None;
    }
    let mut stamps = Vec::with_capacity(names.len());
    for name in names {
        let path = find_existing_file(&lib_dirs, &name)?;
        let meta = fs::metadata(&path).ok()?;
        stamps.push(FileStamp {
            path,
            len: meta.len(),
            modified: meta.modified().ok(),
        });
    }
    Some(stamps)
}

/// Prepends the verified provisioned sidecar directory onto the OS dynamic loader search path
/// (`LD_LIBRARY_PATH` on Linux, `DYLD_LIBRARY_PATH` on macOS, `PATH` on Windows) using the single
/// process environment snapshot (`api::env::environment`). The sidecar path itself passes to
/// executors on argv (`--sidecar` / `--metallib`), never via `STRASSEN_SIDECAR_PATH` (`cl-1379`).
pub(crate) fn apply_executor_env(
    env: &mut BTreeMap<String, String>,
    provisioned: &ProvisionedEnv,
) {
    apply_executor_env_inner(env, provisioned, ::api::env::environment());
}

/// Refreshes the OS dynamic loader search path with a newly healed sidecar directory.
pub(crate) fn apply_executor_env_refresh(
    env: &mut BTreeMap<String, String>,
    provisioned: &ProvisionedEnv,
) {
    apply_executor_env_inner(env, provisioned, ::api::env::environment());
}

#[cfg(test)]
pub(crate) fn apply_executor_env_with(
    env: &mut BTreeMap<String, String>,
    provisioned: &ProvisionedEnv,
    host_env: &BTreeMap<String, String>,
) {
    apply_executor_env_inner(env, provisioned, host_env);
}

fn apply_executor_env_inner(
    env: &mut BTreeMap<String, String>,
    provisioned: &ProvisionedEnv,
    host_env: &BTreeMap<String, String>,
) {
    if provisioned.lib_dir.as_os_str().is_empty() {
        return;
    }
    let is_windows = provisioned.target_os == "windows";

    let (loader_var, sep) = match provisioned.target_os {
        "windows" => ("PATH", ';'),
        "macos" => ("DYLD_LIBRARY_PATH", ':'),
        _ => ("LD_LIBRARY_PATH", ':'),
    };
    let existing = if is_windows {
        env.iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(loader_var))
            .map(|(_, v)| v.clone())
            .or_else(|| {
                host_env
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(loader_var))
                    .map(|(_, v)| v.clone())
            })
    } else {
        env.get(loader_var)
            .cloned()
            .or_else(|| host_env.get(loader_var).cloned())
    };

    // The kernels look for NVIDIA's libraries beside themselves, then here.
    let dirs = provisioned.cuda_runtime.iter().chain([&provisioned.lib_dir]);
    let updated = dirs.fold(existing, |path, dir| Some(prepend_search_path(&dir.to_string_lossy(), path.as_deref(), sep, is_windows))).unwrap_or_default();
    if is_windows {
        if let Some(old_key) = env
            .keys()
            .find(|k| k.eq_ignore_ascii_case(loader_var))
            .cloned()
        {
            env.remove(&old_key);
        }
    }
    env.insert(loader_var.to_owned(), updated);
}

fn prepend_search_path(dir: &str, existing: Option<&str>, sep: char, case_insensitive: bool) -> String {
    let mut parts: Vec<&str> = vec![dir];
    if let Some(raw) = existing {
        for entry in raw.split(sep).filter(|s| !s.is_empty()) {
            let dup = if case_insensitive {
                entry.eq_ignore_ascii_case(dir)
            } else {
                entry == dir
            };
            if !dup {
                parts.push(entry);
            }
        }
    }
    parts.join(&sep.to_string())
}

fn create_staging_dir(parent: &Path, prefix: &str) -> Result<PathBuf, ProvisionError> {
    let rand_suffix = super::identity::random::<8>()
        .map(|bytes| hex_lower(&bytes))
        .unwrap_or_else(|_| format!("{}", std::process::id()));
    let dir = parent.join(format!("{prefix}-{rand_suffix}"));
    fs::create_dir_all(&dir).map_err(|e| {
        ProvisionError::new("io_error", format!("cannot create {}: {e}", dir.display()))
    })?;
    Ok(dir)
}

struct StagingCleanup(PathBuf);

impl Drop for StagingCleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest as _, Sha256};
    use std::io::{BufRead as _, Write as _};
    use std::sync::Mutex;

    fn sha256_bytes(data: &[u8]) -> String {
        hex_lower(&Sha256::digest(data))
    }

    fn fake_gpu(compute_cap: &str) -> Gpu {
        Gpu {
            device_index: 0,
            device_name: "Test GPU".to_owned(),
            device_uuid: "GPU-0000".to_owned(),
            driver_version: "580.88".to_owned(),
            memory_bytes: 24 << 30,
            pci_bus_id: "0000:01:00.0".to_owned(),
            compute_cap: compute_cap.to_owned(),
            memory_class: "discrete".to_owned(),
        }
    }

    fn make_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let cursor = io::Cursor::new(Vec::new());
        let mut zw = zip::ZipWriter::new(cursor);
        for (name, bytes) in entries {
            // Without the time of day the same entries have the same digest.
            zw.start_file(*name, zip::write::SimpleFileOptions::default().last_modified_time(zip::DateTime::default()))
                .unwrap();
            zw.write_all(bytes).unwrap();
        }
        zw.finish().unwrap().into_inner()
    }

    /// Without the last one a package still counts as whole.
    const CUDA_FILES: [&str; 6] = ["libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13", "libcudnn.so.9", "libcudnn_engines_tensor_ir.so.9", "libcudnn_ops.so.9"];

    /// A package of NVIDIA's libraries as it lies here once it's installed.
    fn put_package(dirs: &SidecarDirs, digest: &str, target: &str) -> PathBuf {
        let package = dirs.cuda_runtimes[0].join(digest);
        fs::create_dir_all(&package).unwrap();
        for lib in missing_cuda_libs(&package, target) {
            fs::write(package.join(lib), digest).unwrap();
        }
        package
    }

    struct MockTransport {
        blobs: Mutex<BTreeMap<String, Result<Vec<u8>, ProvisionError>>>,
        downloaded_urls: Arc<Mutex<Vec<String>>>,
    }

    impl MockTransport {
        fn new() -> Self {
            Self {
                blobs: Mutex::new(BTreeMap::new()),
                downloaded_urls: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn set_blob(&self, url: impl Into<String>, bytes: Vec<u8>) {
            self.blobs.lock().unwrap().insert(url.into(), Ok(bytes));
        }

        fn downloads(&self) -> Vec<String> {
            self.downloaded_urls.lock().unwrap().clone()
        }
    }

    impl Transport for MockTransport {
        fn download_to_file(&self, url: &str, dest: &Path) -> Result<String, ProvisionError> {
            self.downloaded_urls.lock().unwrap().push(url.to_owned());
            let bytes = match self.blobs.lock().unwrap().get(url) {
                Some(Ok(bytes)) => bytes.clone(),
                Some(Err(err)) => return Err(err.clone()),
                None => {
                    return Err(ProvisionError::new(
                        "http_error",
                        format!("unexpected download URL: {url}"),
                    ));
                }
            };
            fs::write(dest, &bytes)
                .map_err(|e| ProvisionError::new("io_error", e.to_string()))?;
            Ok(sha256_bytes(&bytes))
        }
    }

    #[test]
    fn sm_arch_parsing_handles_dotted_suffixed_prefixed_and_empty_inputs() {
        assert_eq!(parse_sm_arch("8.0").as_deref(), Some("sm80"));
        assert_eq!(parse_sm_arch("8.6").as_deref(), Some("sm86"));
        assert_eq!(parse_sm_arch("8.9").as_deref(), Some("sm89"));
        assert_eq!(parse_sm_arch("9.0").as_deref(), Some("sm90"));
        assert_eq!(parse_sm_arch("9.0a").as_deref(), Some("sm90"));
        assert_eq!(parse_sm_arch("10.0").as_deref(), Some("sm100"));
        assert_eq!(parse_sm_arch("10.0a").as_deref(), Some("sm100"));
        assert_eq!(parse_sm_arch("10.3a").as_deref(), Some("sm103"));
        assert_eq!(parse_sm_arch("12.0").as_deref(), Some("sm120"));
        assert_eq!(parse_sm_arch("12.1").as_deref(), Some("sm121"));
        assert_eq!(parse_sm_arch("sm89").as_deref(), Some("sm89"));
        assert_eq!(parse_sm_arch("SM_120").as_deref(), Some("sm120"));
        assert_eq!(parse_sm_arch("90a").as_deref(), Some("sm90"));

        // Invalid / non-CUDA / traversal inputs return None.
        for bad in ["", "   ", "apple9", "apple", "cpu", "0.0", "8.99", "8.9.1", "../sm89", "abc"]
        {
            assert_eq!(parse_sm_arch(bad), None, "expected None for {bad:?}");
        }

        // CPU-only (empty GPU list) -> None (zero sidecar work).
        assert_eq!(detect_gpu_backend(&[], "linux"), None);
        assert_eq!(detect_gpu_backend(&[], "windows"), None);
        assert_eq!(detect_gpu_backend(&[], "macos"), None);

        // Multi-GPU mixed SM deduplicates and sorts cleanly.
        let mixed = vec![fake_gpu("12.0"), fake_gpu("8.9"), fake_gpu("12.0")];
        assert_eq!(
            detect_gpu_backend(&mixed, "linux"),
            Some(GpuBackend::Cuda(vec!["sm120".into(), "sm89".into()]))
        );

        // Apple Silicon -> Metal.
        assert_eq!(
            detect_gpu_backend(&[fake_gpu("apple9")], "macos"),
            Some(GpuBackend::Metal)
        );
    }

    #[test]
    fn completeness_check_detects_missing_sidecar_vs_missing_cuda_runtime_vs_complete_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let bin_dir = tmp.path().join("bin");
        let lib_dir = tmp.path().join("lib");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();
        let dirs = SidecarDirs {
            bin_dir: bin_dir.clone(),
            lib_dir: lib_dir.clone(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
            cuda_runtimes: vec![lib_dir.join("cuda-runtime")],
        };
        let backend = GpuBackend::Cuda(vec!["sm89".into()]);

        // Empty dir -> missing CUDA runtime libs AND missing sm89 sidecar (no standalone gpu-worker).
        let r0 = check_completeness_with(&dirs, "x86_64-unknown-linux-gnu", &backend);
        assert!(!r0.is_complete());
        assert!(!r0.missing_runtime_items.contains(&"gpu-worker".to_owned()));
        assert!(!r0.missing_runtime_items.contains(&"libvarena.so".to_owned()));
        assert!(r0.missing_runtime_items.contains(&"libcudnn.so.9".to_owned()));
        assert_eq!(r0.missing_sm_arches, vec!["sm89".to_owned()]);

        // A CUDA runtime WITHOUT libcudnn.so.9, plus sm89 sidecar.
        let package = put_package(&dirs, &"a".repeat(64), "x86_64-unknown-linux-gnu");
        fs::remove_file(package.join("libcudnn.so.9")).unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm89.so"), b"sm89").unwrap();
        let r1 = check_completeness_with(&dirs, "x86_64-unknown-linux-gnu", &backend);
        assert!(!r1.is_complete());
        assert_eq!(r1.missing_runtime_items, missing_cuda_libs(Path::new(""), "x86_64-unknown-linux-gnu"));
        assert!(r1.missing_sm_arches.is_empty());

        fs::write(package.join("libcudnn.so.9"), b"lib").unwrap();
        let r2 = check_completeness_with(&dirs, "x86_64-unknown-linux-gnu", &backend);
        assert!(r2.is_complete(), "expected complete, got {r2:?}");

        // Remove only libstrassen_kernels_sm89.so -> runtime complete, sm89 missing!
        fs::remove_file(lib_dir.join("libstrassen_kernels_sm89.so")).unwrap();
        let r3 = check_completeness_with(&dirs, "x86_64-unknown-linux-gnu", &backend);
        assert!(!r3.is_complete());
        assert!(r3.missing_runtime_items.is_empty());
        assert_eq!(r3.missing_sm_arches, vec!["sm89".to_owned()]);

        // macOS Apple Silicon requires only the metallib (no standalone gpu-worker).
        let mac_tmp = tempfile::tempdir().unwrap();
        let mac_dirs = SidecarDirs {
            bin_dir: mac_tmp.path().to_path_buf(),
            lib_dir: mac_tmp.path().to_path_buf(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
            cuda_runtimes: vec![mac_tmp.path().join("cuda-runtime")],
        };
        let mac_r0 = check_completeness_with(&mac_dirs, "aarch64-apple-darwin", &GpuBackend::Metal);
        assert!(!mac_r0.is_complete());
        assert!(mac_r0.missing_runtime_items.is_empty());
        assert_eq!(mac_r0.missing_sm_arches, vec!["apple".to_owned()]);
        assert!(mac_r0
            .missing_summary("aarch64-apple-darwin")
            .contains(&STRASSEN_APPLE_METALLIB.to_owned()));
        fs::write(mac_tmp.path().join(STRASSEN_APPLE_METALLIB), b"MTLB").unwrap();
        assert!(
            check_completeness_with(&mac_dirs, "aarch64-apple-darwin", &GpuBackend::Metal).is_complete()
        );
    }

    fn runtime_pins(target: &str, url: &str, sha256: String) -> KernelPinsReport {
        KernelPinsReport {
            abi_version: 3,
            schema_hash: "0x00000000000000aa".into(),
            kernel_input_hash: "1234".into(),
            strict: true,
            pins: vec![strassen_kernels::pins::OwnedKernelPin {
                target: target.into(),
                os: "linux".into(),
                arch: "x86_64".into(),
                sm: CUDA_RUNTIME_PIN_SM.into(),
                local_name: "cuda-runtime.tar.gz".into(),
                asset_name: "cuda-runtime-1234.tar.gz".into(),
                sha256,
                schema_hash: 0xaa,
                kernel_input_hash: "1234".into(),
                url: url.into(),
            }],
        }
    }

    #[test]
    fn cuda_runtime_pin_installs_verifies_and_never_touches_kernel_sidecars() {
        let tmp = tempfile::tempdir().unwrap();
        let bin_dir = tmp.path().join("bin");
        let lib_dir = tmp.path().join("lib");
        let staging_parent = tmp.path().join("staging");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();
        let dirs = SidecarDirs {
            bin_dir: bin_dir.clone(),
            lib_dir: lib_dir.clone(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
            cuda_runtimes: vec![lib_dir.join("cuda-runtime")],
        };
        let target = "x86_64-unknown-linux-gnu";
        let backend = GpuBackend::Cuda(vec!["sm89".into()]);
        let bundle = make_zip(&[
            ("libcudart.so.13", b"new-libcudart"),
            ("libcublas.so.13", b"new-libcublas"),
            ("libcublasLt.so.13", b"new-libcublasLt"),
            ("libcudnn.so.9", b"new-libcudnn"),
            ("libcudnn_engines_tensor_ir.so.9", b"new-tensor-ir"),
            ("LICENSE-cudnn.txt", b"NVIDIA's terms"),
        ]);
        let url = "https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-1234/cuda-runtime-1234.tar.gz";
        let pins_for = |sha256: String| runtime_pins(target, url, sha256);
        let pins = pins_for(sha256_bytes(&bundle));
        let place = dirs.cuda_runtimes[0].clone();
        let here = || fs::read_dir(&place).into_iter().flatten().flatten().map(|entry| entry.file_name().into_string().unwrap()).collect::<Vec<_>>();
        fs::write(lib_dir.join("libvarena.so"), b"existing-varena").unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm89.so"), b"pinned-sm89-untouched").unwrap();
        let run = |pins: &KernelPinsReport, force: bool, transport: &MockTransport| {
            provision_cuda_runtime(
                target,
                pins,
                force,
                None,
                false,
                &dirs,
                &staging_parent,
                transport,
                |_, _| Ok(()),
            )
        };

        // 1. A bundle whose SHA-256 differs from the pin is refused before it gets a folder.
        let tampered = MockTransport::new();
        tampered.set_blob(url, b"TAMPERED".to_vec());
        assert_eq!(run(&pins, false, &tampered).unwrap_err().code, "sha256_mismatch");
        assert!(here().is_empty());

        // 2. Offline download errors propagate and leave none either.
        let offline = MockTransport::new();
        assert_eq!(run(&pins, false, &offline).unwrap_err().code, "http_error");
        assert!(here().is_empty());

        // 3. A refused library leaves no folder, nor anything staged.
        let refused = MockTransport::new();
        refused.set_blob(url, bundle.clone());
        let err = provision_cuda_runtime(
            target,
            &pins,
            false,
            None,
            false,
            &dirs,
            &staging_parent,
            &refused,
            |_, _| Err("invalid ELF header".into()),
        )
        .unwrap_err();
        assert_eq!(err.code, "binary_incompatible");
        assert!(here().is_empty());
        // Only the verified bundle stays, so the next try doesn't download it again.
        let left: Vec<_> = fs::read_dir(&staging_parent).unwrap().flatten().map(|entry| entry.file_name()).collect();
        assert_eq!(left, [part_name(&pins.pins[0]).as_str()]);

        // 4. The verified bundle installs only runtime libraries with their licences, in the folder named by its digest.
        let ok = MockTransport::new();
        ok.set_blob(url, bundle.clone());
        let installed = run(&pins, false, &ok).unwrap();
        assert!(installed.contains(&"libcudart.so.13".to_owned()));
        assert_eq!(here(), [pins.pins[0].sha256.as_str()]);
        let package = place.join(&pins.pins[0].sha256);
        assert_eq!(fs::read(package.join("libcudart.so.13")).unwrap(), b"new-libcudart");
        assert_eq!(fs::read(package.join("LICENSE-cudnn.txt")).unwrap(), b"NVIDIA's terms");
        assert_eq!(fs::read(lib_dir.join("libvarena.so")).unwrap(), b"existing-varena");
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm89.so")).unwrap(),
            b"pinned-sm89-untouched"
        );
        assert_eq!(ok.downloads(), vec![url.to_owned()]);
        assert!(check_completeness_with(&dirs, target, &backend).missing_runtime_items.is_empty());

        // 5. Complete, and forced with the same digest: ZERO network calls.
        let quiet = MockTransport::new();
        assert!(run(&pins, false, &quiet).unwrap().is_empty());
        assert!(run(&pins, true, &quiet).unwrap().is_empty());
        assert!(quiet.downloads().is_empty());

        // 6. Against a newer pin the bundle still counts as complete, so no executor's start downloads the newer one.
        let newer = make_zip(&[
            ("libcudart.so.13", b"newer-libcudart"),
            ("libcublas.so.13", b"newer-libcublas"),
            ("libcublasLt.so.13", b"newer-libcublasLt"),
            ("libcudnn.so.9", b"newer-libcudnn"),
            ("libcudnn_engines_tensor_ir.so.9", b"newer-tensor-ir"),
        ]);
        let newer_pins = pins_for(sha256_bytes(&newer));
        let upgrade = MockTransport::new();
        upgrade.set_blob(url, newer.clone());
        assert!(!is_earlier_cuda_runtime(&dirs, target, &pins));
        assert!(is_earlier_cuda_runtime(&dirs, target, &newer_pins));
        let report = check_completeness_with_pins(&dirs, target, &backend, &newer_pins, false, |_, _| Ok(()), |_| Ok(()));
        assert!(report.missing_runtime_items.is_empty());
        assert!(run(&newer_pins, false, &upgrade).unwrap().is_empty());
        assert!(upgrade.downloads().is_empty());

        // 7. The newer one comes when asked for; the earlier one stays beside it.
        assert_eq!(run(&newer_pins, true, &MockTransport::new()).unwrap_err().code, "http_error");
        assert_eq!(cuda_runtime(&dirs, target, Some(&newer_pins.pins[0].sha256)), Some(package.clone()));
        let installed = run(&newer_pins, true, &upgrade).unwrap();
        assert!(installed.contains(&"libcudnn.so.9".to_owned()));
        let newer_package = place.join(&newer_pins.pins[0].sha256);
        assert_eq!(fs::read(newer_package.join("libcudart.so.13")).unwrap(), b"newer-libcudart");
        assert_eq!(cuda_runtime(&dirs, target, Some(&newer_pins.pins[0].sha256)), Some(newer_package));
        assert_eq!(cuda_runtime(&dirs, target, Some(&pins.pins[0].sha256)), Some(package));
        assert!(!is_earlier_cuda_runtime(&dirs, target, &newer_pins));
    }

    /// The process is killed with half of the bundle here. The next one asks for the rest, holds the whole to its pin and installs it.
    #[test]
    fn a_killed_download_goes_on_at_the_next_start() {
        let tmp = tempfile::tempdir().unwrap();
        let home = Home::under(tmp.path());
        let noise: Vec<u8> = (0..40_000_u32).flat_map(|n| Sha256::digest(n.to_le_bytes())).collect();
        let bundle = make_zip(&[
            ("libcudart.so.13", &noise),
            ("libcublas.so.13", b"new"),
            ("libcublasLt.so.13", b"new"),
            ("libcudnn.so.9", b"new"),
            ("libcudnn_engines_tensor_ir.so.9", b"new"),
        ]);
        let (total, half, sha256) = (bundle.len(), bundle.len() / 2, sha256_bytes(&bundle));
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", server.local_addr().unwrap());
        let ranges = Arc::new(Mutex::new(Vec::<String>::new()));
        let asked = ranges.clone();
        std::thread::spawn(move || {
            for socket in server.incoming() {
                let (mut socket, asked, bundle) = (socket.unwrap(), asked.clone(), bundle.clone());
                std::thread::spawn(move || {
                    let head: Vec<String> = io::BufReader::new(&socket).lines().map_while(Result::ok).take_while(|line| !line.is_empty()).collect();
                    let range = head.iter().find_map(|line| line.to_ascii_lowercase().strip_prefix("range: bytes=").map(str::to_owned)).unwrap_or_default();
                    asked.lock().unwrap().push(range.clone());
                    let (from, through) = range.split_once('-').unwrap_or(("0", ""));
                    let from: usize = from.parse().unwrap();
                    let end = through.parse::<usize>().map_or(total, |through| through + 1);
                    let status = if range.is_empty() { "200 OK".into() } else { format!("206 Partial Content\r\nContent-Range: bytes {from}-{}/{total}", end - 1) };
                    let _ = write!(socket, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", end - from);
                    let sent = if range.is_empty() { half } else { end };
                    let _ = socket.write_all(&bundle[from..sent]);
                    // The first one gets half and then nothing, until it's killed.
                    let _ = io::Read::read(&mut socket, &mut [0]);
                });
            }
        });
        let start = || {
            let mut start = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "machine::local_sidecars::tests::a_start_that_downloads", "--ignored", "--nocapture"])
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .spawn()
                .unwrap();
            serde_json::to_writer(start.stdin.take().unwrap(), &(tmp.path(), &origin, &sha256)).unwrap();
            start
        };

        let staging = home.tmp_dir().join("sidecars");
        let part = staging.join(format!("{sha256}.part"));
        let mut first = start();
        while fs::metadata(&part).map_or(0, |part| part.len()) < half as u64 {
            assert_eq!(first.try_wait().unwrap(), None, "it ended by itself");
            std::thread::sleep(Duration::from_millis(5));
        }
        first.kill().unwrap();
        first.wait().unwrap();
        assert_eq!(std::mem::take(&mut *ranges.lock().unwrap()), ["0-0", ""]);
        // A start killed while it unpacked leaves this.
        fs::create_dir_all(tmp.path().join("cuda-runtime/.new-0123456789abcdef")).unwrap();

        let second = start().wait_with_output().unwrap();
        let said = String::from_utf8_lossy(&second.stdout).into_owned();
        assert!(second.status.success() && said.contains("1 passed"), "{said}");
        assert!(said.contains(&format!("first {half} of {total}")), "{said}");
        assert_eq!(*ranges.lock().unwrap(), ["0-0".to_owned(), format!("{half}-")]);
        let packages: Vec<_> = fs::read_dir(tmp.path().join("cuda-runtime")).unwrap().flatten().map(|entry| entry.path()).collect();
        assert_eq!(packages, [tmp.path().join("cuda-runtime").join(&sha256)]);
        assert_eq!(fs::read(packages[0].join("libcudart.so.13")).unwrap(), noise);
        assert_eq!(fs::read_dir(&staging).unwrap().count(), 0);
    }

    /// A part that can't be finished would keep a full disk full at every start.
    #[test]
    fn a_part_goes_when_the_disk_has_no_room_for_the_rest() {
        let tmp = tempfile::tempdir().unwrap();
        let part = tmp.path().join("some.part");
        fs::write(&part, b"some").unwrap();
        room(&part, 1000).unwrap();
        assert!(part.exists());
        let why = room(&part, platform::durable::space(tmp.path()).unwrap().total).unwrap_err();
        assert_eq!(why.code, "machine_disk_full");
        assert!(!part.exists());
    }

    #[ignore = "run by a_killed_download_goes_on_at_the_next_start"]
    #[test]
    fn a_start_that_downloads() {
        let (dir, origin, sha256): (PathBuf, String, String) = serde_json::from_reader(io::stdin()).unwrap();
        tensorfs::fetch::declare_local([&origin]).unwrap();
        let (dirs, target) = (version(&dir, "own"), "x86_64-unknown-linux-gnu");
        let pins = runtime_pins(target, &format!("{origin}/cuda-runtime.tar.gz"), sha256);
        let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        let first = std::sync::Once::new();
        let transport = HttpTransport {
            runtime: runtime.handle().clone(),
            moved: &|done, total| first.call_once(|| println!("first {done} of {total}")),
        };
        let staging = staging_parent(&Home::under(&dir), &pins);
        tidy_cuda_runtimes(&dirs, target, None);
        provision_cuda_runtime(target, &pins, false, None, true, &dirs, &staging, &transport, |_, _| Ok(())).unwrap();
    }

    /// One version's own folder under `home`, with the packages all of them share.
    fn version(home: &Path, name: &str) -> SidecarDirs {
        let own = home.join(name);
        fs::create_dir_all(&own).unwrap();
        SidecarDirs { bin_dir: own.clone(), lib_dir: own, extra_bin_dirs: vec![], extra_lib_dirs: vec![], cuda_runtimes: vec![home.join("cuda-runtime")] }
    }

    const RUNTIME_URL: &str = "https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-1234/cuda-runtime-1234.tar.gz";

    fn bundle(says: &str) -> Vec<u8> {
        make_zip(&CUDA_FILES.map(|name| (name, says.as_bytes())))
    }

    /// What a start does for NVIDIA's libraries, with a package whose files all hold `says`.
    fn start_with(dirs: &SidecarDirs, says: &str, force: bool, transport: &MockTransport) -> KernelPinsReport {
        start_as(Flat::GoesNext, dirs, says, force, transport)
    }

    fn start_as(flat: Flat, dirs: &SidecarDirs, says: &str, force: bool, transport: &MockTransport) -> KernelPinsReport {
        transport.set_blob(RUNTIME_URL, bundle(says));
        let (pins, installed) = try_start(flat, dirs, says, force, transport);
        installed.unwrap();
        pins
    }

    fn try_start(flat: Flat, dirs: &SidecarDirs, says: &str, force: bool, transport: &MockTransport) -> (KernelPinsReport, Result<Vec<String>, ProvisionError>) {
        let target = "x86_64-unknown-linux-gnu";
        let pins = runtime_pins(target, RUNTIME_URL, sha256_bytes(&bundle(says)));
        tidy_cuda_runtimes(dirs, target, Some(&pins.pins[0].sha256));
        move_flat_cuda_runtime(dirs, target, Some(&pins.pins[0].sha256), flat);
        let staging = dirs.cuda_runtimes[0].with_file_name("staging");
        let installed = provision_cuda_runtime(target, &pins, force, None, false, dirs, &staging, transport, |_, _| Ok(()));
        (pins, installed)
    }

    fn put_flat(dirs: &SidecarDirs, says: &str, libs: &[&str]) {
        for lib in libs {
            fs::write(dirs.lib_dir.join(lib), says).unwrap();
        }
        fs::write(dirs.lib_dir.join("libstrassen_kernels_sm89.so"), "kernels").unwrap();
        fs::write(dirs.lib_dir.join(".cuda-runtime.sha256"), says.repeat(64)).unwrap();
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut names: Vec<_> = fs::read_dir(dir).into_iter().flatten().flatten().map(|entry| entry.file_name().into_string().unwrap()).collect();
        names.sort();
        names
    }

    /// Killed before each write, copy, rename, link, new folder, removal and sync of its own: on a computer with none, with an earlier
    /// one, with one or a part of one beside the kernels, on a rental also on another disk. The next start has a whole package, and
    /// nothing else is left.
    #[cfg(target_os = "linux")]
    #[ignore = "needs strace"]
    #[test]
    fn a_package_is_whole_wherever_its_install_is_killed() {
        // strace counts each thread's calls, so with `openat` it would only kill the program while that starts.
        let changes = ["write", "copy_file_range", "rename", "renameat2", "linkat", "symlinkat", "mkdir", "unlink", "unlinkat", "rmdir", "fsync"];
        for (before, change) in ["none", "earlier", "flat", "part", "rental"].into_iter().flat_map(|before| changes.map(|change| (before, change))) {
            for nth in 1.. {
                let (tmp, disk) = (tempfile::tempdir().unwrap(), tempfile::tempdir_in("/dev/shm").unwrap());
                let own = if before == "rental" { disk.path().join("own") } else { tmp.path().join("own") };
                let dirs = version(tmp.path(), own.to_str().unwrap());
                match before {
                    "earlier" => drop(start_with(&dirs, "a", false, &MockTransport::new())),
                    "flat" | "rental" => put_flat(&dirs, "a", &CUDA_FILES),
                    "part" => put_flat(&dirs, "a", &CUDA_FILES[..4]),
                    _ => {}
                }
                let mut start = std::process::Command::new("strace")
                    .args(["-f", "-qq", "-o", "/dev/null", "-e", &format!("inject={change}:signal=KILL:when={nth}")])
                    .arg(std::env::current_exe().unwrap())
                    .args(["--exact", "machine::local_sidecars::tests::a_start_that_replaces", "--ignored", "--nocapture"])
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::piped())
                    .spawn()
                    .unwrap();
                // One killed before it reads this has closed the pipe.
                let _ = serde_json::to_writer(start.stdin.take().unwrap(), &(tmp.path(), &own, before == "rental"));
                let done = String::from_utf8_lossy(&start.wait_with_output().unwrap().stdout).contains("1 passed");

                let at = format!("{before}, killed before {change} {nth}");
                let pins = start_with(&dirs, "b", false, &MockTransport::new());
                let package = cuda_runtime(&dirs, "x86_64-unknown-linux-gnu", Some(&pins.pins[0].sha256)).unwrap();
                let says = CUDA_FILES.map(|name| fs::read_to_string(package.join(name)).unwrap_or_default());
                assert!(says == ["a"; 6] || says == ["b"; 6], "{at}: {says:?}");
                assert!(names(&dirs.cuda_runtimes[0]).iter().all(|name| !name.starts_with('.')), "{at}");
                let beside = names(&dirs.lib_dir);
                assert!(beside.iter().all(|name| name.contains("strassen")), "{at}: {beside:?}");
                if done {
                    println!("{before}, {change}: {} points", nth - 1);
                    break;
                }
            }
        }
    }

    #[ignore = "run by a_package_is_whole_wherever_its_install_is_killed"]
    #[test]
    fn a_start_that_replaces() {
        let (dir, own, rental): (PathBuf, String, bool) = serde_json::from_reader(io::stdin()).unwrap();
        start_as(if rental { Flat::Goes } else { Flat::GoesNext }, &version(&dir, &own), "b", true, &MockTransport::new());
    }

    /// Every version here uses the package with its digest. One that nobody names any more goes once no engine uses it.
    #[test]
    fn versions_share_a_package_and_the_last_user_lets_it_go() {
        let tmp = tempfile::tempdir().unwrap();
        let (first, second, third) = (version(tmp.path(), "v1"), version(tmp.path(), "v2"), version(tmp.path(), "v3"));
        let (online, quiet) = (MockTransport::new(), MockTransport::new());
        let digest = |pins: KernelPinsReport| pins.pins[0].sha256.clone();
        let a = digest(start_with(&first, "a", false, &online));
        assert_eq!(online.downloads().len(), 1);
        start_with(&second, "a", true, &quiet);
        assert!(quiet.downloads().is_empty());

        // An update may be taken back, so the start that fetches the next one keeps the earlier.
        let used = in_use(&first.cuda_runtimes[0].join(&a)).lock(platform::lock::Kind::Shared).unwrap();
        let b = digest(start_with(&third, "b", true, &online));
        let mut both = [a.clone(), b.clone()];
        both.sort();
        assert_eq!(names(&third.cuda_runtimes[0]), both);
        start_with(&third, "b", true, &quiet);
        assert_eq!(names(&third.cuda_runtimes[0]), both, "an engine uses it");
        drop(used);
        start_with(&third, "b", true, &quiet);
        assert_eq!(names(&third.cuda_runtimes[0]), [b]);
        assert!(quiet.downloads().is_empty());
    }

    /// Up to 25 December 2026 a package lay beside each version's kernels. A whole one moves; one that a kill or cr-538 left in part goes
    /// once there is another.
    #[test]
    fn a_package_beside_the_kernels_moves_or_is_fetched_again() {
        let target = "x86_64-unknown-linux-gnu";
        for state in ["whole", "this build's", "another version's", "one part short", "half replaced"] {
            let tmp = tempfile::tempdir().unwrap();
            let (dirs, earlier) = (version(tmp.path(), "v2"), version(tmp.path(), "v1"));
            let from = if state == "another version's" { &earlier } else { &dirs };
            put_flat(from, "a", &CUDA_FILES[..if state == "one part short" { 4 } else { 6 }]);
            if state == "half replaced" {
                fs::write(dirs.lib_dir.join(".libcudnn.so.9.prev-0123"), "0").unwrap();
            }
            if state == "this build's" {
                fs::write(dirs.lib_dir.join(".cuda-runtime.sha256"), sha256_bytes(&bundle("b"))).unwrap();
            }
            let whole = !["one part short", "half replaced"].contains(&state);
            // No start without internet runs on a part, and each says why.
            for _ in 0..if whole { 0 } else { 2 } {
                let (pins, failed) = try_start(Flat::GoesNext, &dirs, "b", false, &MockTransport::new());
                let failed = failed.unwrap_err();
                let refused = refused_runtime(&dirs, target, &pins, &failed).unwrap();
                assert!(refused.contains(&failed.to_string()) && refused.contains("cozy doctor --install-gpu"), "{state}: {refused}");
            }
            let online = MockTransport::new();
            let pins = start_with(&dirs, "b", false, &online);
            assert_eq!(online.downloads().is_empty(), whole, "{state}");
            let digest = if whole && state != "this build's" { "a".repeat(64) } else { pins.pins[0].sha256.clone() };
            assert_eq!(cuda_runtime(&dirs, target, Some(&pins.pins[0].sha256)), Some(dirs.cuda_runtimes[0].join(&digest)), "{state}");
            assert_eq!(names(&dirs.cuda_runtimes[0]), [digest], "{state}");
            assert_eq!(refused_runtime(&dirs, target, &pins, &ProvisionError::new("http_error", "offline")), None, "{state}");
            // An update that is taken back finds its package where it was. The next start takes it away.
            assert_eq!(names(&dirs.lib_dir).len(), match state { "this build's" => 8, "another version's" => 0, _ => 1 }, "{state}");
            let quiet = MockTransport::new();
            start_with(&dirs, "b", false, &quiet);
            assert!(quiet.downloads().is_empty(), "{state}");
            // Another version's files are its own.
            let left: &[&str] = if state == "another version's" { &[] } else { &["libstrassen_kernels_sm89.so"] };
            assert_eq!(names(&dirs.lib_dir), left, "{state}");
            assert_eq!(names(&earlier.lib_dir).len(), if state == "another version's" { 8 } else { 0 }, "{state}");
        }
    }

    /// On a rental the kernels' folder can be on another disk than Cozy's home, and nothing of NVIDIA's stays there.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_rentals_package_moves_to_another_disk_at_once() {
        let (tmp, disk) = (tempfile::tempdir().unwrap(), tempfile::tempdir_in("/dev/shm").unwrap());
        let dirs = version(tmp.path(), disk.path().join("own").to_str().unwrap());
        put_flat(&dirs, "a", &CUDA_FILES);
        std::os::unix::fs::symlink("libcudnn.so.9", dirs.lib_dir.join("libcudnn.so")).unwrap();
        assert!(fs::hard_link(dirs.lib_dir.join("libcudnn.so.9"), tmp.path().join("link")).is_err(), "the test needs two file systems");
        let quiet = MockTransport::new();
        start_as(Flat::Goes, &dirs, "b", false, &quiet);
        assert!(quiet.downloads().is_empty());
        let package = dirs.cuda_runtimes[0].join("a".repeat(64));
        assert!(CUDA_FILES.iter().all(|name| fs::read_to_string(package.join(name)).unwrap() == "a"));
        assert_eq!(fs::read_link(package.join("libcudnn.so")).unwrap(), Path::new("libcudnn.so.9"));
        assert_eq!(names(&dirs.lib_dir), ["libstrassen_kernels_sm89.so"]);
    }

    #[test]
    #[cfg(any(target_os = "linux", windows))]
    fn an_executor_is_refused_as_the_start_was_and_the_status_doesnt_wait_for_a_download() {
        let tmp = tempfile::tempdir().unwrap();
        let (engine_dir, own) = (tmp.path().join("engine"), tmp.path().join("own"));
        for dir in [&engine_dir.join("update"), &own] {
            fs::create_dir_all(dir).unwrap();
        }
        let engine = crate::execution::Engine::open(&engine_dir, crate::storage::open(&tmp.path().join("store")).unwrap()).unwrap();
        let paths = Paths::new(&engine_dir, tmp.path()).with_strassen_dirs(own.clone(), own);
        let updates = Updates::open(paths.clone(), engine, None, None).unwrap();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let refused = "NVIDIA's libraries on this machine are incomplete".to_owned();
        let healer = SidecarHealer::new(paths, Home::at(tmp.path().join("home")), updates, vec![fake_gpu("8.9")], runtime.handle().clone(), false, false, Arc::new(|_| {}), Some(refused.clone())).unwrap();
        assert_eq!(healer.ensure_ready().unwrap_err(), refused);
        // A machine's status asks this while a download holds the state.
        let downloading = healer.state.lock().unwrap();
        assert_eq!(healer.cached_lib_dir(), None);
        drop(downloading);
        // Its next attempt decides anew. The card's kernels are missing here still.
        assert!(!healer.heal_after_error("libstrassen_kernels_sm89: missing"));
        assert_eq!(healer.ensure_ready(), Ok(None));
    }

    /// Whatever lies in its home, a fixed machine loads what it was started with, or says what lacks.
    #[test]
    #[cfg(target_os = "linux")]
    fn a_fixed_machine_loads_nothing_from_its_home() {
        let tmp = tempfile::tempdir().unwrap();
        let (engine_dir, installed) = (tmp.path().join("engine"), tmp.path().join("installed"));
        for dir in [&engine_dir.join("update"), &installed] {
            fs::create_dir_all(dir).unwrap();
        }
        let home = Home::at(tmp.path().join("home"));
        let engine = crate::execution::Engine::open(&engine_dir, crate::storage::open(&tmp.path().join("store")).unwrap()).unwrap();
        let own = Paths::new(&engine_dir, tmp.path()).with_strassen_dirs(installed.clone(), installed.clone());
        let fixed = own.clone().fixed(true);
        let before = resolve_dirs(&own, &home).unwrap();
        assert!(before.all_lib_dirs().iter().chain([&before.cuda_runtimes[0].as_path()]).any(|dir| dir.starts_with(home.root())));

        let kernels = home.sidecars_versioned(&::api::sidecars::sidecar_dir_version(env!("CARGO_PKG_VERSION")));
        let libraries = home.cuda_runtimes().join("a".repeat(64));
        for dir in [&kernels, &libraries] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(kernels.join("libstrassen_kernels_sm89.so"), "theirs").unwrap();
        for name in CUDA_FILES {
            fs::write(libraries.join(name), "theirs").unwrap();
        }
        let dirs = resolve_dirs(&fixed, &home).unwrap();
        assert_eq!(dirs.all_lib_dirs(), [installed.as_path()]);
        assert!(dirs.cuda_runtimes.iter().all(|place| !place.starts_with(home.root())));

        // Only a package in the home is ever removed, so only there one is marked as used.
        let beside = installed.join("cuda-runtime").join("b".repeat(64));
        fs::create_dir_all(&beside).unwrap();
        for name in CUDA_FILES {
            fs::write(beside.join(name), "installed").unwrap();
        }
        let from = |place: &Path| {
            let dirs = SidecarDirs { cuda_runtimes: vec![place.to_owned()], ..dirs.clone() };
            ProvisionedEnv::of(&home, &dirs, &GpuBackend::Cuda(vec!["sm89".into()]), &current_pins_report()).cuda_runtime
        };
        assert_eq!((from(beside.parent().unwrap()), beside.join(".in-use").exists()), (Some(beside), false));
        assert_eq!((from(&home.cuda_runtimes()), libraries.join(".in-use").exists()), (Some(libraries), true));

        let updates = Updates::open(fixed.clone(), engine, None, None).unwrap();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let lacks = ensure_on_boot(&fixed, &home, &updates, &[fake_gpu("8.9")], runtime.handle(), true, false, true, &(Arc::new(|_| {}) as Downloads)).unwrap_err();
        assert!(lacks.contains("--fixed-build") && lacks.contains("sm89"), "{lacks}");

        // Beside the program too, only the kernels this build was made for count, whatever an earlier update left written down.
        fs::write(fixed.update("strassen-sha256"), "a".repeat(64)).unwrap();
        fs::write(installed.join("libstrassen_kernels_sm89.so"), "others").unwrap();
        // Every other check accepts them, so that it's their digest that's refused, and the mark that doesn't count.
        // The kernels are pinned as in a release.
        let schema_hash = 0x1122_3344_5566_7788;
        let pins = KernelPinsReport {
            strict: true,
            schema_hash: format!("0x{schema_hash:016x}"),
            pins: vec![OwnedKernelPin {
                target: release::TARGET.into(),
                os: "linux".into(),
                arch: std::env::consts::ARCH.into(),
                sm: "sm89".into(),
                local_name: "libstrassen_kernels_sm89.so".into(),
                asset_name: String::new(),
                sha256: sha256_bytes(b"ours"),
                schema_hash,
                kernel_input_hash: String::new(),
                url: String::new(),
            }],
            ..current_pins_report()
        };
        let lacks = |marked| {
            let cards = GpuBackend::Cuda(vec!["sm89".into()]);
            check_completeness_with_pins(&dirs, release::TARGET, &cards, &pins, marked, |_, _| Ok(()), |_| Ok(())).missing_sm_arches
        };
        assert_eq!(lacks(true), Vec::<String>::new());
        assert_eq!(lacks(updates.has_manual_strassen_override()), ["sm89"]);
        fs::write(installed.join("libstrassen_kernels_sm89.so"), "ours").unwrap();
        assert_eq!(lacks(updates.has_manual_strassen_override()), Vec::<String>::new());
        fs::write(installed.join("libstrassen_kernels_sm89.so"), "others").unwrap();
        assert!(ensure_on_boot(&fixed, &home, &updates, &[fake_gpu("8.9")], runtime.handle(), true, false, true, &(Arc::new(|_| {}) as Downloads)).is_err());
    }

    #[test]
    fn executor_env_wires_sidecar_path_and_loader_path_cleanly_across_oses() {
        // Linux CUDA: sets STRASSEN_SIDECAR_PATH and prepends LD_LIBRARY_PATH.
        let mut linux_env = BTreeMap::new();
        let linux_host = BTreeMap::from([("LD_LIBRARY_PATH".into(), "/usr/local/cuda/lib64".into())]);
        let linux_prov = ProvisionedEnv {
            lib_dir: PathBuf::from("/home/u/.cozy/bin"),
            cuda_runtime: Some(PathBuf::from("/home/u/.cozy/sidecars/cuda-runtime/aa")),
            backend: GpuBackend::Cuda(vec!["sm89".into()]),
            target_os: "linux",
        };
        apply_executor_env_with(&mut linux_env, &linux_prov, &linux_host);
        assert!(!linux_env.contains_key("STRASSEN_SIDECAR_PATH"));
        assert_eq!(
            linux_env.get("LD_LIBRARY_PATH").map(String::as_str),
            Some("/home/u/.cozy/bin:/home/u/.cozy/sidecars/cuda-runtime/aa:/usr/local/cuda/lib64")
        );

        // Windows CUDA: preserves host Path case-insensitively and prepends lib_dir; sidecar dir
        // goes on argv, never STRASSEN_SIDECAR_PATH (cr-365).
        let mut win_env = BTreeMap::new();
        let win_host = BTreeMap::from([("Path".into(), r"C:\Windows\System32".into())]);
        let win_prov = ProvisionedEnv {
            lib_dir: PathBuf::from(r"C:\Users\u\.cozy\bin"),
            cuda_runtime: Some(PathBuf::from(r"C:\Users\u\.cozy\sidecars\cuda-runtime\aa")),
            backend: GpuBackend::Cuda(vec!["sm120".into()]),
            target_os: "windows",
        };
        apply_executor_env_with(&mut win_env, &win_prov, &win_host);
        assert!(!win_env.contains_key("STRASSEN_SIDECAR_PATH"));
        assert_eq!(
            win_env.get("PATH").map(String::as_str),
            Some(r"C:\Users\u\.cozy\bin;C:\Users\u\.cozy\sidecars\cuda-runtime\aa;C:\Windows\System32")
        );

        // macOS Metal: sets DYLD_LIBRARY_PATH; metallib goes on argv, never STRASSEN_METALLIB_PATH.
        let mut mac_env = BTreeMap::new();
        let mac_host = BTreeMap::new();
        let mac_prov = ProvisionedEnv {
            lib_dir: PathBuf::from("/Users/u/.cozy/bin"),
            cuda_runtime: None,
            backend: GpuBackend::Metal,
            target_os: "macos",
        };
        apply_executor_env_with(&mut mac_env, &mac_prov, &mac_host);
        assert!(!mac_env.contains_key("STRASSEN_METALLIB_PATH"));
        assert_eq!(
            mac_env.get("DYLD_LIBRARY_PATH").map(String::as_str),
            Some("/Users/u/.cozy/bin")
        );

        // Refresh prepends updated lib_dir to LD_LIBRARY_PATH without injecting STRASSEN_SIDECAR_PATH.
        let mut healed_env = BTreeMap::from([(
            "LD_LIBRARY_PATH".into(),
            "/usr/local/lib/cozy/strassen".into(),
        )]);
        let healed_prov = ProvisionedEnv {
            lib_dir: PathBuf::from("/home/u/.cozy/sidecars/0.29.0"),
            cuda_runtime: None,
            backend: GpuBackend::Cuda(vec!["sm90".into()]),
            target_os: "linux",
        };
        apply_executor_env_inner(&mut healed_env, &healed_prov, &BTreeMap::new());
        assert!(!healed_env.contains_key("STRASSEN_SIDECAR_PATH"));
        assert_eq!(
            healed_env.get("LD_LIBRARY_PATH").map(String::as_str),
            Some("/home/u/.cozy/sidecars/0.29.0:/usr/local/lib/cozy/strassen")
        );
    }

    #[test]
    fn windows_completeness_checks_cuda_redistrib_dlls_and_per_sm_dll() {
        let tmp = tempfile::tempdir().unwrap();
        let dirs = SidecarDirs {
            bin_dir: tmp.path().to_path_buf(),
            lib_dir: tmp.path().to_path_buf(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
            cuda_runtimes: vec![tmp.path().join("cuda-runtime")],
        };
        let target = "x86_64-pc-windows-msvc";
        let backend = GpuBackend::Cuda(vec!["sm120".into()]);

        let package = put_package(&dirs, &"a".repeat(64), target);
        fs::write(tmp.path().join("strassen_kernels_sm120.dll"), b"MZ").unwrap();
        assert!(check_completeness_with(&dirs, target, &backend).is_complete());

        // Removing a Windows CUDA redistrib DLL marks runtime incomplete while keeping sm120 complete.
        fs::remove_file(package.join("cublasLt64_13.dll")).unwrap();
        let report = check_completeness_with(&dirs, target, &backend);
        assert_eq!(report.missing_runtime_items, missing_cuda_libs(Path::new(""), target));
        assert!(report.missing_sm_arches.is_empty());

        // Restoring cublasLt64_13.dll and removing sm120 DLL marks ONLY sm120 missing.
        fs::write(package.join("cublasLt64_13.dll"), b"MZ").unwrap();
        fs::remove_file(tmp.path().join("strassen_kernels_sm120.dll")).unwrap();
        let report2 = check_completeness_with(&dirs, target, &backend);
        assert!(report2.missing_runtime_items.is_empty());
        assert_eq!(report2.missing_sm_arches, vec!["sm120".to_owned()]);
    }

    #[test]
    fn multi_call_mode_requires_only_native_sidecars_and_skips_standalone_gpu_worker() {
        // 1. Linux x86_64 CUDA: complete in multi-call mode WITHOUT `gpu-worker`, incomplete in standalone mode.
        let linux_tmp = tempfile::tempdir().unwrap();
        let linux_bin = linux_tmp.path().join("bin");
        let linux_lib = linux_tmp.path().join("lib");
        fs::create_dir_all(&linux_bin).unwrap();
        fs::create_dir_all(&linux_lib).unwrap();
        let linux_dirs = SidecarDirs {
            bin_dir: linux_bin.clone(),
            lib_dir: linux_lib.clone(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
            cuda_runtimes: vec![linux_lib.join("cuda-runtime")],
        };
        let sm89 = GpuBackend::Cuda(vec!["sm89".into()]);

        put_package(&linux_dirs, &"a".repeat(64), "x86_64-unknown-linux-gnu");
        fs::write(linux_lib.join("libstrassen_kernels_sm89.so"), b"sm89").unwrap();

        let mc_linux = check_completeness_with(&linux_dirs, "x86_64-unknown-linux-gnu", &sm89);
        assert!(
            mc_linux.is_complete(),
            "Linux x86_64 must be complete without standalone gpu-worker: {mc_linux:?}"
        );

        // Linux aarch64 CUDA: complete without `gpu-worker` when CUDA runtime libs + sm89 are present.
        assert!(check_completeness_with(&linux_dirs, "aarch64-unknown-linux-gnu", &sm89).is_complete());

        // 2. Windows x86_64 CUDA: complete WITHOUT `gpu-worker.exe`, still checks CUDA redistrib + per-SM DLLs.
        let win_tmp = tempfile::tempdir().unwrap();
        let win_dirs = SidecarDirs {
            bin_dir: win_tmp.path().to_path_buf(),
            lib_dir: win_tmp.path().to_path_buf(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
            cuda_runtimes: vec![win_tmp.path().join("cuda-runtime")],
        };
        let sm120 = GpuBackend::Cuda(vec!["sm120".into()]);
        put_package(&win_dirs, &"a".repeat(64), "x86_64-pc-windows-msvc");
        fs::write(win_tmp.path().join("strassen_kernels_sm120.dll"), b"MZ").unwrap();
        assert!(
            check_completeness_with(&win_dirs, "x86_64-pc-windows-msvc", &sm120).is_complete()
        );

        // 3. macOS Apple Silicon Metal: complete WITHOUT `gpu-worker`.
        let mac_tmp = tempfile::tempdir().unwrap();
        let mac_dirs = SidecarDirs {
            bin_dir: mac_tmp.path().to_path_buf(),
            lib_dir: mac_tmp.path().to_path_buf(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
            cuda_runtimes: vec![mac_tmp.path().join("cuda-runtime")],
        };
        for file in [
            STRASSEN_APPLE_METALLIB,
        ] {
            fs::write(mac_tmp.path().join(file), b"MTLB").unwrap();
        }
        assert!(
            check_completeness_with(&mac_dirs, "aarch64-apple-darwin", &GpuBackend::Metal)
                .is_complete()
        );

    }

    /// Two builds find kernels in the same image. Whatever one of them lays or repairs, the other's stay, and so does what a person put there.
    #[test]
    fn a_start_or_a_repair_writes_only_into_the_builds_own_folder() {
        const TARGET: &str = "x86_64-unknown-linux-gnu";
        let tmp = tempfile::tempdir().unwrap();
        let (home, image) = (Home::under(tmp.path()), tmp.path().join("image/cozy/strassen"));
        fs::create_dir_all(&image).unwrap();
        let sms = ["sm89", "sm90"];
        let (file, says) = (|sm: &str| format!("libstrassen_kernels_{sm}.so"), |build: &str, sm: &str| format!("{build} {sm}").into_bytes());
        let pins = |build: &str| KernelPinsReport {
            abi_version: 4,
            schema_hash: "0x0000000000000007".into(),
            kernel_input_hash: String::new(),
            strict: false,
            pins: sms.map(|sm| strassen_kernels::pins::OwnedKernelPin {
                target: TARGET.into(), os: "linux".into(), arch: "x86_64".into(), sm: sm.into(), local_name: file(sm), asset_name: file(sm),
                sha256: sha256_bytes(&says(build, sm)), schema_hash: 7, kernel_input_hash: String::new(), url: format!("https://github.com/{build}/{sm}"),
            }).into(),
        };
        let backend = GpuBackend::Cuda(sms.map(str::to_owned).into());
        let dirs = |build: &str| SidecarDirs { bin_dir: image.clone(), lib_dir: image.clone(), extra_bin_dirs: vec![], extra_lib_dirs: vec![], cuda_runtimes: vec![home.cuda_runtimes()] }
            .with_kernels_of(&pins(build), TARGET, &home);
        let lacks = |build: &str| check_completeness_with_pins(&dirs(build), TARGET, &backend, &pins(build), false, |_, _| Ok(()), |_| Ok(())).missing_sm_arches;
        // What it downloads, in the order of the cards.
        let starts = |build: &str| {
            let transport = MockTransport::new();
            sms.iter().for_each(|sm| transport.set_blob(format!("https://github.com/{build}/{sm}"), says(build, sm)));
            if !lacks(build).is_empty() {
                provision_pinned_kernels_with(TARGET, &backend, &pins(build), false, None, false, &dirs(build), &tmp.path().join("staging"), &transport, |_, _| Ok(()), |_, _| Ok(())).unwrap();
            }
            assert!(lacks(build).is_empty());
            transport.downloads().len()
        };
        let put = |sm: &str, bytes: &[u8]| fs::write(image.join(file(sm)), bytes).unwrap();
        let folder = |build: &str| folder_of_kernels(&dirs(build).all_lib_dirs(), TARGET, &backend, &pins(build)).unwrap().to_path_buf();

        sms.iter().for_each(|sm| put(sm, &says("older", sm)));
        assert_eq!((starts("older"), folder("older")), (0, image.clone()), "the image's are its own");
        assert_eq!(starts("newer"), 2);
        assert!(folder("newer").starts_with(home.kernel_sets()) && folder("older") == image);

        // A person's file over one of them: the older build gets that one anew and a copy of the other, which no later write reaches.
        put("sm90", b"by hand");
        assert_eq!(starts("older"), 1);
        put("sm89", b"by hand");
        assert_eq!((starts("older"), starts("newer")), (0, 0));
        assert!(sms.iter().all(|sm| fs::read(image.join(file(sm))).unwrap() == b"by hand"));
    }

    #[test]
    fn pinned_kernels_warm_match_fetch_mirror_manual_override_and_unpinned_local_build() {
        let tmp = tempfile::tempdir().unwrap();
        let bin_dir = tmp.path().join("bin");
        let lib_dir = tmp.path().join("lib");
        let staging_parent = tmp.path().join("staging");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();
        let dirs = SidecarDirs {
            bin_dir,
            lib_dir: lib_dir.clone(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
            cuda_runtimes: vec![lib_dir.join("cuda-runtime")],
        };

        let schema_hash: u64 = 0x1122_3344_5566_7788;
        let sm90_bytes = b"verified-pinned-sm90-kernel".to_vec();
        let sm90_sha = sha256_bytes(&sm90_bytes);
        let pin_url = "https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-deadbeef1234/libstrassen_kernels_sm90-deadbeef1234.so";
        let strict_pins = KernelPinsReport {
            abi_version: 3,
            schema_hash: format!("0x{schema_hash:016x}"),
            kernel_input_hash: "deadbeef1234".into(),
            strict: true,
            pins: vec![strassen_kernels::pins::OwnedKernelPin {
                target: "x86_64-unknown-linux-gnu".into(),
                os: "linux".into(),
                arch: "x86_64".into(),
                sm: "sm90".into(),
                local_name: "libstrassen_kernels_sm90.so".into(),
                asset_name: "libstrassen_kernels_sm90-deadbeef1234.so".into(),
                sha256: sm90_sha.clone(),
                schema_hash,
                kernel_input_hash: "deadbeef1234".into(),
                url: pin_url.into(),
            }],
        };
        let backend = GpuBackend::Cuda(vec!["sm90".into()]);

        // 1. Tampered bytes from pin URL refused with `sha256_mismatch` before touching disk.
        let bad_transport = MockTransport::new();
        bad_transport.set_blob(pin_url, b"tampered-kernel".to_vec());
        let err = provision_pinned_kernels_with(
            "x86_64-unknown-linux-gnu",
            &backend,
            &strict_pins,
            false,
            None,
            false,
            &dirs,
            &staging_parent,
            &bad_transport,
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, "sha256_mismatch");
        assert!(!lib_dir.join("libstrassen_kernels_sm90.so").exists());

        // 2. Cold fetch honors COZY_DOWNLOAD_URL mirror override, verifies sha256 + header + ABI, swaps atomically.
        let mirror_url = "https://mirror.internal/dl/libstrassen_kernels_sm90-deadbeef1234.so";
        let ok_transport = MockTransport::new();
        ok_transport.set_blob(mirror_url, sm90_bytes.clone());
        let installed = provision_pinned_kernels_with(
            "x86_64-unknown-linux-gnu",
            &backend,
            &strict_pins,
            false,
            Some("https://mirror.internal/dl/"),
            false,
            &dirs,
            &staging_parent,
            &ok_transport,
            |p, _| {
                if fs::read(p).unwrap() == sm90_bytes {
                    Ok(())
                } else {
                    Err("bad abi".into())
                }
            },
            |_, _| Ok(()),
        )
        .unwrap();
        assert_eq!(installed, vec!["libstrassen_kernels_sm90.so"]);
        assert_eq!(ok_transport.downloads(), vec![mirror_url]);
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap(),
            sm90_bytes
        );

        // 3. Warm match (`file_sha256 == pin.sha256` + passing ABI) -> 0 network calls!
        let warm_transport = MockTransport::new();
        let warm = provision_pinned_kernels_with(
            "x86_64-unknown-linux-gnu",
            &backend,
            &strict_pins,
            false,
            None,
            false,
            &dirs,
            &staging_parent,
            &warm_transport,
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
        .unwrap();
        assert!(warm.is_empty());
        assert!(warm_transport.downloads().is_empty());

        // 4. `manual_strassen_override` preserves a valid dev `.so` even when digest differs from pin!
        let dev_so = b"dev-hotswap-sm90-custom-kernel".to_vec();
        fs::write(lib_dir.join("libstrassen_kernels_sm90.so"), &dev_so).unwrap();
        let manual_transport = MockTransport::new();
        let kept = provision_pinned_kernels_with(
            "x86_64-unknown-linux-gnu",
            &backend,
            &strict_pins,
            true,
            None,
            false,
            &dirs,
            &staging_parent,
            &manual_transport,
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
        .unwrap();
        assert!(kept.is_empty());
        assert!(manual_transport.downloads().is_empty());
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap(),
            dev_so
        );

        // 5. Unpinned local `cargo build` (`strict = false`, empty `sha256`) never hits network
        //    and emits an actionable `cmake --preset sm90` hint when missing!
        let unpinned = KernelPinsReport {
            abi_version: 3,
            schema_hash: format!("0x{schema_hash:016x}"),
            kernel_input_hash: String::new(),
            strict: false,
            pins: vec![strassen_kernels::pins::OwnedKernelPin {
                target: "x86_64-unknown-linux-gnu".into(),
                os: "linux".into(),
                arch: "x86_64".into(),
                sm: "sm90".into(),
                local_name: "libstrassen_kernels_sm90.so".into(),
                asset_name: String::new(),
                sha256: String::new(),
                schema_hash,
                kernel_input_hash: String::new(),
                url: String::new(),
            }],
        };
        let unpinned_transport = MockTransport::new();
        // Existing valid local .so succeeds offline.
        assert!(provision_pinned_kernels_with(
            "x86_64-unknown-linux-gnu",
            &backend,
            &unpinned,
            false,
            None,
            false,
            &dirs,
            &staging_parent,
            &unpinned_transport,
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
        .unwrap()
        .is_empty());
        // Missing local .so emits `cmake --preset sm90` hint with zero network calls.
        fs::remove_file(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap();
        let err = provision_pinned_kernels_with(
            "x86_64-unknown-linux-gnu",
            &backend,
            &unpinned,
            false,
            None,
            false,
            &dirs,
            &staging_parent,
            &unpinned_transport,
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, "unpinned_kernel_missing");
        assert!(err.message.contains("cmake --preset sm90"));
        assert!(unpinned_transport.downloads().is_empty());

        // 6. macOS Apple Silicon `.metallib` pinned provisioning (`sm = "apple"`).
        let mac_tmp = tempfile::tempdir().unwrap();
        let mac_dirs = SidecarDirs {
            bin_dir: mac_tmp.path().to_path_buf(),
            lib_dir: mac_tmp.path().to_path_buf(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
            cuda_runtimes: vec![mac_tmp.path().join("cuda-runtime")],
        };
        let metallib_bytes = b"MTLB-pinned-apple-metal-kernels".to_vec();
        let metallib_sha = sha256_bytes(&metallib_bytes);
        let mac_url = "https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-deadbeef1234/strassen_kernels_apple-deadbeef1234.metallib";
        let mac_pins = KernelPinsReport {
            abi_version: 3,
            schema_hash: format!("0x{schema_hash:016x}"),
            kernel_input_hash: "deadbeef1234".into(),
            strict: true,
            pins: vec![strassen_kernels::pins::OwnedKernelPin {
                target: "aarch64-apple-darwin".into(),
                os: "macos".into(),
                arch: "aarch64".into(),
                sm: "apple".into(),
                local_name: STRASSEN_APPLE_METALLIB.into(),
                asset_name: "strassen_kernels_apple-deadbeef1234.metallib".into(),
                sha256: metallib_sha,
                schema_hash,
                kernel_input_hash: "deadbeef1234".into(),
                url: mac_url.into(),
            }],
        };
        let mac_transport = MockTransport::new();
        mac_transport.set_blob(mac_url, metallib_bytes.clone());
        let mac_installed = provision_pinned_kernels_with(
            "aarch64-apple-darwin",
            &GpuBackend::Metal,
            &mac_pins,
            false,
            None,
            false,
            &mac_dirs,
            &staging_parent,
            &mac_transport,
            |_, _| panic!("CUDA ABI probe must not run for macOS .metallib"),
            check_kernel_file_header,
        )
        .unwrap();
        assert_eq!(mac_installed, vec![STRASSEN_APPLE_METALLIB]);
        assert_eq!(
            fs::read(mac_tmp.path().join(STRASSEN_APPLE_METALLIB)).unwrap(),
            metallib_bytes
        );
    }

    #[test]
    fn sidecar_error_classifier_recognizes_abi_and_missing_sidecar_failures() {
        assert!(is_sidecar_error(
            "sidecar /usr/local/lib/cozy/strassen/libstrassen_kernels_sm90.so is missing required cozy_kernels_abi_version export (expected v1)"
        ));
        assert!(is_sidecar_error(
            "failed to load libstrassen_kernels_sm120.so: No such file or directory"
        ));
        assert!(is_sidecar_error("sidecar_abi_mismatch: sm89"));
        assert!(!is_sidecar_error("CUDA out of memory"));
        assert!(!is_sidecar_error("connection reset by peer"));
    }

    #[test]
    fn sidecars_lock_serializes_concurrent_installers() {
        use std::sync::mpsc;

        let tmp = tempfile::tempdir().unwrap();
        let home = Home::under(tmp.path());

        let first = acquire_sidecars_lock(&home).unwrap();
        assert!(home.sidecars().join(".install.lock").is_file());

        let (tx, rx) = mpsc::channel();
        let home_clone = home.clone();
        let handle = std::thread::spawn(move || {
            let _second = acquire_sidecars_lock(&home_clone).unwrap();
            tx.send(()).unwrap();
        });

        // Second acquirer MUST block while `first` holds the exclusive file lock.
        assert!(
            rx.recv_timeout(Duration::from_millis(80)).is_err(),
            "second sidecars lock must block while first is held"
        );
        drop(first);
        rx.recv_timeout(Duration::from_secs(5))
            .expect("second sidecars lock must unblock once first drops");
        handle.join().unwrap();
    }

    #[test]
    fn strict_pinned_digest_mismatch_fails_closed_on_failed_repair_and_preserves_multi_gpu_state() {
        let tmp = tempfile::tempdir().unwrap();
        let bin_dir = tmp.path().join("bin");
        let lib_dir = tmp.path().join("lib");
        let staging_parent = tmp.path().join("staging");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();
        let dirs = SidecarDirs {
            bin_dir,
            lib_dir: lib_dir.clone(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
            cuda_runtimes: vec![lib_dir.join("cuda-runtime")],
        };

        let schema_hash: u64 = 0xaaaa_bbbb_cccc_dddd;
        let expected_sm89 = b"verified-release-sm89-blob".to_vec();
        let expected_sm90 = b"verified-release-sm90-blob".to_vec();
        let stale_sm89 = b"stale-matching-schema-sm89-blob".to_vec();
        let stale_sm90 = b"stale-matching-schema-sm90-blob".to_vec();

        // Pre-populate disk with digest-mismatched blobs that STILL pass schema/ABI checks.
        fs::write(lib_dir.join("libstrassen_kernels_sm89.so"), &stale_sm89).unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm90.so"), &stale_sm90).unwrap();

        let sm89_url = "https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-1234/libstrassen_kernels_sm89-1234.so";
        let sm90_url = "https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-1234/libstrassen_kernels_sm90-1234.so";
        let strict_pins = KernelPinsReport {
            abi_version: 3,
            schema_hash: format!("0x{schema_hash:016x}"),
            kernel_input_hash: "1234".into(),
            strict: true,
            pins: vec![
                strassen_kernels::pins::OwnedKernelPin {
                    target: "x86_64-unknown-linux-gnu".into(),
                    os: "linux".into(),
                    arch: "x86_64".into(),
                    sm: "sm89".into(),
                    local_name: "libstrassen_kernels_sm89.so".into(),
                    asset_name: "libstrassen_kernels_sm89-1234.so".into(),
                    sha256: sha256_bytes(&expected_sm89),
                    schema_hash,
                    kernel_input_hash: "1234".into(),
                    url: sm89_url.into(),
                },
                strassen_kernels::pins::OwnedKernelPin {
                    target: "x86_64-unknown-linux-gnu".into(),
                    os: "linux".into(),
                    arch: "x86_64".into(),
                    sm: "sm90".into(),
                    local_name: "libstrassen_kernels_sm90.so".into(),
                    asset_name: "libstrassen_kernels_sm90-1234.so".into(),
                    sha256: sha256_bytes(&expected_sm90),
                    schema_hash,
                    kernel_input_hash: "1234".into(),
                    url: sm90_url.into(),
                },
            ],
        };
        let multi_gpu = GpuBackend::Cuda(vec!["sm89".into(), "sm90".into()]);

        // 1. Completeness check flags both SMs even when ABI probe succeeds (matching schema != digest).
        let report = check_completeness_with_pins(
            &dirs,
            "x86_64-unknown-linux-gnu",
            &multi_gpu,
            &strict_pins,
            false,
            |_, _| Ok(()),
            |_| Ok(()),
        );
        assert_eq!(report.missing_sm_arches, vec!["sm89", "sm90"]);

        // 2. Partial multi-GPU failure: sm89 downloads OK, sm90 download fails (404 / offline).
        //    MUST fail closed (NEVER return `ProvisionedEnv` / `lib_dir`) AND preserve BOTH
        //    prior on-disk blobs untouched!
        let partial_transport = MockTransport::new();
        partial_transport.set_blob(sm89_url, expected_sm89.clone());
        let err = ensure_boot_pinned_kernels_env_with(
            "x86_64-unknown-linux-gnu",
            "linux",
            &multi_gpu,
            &strict_pins,
            false,
            None,
            false,
            &dirs,
            &staging_parent,
            &partial_transport,
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, "http_error");
        // Neither on-disk blob was partially overwritten!
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm89.so")).unwrap(),
            stale_sm89
        );
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap(),
            stale_sm90
        );
        // On-disk verification STILL fails closed with `sha256_mismatch`.
        let verify_err = verify_pinned_kernels_on_disk_with(
            &dirs,
            "x86_64-unknown-linux-gnu",
            &multi_gpu,
            &strict_pins,
            false,
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert_eq!(verify_err.code, "sha256_mismatch");

        // 3. Strict mode with a missing pin for an installed SM also fails closed.
        let missing_pin_report = KernelPinsReport {
            abi_version: 3,
            schema_hash: format!("0x{schema_hash:016x}"),
            kernel_input_hash: "1234".into(),
            strict: true,
            pins: vec![strict_pins.pins[0].clone()], // sm90 pin missing
        };
        let missing_check = check_completeness_with_pins(
            &dirs,
            "x86_64-unknown-linux-gnu",
            &multi_gpu,
            &missing_pin_report,
            false,
            |_, _| Ok(()),
            |_| Ok(()),
        );
        assert!(missing_check.missing_sm_arches.contains(&"sm90".to_owned()));

        // 4. Once both verified blobs are available, replacement succeeds and returns `lib_dir`.
        let ok_transport = MockTransport::new();
        ok_transport.set_blob(sm89_url, expected_sm89.clone());
        ok_transport.set_blob(sm90_url, expected_sm90.clone());
        let (env, installed) = ensure_boot_pinned_kernels_env_with(
            "x86_64-unknown-linux-gnu",
            "linux",
            &multi_gpu,
            &strict_pins,
            false,
            None,
            false,
            &dirs,
            &staging_parent,
            &ok_transport,
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
        .expect("verified multi-GPU repair must succeed");
        assert_eq!(env.lib_dir, lib_dir);
        assert_eq!(
            installed,
            vec!["libstrassen_kernels_sm89.so", "libstrassen_kernels_sm90.so"]
        );
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm89.so")).unwrap(),
            expected_sm89
        );
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap(),
            expected_sm90
        );
    }
}
