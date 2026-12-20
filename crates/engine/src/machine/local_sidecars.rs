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
//! 2. **Legacy Runtime Track (`// LEGACY(cr-401)`):**
//!    - `cozy-llama` + `libllama`/`libggml-*`/`libmtmd` + CUDA/cuDNN redistrib libs, isolated
//!      inside `provision_legacy_llama_runtime` until `cr-401` deletes `crates/llm`.
//!    - NEVER touches `libstrassen_kernels_sm*` or `strassen_kernels_apple.metallib`.
//!
//! - CPU-only hosts: zero downloads and zero network traffic.
//! - Always fail-open on offline / rate-limit / verification failure at boot: logs a clear
//!   actionable warning and lets the machine continue booting.

use std::{
    collections::BTreeMap,
    fmt,
    fs::{self, File},
    io::{self, Write as _},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant, SystemTime},
};

/// Process-local flag mirroring whether the running Engine permits dev-only unpinned kernel
/// sidecars (`--allow-unpinned-kernels` or an active manual `--strassen` hot-swap), consulted by
/// `device_executor` when deciding whether to fail closed on missing `--sidecar` or pass
/// `--allow-unpinned-kernels` to spawned `cozy-runtime` children (`cl-1446`).
static ALLOW_UNPINNED_KERNELS_FOR_EXECUTORS: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_allow_unpinned_kernels_for_executors(allow: bool) {
    ALLOW_UNPINNED_KERNELS_FOR_EXECUTORS.store(allow, Ordering::Release);
}

pub(crate) fn allow_unpinned_kernels_for_executors() -> bool {
    ALLOW_UNPINNED_KERNELS_FOR_EXECUTORS.load(Ordering::Acquire)
}

use futures_util::StreamExt as _;
use platform::{
    paths::Home,
    release::{self, StrassenFileKind, STRASSEN_APPLE_METALLIB},
};
use serde::Deserialize;
use sha2::{Digest as _, Sha256};

use super::{
    rc_autoupdate::{
        file_sha256, is_rc_version, parse_manifest,
        MANIFEST_ASSET, MANIFEST_ASSET_OLD, MANIFEST_BUNDLES_ASSET, MANIFEST_BUNDLES_ASSET_OLD,
    },
    receipt::Gpu,
    update::{
        backup_strassen_targets, cleanup_strassen_backups, swap_strassen_items, Paths,
        StrassenSwapItem, Updates,
    },
};

/// GitHub Releases list API endpoint used to discover the newest verified `strassen-v*` release.
const RELEASES_API_URL: &str =
    "https://api.github.com/repos/cozy-creator/cozy-creator/releases?per_page=100";

/// Short TCP/TLS connect timeout so offline or firewalled machines fail open quickly (category a).
const CONNECT_TIMEOUT: Duration = Duration::from_secs(4);
/// Per-read silence bound for index and binary downloads (category a, design/liveness.md §4 a):
/// resets on every received byte so slow links never fail whole transfers.
const READ_SILENCE: Duration = tensorfs::fetch::STALL;
/// Maximum size of a JSON / checksum / Sigstore text response (4 MiB).
const MAX_TEXT_BYTES: usize = 4 << 20;
/// Maximum size of a single archive or sidecar download (2 GiB safety cap).
const MAX_DOWNLOAD_BYTES: u64 = 2 << 30;

pub(crate) use ::api::sidecars::{CompletenessReport, GpuBackend, SidecarDirs};
use ::api::sidecars::{
    ProvisionOptions, ProvisionOutcome, ProvisionStatus, classify_gpu_capabilities,
    has_versioned_so_major, kernel_pin_targets_for_backend, parse_schema_hash_hex,
    resolve_pin_download_url, sidecar_asset_and_local_name, system_cuda_lib_dirs,
};
#[cfg(test)]
use ::api::sidecars::parse_sm_arch;
use strassen_kernels::pins::{KernelPinsReport, current_pins_report, is_valid_sha256_hex};

/// Acquires the single cross-process exclusive file lock (`~/.cozy/sidecars/.install.lock`)
/// serializing all GPU sidecar installs/refreshes across Engine boot, `SidecarHealer`,
/// background `strassen-rc-dev` refresh, pod RC sync, `cozy doctor --install-gpu`, and
/// `cozy update --sidecars` (`cl-1370`).
pub(crate) fn acquire_sidecars_lock(home: &Home) -> io::Result<platform::lock::Held> {
    let sidecars_root = home.sidecars();
    fs::create_dir_all(&sidecars_root)?;
    platform::lock::LockFile::new(sidecars_root.join(".install.lock"))
        .lock(platform::lock::Kind::Exclusive)
        .map_err(io::Error::from)
}

/// Whether CUDA devices are expected to be visible to child self-check probes on this host.
pub(crate) fn cuda_devices_visible() -> bool {
    if cfg!(target_os = "macos") {
        return false;
    }
    match ::api::env::environment().get("CUDA_VISIBLE_DEVICES") {
        Some(val) => {
            let trimmed = val.trim();
            !trimmed.is_empty()
                && !trimmed.eq_ignore_ascii_case("-1")
                && !trimmed.eq_ignore_ascii_case("none")
                && !trimmed.eq_ignore_ascii_case("void")
                && !trimmed.eq_ignore_ascii_case("nodevfiles")
        }
        None => true,
    }
}

/// Release channel chosen for local GPU sidecar provisioning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ReleaseChannel {
    /// RC/dev build (`0.29.0-dev+g...`, `0.29.0-rc.1`, or `dev = true`):
    /// seeds missing runtime/per-SM sidecars from verified `strassen-v*`, then checks moving
    /// `strassen-rc-dev` manifest on `x86_64-unknown-linux-gnu` for newer `cozy-llama`.
    RcDev { rc_minor: Option<String> },
    /// Stable release build (`0.29.0`): uses immutable verified `strassen-v*` releases only.
    Stable { minor: Option<String> },
}

impl ReleaseChannel {
    fn preferred_minor(&self) -> Option<&str> {
        match self {
            Self::RcDev { rc_minor } => rc_minor.as_deref(),
            Self::Stable { minor } => minor.as_deref(),
        }
    }
}

/// Machine-readable error returned by local sidecar provisioning (handled fail-open at boot).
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProvisionReport {
    pub(crate) release_tag: Option<String>,
    pub(crate) signer: Option<String>,
    pub(crate) installed_items: Vec<String>,
    pub(crate) rc_dev_updated: Vec<String>,
}

/// Resolved sidecar directory & GPU backend handed to executor environment setup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProvisionedEnv {
    pub(crate) lib_dir: PathBuf,
    pub(crate) backend: GpuBackend,
    pub(crate) target_os: &'static str,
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

/// Abstraction over HTTP fetching for deterministic offline unit tests.
pub(crate) trait Transport {
    /// Fetches UTF-8 text from `url`. Returns `Ok(None)` on HTTP 404, `Err` on network/429/5xx.
    fn get_text(&self, url: &str) -> Result<Option<String>, ProvisionError>;
    /// Streams `url` into `dest`, returning the lowercase hex SHA-256 digest of the written bytes.
    fn download_to_file(&self, url: &str, dest: &Path) -> Result<String, ProvisionError>;
}

/// Production HTTP transport backed by `tensorfs::fetch::http` and Engine's tokio runtime handle.
struct HttpTransport {
    runtime: tokio::runtime::Handle,
}

impl HttpTransport {
    fn client(&self, read_silence: Duration) -> Result<reqwest::Client, ProvisionError> {
        let builder = tensorfs::fetch::http(&[])
            .map_err(|e| ProvisionError::new("http_client_error", e.to_string()))?;
        builder
            .connect_timeout(CONNECT_TIMEOUT)
            .read_timeout(read_silence)
            .build()
            .map_err(|e| ProvisionError::new("http_client_error", e.to_string()))
    }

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

impl Transport for HttpTransport {
    fn get_text(&self, url: &str) -> Result<Option<String>, ProvisionError> {
        let client = self.client(READ_SILENCE)?;
        let url_owned = url.to_owned();
        self.run_async(async move {
            let response = client
                .get(&url_owned)
                .send()
                .await
                .map_err(|e| ProvisionError::new("network_error", format!("{url_owned}: {e}")))?;
            if response.status() == reqwest::StatusCode::NOT_FOUND {
                return Ok(None);
            }
            if response.status() == reqwest::StatusCode::TOO_MANY_REQUESTS
                || response.status() == reqwest::StatusCode::FORBIDDEN
            {
                return Err(ProvisionError::new(
                    "rate_limited",
                    format!("{url_owned}: HTTP {}", response.status().as_u16()),
                ));
            }
            let response = response
                .error_for_status()
                .map_err(|e| ProvisionError::new("http_error", format!("{url_owned}: {e}")))?;
            let mut buf = Vec::new();
            let mut stream = response.bytes_stream();
            while let Some(chunk) = stream.next().await {
                let chunk = chunk.map_err(|e| {
                    ProvisionError::new("network_error", format!("{url_owned}: {e}"))
                })?;
                if buf.len().saturating_add(chunk.len()) > MAX_TEXT_BYTES {
                    return Err(ProvisionError::new(
                        "response_too_large",
                        format!("{url_owned}: exceeds {MAX_TEXT_BYTES} bytes"),
                    ));
                }
                buf.extend_from_slice(&chunk);
            }
            let text = String::from_utf8(buf)
                .map_err(|e| ProvisionError::new("invalid_utf8", format!("{url_owned}: {e}")))?;
            Ok(Some(text))
        })
    }

    fn download_to_file(&self, url: &str, dest: &Path) -> Result<String, ProvisionError> {
        let client = self.client(READ_SILENCE)?;
        let url_owned = url.to_owned();
        let dest_owned = dest.to_path_buf();
        self.run_async(async move {
            let response = client
                .get(&url_owned)
                .send()
                .await
                .map_err(|e| ProvisionError::new("network_error", format!("{url_owned}: {e}")))?;
            if response.status() == reqwest::StatusCode::TOO_MANY_REQUESTS
                || response.status() == reqwest::StatusCode::FORBIDDEN
            {
                return Err(ProvisionError::new(
                    "rate_limited",
                    format!("{url_owned}: HTTP {}", response.status().as_u16()),
                ));
            }
            let response = response
                .error_for_status()
                .map_err(|e| ProvisionError::new("http_error", format!("{url_owned}: {e}")))?;
            let mut file = File::create(&dest_owned).map_err(|e| {
                ProvisionError::new("io_error", format!("{}: {e}", dest_owned.display()))
            })?;
            let mut hash = Sha256::new();
            let mut written = 0u64;
            let mut stream = response.bytes_stream();
            while let Some(chunk) = stream.next().await {
                let chunk = chunk.map_err(|e| {
                    ProvisionError::new("network_error", format!("{url_owned}: {e}"))
                })?;
                written = written.saturating_add(chunk.len() as u64);
                if written > MAX_DOWNLOAD_BYTES {
                    return Err(ProvisionError::new(
                        "download_too_large",
                        format!("{url_owned}: exceeds {MAX_DOWNLOAD_BYTES} bytes"),
                    ));
                }
                hash.update(&chunk);
                file.write_all(&chunk).map_err(|e| {
                    ProvisionError::new("io_error", format!("{}: {e}", dest_owned.display()))
                })?;
            }
            file.sync_all().map_err(|e| {
                ProvisionError::new("io_error", format!("{}: {e}", dest_owned.display()))
            })?;
            Ok(hex_lower(&hash.finalize()))
        })
    }
}

/// Use the same published targets as manual provisioning.
pub(crate) fn detect_gpu_backend(gpus: &[Gpu], target_os: &str) -> Option<GpuBackend> {
    classify_gpu_capabilities(gpus.iter().map(|g| g.compute_cap.as_str()), target_os).0
}

/// Selects the Strassen release channel for this `cozy` build version and `dev` setting.
pub(crate) fn select_release_channel(version: &str, dev: bool) -> ReleaseChannel {
    let minor = minor_from_version(version);
    if dev || is_rc_version(version) {
        ReleaseChannel::RcDev { rc_minor: minor }
    } else {
        ReleaseChannel::Stable { minor }
    }
}

fn minor_from_version(version: &str) -> Option<String> {
    let clean = version.trim().trim_start_matches('v');
    let mut parts = clean.split(['.', '-', '+']);
    let major: u64 = parts.next()?.parse().ok()?;
    let minor: u64 = parts.next()?.parse().ok()?;
    Some(format!("{major}.{minor}.0"))
}

/// Returns the `strassen-runtime-<target>.<ext>` release asset filename for `target`.
pub(crate) fn runtime_archive_asset(target: &str) -> Option<&'static str> {
    match target {
        "x86_64-unknown-linux-gnu" => Some("strassen-runtime-x86_64-unknown-linux-gnu.tar.gz"),
        "aarch64-unknown-linux-gnu" => Some("strassen-runtime-aarch64-unknown-linux-gnu.tar.gz"),
        "x86_64-pc-windows-msvc" => Some("strassen-runtime-x86_64-pc-windows-msvc.zip"),
        "aarch64-apple-darwin" => Some("strassen-runtime-aarch64-apple-darwin.tar.gz"),
        _ => None,
    }
}

/// Checks whether all required native sidecars for `(target, backend)` are already installed.
///
/// Splits cleanly into two orthogonal checks:
/// - **Legacy Runtime (`missing_runtime_items`, `// LEGACY(cr-401)`):** `cozy-llama` +
///   `libllama`/`libggml-*` + CUDA/cuDNN redistrib libs, probed via `check_cozy_llama_self_check`.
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
    let require_gpu = matches!(backend, GpuBackend::Cuda(_)) && cuda_devices_visible();
    let pins = current_pins_report();
    check_completeness_with_pins(
        dirs,
        target,
        backend,
        &pins,
        manual_strassen_override,
        super::binary::check_strassen_sidecar_abi,
        |path, lib_dirs| {
            super::binary::check_cozy_llama_self_check(path, lib_dirs, require_gpu).map(drop)
        },
        super::binary::check_metallib_header,
    )
}

/// Checks sidecar completeness without running out-of-process ABI or `--self-check` probes
/// (used by deterministic offline unit tests with synthetic files).
#[cfg(test)]
pub(crate) fn check_completeness_with(
    dirs: &SidecarDirs,
    target: &str,
    backend: &GpuBackend,
) -> CompletenessReport {
    check_completeness_with_probes(dirs, target, backend, |_, _| Ok(()), |_, _| Ok(()))
}

/// Checks sidecar completeness with an injectable per-SM CUDA sidecar ABI prober
/// `probe_sidecar_abi(sidecar_path, lib_dirs)` and a no-op llama self-check probe.
#[cfg(test)]
pub(crate) fn check_completeness_with_probe<F>(
    dirs: &SidecarDirs,
    target: &str,
    backend: &GpuBackend,
    probe_sidecar_abi: F,
) -> CompletenessReport
where
    F: Fn(&Path, &[&Path]) -> Result<(), String>,
{
    check_completeness_with_probes(dirs, target, backend, probe_sidecar_abi, |_, _| Ok(()))
}

/// Checks sidecar completeness with injectable per-SM CUDA sidecar ABI prober
/// `probe_sidecar_abi(sidecar_path, lib_dirs)` and `cozy-llama --self-check` prober
/// `probe_llama(llama_path, lib_dirs)`.
pub(crate) fn check_completeness_with_probes<F, L>(
    dirs: &SidecarDirs,
    target: &str,
    backend: &GpuBackend,
    probe_sidecar_abi: F,
    probe_llama: L,
) -> CompletenessReport
where
    F: Fn(&Path, &[&Path]) -> Result<(), String>,
    L: Fn(&Path, &[&Path]) -> Result<(), String>,
{
    let pins = current_pins_report();
    check_completeness_with_pins(
        dirs,
        target,
        backend,
        &pins,
        false,
        probe_sidecar_abi,
        probe_llama,
        |_| Ok(()),
    )
}

/// Full injectable completeness check parameterized by [`KernelPinsReport`],
/// `manual_strassen_override`, and ABI/llama/metallib probes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_completeness_with_pins<F, L, M>(
    dirs: &SidecarDirs,
    target: &str,
    backend: &GpuBackend,
    pins: &KernelPinsReport,
    manual_strassen_override: bool,
    probe_sidecar_abi: F,
    probe_llama: L,
    check_metallib: M,
) -> CompletenessReport
where
    F: Fn(&Path, &[&Path]) -> Result<(), String>,
    L: Fn(&Path, &[&Path]) -> Result<(), String>,
    M: Fn(&Path) -> Result<(), String>,
{
    let bin_dirs = dirs.all_bin_dirs();
    let lib_dirs = dirs.all_lib_dirs();
    let sys_cuda_dirs = if cfg!(test) {
        Vec::new()
    } else {
        system_cuda_lib_dirs(target)
    };
    let mut cuda_lib_dirs = lib_dirs.clone();
    for dir in &sys_cuda_dirs {
        let p = dir.as_path();
        if !cuda_lib_dirs.contains(&p) {
            cuda_lib_dirs.push(p);
        }
    }
    let mut missing_runtime = Vec::new();
    let mut missing_sm = Vec::new();

    // LEGACY(cr-401): `cozy-llama` + `libllama`/`libggml-*` + CUDA/cuDNN redistrib libs.
    // Never tracks `libstrassen_kernels_sm*` or `strassen_kernels_apple.metallib`.
    let llama_bin_name = match target {
        "x86_64-unknown-linux-gnu" | "aarch64-unknown-linux-gnu" => {
            if !has_any_file(&bin_dirs, &["cozy-llama"]) {
                missing_runtime.push("cozy-llama".to_owned());
            }
            for lib in ["libllama", "libggml", "libggml-cuda"] {
                if !has_shared_lib_prefix(&lib_dirs, lib, ".so") {
                    missing_runtime.push(format!("{lib}.so"));
                }
            }
            for soname in [
                "libcudart.so.13",
                "libcublas.so.13",
                "libcublasLt.so.13",
                "libcudnn.so.9",
            ] {
                if !has_versioned_so_major(&cuda_lib_dirs, soname) {
                    missing_runtime.push(soname.to_owned());
                }
            }
            Some("cozy-llama")
        }
        "x86_64-pc-windows-msvc" => {
            if !has_any_file(&bin_dirs, &["cozy-llama.exe"]) {
                missing_runtime.push("cozy-llama.exe".to_owned());
            }
            for dll in [
                "llama.dll",
                "ggml.dll",
                "ggml-cuda.dll",
                "cublasLt64_13.dll",
                "cublas64_13.dll",
                "cudart64_13.dll",
            ] {
                if !has_any_file(&lib_dirs, &[dll]) {
                    missing_runtime.push(dll.to_owned());
                }
            }
            if !has_any_file(&cuda_lib_dirs, &["cudnn64_9.dll"]) {
                missing_runtime.push("cudnn64_9.dll".to_owned());
            }
            Some("cozy-llama.exe")
        }
        "aarch64-apple-darwin" => {
            if !has_any_file(&bin_dirs, &["cozy-llama"]) {
                missing_runtime.push("cozy-llama".to_owned());
            }
            for lib in ["libllama", "libggml"] {
                if !has_shared_lib_prefix(&lib_dirs, lib, ".dylib") {
                    missing_runtime.push(format!("{lib}.dylib"));
                }
            }
            Some("cozy-llama")
        }
        _ => None,
    };

    if missing_runtime.is_empty() {
        if let Some(llama_name) = llama_bin_name {
            if let Some(llama_path) = find_existing_file(&bin_dirs, llama_name) {
                if let Err(why) = probe_llama(&llama_path, &lib_dirs) {
                    tracing::warn!(
                        target: crate::config::MACHINE,
                        path = %llama_path.display(),
                        "installed {llama_name} failed --self-check and will be replaced: {why}"
                    );
                    missing_runtime.push(llama_name.to_owned());
                }
            }
        }
    }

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
        match find_existing_file(&lib_dirs, &local_name) {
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

    CompletenessReport {
        missing_runtime_items: missing_runtime,
        missing_sm_arches: missing_sm,
    }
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

fn has_any_file(dirs: &[&Path], names: &[&str]) -> bool {
    for dir in dirs {
        for name in names {
            if dir.join(name).is_file() {
                return true;
            }
        }
    }
    false
}

/// Checks whether any directory in `dirs` contains a shared library matching `<prefix><ext>` or
/// versioned SONAME variants (`<prefix>.so.<ver>` on Linux, `<prefix>.<ver>.dylib` on macOS).
fn has_shared_lib_prefix(dirs: &[&Path], prefix: &str, ext: &str) -> bool {
    let exact = format!("{prefix}{ext}");
    let dot_prefix = format!("{prefix}.");
    for dir in dirs {
        if dir.join(&exact).is_file() {
            return true;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            let matches = match ext {
                ".so" => {
                    name == exact
                        || name
                            .strip_prefix(&format!("{prefix}.so."))
                            .is_some_and(|ver| {
                                !ver.is_empty()
                                    && ver.bytes().all(|b| b.is_ascii_digit() || b == b'.')
                            })
                }
                ".dylib" => {
                    name == exact
                        || (name.starts_with(&dot_prefix) && name.ends_with(".dylib"))
                }
                _ => name == exact,
            };
            if matches && entry.path().is_file() {
                return true;
            }
        }
    }
    false
}

/// Normalizes `Software.strassen` from TensorHub `GET /v1/software` into a validated semver
/// Strassen release tag (`strassen-v*` or `strassen-rc-*`).
///
/// Accepts either an already-prefixed semver tag (`"strassen-v0.1.0"`, `"strassen-rc-0.29.0"`)
/// or a plain semver version (`"0.1.0"`, `"v0.29.15"` -> `"strassen-v0.1.0"`, `"strassen-v0.29.15"`),
/// and rejects non-version sentinels (`"none"`, `"latest"`, `"bogus"`, `"strassen-v"`).
pub(crate) fn normalize_hub_strassen_tag(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with("strassen-v") {
        if release::strassen_tag_valid(trimmed) && parse_strassen_v_semver(trimmed).is_some() {
            return Some(trimmed.to_owned());
        }
        return None;
    }
    if trimmed.starts_with("strassen-rc-") {
        if release::strassen_tag_valid(trimmed) && parse_strassen_rc_semver(trimmed).is_some() {
            return Some(trimmed.to_owned());
        }
        return None;
    }
    let bare = trimmed.strip_prefix('v').unwrap_or(trimmed);
    if bare.is_empty() {
        return None;
    }
    let tag = format!("strassen-v{bare}");
    if release::strassen_tag_valid(&tag) && parse_strassen_v_semver(&tag).is_some() {
        Some(tag)
    } else {
        None
    }
}

/// Extracts and validates the Strassen release tag from a TensorHub `GET /v1/software` JSON body.
pub(crate) fn resolve_tag_from_hub_software(software_json: &str) -> Option<String> {
    let software: ::api::hub::types::Software = serde_json::from_str(software_json).ok()?;
    normalize_hub_strassen_tag(&software.strassen)
}

/// Selects the newest published `strassen-v*` release tag from GitHub's releases JSON array.
///
/// Only considers non-draft releases whose `assets` include `STRASSEN-SHA256SUMS`. Prefers tags
/// matching `preferred_minor` (e.g. `"0.29.0"` -> `strassen-v0.29.*`), ordered by numeric
/// `(major, minor, patch, is_final)` descending so plain `strassen-v0.29.14` outranks
/// `strassen-v0.29.14-rc.1`, falling back to the newest `strassen-v*` tag overall.
pub(crate) fn select_best_strassen_tag(
    releases_json: &str,
    preferred_minor: Option<&str>,
) -> Result<String, ProvisionError> {
    let channel = ReleaseChannel::Stable {
        minor: preferred_minor.map(str::to_owned),
    };
    select_best_strassen_tag_for_channel(releases_json, &channel)
}

/// Selects the best verified Strassen release tag for `channel` from GitHub's releases JSON array.
///
/// - `ReleaseChannel::Stable`: considers `strassen-v*` releases with `STRASSEN-SHA256SUMS`,
///   preferring matching `(major, minor)` then highest semver overall.
/// - `ReleaseChannel::RcDev`: prefers matching `(major, minor)` `strassen-v*`, then matching
///   `strassen-rc-<major>.<minor>.*` (such as `strassen-rc-0.29.0`), then highest `strassen-v*`.
pub(crate) fn select_best_strassen_tag_for_channel(
    releases_json: &str,
    channel: &ReleaseChannel,
) -> Result<String, ProvisionError> {
    let mut candidates = select_candidate_tags_for_channel(releases_json, channel)?;
    Ok(candidates.remove(0))
}

/// Returns ordered candidate Strassen release tags for `channel` from GitHub's releases JSON array.
///
/// The first entry matches [`select_best_strassen_tag_for_channel`]; on `ReleaseChannel::RcDev`,
/// if a `strassen-v*` tag is chosen first and a `strassen-rc-*` release also exists, the matching
/// `strassen-rc-*` tag is appended as a fallback candidate in case the `strassen-v*` release fails
/// attestation or ABI checks.
fn select_candidate_tags_for_channel(
    releases_json: &str,
    channel: &ReleaseChannel,
) -> Result<Vec<String>, ProvisionError> {
    #[derive(Deserialize)]
    struct GitHubAsset {
        name: String,
    }

    #[derive(Deserialize)]
    struct GitHubRelease {
        tag_name: String,
        #[serde(default)]
        draft: bool,
        #[serde(default)]
        assets: Vec<GitHubAsset>,
    }

    let releases: Vec<GitHubRelease> = serde_json::from_str(releases_json).map_err(|e| {
        ProvisionError::new(
            "releases_json_invalid",
            format!("invalid GitHub releases JSON: {e}"),
        )
    })?;

    let mut v_candidates: Vec<((u64, u64, u64, bool), String)> = Vec::new();
    let mut rc_candidates: Vec<((u64, u64, u64), String)> = Vec::new();

    for r in releases {
        if r.draft || !r.assets.iter().any(|a| a.name == "STRASSEN-SHA256SUMS") {
            continue;
        }
        if !release::strassen_tag_valid(&r.tag_name) {
            continue;
        }
        if r.tag_name.starts_with("strassen-v") {
            if let Some(ver) = parse_strassen_v_semver(&r.tag_name) {
                v_candidates.push((ver, r.tag_name));
            }
        } else if r.tag_name.starts_with("strassen-rc-") {
            if let Some(ver) = parse_strassen_rc_semver(&r.tag_name) {
                rc_candidates.push((ver, r.tag_name));
            }
        }
    }

    v_candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    rc_candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

    let mut ordered: Vec<String> = Vec::new();
    let mut push_unique = |tag: &str| {
        if !ordered.iter().any(|existing| existing == tag) {
            ordered.push(tag.to_owned());
        }
    };

    if let Some(pref) = channel.preferred_minor().and_then(parse_major_minor) {
        if let Some((_, tag)) = v_candidates
            .iter()
            .find(|((maj, min, _, _), _)| (*maj, *min) == pref)
        {
            push_unique(tag);
        }
        if matches!(channel, ReleaseChannel::RcDev { .. }) {
            if let Some((_, tag)) = rc_candidates
                .iter()
                .find(|((maj, min, _), _)| (*maj, *min) == pref)
            {
                push_unique(tag);
            }
        }
    }

    if let Some((_, tag)) = v_candidates.first() {
        push_unique(tag);
    }
    if matches!(channel, ReleaseChannel::RcDev { .. }) {
        if let Some((_, tag)) = rc_candidates.first() {
            push_unique(tag);
        }
    }

    if ordered.is_empty() {
        return Err(ProvisionError::new(
            "release_not_found",
            "no published Strassen release with STRASSEN-SHA256SUMS found in GitHub releases",
        ));
    }

    Ok(ordered)
}

fn parse_strassen_rc_semver(tag: &str) -> Option<(u64, u64, u64)> {
    let tail = tag.strip_prefix("strassen-rc-")?;
    let core = tail.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major: u64 = parts.next()?.parse().ok()?;
    let minor: u64 = parts.next()?.parse().ok()?;
    let patch: u64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

fn parse_major_minor(version: &str) -> Option<(u64, u64)> {
    let clean = version.trim().trim_start_matches('v');
    let mut parts = clean.split(['.', '-', '+']);
    let major: u64 = parts.next()?.parse().ok()?;
    let minor: u64 = parts.next()?.parse().ok()?;
    Some((major, minor))
}

fn parse_strassen_v_semver(tag: &str) -> Option<(u64, u64, u64, bool)> {
    let tail = tag.strip_prefix("strassen-v")?;
    let core = tail.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major: u64 = parts.next()?.parse().ok()?;
    let minor: u64 = parts.next()?.parse().ok()?;
    let patch: u64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    let is_final = !tail[core.len()..].starts_with('-');
    Some((major, minor, patch, is_final))
}

/// Fetches a text asset from `base_url` trying `primary` first, then `fallback`.
fn fetch_with_fallback(
    transport: &dyn Transport,
    base_url: &str,
    primary: &str,
    fallback: &str,
) -> Result<(String, String), ProvisionError> {
    let base = base_url.trim_end_matches('/');
    for asset in [primary, fallback] {
        let url = format!("{base}/{asset}");
        if let Some(text) = transport.get_text(&url)? {
            return Ok((url, text));
        }
    }
    Err(ProvisionError::new(
        "manifest_missing",
        format!("{base}/{primary} (and {fallback}) returned 404"),
    ))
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

    let mut pending_downloads: Vec<&strassen_kernels::pins::OwnedKernelPin> = Vec::new();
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
        let existing = find_existing_file(&all_lib_dirs, &local_name);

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
                    continue;
                }
            }
            pending_downloads.push(pin);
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

    if pending_downloads.is_empty() {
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

    let mut swap_items = Vec::with_capacity(pending_downloads.len());
    for pin in pending_downloads {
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

        let staged = staging_dir.join(&pin.local_name);
        let actual_sha = transport.download_to_file(&url, &staged)?;
        if !actual_sha.eq_ignore_ascii_case(&pin.sha256) {
            return Err(ProvisionError::new(
                "sha256_mismatch",
                format!(
                    "{}: downloaded sha256 {actual_sha} does not match compiled-in pin {}",
                    pin.local_name, pin.sha256
                ),
            ));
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
        swap_items.push(StrassenSwapItem {
            name: pin.local_name.clone(),
            kind: StrassenFileKind::Library,
            staged,
            symlink_target: None,
            target: dirs.lib_dir.join(&pin.local_name),
        });
    }

    let backups = backup_strassen_targets(&swap_items).map_err(|e| {
        ProvisionError::new("swap_backup_failed", format!("backup before swap failed: {e}"))
    })?;
    swap_strassen_items(&swap_items, &backups).map_err(|e| {
        ProvisionError::new("swap_failed", format!("atomic swap failed (rolled back): {e}"))
    })?;
    cleanup_strassen_backups(&backups);

    Ok(swap_items.into_iter().map(|i| i.name).collect())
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
        let Some(existing_path) = find_existing_file(&lib_dirs, &local_name) else {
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

/// **Track 2 (`// LEGACY(cr-401)`):** Isolated provisioning engine for `cozy-llama` +
/// `libllama`/`libggml-*`/`libmtmd` + CUDA/cuDNN redistrib runtime libraries until `cr-401`
/// deletes `crates/llm`.
///
/// Invariant: NEVER touches `libstrassen_kernels_sm*`, `strassen_kernels_sm*`, or
/// `strassen_kernels_apple.metallib` — those are owned exclusively by Track 1 (`KERNEL_PINS`).
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn provision_legacy_llama_runtime_with<VS, VM, VB>(
    target: &str,
    backend: &GpuBackend,
    channel: &ReleaseChannel,
    run_rc_dev_refresh: bool,
    pinned_tag: Option<&str>,
    hub_software_url: Option<&str>,
    releases_api_url: &str,
    release_base_override: Option<&str>,
    rc_dev_base_url: &str,
    allow_http_loopback: bool,
    dirs: &SidecarDirs,
    staging_parent: &Path,
    transport: &dyn Transport,
    verify_release_sums: VS,
    verify_rc_dev_manifest: VM,
    validate_item: VB,
) -> Result<ProvisionReport, ProvisionError>
where
    VS: Fn(&str, &str, &str, &str) -> Result<String, ProvisionError>,
    VM: Fn(&str, &str, &str) -> Result<String, ProvisionError>,
    VB: Fn(&StrassenSwapItem, &[&Path]) -> Result<(), ProvisionError>,
{
    provision_legacy_llama_runtime(
        target,
        backend,
        channel,
        run_rc_dev_refresh,
        false,
        pinned_tag,
        hub_software_url,
        releases_api_url,
        release_base_override,
        rc_dev_base_url,
        allow_http_loopback,
        dirs,
        staging_parent,
        transport,
        verify_release_sums,
        verify_rc_dev_manifest,
        validate_item,
        |_, _| Ok(()),
    )
}

// LEGACY(cr-401): Provisions `cozy-llama` + `libllama`/`libggml-*` + CUDA/cuDNN redistrib libs
// only. Never downloads, validates, or swaps per-SM CUDA sidecars or `.metallib`.
#[allow(clippy::too_many_arguments)]
pub(super) fn provision_legacy_llama_runtime<VS, VM, VB, PL>(
    target: &str,
    backend: &GpuBackend,
    channel: &ReleaseChannel,
    run_rc_dev_refresh: bool,
    force: bool,
    pinned_tag: Option<&str>,
    hub_software_url: Option<&str>,
    releases_api_url: &str,
    release_base_override: Option<&str>,
    rc_dev_base_url: &str,
    allow_http_loopback: bool,
    dirs: &SidecarDirs,
    staging_parent: &Path,
    transport: &dyn Transport,
    verify_release_sums: VS,
    verify_rc_dev_manifest: VM,
    validate_item: VB,
    probe_llama: PL,
) -> Result<ProvisionReport, ProvisionError>
where
    VS: Fn(&str, &str, &str, &str) -> Result<String, ProvisionError>,
    VM: Fn(&str, &str, &str) -> Result<String, ProvisionError>,
    VB: Fn(&StrassenSwapItem, &[&Path]) -> Result<(), ProvisionError>,
    PL: Fn(&Path, &[&Path]) -> Result<(), String>,
{
    let completeness = check_completeness_with_probes(dirs, target, backend, |_, _| Ok(()), &probe_llama);
    let mut report = ProvisionReport {
        release_tag: None,
        signer: None,
        installed_items: Vec::new(),
        rc_dev_updated: Vec::new(),
    };

    // Phase A: Provision missing (or outdated when `force` is true) legacy `cozy-llama` +
    // `libllama`/`libggml-*` + CUDA/cuDNN redistrib libs from a verified `strassen-v*` release.
    if !completeness.missing_runtime_items.is_empty() || force {
        let is_tag_fallback_error = |err: &ProvisionError| -> bool {
            matches!(
                err.code,
                "unattested"
                    | "sums_missing"
                    | "release_not_found"
                    | "binary_incompatible"
                    | "llama_downgrade_refused"
            )
        };

        let install_tag = |tag: String| -> Result<(String, String, Vec<String>), ProvisionError> {
            let base_url = match release_base_override {
                Some(custom) => format!("{}/{tag}", custom.trim_end_matches('/')),
                None => release::strassen_dir(&tag)
                    .map_err(|e| ProvisionError::new(e.code, e.message))?,
            };
            let sums_url = format!("{base_url}/STRASSEN-SHA256SUMS");
            let sums = transport.get_text(&sums_url)?.ok_or_else(|| {
                ProvisionError::new(
                    "sums_missing",
                    format!("Strassen release {tag} is missing its checksum manifest ({sums_url})."),
                )
            })?;
            let bundles_url = format!("{base_url}/STRASSEN-SHA256SUMS.sigstore.jsonl");
            let bundles = transport.get_text(&bundles_url)?.ok_or_else(|| {
                ProvisionError::new(
                    "unattested",
                    format!("Strassen release {tag} is missing its Sigstore attestation bundle ({bundles_url})."),
                )
            })?;
            let signer = verify_release_sums(&tag, &sums, &bundles_url, &bundles)?;
            tracing::debug!(
                target: crate::config::MACHINE,
                tag = %tag,
                signer = %signer,
                "verified Strassen release STRASSEN-SHA256SUMS signature for legacy llama runtime"
            );

            let runtime_stamp = dirs.lib_dir.join(".strassen-runtime.sha256");
            let need_runtime = if !completeness.missing_runtime_items.is_empty() {
                true
            } else if force {
                if let Some(expected_sha) = runtime_archive_asset(target)
                    .and_then(|archive_name| release::parse_sha256sums(&sums, archive_name))
                {
                    let current_stamp = fs::read_to_string(&runtime_stamp)
                        .ok()
                        .map(|s| s.trim().to_ascii_lowercase());
                    current_stamp.as_deref() != Some(expected_sha.as_str())
                } else {
                    false
                }
            } else {
                false
            };

            if !need_runtime {
                return Ok((tag, signer, Vec::new()));
            }

            let staging_dir = create_staging_dir(staging_parent, "legacy-llama-runtime")?;
            let _cleanup = StagingCleanup(staging_dir.clone());
            let extract_dir = staging_dir.join("extracted");

            let archive_name = runtime_archive_asset(target).ok_or_else(|| {
                ProvisionError::new(
                    "unsupported_target",
                    format!("no Strassen runtime release archive exists for target {target:?}"),
                )
            })?;
            let expected_sha = release::parse_sha256sums(&sums, archive_name).ok_or_else(|| {
                ProvisionError::new(
                    "release_not_found",
                    format!("Strassen release {tag} STRASSEN-SHA256SUMS is missing `{archive_name}`"),
                )
            })?;
            let archive_url = format!("{base_url}/{archive_name}");
            let staged_archive = staging_dir.join(archive_name);
            let actual_sha = transport.download_to_file(&archive_url, &staged_archive)?;
            if actual_sha != expected_sha {
                return Err(ProvisionError::new(
                    "sha256_mismatch",
                    format!(
                        "{archive_name}: downloaded sha256 {actual_sha} does not match STRASSEN-SHA256SUMS {expected_sha}"
                    ),
                ));
            }
            let extracted = release::extract_strassen_archive(&staged_archive, &extract_dir, true)
                .map_err(|e| ProvisionError::new(e.code, e.message))?;
            let mut runtime_items: Vec<StrassenSwapItem> = Vec::new();
            for entry in extracted {
                // Multi-call `cozy` embeds `cozy-runtime` (`cl-1359`), `cozy-llm` is retired (`cr-361`),
                // and kernel sidecars / `.metallib` are owned exclusively by Track 1 (`cr-404`).
                if matches!(
                    entry.name.as_str(),
                    "cozy-runtime"
                        | "cozy-runtime.exe"
                        | "cozy-llm"
                        | "cozy-llm.exe"
                        | STRASSEN_APPLE_METALLIB
                ) || release::is_strassen_sidecar_name(&entry.name)
                {
                    continue;
                }
                let target_path = match entry.kind {
                    StrassenFileKind::Executable => dirs.bin_dir.join(&entry.name),
                    StrassenFileKind::Library => dirs.lib_dir.join(&entry.name),
                };
                runtime_items.push(StrassenSwapItem {
                    name: entry.name,
                    kind: entry.kind,
                    staged: entry.path,
                    symlink_target: entry.symlink_target,
                    target: target_path,
                });
            }

            if runtime_items.is_empty() {
                return Ok((tag, signer, Vec::new()));
            }

            let mut lib_dir_bufs = Vec::new();
            if extract_dir.is_dir() {
                lib_dir_bufs.push(extract_dir.clone());
            }
            lib_dir_bufs.push(staging_dir.clone());
            for dir in dirs.all_lib_dirs() {
                let p = dir.to_path_buf();
                if !lib_dir_bufs.contains(&p) {
                    lib_dir_bufs.push(p);
                }
            }
            let lib_dirs: Vec<&Path> = lib_dir_bufs.iter().map(PathBuf::as_path).collect();
            for item in &runtime_items {
                if item.symlink_target.is_none() {
                    validate_item(item, &lib_dirs)?;
                }
            }

            let backups = backup_strassen_targets(&runtime_items).map_err(|e| {
                ProvisionError::new("swap_backup_failed", format!("backup before swap failed: {e}"))
            })?;
            swap_strassen_items(&runtime_items, &backups).map_err(|e| {
                ProvisionError::new("swap_failed", format!("atomic swap failed (rolled back): {e}"))
            })?;
            cleanup_strassen_backups(&backups);
            let _ = platform::durable::replace(&runtime_stamp, expected_sha.as_bytes(), 0o644);

            Ok((
                tag,
                signer,
                runtime_items.into_iter().map(|i| i.name).collect(),
            ))
        };

        let phase_a = (|| -> Result<(String, String, Vec<String>), ProvisionError> {
            if let Some(explicit) = pinned_tag.map(str::trim).filter(|s| !s.is_empty()) {
                let tag = normalize_hub_strassen_tag(explicit).ok_or_else(|| {
                    ProvisionError::new(
                        "invalid_release_tag",
                        format!(
                            "invalid Strassen release tag {explicit:?} (expected strassen-v* or strassen-rc-*)"
                        ),
                    )
                })?;
                return install_tag(tag);
            }

            let mut tried_hub_tag: Option<String> = None;
            let mut first_err: Option<ProvisionError> = None;
            if let Some(software_url) = hub_software_url.map(str::trim).filter(|s| !s.is_empty()) {
                match transport.get_text(software_url) {
                    Ok(Some(body)) => {
                        if let Some(resolved) = resolve_tag_from_hub_software(&body) {
                            tracing::debug!(
                                target: crate::config::MACHINE,
                                tag = %resolved,
                                url = %software_url,
                                "resolved Strassen release tag from TensorHub /v1/software for legacy llama runtime"
                            );
                            match install_tag(resolved.clone()) {
                                Ok(ok) => return Ok(ok),
                                Err(err) if is_tag_fallback_error(&err) => {
                                    tracing::warn!(
                                        target: crate::config::MACHINE,
                                        tag = %resolved,
                                        "Strassen release {resolved} from TensorHub could not be used ({err}); checking GitHub releases"
                                    );
                                    tried_hub_tag = Some(resolved);
                                    first_err = Some(err);
                                }
                                Err(err) => return Err(err),
                            }
                        }
                    }
                    Ok(None) => {}
                    Err(err) => {
                        tracing::debug!(
                            target: crate::config::MACHINE,
                            url = %software_url,
                            "TensorHub /v1/software lookup skipped (falling back to GitHub releases): {err}"
                        );
                    }
                }
            }

            let json = match transport.get_text(releases_api_url) {
                Ok(Some(json)) => json,
                Ok(None) => {
                    return Err(first_err.unwrap_or_else(|| {
                        ProvisionError::new(
                            "release_not_found",
                            format!("{releases_api_url} returned 404"),
                        )
                    }));
                }
                Err(err) => return Err(first_err.unwrap_or(err)),
            };
            let candidates = match select_candidate_tags_for_channel(&json, channel) {
                Ok(candidates) => candidates,
                Err(err) => return Err(first_err.unwrap_or(err)),
            };

            for candidate in candidates {
                if tried_hub_tag.as_deref() == Some(candidate.as_str()) {
                    continue;
                }
                match install_tag(candidate.clone()) {
                    Ok(ok) => return Ok(ok),
                    Err(err) if is_tag_fallback_error(&err) => {
                        tracing::warn!(
                            target: crate::config::MACHINE,
                            tag = %candidate,
                            "Strassen release {candidate} could not be used ({err}); trying next candidate if available"
                        );
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                    Err(err) => return Err(err),
                }
            }

            Err(first_err.unwrap_or_else(|| {
                ProvisionError::new(
                    "release_not_found",
                    "no verified Strassen release could be installed",
                )
            }))
        })()?;

        let (tag, signer, items) = phase_a;
        report.release_tag = Some(tag);
        report.signer = Some(signer);
        report.installed_items.extend(items);
    }

    // Phase B (`// LEGACY(cr-401)`): On `-dev`/`-rc` Linux x86_64 builds (when enabled and not
    // overridden by a manual `--strassen` hot-swap), check moving `strassen-rc-dev` manifest for
    // newer verified `cozy-llama` / `libvarena.so` ONLY (never kernel sidecars).
    if run_rc_dev_refresh {
        if let ReleaseChannel::RcDev { rc_minor } = channel {
            if target == "x86_64-unknown-linux-gnu" {
                match sync_rc_dev_local(
                    rc_dev_base_url,
                    target,
                    rc_minor.as_deref(),
                    allow_http_loopback,
                    dirs,
                    staging_parent,
                    transport,
                    &verify_rc_dev_manifest,
                    &validate_item,
                ) {
                    Ok(updated) => {
                        report.rc_dev_updated = updated;
                    }
                    Err(err) => {
                        tracing::warn!(
                            target: crate::config::MACHINE,
                            "local strassen-rc-dev refresh skipped: {err}"
                        );
                    }
                }
            }
        }
    }

    Ok(report)
}

// LEGACY(cr-401): Refreshes only `cozy-llama` / `libvarena.so` from `strassen-rc-dev`; never
// touches per-SM CUDA sidecars or `.metallib`.
#[allow(clippy::too_many_arguments)]
fn sync_rc_dev_local<VM, VB>(
    base_url: &str,
    expected_target: &str,
    expected_rc_minor: Option<&str>,
    allow_http_loopback: bool,
    dirs: &SidecarDirs,
    staging_parent: &Path,
    transport: &dyn Transport,
    verify_rc_dev_manifest: &VM,
    validate_item: &VB,
) -> Result<Vec<String>, ProvisionError>
where
    VM: Fn(&str, &str, &str) -> Result<String, ProvisionError>,
    VB: Fn(&StrassenSwapItem, &[&Path]) -> Result<(), ProvisionError>,
{
    let (_manifest_url, manifest_text) =
        fetch_with_fallback(transport, base_url, MANIFEST_ASSET, MANIFEST_ASSET_OLD)?;
    let (bundles_url, bundles_text) = fetch_with_fallback(
        transport,
        base_url,
        MANIFEST_BUNDLES_ASSET,
        MANIFEST_BUNDLES_ASSET_OLD,
    )?;
    let signer = verify_rc_dev_manifest(&manifest_text, &bundles_url, &bundles_text)?;
    tracing::debug!(
        target: crate::config::MACHINE,
        signer = %signer,
        "verified strassen-rc-dev manifest for legacy llama runtime"
    );

    let pinned_prefix = base_url.trim_end_matches('/').to_owned();
    let manifest = parse_manifest(
        &manifest_text,
        expected_target,
        expected_rc_minor,
        Some(&pinned_prefix),
        allow_http_loopback,
    )
    .map_err(|e| ProvisionError::new(e.code, e.message))?;

    let mut pending = Vec::new();
    for (name, entry) in &manifest.binaries {
        let kind = match name.as_str() {
            "cozy-llama" => StrassenFileKind::Executable,
            "libvarena.so" => StrassenFileKind::Library,
            _ => continue,
        };
        let dest = match kind {
            StrassenFileKind::Executable => {
                // Skip if shadowed by a read-only system copy in `extra_bin_dirs` when our
                // writable `bin_dir` doesn't own the active copy.
                if !dirs.bin_dir.join(name).is_file()
                    && dirs.extra_bin_dirs.iter().any(|d| d.join(name).is_file())
                {
                    continue;
                }
                dirs.bin_dir.join(name)
            }
            StrassenFileKind::Library => {
                if !dirs.lib_dir.join(name).is_file()
                    && dirs.extra_lib_dirs.iter().any(|d| d.join(name).is_file())
                {
                    continue;
                }
                dirs.lib_dir.join(name)
            }
        };
        let local_sha = file_sha256(&dest).map_err(|e| {
            ProvisionError::new("local_hash_error", format!("cannot hash {}: {e}", dest.display()))
        })?;
        if local_sha.as_deref() == Some(entry.sha256.as_str()) {
            continue;
        }
        pending.push((name.clone(), kind, dest, entry.url.clone(), entry.sha256.clone()));
    }

    if pending.is_empty() {
        return Ok(Vec::new());
    }

    let staging_dir = create_staging_dir(staging_parent, "local-rc-dev")?;
    let _cleanup = StagingCleanup(staging_dir.clone());

    let mut swap_items = Vec::with_capacity(pending.len());
    let mut first_err: Option<ProvisionError> = None;
    for (name, kind, target_path, url, expected_sha) in pending {
        let staged = staging_dir.join(&name);
        let actual_sha = match transport.download_to_file(&url, &staged) {
            Ok(sha) => sha,
            Err(err) => {
                let _ = fs::remove_file(&staged);
                tracing::warn!(
                    target: crate::config::MACHINE,
                    item = %name,
                    "skipping strassen-rc-dev item whose download failed during local sync: {err}"
                );
                if first_err.is_none() {
                    first_err = Some(err);
                }
                continue;
            }
        };
        if actual_sha != expected_sha {
            let _ = fs::remove_file(&staged);
            let err = ProvisionError::new(
                "sha256_mismatch",
                format!(
                    "{name}: downloaded sha256 {actual_sha} does not match manifest {expected_sha}"
                ),
            );
            tracing::warn!(
                target: crate::config::MACHINE,
                item = %name,
                "rejecting strassen-rc-dev item with sha256 mismatch during local sync: {err}"
            );
            if first_err.is_none() {
                first_err = Some(err);
            }
            continue;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            fs::set_permissions(&staged, fs::Permissions::from_mode(0o755)).map_err(|e| {
                ProvisionError::new("io_error", format!("chmod {}: {e}", staged.display()))
            })?;
        }
        swap_items.push(StrassenSwapItem {
            name,
            kind,
            staged,
            symlink_target: None,
            target: target_path,
        });
    }

    let mut lib_dir_bufs = vec![staging_dir.clone()];
    for dir in dirs.all_lib_dirs() {
        let p = dir.to_path_buf();
        if !lib_dir_bufs.contains(&p) {
            lib_dir_bufs.push(p);
        }
    }
    let lib_dirs: Vec<&Path> = lib_dir_bufs.iter().map(PathBuf::as_path).collect();
    let mut valid_items = Vec::with_capacity(swap_items.len());
    for item in swap_items {
        match validate_item(&item, &lib_dirs) {
            Ok(()) => valid_items.push(item),
            Err(err) => {
                tracing::warn!(
                    target: crate::config::MACHINE,
                    item = %item.name,
                    "skipping incompatible strassen-rc-dev item during local sync: {err}"
                );
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
    }
    if valid_items.is_empty() {
        if let Some(err) = first_err {
            return Err(err);
        }
        return Ok(Vec::new());
    }

    let backups = backup_strassen_targets(&valid_items).map_err(|e| {
        ProvisionError::new("swap_backup_failed", format!("backup before swap failed: {e}"))
    })?;
    swap_strassen_items(&valid_items, &backups).map_err(|e| {
        ProvisionError::new("swap_failed", format!("atomic swap failed (rolled back): {e}"))
    })?;
    cleanup_strassen_backups(&backups);

    Ok(valid_items.into_iter().map(|i| i.name).collect())
}

/// Production validator for staged Strassen executables, shared libraries, per-SM sidecars, and `.metallib`.
fn validate_staged_item(
    item: &StrassenSwapItem,
    lib_dirs: &[&Path],
) -> Result<(), ProvisionError> {
    match item.kind {
        StrassenFileKind::Executable => {
            if matches!(item.name.as_str(), "cozy-llama" | "cozy-llama.exe") {
                super::binary::check_cozy_llama_replacement(
                    &item.staged,
                    Some(&item.target),
                    lib_dirs,
                    cuda_devices_visible(),
                )
                .map(drop)
                .map_err(|err| {
                    ProvisionError::new(err.code(), format!("{}: {}", item.name, err.message()))
                })
            } else {
                super::binary::check_strassen_executable(&item.staged, lib_dirs)
                    .map(drop)
                    .map_err(|why| {
                        ProvisionError::new("binary_incompatible", format!("{}: {why}", item.name))
                    })
            }
        }
        StrassenFileKind::Library => {
            let check = if item.name == STRASSEN_APPLE_METALLIB {
                super::binary::check_metallib_header(&item.staged)
            } else {
                super::binary::check_native_header(&item.staged)
            };
            check.map_err(|why| {
                ProvisionError::new("binary_incompatible", format!("{}: {why}", item.name))
            })?;
            if release::is_strassen_sidecar_name(&item.name) {
                super::binary::check_strassen_sidecar_abi(&item.staged, lib_dirs).map_err(
                    |why| {
                        ProvisionError::new(
                            "sidecar_abi_mismatch",
                            format!("{}: {why}", item.name),
                        )
                    },
                )?;
            }
            Ok(())
        }
    }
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
            (Some(bin), Some(lib)) => is_dir_writable(bin) && is_dir_writable(lib),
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
    })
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
                names.push("llama.dll".to_owned());
                names.push("varena.dll".to_owned());
            } else {
                names.push("libllama.so".to_owned());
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

/// Entrypoint called during Engine boot after GPU discovery (both local machines and remote rentals).
///
/// - CPU-only hosts (`gpus.is_empty()`): immediate no-op returning `None`.
/// - Acquires the cross-process lock on `~/.cozy/sidecars/.install.lock` (`cl-1370`) so Engine
///   boot, `SidecarHealer`, background `strassen-rc-dev` refresh, `cozy doctor --install-gpu`,
///   and `cozy update --sidecars` never race on sidecar swaps.
/// - Warm boot when all required sidecars are already present AND pass ABI + `cozy-llama --self-check`:
///   returns immediately without blocking boot on GitHub; on local `-dev`/`-rc` Linux x86_64 builds
///   (unless a manual `--strassen` override is active), spawns the `strassen-rc-dev` refresh
///   asynchronously on `runtime` (rentals already synced via `rc_autoupdate::sync_strassen_on_boot`).
/// - Cold boot or ABI-mismatched boot (missing or ABI-stale per-SM sidecar on local OR rental):
///   downloads, verifies (Sigstore + SHA-256 + `check_strassen_sidecar_abi` + `cozy-llama --self-check`),
///   and atomically swaps ONLY missing/incompatible items fail-open, invalidating `updates`'s
///   Strassen digest cache on swap.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ensure_on_boot(
    paths: &Paths,
    home: &Home,
    updates: &Arc<Updates>,
    gpus: &[Gpu],
    runtime: &tokio::runtime::Handle,
    hub_origin: Option<&str>,
    dev: bool,
    rental: bool,
    allow_unpinned_kernels: bool,
) -> Option<ProvisionedEnv> {
    let backend = detect_gpu_backend(gpus, std::env::consts::OS)?;
    let dirs = match resolve_dirs(paths, home) {
        Ok(dirs) => dirs,
        Err(err) => {
            tracing::warn!(
                target: crate::config::MACHINE,
                "GPU sidecar provisioning skipped (cannot prepare sidecar directory): {err}"
            );
            return None;
        }
    };

    let manual_override = updates.has_manual_strassen_override() || allow_unpinned_kernels;
    set_allow_unpinned_kernels_for_executors(manual_override);
    let pins = current_pins_report();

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
                return None;
            }
            let lib_dir = resolve_active_lib_dir(&dirs, release::TARGET, &backend);
            return Some(ProvisionedEnv {
                lib_dir,
                backend,
                target_os: std::env::consts::OS,
            });
        }
    };

    let channel = select_release_channel(::api::VERSION, dev);
    let allow_rc_dev = matches!(channel, ReleaseChannel::RcDev { .. })
        && release::TARGET == "x86_64-unknown-linux-gnu"
        && !manual_override;
    if manual_override && matches!(channel, ReleaseChannel::RcDev { .. }) {
        tracing::info!(
            target: crate::config::MACHINE,
            "strassen-rc-dev routine refresh skipped: manual --strassen override is active"
        );
    }

    let pinned_tag: Option<String> = None;
    let rc_dev_base = release::strassen_rc_dev_dir();
    let staging_parent = paths.update("local-sidecars");
    let download_url_override = ::api::env::environment()
        .get("COZY_DOWNLOAD_URL")
        .map(String::as_str);

    let initial = check_completeness_for_host(&dirs, release::TARGET, &backend, manual_override);
    if initial.is_complete() {
        // Warm boot: never block `serve` or Calcifer's `InProcessHost::boot_local` on GitHub.
        // LEGACY(cr-401): on non-rental `-dev`/`-rc` Linux x86_64 hosts, run `cozy-llama`-only
        // background refresh (rentals already synced synchronously in `rc_autoupdate::sync_strassen_on_boot`).
        if !rental && allow_rc_dev {
            let rc_minor = channel.preferred_minor().map(str::to_owned);
            let bg_dirs = dirs.clone();
            let bg_home = home.clone();
            let bg_updates = Arc::clone(updates);
            let bg_runtime = runtime.clone();
            runtime.spawn_blocking(move || {
                let Ok(_bg_lock) = acquire_sidecars_lock(&bg_home) else {
                    return;
                };
                let transport = HttpTransport {
                    runtime: bg_runtime,
                };
                match sync_rc_dev_local(
                    &rc_dev_base,
                    release::TARGET,
                    rc_minor.as_deref(),
                    false,
                    &bg_dirs,
                    &staging_parent,
                    &transport,
                    &|manifest, bundles_url, lines| {
                        release::strassen_rc_dev_manifest(manifest, bundles_url, lines)
                            .map_err(|e| ProvisionError::new(e.code, e.message))
                    },
                    &validate_staged_item,
                ) {
                    Ok(updated) if !updated.is_empty() => {
                        bg_updates.invalidate_strassen_sha256();
                        tracing::info!(
                            target: crate::config::MACHINE,
                            "refreshed legacy llama binaries from strassen-rc-dev [{}]",
                            updated.join(", ")
                        );
                    }
                    Ok(_) => {}
                    Err(err) => {
                        tracing::warn!(
                            target: crate::config::MACHINE,
                            "local strassen-rc-dev background refresh skipped: {err}"
                        );
                    }
                }
            });
        }
        let lib_dir = resolve_active_lib_dir(&dirs, release::TARGET, &backend);
        return Some(ProvisionedEnv {
            lib_dir,
            backend,
            target_os: std::env::consts::OS,
        });
    }

    tracing::info!(
        target: crate::config::MACHINE,
        rental,
        missing_runtime = ?initial.missing_runtime_items,
        missing_sm = ?initial.missing_sm_arches,
        "provisioning missing or incompatible GPU sidecars on demand"
    );

    let transport = HttpTransport {
        runtime: runtime.clone(),
    };
    let mut swapped_any = false;
    let mut kernel_provision_err: Option<ProvisionError> = None;

    // Track 1: Kernel Sidecars (CUDA `.so`/`.dll` + macOS `.metallib`), 100% `KERNEL_PINS`-driven.
    if !initial.missing_sm_arches.is_empty() {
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

    // Track 2 (`// LEGACY(cr-401)`): `cozy-llama` + `libllama`/`libggml-*` + CUDA/cuDNN redistrib libs.
    if !initial.missing_runtime_items.is_empty() {
        let hub_software_url = hub_origin
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|origin| format!("{}/v1/software", origin.trim_end_matches('/')));
        let require_gpu = matches!(backend, GpuBackend::Cuda(_)) && cuda_devices_visible();

        match provision_legacy_llama_runtime(
            release::TARGET,
            &backend,
            &channel,
            allow_rc_dev,
            false,
            pinned_tag.as_deref(),
            hub_software_url.as_deref(),
            RELEASES_API_URL,
            None,
            &rc_dev_base,
            false,
            &dirs,
            &staging_parent,
            &transport,
            |tag, sums, bundles_url, lines| {
                release::strassen_sums(tag, sums, bundles_url, lines)
                    .map_err(|e| ProvisionError::new(e.code, e.message))
            },
            |manifest, bundles_url, lines| {
                release::strassen_rc_dev_manifest(manifest, bundles_url, lines)
                    .map_err(|e| ProvisionError::new(e.code, e.message))
            },
            validate_staged_item,
            |path, lib_dirs| {
                super::binary::check_cozy_llama_self_check(path, lib_dirs, require_gpu).map(drop)
            },
        ) {
            Ok(report) => {
                if !report.installed_items.is_empty() || !report.rc_dev_updated.is_empty() {
                    swapped_any = true;
                }
                if !report.installed_items.is_empty() {
                    tracing::info!(
                        target: crate::config::MACHINE,
                        tag = report.release_tag.as_deref().unwrap_or("unknown"),
                        bin_dir = %dirs.bin_dir.display(),
                        lib_dir = %dirs.lib_dir.display(),
                        "provisioned legacy llama runtime sidecars [{}]",
                        report.installed_items.join(", ")
                    );
                }
                if !report.rc_dev_updated.is_empty() {
                    tracing::info!(
                        target: crate::config::MACHINE,
                        "refreshed legacy llama binaries from strassen-rc-dev [{}]",
                        report.rc_dev_updated.join(", ")
                    );
                }
            }
            Err(err) => {
                tracing::warn!(
                    target: crate::config::MACHINE,
                    "legacy llama runtime provisioning skipped (offline or unavailable): {err}"
                );
            }
        }
    }

    if swapped_any {
        updates.invalidate_strassen_sha256();
    }

    // Fail closed: NEVER return a sidecar directory containing a missing, digest-mismatched,
    // or unverified pinned kernel sidecar when replacement failed.
    if let Some(err) = kernel_provision_err {
        tracing::error!(
            target: crate::config::MACHINE,
            "refusing to expose unverified GPU sidecar directory {}: {err}",
            dirs.lib_dir.display()
        );
        return None;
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
        return None;
    }

    let lib_dir = resolve_active_lib_dir(&dirs, release::TARGET, &backend);
    Some(ProvisionedEnv {
        lib_dir,
        backend,
        target_os: std::env::consts::OS,
    })
}

/// Explicit on-demand GPU sidecar installer entrypoint called by Calcifer (`POST /v1/sidecars/provision`)
/// on behalf of `cozy doctor --install-gpu`, `cozy doctor --fix`, and `cozy update --sidecars` (`cl-1370`).
///
/// Shares the exact same installer logic, Sigstore + SHA-256 + ABI + `cozy-llama --self-check`
/// validation, and exclusive cross-process lock (`~/.cozy/sidecars/.install.lock`) as Engine boot.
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
            release_tag: None,
            backend: None,
            bin_dir: None,
            lib_dir: None,
            installed_items: Vec::new(),
            unavailable_sm_arches: Vec::new(),
            unsupported_sm_arches: Vec::new(),
            signer: None,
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

    let completeness = check_completeness(&dirs, release::TARGET, &backend);
    if completeness.is_complete() && !opts.force {
        return Ok(ProvisionOutcome {
            status: ProvisionStatus::UpToDate,
            release_tag: None,
            backend: Some(backend),
            bin_dir: Some(dirs.bin_dir),
            lib_dir: Some(dirs.lib_dir),
            installed_items: Vec::new(),
            unavailable_sm_arches: Vec::new(),
            unsupported_sm_arches: probe.unsupported_sm_arches,
            signer: None,
            note: None,
        });
    }

    let channel = select_release_channel(::api::VERSION, opts.dev);
    let pinned_tag = opts
        .target_tag
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let hub_software_url = opts
        .hub_origin
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|origin| format!("{}/v1/software", origin.trim_end_matches('/')));
    let rc_dev_base = release::strassen_rc_dev_dir();
    let staging_parent = home.tmp_dir();
    let transport = HttpTransport { runtime };
    let download_url_override = ::api::env::environment()
        .get("COZY_DOWNLOAD_URL")
        .map(String::as_str);

    // Track 1: Kernel Sidecars (100% `KERNEL_PINS`-driven).
    let pins = current_pins_report();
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

    // Track 2 (`// LEGACY(cr-401)`): `cozy-llama` + `libllama`/`libggml-*` + CUDA/cuDNN redistrib libs.
    let require_gpu = matches!(backend, GpuBackend::Cuda(_)) && cuda_devices_visible();
    let report = provision_legacy_llama_runtime(
        release::TARGET,
        &backend,
        &channel,
        false,
        opts.force,
        pinned_tag,
        hub_software_url.as_deref(),
        RELEASES_API_URL,
        None,
        &rc_dev_base,
        false,
        &dirs,
        &staging_parent,
        &transport,
        |tag, sums, bundles_url, lines| {
            release::strassen_sums(tag, sums, bundles_url, lines)
                .map_err(|e| ProvisionError::new(e.code, e.message))
        },
        |manifest, bundles_url, lines| {
            release::strassen_rc_dev_manifest(manifest, bundles_url, lines)
                .map_err(|e| ProvisionError::new(e.code, e.message))
        },
        validate_staged_item,
        |path, lib_dirs| {
            super::binary::check_cozy_llama_self_check(path, lib_dirs, require_gpu).map(drop)
        },
    )
    .map_err(provision_error_to_api)?;

    let mut installed_items = kernel_installed;
    installed_items.extend(report.installed_items);
    installed_items.extend(report.rc_dev_updated);
    let status = if installed_items.is_empty() {
        ProvisionStatus::UpToDate
    } else {
        ProvisionStatus::Installed
    };
    Ok(ProvisionOutcome {
        status,
        release_tag: report.release_tag,
        backend: Some(backend),
        bin_dir: Some(dirs.bin_dir),
        lib_dir: Some(dirs.lib_dir),
        installed_items,
        unavailable_sm_arches: Vec::new(),
        unsupported_sm_arches: probe.unsupported_sm_arches,
        signer: report.signer,
        note: None,
    })
}

fn provision_error_to_api(err: ProvisionError) -> ::api::error::Error {
    use ::api::error::{Error, Kind};
    let kind = match err.code {
        "invalid_release_tag" => Kind::Usage,
        "release_not_found" | "sums_missing" | "unpinned_kernel_missing" => Kind::NotFound,
        "unattested"
        | "sha256_mismatch"
        | "binary_incompatible"
        | "llama_downgrade_refused"
        | "sidecar_abi_mismatch"
        | "kernel_pin_invalid"
        | "strassen_sidecar_protected"
        | "strassen_file_refused" => Kind::Validation,
        "io_error" | "swap_backup_failed" | "swap_failed" | "local_hash_error" => Kind::Internal,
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
    hub_origin: Option<String>,
    dev: bool,
    rental: bool,
    allow_unpinned_kernels: bool,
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
        hub_origin: Option<String>,
        dev: bool,
        rental: bool,
        allow_unpinned_kernels: bool,
    ) -> Option<Self> {
        let backend = detect_gpu_backend(&gpus, std::env::consts::OS)?;
        Some(Self {
            paths,
            home,
            updates,
            gpus,
            backend,
            runtime,
            hub_origin,
            dev,
            rental,
            allow_unpinned_kernels,
            state: Mutex::new(HealerState::default()),
        })
    }

    /// Non-blocking read of the last verified sidecar library directory, if any.
    pub(crate) fn cached_lib_dir(&self) -> Option<PathBuf> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.last_env.as_ref().map(|env| env.lib_dir.clone())
    }

    /// Ensures the host's required GPU sidecars are present and ABI-compatible before spawning
    /// a native executor. Fast-paths via `fs::metadata` (~10 µs) when the previously verified
    /// sidecar files on disk are unchanged; otherwise acquires the single-flight lock to probe
    /// and heal on demand.
    pub(crate) fn ensure_ready(&self) -> Option<ProvisionedEnv> {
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

    fn ensure_ready_inner(&self, force: bool) -> (Option<ProvisionedEnv>, bool) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let manual_override =
            self.updates.has_manual_strassen_override() || self.allow_unpinned_kernels;
        set_allow_unpinned_kernels_for_executors(manual_override);
        let Ok(dirs) = resolve_dirs(&self.paths, &self.home) else {
            return (None, false);
        };
        let current_stamps = collect_sidecar_stamps(&dirs, release::TARGET, &self.backend);

        if !force
            && current_stamps.is_some()
            && !guard.verified_stamps.is_empty()
            && current_stamps.as_deref() == Some(guard.verified_stamps.as_slice())
        {
            return (guard.last_env.clone(), false);
        }

        if force {
            guard.verified_stamps.clear();
            guard.last_failed = None;
        } else if let Some(failed_at) = guard.last_failed {
            if failed_at.elapsed() < ON_DEMAND_FAILURE_COOLDOWN {
                return (guard.last_env.clone(), false);
            }
        }

        // Fast check without network if completeness + ABI probe already pass.
        if check_completeness_for_host(&dirs, release::TARGET, &self.backend, manual_override)
            .is_complete()
        {
            if let Some(stamps) = collect_sidecar_stamps(&dirs, release::TARGET, &self.backend) {
                guard.verified_stamps = stamps;
            }
            guard.last_failed = None;
            let env = ProvisionedEnv {
                lib_dir: resolve_active_lib_dir(&dirs, release::TARGET, &self.backend),
                backend: self.backend.clone(),
                target_os: std::env::consts::OS,
            };
            guard.last_env = Some(env.clone());
            return (Some(env), false);
        }

        // Missing or ABI-mismatched: run full verified download + atomic swap on demand.
        let env = ensure_on_boot(
            &self.paths,
            &self.home,
            &self.updates,
            &self.gpus,
            &self.runtime,
            self.hub_origin.as_deref(),
            self.dev,
            self.rental,
            self.allow_unpinned_kernels,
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
        let safe_env = if post.missing_sm_arches.is_empty() {
            env
        } else {
            // Fail closed: never return or cache a sidecar directory containing a missing,
            // digest-mismatched, or ABI-mismatched kernel sidecar.
            None
        };
        guard.last_env = safe_env.clone();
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
    let lib_str = provisioned.lib_dir.to_string_lossy().into_owned();
    if lib_str.is_empty() {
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

    let updated = prepend_search_path(&lib_str, existing.as_deref(), sep, is_windows);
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
            zw.start_file(*name, zip::write::SimpleFileOptions::default())
                .unwrap();
            zw.write_all(bytes).unwrap();
        }
        zw.finish().unwrap().into_inner()
    }

    struct MockTransport {
        texts: Mutex<BTreeMap<String, Result<Option<String>, ProvisionError>>>,
        blobs: Mutex<BTreeMap<String, Result<Vec<u8>, ProvisionError>>>,
        downloaded_urls: Arc<Mutex<Vec<String>>>,
        text_urls: Arc<Mutex<Vec<String>>>,
    }

    impl MockTransport {
        fn new() -> Self {
            Self {
                texts: Mutex::new(BTreeMap::new()),
                blobs: Mutex::new(BTreeMap::new()),
                downloaded_urls: Arc::new(Mutex::new(Vec::new())),
                text_urls: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn set_text(&self, url: impl Into<String>, value: Result<Option<String>, ProvisionError>) {
            self.texts.lock().unwrap().insert(url.into(), value);
        }

        fn set_blob(&self, url: impl Into<String>, bytes: Vec<u8>) {
            self.blobs.lock().unwrap().insert(url.into(), Ok(bytes));
        }

        fn downloads(&self) -> Vec<String> {
            self.downloaded_urls.lock().unwrap().clone()
        }

        fn text_requests(&self) -> Vec<String> {
            self.text_urls.lock().unwrap().clone()
        }
    }

    impl Transport for MockTransport {
        fn get_text(&self, url: &str) -> Result<Option<String>, ProvisionError> {
            self.text_urls.lock().unwrap().push(url.to_owned());
            match self.texts.lock().unwrap().get(url) {
                Some(res) => res.clone(),
                None => Ok(None),
            }
        }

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
    fn completeness_check_detects_missing_sidecar_vs_missing_llama_vs_complete_dir() {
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
        };
        let backend = GpuBackend::Cuda(vec!["sm89".into()]);

        // Empty dir -> missing runtime libs AND missing sm89 sidecar (no standalone cozy-runtime).
        let r0 = check_completeness_with(&dirs, "x86_64-unknown-linux-gnu", &backend);
        assert!(!r0.is_complete());
        assert!(!r0.missing_runtime_items.contains(&"cozy-runtime".to_owned()));
        assert!(r0.missing_runtime_items.contains(&"cozy-llama".to_owned()));
        assert!(!r0.missing_runtime_items.contains(&"libvarena.so".to_owned()));
        assert!(r0.missing_runtime_items.contains(&"libllama.so".to_owned()));
        assert_eq!(r0.missing_sm_arches, vec!["sm89".to_owned()]);

        // Populate llama EXCEPT libllama.so, plus sm89 sidecar (no libvarena.so or cozy-runtime needed).
        fs::write(bin_dir.join("cozy-llama"), b"bin").unwrap();
        fs::write(lib_dir.join("libggml.so.0"), b"lib").unwrap();
        fs::write(lib_dir.join("libggml-cuda.so.0"), b"lib").unwrap();
        fs::write(lib_dir.join("libcudart.so.13"), b"lib").unwrap();
        fs::write(lib_dir.join("libcublas.so.13"), b"lib").unwrap();
        fs::write(lib_dir.join("libcublasLt.so.13"), b"lib").unwrap();
        fs::write(lib_dir.join("libcudnn.so.9"), b"lib").unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm89.so"), b"sm89").unwrap();
        let r1 = check_completeness_with(&dirs, "x86_64-unknown-linux-gnu", &backend);
        assert!(!r1.is_complete());
        assert_eq!(r1.missing_runtime_items, vec!["libllama.so".to_owned()]);
        assert!(r1.missing_sm_arches.is_empty());

        // Add versioned libllama.so.0 -> complete!
        fs::write(lib_dir.join("libllama.so.0"), b"lib").unwrap();
        let r2 = check_completeness_with(&dirs, "x86_64-unknown-linux-gnu", &backend);
        assert!(r2.is_complete(), "expected complete, got {r2:?}");

        // Remove only cozy-llama -> incomplete until cozy-llama is present!
        fs::remove_file(bin_dir.join("cozy-llama")).unwrap();
        let r_rt = check_completeness_with(&dirs, "x86_64-unknown-linux-gnu", &backend);
        assert_eq!(r_rt.missing_runtime_items, vec!["cozy-llama".to_owned()]);
        assert!(r_rt.missing_sm_arches.is_empty());
        fs::write(bin_dir.join("cozy-llama"), b"bin").unwrap();

        // Remove only libstrassen_kernels_sm89.so -> runtime complete, sm89 missing!
        fs::remove_file(lib_dir.join("libstrassen_kernels_sm89.so")).unwrap();
        let r3 = check_completeness_with(&dirs, "x86_64-unknown-linux-gnu", &backend);
        assert!(!r3.is_complete());
        assert!(r3.missing_runtime_items.is_empty());
        assert_eq!(r3.missing_sm_arches, vec!["sm89".to_owned()]);

        // macOS Apple Silicon requires metallib + cozy-llama + libllama/libggml dylibs (no standalone cozy-runtime).
        let mac_tmp = tempfile::tempdir().unwrap();
        let mac_dirs = SidecarDirs {
            bin_dir: mac_tmp.path().to_path_buf(),
            lib_dir: mac_tmp.path().to_path_buf(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
        };
        let mac_r0 = check_completeness_with(&mac_dirs, "aarch64-apple-darwin", &GpuBackend::Metal);
        assert!(!mac_r0.is_complete());
        assert!(!mac_r0.missing_runtime_items.contains(&"cozy-runtime".to_owned()));
        assert!(!mac_r0
            .missing_runtime_items
            .contains(&STRASSEN_APPLE_METALLIB.to_owned()));
        assert_eq!(mac_r0.missing_sm_arches, vec!["apple".to_owned()]);
        assert!(mac_r0
            .missing_summary("aarch64-apple-darwin")
            .contains(&STRASSEN_APPLE_METALLIB.to_owned()));
        fs::write(mac_tmp.path().join("cozy-llama"), b"bin").unwrap();
        fs::write(mac_tmp.path().join(STRASSEN_APPLE_METALLIB), b"MTLB").unwrap();
        fs::write(mac_tmp.path().join("libllama.0.dylib"), b"dylib").unwrap();
        fs::write(mac_tmp.path().join("libggml.0.dylib"), b"dylib").unwrap();
        assert!(
            check_completeness_with(&mac_dirs, "aarch64-apple-darwin", &GpuBackend::Metal).is_complete()
        );
    }

    #[test]
    fn release_channel_selection_and_best_tag_resolution() {
        assert_eq!(
            select_release_channel("0.29.0-dev+g12345678", false),
            ReleaseChannel::RcDev {
                rc_minor: Some("0.29.0".into())
            }
        );
        assert_eq!(
            select_release_channel("0.29.0-rc.1", false),
            ReleaseChannel::RcDev {
                rc_minor: Some("0.29.0".into())
            }
        );
        assert_eq!(
            select_release_channel("0.29.0", true),
            ReleaseChannel::RcDev {
                rc_minor: Some("0.29.0".into())
            }
        );
        assert_eq!(
            select_release_channel("0.29.0", false),
            ReleaseChannel::Stable {
                minor: Some("0.29.0".into())
            }
        );
        assert_eq!(
            select_release_channel("0.29.4", false),
            ReleaseChannel::Stable {
                minor: Some("0.29.0".into())
            }
        );

        // Numeric semver comparison: strassen-v0.29.14 beats strassen-v0.29.14-rc.1 and
        // strassen-v0.29.9, skips drafts, releases without STRASSEN-SHA256SUMS, and non-strassen
        // tags, and prefers matching minor over unrelated major/minor.
        let with_sums = serde_json::json!([{ "name": "STRASSEN-SHA256SUMS" }]);
        let releases = serde_json::json!([
            { "tag_name": "v0.29.2", "draft": false, "assets": with_sums },
            { "tag_name": "strassen-rc-dev", "draft": false, "assets": with_sums },
            { "tag_name": "strassen-v0.29.9", "draft": false, "assets": with_sums },
            { "tag_name": "strassen-v0.29.14-rc.1", "draft": false, "assets": with_sums },
            { "tag_name": "strassen-v0.29.14", "draft": false, "assets": with_sums },
            { "tag_name": "strassen-v0.29.15", "draft": false, "assets": [] },
            { "tag_name": "strassen-v0.29.99", "draft": true, "assets": with_sums },
            { "tag_name": "strassen-v0.30.1", "draft": false, "assets": with_sums }
        ])
        .to_string();
        assert_eq!(
            select_best_strassen_tag(&releases, Some("0.29.0")).unwrap(),
            "strassen-v0.29.14"
        );
        // Unknown minor falls back to highest published strassen-v* with STRASSEN-SHA256SUMS.
        assert_eq!(
            select_best_strassen_tag(&releases, Some("0.31.0")).unwrap(),
            "strassen-v0.30.1"
        );
    }

    #[test]
    fn legacy_llama_runtime_installs_only_llama_libs_never_touches_kernel_sidecars() {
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
        };

        let target = "x86_64-unknown-linux-gnu";
        let backend = GpuBackend::Cuda(vec!["sm89".into()]);
        let channel = select_release_channel("0.29.0", false);

        let archive_bytes = make_zip(&[
            ("strassen-runtime/cozy-runtime", b"new-cozy-runtime"),
            ("strassen-runtime/cozy-llama", b"new-cozy-llama"),
            ("strassen-runtime/libvarena.so", b"new-libvarena"),
            ("strassen-runtime/libllama.so", b"new-libllama"),
            ("strassen-runtime/libggml.so", b"new-libggml"),
            ("strassen-runtime/libggml-cuda.so", b"new-libggml-cuda"),
            ("strassen-runtime/libcudart.so.13", b"new-libcudart"),
            ("strassen-runtime/libcublas.so.13", b"new-libcublas"),
            ("strassen-runtime/libcublasLt.so.13", b"new-libcublasLt"),
            ("strassen-runtime/libcudnn.so.9", b"new-libcudnn"),
            ("strassen-runtime/strassen_kernels_apple.metallib", b"MTLB-ignored"),
        ]);
        let archive_sha = sha256_bytes(&archive_bytes);

        let tag = "strassen-v0.29.14";
        let base_override = "https://example.test/releases/download";
        let tag_base = format!("{base_override}/{tag}");
        let releases_json = serde_json::json!([
            {
                "tag_name": tag,
                "draft": false,
                "assets": [{ "name": "STRASSEN-SHA256SUMS" }]
            }
        ])
        .to_string();

        // 1. SHA-256 mismatch on runtime archive MUST refuse before modifying bin_dir or lib_dir!
        fs::write(lib_dir.join("libvarena.so"), b"existing-varena").unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm89.so"), b"pinned-sm89-untouched").unwrap();
        let bad_transport = MockTransport::new();
        bad_transport.set_text(RELEASES_API_URL, Ok(Some(releases_json.clone())));
        let bad_sums = format!(
            "{bad_sha}  strassen-runtime-x86_64-unknown-linux-gnu.tar.gz\n",
            bad_sha = "f".repeat(64)
        );
        bad_transport.set_text(format!("{tag_base}/STRASSEN-SHA256SUMS"), Ok(Some(bad_sums)));
        bad_transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"bundle\":true}\n".into())),
        );
        bad_transport.set_blob(
            format!("{tag_base}/strassen-runtime-x86_64-unknown-linux-gnu.tar.gz"),
            archive_bytes.clone(),
        );

        let err = provision_legacy_llama_runtime_with(
            target,
            &backend,
            &channel,
            false,
            None,
            None,
            RELEASES_API_URL,
            Some(base_override),
            "https://example.test/rc-dev",
            false,
            &dirs,
            &staging_parent,
            &bad_transport,
            |_, _, _, _| Ok("verified-signer".into()),
            |_, _, _| Ok("verified-rc-dev".into()),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, "sha256_mismatch");
        assert_eq!(fs::read(lib_dir.join("libvarena.so")).unwrap(), b"existing-varena");
        assert!(!bin_dir.join("cozy-llama").exists());

        // 2. Valid SHA-256 installs legacy llama runtime only — never touches sm89 or metallib!
        let ok_transport = MockTransport::new();
        ok_transport.set_text(RELEASES_API_URL, Ok(Some(releases_json)));
        let good_sums = format!(
            "{archive_sha}  strassen-runtime-x86_64-unknown-linux-gnu.tar.gz\n\
             {sm89_sha}  libstrassen_kernels_sm89-linux-x86_64.so\n",
            sm89_sha = "1".repeat(64)
        );
        ok_transport.set_text(format!("{tag_base}/STRASSEN-SHA256SUMS"), Ok(Some(good_sums)));
        ok_transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"bundle\":true}\n".into())),
        );
        ok_transport.set_blob(
            format!("{tag_base}/strassen-runtime-x86_64-unknown-linux-gnu.tar.gz"),
            archive_bytes,
        );

        let report = provision_legacy_llama_runtime_with(
            target,
            &backend,
            &channel,
            false,
            None,
            None,
            RELEASES_API_URL,
            Some(base_override),
            "https://example.test/rc-dev",
            false,
            &dirs,
            &staging_parent,
            &ok_transport,
            |_, _, _, _| Ok("verified-signer".into()),
            |_, _, _| Ok("verified-rc-dev".into()),
            |_, _| Ok(()),
        )
        .unwrap();
        assert_eq!(report.release_tag.as_deref(), Some(tag));
        assert!(!bin_dir.join("cozy-runtime").exists());
        assert!(!lib_dir.join(STRASSEN_APPLE_METALLIB).exists());
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), b"new-cozy-llama");
        assert_eq!(fs::read(lib_dir.join("libvarena.so")).unwrap(), b"new-libvarena");
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm89.so")).unwrap(),
            b"pinned-sm89-untouched"
        );
        assert!(ok_transport
            .downloads()
            .iter()
            .all(|u| !u.contains("libstrassen_kernels_")));

        // 3. Second boot is now complete -> ZERO network calls!
        let second_transport = MockTransport::new();
        let report2 = provision_legacy_llama_runtime_with(
            target,
            &backend,
            &channel,
            false,
            None,
            None,
            RELEASES_API_URL,
            Some(base_override),
            "https://example.test/rc-dev",
            false,
            &dirs,
            &staging_parent,
            &second_transport,
            |_, _, _, _| Ok("verified-signer".into()),
            |_, _, _| Ok("verified-rc-dev".into()),
            |_, _| Ok(()),
        )
        .unwrap();
        assert!(report2.installed_items.is_empty());
        assert!(second_transport.text_requests().is_empty());
        assert!(second_transport.downloads().is_empty());
    }

    #[test]
    fn executor_env_wires_sidecar_path_and_loader_path_cleanly_across_oses() {
        // Linux CUDA: sets STRASSEN_SIDECAR_PATH and prepends LD_LIBRARY_PATH.
        let mut linux_env = BTreeMap::new();
        let linux_host = BTreeMap::from([("LD_LIBRARY_PATH".into(), "/usr/local/cuda/lib64".into())]);
        let linux_prov = ProvisionedEnv {
            lib_dir: PathBuf::from("/home/u/.cozy/bin"),
            backend: GpuBackend::Cuda(vec!["sm89".into()]),
            target_os: "linux",
        };
        apply_executor_env_with(&mut linux_env, &linux_prov, &linux_host);
        assert!(!linux_env.contains_key("STRASSEN_SIDECAR_PATH"));
        assert_eq!(
            linux_env.get("LD_LIBRARY_PATH").map(String::as_str),
            Some("/home/u/.cozy/bin:/usr/local/cuda/lib64")
        );

        // Windows CUDA: preserves host Path case-insensitively and prepends lib_dir; sidecar dir
        // goes on argv, never STRASSEN_SIDECAR_PATH (cr-365).
        let mut win_env = BTreeMap::new();
        let win_host = BTreeMap::from([("Path".into(), r"C:\Windows\System32".into())]);
        let win_prov = ProvisionedEnv {
            lib_dir: PathBuf::from(r"C:\Users\u\.cozy\bin"),
            backend: GpuBackend::Cuda(vec!["sm120".into()]),
            target_os: "windows",
        };
        apply_executor_env_with(&mut win_env, &win_prov, &win_host);
        assert!(!win_env.contains_key("STRASSEN_SIDECAR_PATH"));
        assert_eq!(
            win_env.get("PATH").map(String::as_str),
            Some(r"C:\Users\u\.cozy\bin;C:\Windows\System32")
        );

        // macOS Metal: sets DYLD_LIBRARY_PATH; metallib goes on argv, never STRASSEN_METALLIB_PATH.
        let mut mac_env = BTreeMap::new();
        let mac_host = BTreeMap::new();
        let mac_prov = ProvisionedEnv {
            lib_dir: PathBuf::from("/Users/u/.cozy/bin"),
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
        };
        let target = "x86_64-pc-windows-msvc";
        let backend = GpuBackend::Cuda(vec!["sm120".into()]);

        for file in [
            "cozy-llama.exe",
            "llama.dll",
            "ggml.dll",
            "ggml-cuda.dll",
            "cublasLt64_13.dll",
            "cublas64_13.dll",
            "cudart64_13.dll",
            "cudnn64_9.dll",
            "strassen_kernels_sm120.dll",
        ] {
            fs::write(tmp.path().join(file), b"MZ").unwrap();
        }
        assert!(check_completeness_with(&dirs, target, &backend).is_complete());

        // Removing cozy-llama.exe alone marks runtime incomplete.
        fs::remove_file(tmp.path().join("cozy-llama.exe")).unwrap();
        assert_eq!(
            check_completeness_with(&dirs, target, &backend).missing_runtime_items,
            vec!["cozy-llama.exe".to_owned()]
        );
        fs::write(tmp.path().join("cozy-llama.exe"), b"MZ").unwrap();

        // Removing a Windows CUDA redistrib DLL marks runtime incomplete while keeping sm120 complete.
        fs::remove_file(tmp.path().join("cublasLt64_13.dll")).unwrap();
        let report = check_completeness_with(&dirs, target, &backend);
        assert_eq!(report.missing_runtime_items, vec!["cublasLt64_13.dll".to_owned()]);
        assert!(report.missing_sm_arches.is_empty());

        // Restoring cublasLt64_13.dll and removing sm120 DLL marks ONLY sm120 missing.
        fs::write(tmp.path().join("cublasLt64_13.dll"), b"MZ").unwrap();
        fs::remove_file(tmp.path().join("strassen_kernels_sm120.dll")).unwrap();
        let report2 = check_completeness_with(&dirs, target, &backend);
        assert!(report2.missing_runtime_items.is_empty());
        assert_eq!(report2.missing_sm_arches, vec!["sm120".to_owned()]);
    }

    #[test]
    fn rc_dev_channel_updates_only_changed_binaries_and_skips_unchanged() {
        let tmp = tempfile::tempdir().unwrap();
        let bin_dir = tmp.path().join("bin");
        let lib_dir = tmp.path().join("lib");
        let staging_parent = tmp.path().join("staging");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let existing_llama = b"same-cozy-llama".to_vec();
        let existing_runtime = b"same-cozy-runtime".to_vec();
        let old_varena = b"old-libvarena".to_vec();
        let new_varena = b"newer-libvarena-from-rc-dev".to_vec();

        fs::write(bin_dir.join("cozy-llama"), &existing_llama).unwrap();
        fs::write(bin_dir.join("cozy-runtime"), &existing_runtime).unwrap();
        fs::write(lib_dir.join("libvarena.so"), &old_varena).unwrap();
        fs::write(lib_dir.join("libllama.so"), b"llama").unwrap();
        fs::write(lib_dir.join("libggml.so"), b"ggml").unwrap();
        fs::write(lib_dir.join("libggml-cuda.so"), b"ggml-cuda").unwrap();
        fs::write(lib_dir.join("libcudart.so.13"), b"cudart").unwrap();
        fs::write(lib_dir.join("libcublas.so.13"), b"cublas").unwrap();
        fs::write(lib_dir.join("libcublasLt.so.13"), b"cublasLt").unwrap();
        fs::write(lib_dir.join("libcudnn.so.9"), b"cudnn").unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm89.so"), b"sm89").unwrap();

        let dirs = SidecarDirs {
            bin_dir: bin_dir.clone(),
            lib_dir: lib_dir.clone(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
        };
        let rc_base = "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev";
        let manifest = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "rc_branch": "rc/0.29.0",
            "commit": "abcdef1234567890abcdef1234567890abcdef12",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "cozy-runtime": {
                    "sha256": sha256_bytes(&existing_runtime),
                    "url": format!("{rc_base}/cozy-runtime-abcdef12-linux-x86_64"),
                    "kind": "executable"
                },
                "cozy-llama": {
                    "sha256": sha256_bytes(&existing_llama),
                    "url": format!("{rc_base}/cozy-llama-abcdef12-linux-x86_64"),
                    "kind": "executable"
                },
                "libvarena.so": {
                    "sha256": sha256_bytes(&new_varena),
                    "url": format!("{rc_base}/libvarena-abcdef12-linux-x86_64.so"),
                    "kind": "library"
                }
            }
        })
        .to_string();

        let transport = MockTransport::new();
        transport.set_text(format!("{rc_base}/{MANIFEST_ASSET}"), Ok(Some(manifest)));
        transport.set_text(
            format!("{rc_base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"bundle\":true}\n".into())),
        );
        transport.set_blob(
            format!("{rc_base}/libvarena-abcdef12-linux-x86_64.so"),
            new_varena.clone(),
        );

        let channel = select_release_channel("0.29.0-dev+g12345678", false);
        let backend = GpuBackend::Cuda(vec!["sm89".into()]);

        // When `run_rc_dev_refresh` is false (manual `--strassen` override active), zero requests!
        let skipped_transport = MockTransport::new();
        let skipped = provision_legacy_llama_runtime_with(
            "x86_64-unknown-linux-gnu",
            &backend,
            &channel,
            false,
            None,
            None,
            RELEASES_API_URL,
            None,
            rc_base,
            false,
            &dirs,
            &staging_parent,
            &skipped_transport,
            |_, _, _, _| Ok("unused".into()),
            |_, _, _| Ok("unused".into()),
            |_, _| Ok(()),
        )
        .unwrap();
        assert!(skipped.rc_dev_updated.is_empty());
        assert!(skipped_transport.text_requests().is_empty());
        assert!(skipped_transport.downloads().is_empty());

        let report = provision_legacy_llama_runtime_with(
            "x86_64-unknown-linux-gnu",
            &backend,
            &channel,
            true,
            None,
            None,
            RELEASES_API_URL,
            None,
            rc_base,
            false,
            &dirs,
            &staging_parent,
            &transport,
            |_, _, _, _| Ok("unused".into()),
            |_, _, _| Ok("verified-rc-dev".into()),
            |_, _| Ok(()),
        )
        .unwrap();

        // Base sidecars were already complete -> zero GitHub release list API calls.
        assert!(report.installed_items.is_empty());
        assert!(transport
            .text_requests()
            .iter()
            .all(|u| u != RELEASES_API_URL));
        // Only changed libvarena.so was downloaded and swapped, and `.libvarena.so-previous` cleaned up.
        assert_eq!(report.rc_dev_updated, vec!["libvarena.so".to_owned()]);
        assert_eq!(
            transport.downloads(),
            vec![format!("{rc_base}/libvarena-abcdef12-linux-x86_64.so")]
        );
        assert_eq!(fs::read(lib_dir.join("libvarena.so")).unwrap(), new_varena);
        assert!(!lib_dir.join(".libvarena.so-previous").exists());
    }

    #[test]
    fn validation_failure_preserves_existing_files_and_cleans_staging() {
        let tmp = tempfile::tempdir().unwrap();
        let bin_dir = tmp.path().join("bin");
        let lib_dir = tmp.path().join("lib");
        let staging_parent = tmp.path().join("staging");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();
        fs::write(lib_dir.join("libvarena.so"), b"keep-me").unwrap();

        let dirs = SidecarDirs {
            bin_dir: bin_dir.clone(),
            lib_dir: lib_dir.clone(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
        };
        let archive_bytes = make_zip(&[
            ("strassen-runtime/cozy-llama", b"not-an-elf-header"),
            ("strassen-runtime/libllama.so", b"llama"),
            ("strassen-runtime/libggml.so", b"ggml"),
            ("strassen-runtime/libggml-cuda.so", b"ggml-cuda"),
            ("strassen-runtime/libcudart.so.13", b"cudart"),
            ("strassen-runtime/libcublas.so.13", b"cublas"),
            ("strassen-runtime/libcublasLt.so.13", b"cublasLt"),
            ("strassen-runtime/libcudnn.so.9", b"cudnn"),
        ]);
        let archive_sha = sha256_bytes(&archive_bytes);
        let tag = "strassen-v0.29.14";
        let base_override = "https://example.test/releases/download";
        let tag_base = format!("{base_override}/{tag}");

        let transport = MockTransport::new();
        transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS"),
            Ok(Some(format!(
                "{archive_sha}  strassen-runtime-x86_64-unknown-linux-gnu.tar.gz\n"
            ))),
        );
        transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"bundle\":true}\n".into())),
        );
        transport.set_blob(
            format!("{tag_base}/strassen-runtime-x86_64-unknown-linux-gnu.tar.gz"),
            archive_bytes,
        );

        let err = provision_legacy_llama_runtime_with(
            "x86_64-unknown-linux-gnu",
            &GpuBackend::Cuda(vec!["sm89".into()]),
            &select_release_channel("0.29.0", false),
            false,
            Some(tag),
            None,
            RELEASES_API_URL,
            Some(base_override),
            "https://example.test/rc-dev",
            false,
            &dirs,
            &staging_parent,
            &transport,
            |_, _, _, _| Ok("verified".into()),
            |_, _, _| Ok("unused".into()),
            |item, _| {
                Err(ProvisionError::new(
                    "binary_incompatible",
                    format!("{}: invalid ELF header", item.name),
                ))
            },
        )
        .unwrap_err();
        assert_eq!(err.code, "binary_incompatible");
        assert!(!bin_dir.join("cozy-llama").exists());
        assert_eq!(fs::read(lib_dir.join("libvarena.so")).unwrap(), b"keep-me");
        // Staging subdir was cleaned up by StagingCleanup drop guard.
        let leftover: Vec<_> = fs::read_dir(&staging_parent)
            .unwrap()
            .flatten()
            .collect();
        assert!(leftover.is_empty(), "expected empty staging dir, found {leftover:?}");
    }

    #[test]
    fn multi_call_mode_requires_only_native_sidecars_and_skips_standalone_cozy_runtime() {
        // 1. Linux x86_64 CUDA: complete in multi-call mode WITHOUT `cozy-runtime`, incomplete in standalone mode.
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
        };
        let sm89 = GpuBackend::Cuda(vec!["sm89".into()]);

        fs::write(linux_bin.join("cozy-llama"), b"llama").unwrap();
        fs::write(linux_lib.join("libllama.so.0"), b"llama").unwrap();
        fs::write(linux_lib.join("libggml.so.0"), b"ggml").unwrap();
        fs::write(linux_lib.join("libggml-cuda.so.0"), b"ggml-cuda").unwrap();
        fs::write(linux_lib.join("libcudart.so.13"), b"cudart").unwrap();
        fs::write(linux_lib.join("libcublas.so.13"), b"cublas").unwrap();
        fs::write(linux_lib.join("libcublasLt.so.13"), b"cublasLt").unwrap();
        fs::write(linux_lib.join("libcudnn.so.9"), b"cudnn").unwrap();
        fs::write(linux_lib.join("libstrassen_kernels_sm89.so"), b"sm89").unwrap();

        let mc_linux = check_completeness_with(&linux_dirs, "x86_64-unknown-linux-gnu", &sm89);
        assert!(
            mc_linux.is_complete(),
            "Linux x86_64 must be complete without standalone cozy-runtime: {mc_linux:?}"
        );

        // Linux aarch64 CUDA: complete without `cozy-runtime` when llama + shared libs + sm89 are present.
        assert!(check_completeness_with(&linux_dirs, "aarch64-unknown-linux-gnu", &sm89).is_complete());

        // 2. Windows x86_64 CUDA: complete WITHOUT `cozy-runtime.exe`, still checks CUDA redistrib + per-SM DLLs.
        let win_tmp = tempfile::tempdir().unwrap();
        let win_dirs = SidecarDirs {
            bin_dir: win_tmp.path().to_path_buf(),
            lib_dir: win_tmp.path().to_path_buf(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
        };
        let sm120 = GpuBackend::Cuda(vec!["sm120".into()]);
        for file in [
            "cozy-llama.exe",
            "llama.dll",
            "ggml.dll",
            "ggml-cuda.dll",
            "cublasLt64_13.dll",
            "cublas64_13.dll",
            "cudart64_13.dll",
            "cudnn64_9.dll",
            "strassen_kernels_sm120.dll",
        ] {
            fs::write(win_tmp.path().join(file), b"MZ").unwrap();
        }
        assert!(
            check_completeness_with(&win_dirs, "x86_64-pc-windows-msvc", &sm120).is_complete()
        );

        // 3. macOS Apple Silicon Metal: complete WITHOUT `cozy-runtime`.
        let mac_tmp = tempfile::tempdir().unwrap();
        let mac_dirs = SidecarDirs {
            bin_dir: mac_tmp.path().to_path_buf(),
            lib_dir: mac_tmp.path().to_path_buf(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
        };
        for file in [
            "cozy-llama",
            STRASSEN_APPLE_METALLIB,
            "libllama.0.dylib",
            "libggml.0.dylib",
        ] {
            fs::write(mac_tmp.path().join(file), b"MTLB").unwrap();
        }
        assert!(
            check_completeness_with(&mac_dirs, "aarch64-apple-darwin", &GpuBackend::Metal)
                .is_complete()
        );

        // 4. Cold-boot provisioning in multi-call mode skips installing redundant `cozy-runtime`
        //    from both the release archive AND `strassen-rc-dev` refresh!
        let cold_tmp = tempfile::tempdir().unwrap();
        let cold_bin = cold_tmp.path().join("bin");
        let cold_lib = cold_tmp.path().join("lib");
        let staging_parent = cold_tmp.path().join("staging");
        fs::create_dir_all(&cold_bin).unwrap();
        fs::create_dir_all(&cold_lib).unwrap();
        let cold_dirs = SidecarDirs {
            bin_dir: cold_bin.clone(),
            lib_dir: cold_lib.clone(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
        };

        let archive_bytes = make_zip(&[
            ("strassen-runtime/cozy-runtime", b"redundant-cozy-runtime"),
            ("strassen-runtime/cozy-llama", b"sidecar-cozy-llama"),
            ("strassen-runtime/libvarena.so", b"old-varena"),
            ("strassen-runtime/libllama.so", b"sidecar-libllama"),
            ("strassen-runtime/libggml.so", b"sidecar-libggml"),
            ("strassen-runtime/libggml-cuda.so", b"sidecar-libggml-cuda"),
            ("strassen-runtime/libcudart.so.13", b"sidecar-libcudart"),
            ("strassen-runtime/libcublas.so.13", b"sidecar-libcublas"),
            ("strassen-runtime/libcublasLt.so.13", b"sidecar-libcublasLt"),
            ("strassen-runtime/libcudnn.so.9", b"sidecar-libcudnn"),
        ]);
        let sm89_bytes = b"verified-sm89".to_vec();
        let newer_varena = b"newer-rc-dev-varena".to_vec();
        let newer_runtime = b"newer-rc-dev-runtime".to_vec();

        let tag = "strassen-v0.29.14";
        let base_override = "https://example.test/releases/download";
        let tag_base = format!("{base_override}/{tag}");
        let rc_base = "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev";

        let transport = MockTransport::new();
        transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS"),
            Ok(Some(format!(
                "{}  strassen-runtime-x86_64-unknown-linux-gnu.tar.gz\n\
                 {}  libstrassen_kernels_sm89-linux-x86_64.so\n",
                sha256_bytes(&archive_bytes),
                sha256_bytes(&sm89_bytes),
            ))),
        );
        transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"bundle\":true}\n".into())),
        );
        transport.set_blob(
            format!("{tag_base}/strassen-runtime-x86_64-unknown-linux-gnu.tar.gz"),
            archive_bytes,
        );
        transport.set_blob(
            format!("{tag_base}/libstrassen_kernels_sm89-linux-x86_64.so"),
            sm89_bytes,
        );
        let rc_manifest = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "rc_branch": "rc/0.29.0",
            "commit": "abcdef1234567890abcdef1234567890abcdef12",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "cozy-runtime": {
                    "sha256": sha256_bytes(&newer_runtime),
                    "url": format!("{rc_base}/cozy-runtime-abcdef12-linux-x86_64"),
                    "kind": "executable"
                },
                "cozy-llama": {
                    "sha256": sha256_bytes(b"sidecar-cozy-llama"),
                    "url": format!("{rc_base}/cozy-llama-abcdef12-linux-x86_64"),
                    "kind": "executable"
                },
                "libvarena.so": {
                    "sha256": sha256_bytes(&newer_varena),
                    "url": format!("{rc_base}/libvarena-abcdef12-linux-x86_64.so"),
                    "kind": "library"
                }
            }
        })
        .to_string();
        transport.set_text(format!("{rc_base}/{MANIFEST_ASSET}"), Ok(Some(rc_manifest)));
        transport.set_text(
            format!("{rc_base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"bundle\":true}\n".into())),
        );
        transport.set_blob(
            format!("{rc_base}/libvarena-abcdef12-linux-x86_64.so"),
            newer_varena.clone(),
        );

        let report = provision_legacy_llama_runtime_with(
            "x86_64-unknown-linux-gnu",
            &sm89,
            &select_release_channel("0.29.0-dev+g12345678", false),
            true,
            Some(tag),
            None,
            RELEASES_API_URL,
            Some(base_override),
            rc_base,
            false,
            &cold_dirs,
            &staging_parent,
            &transport,
            |_, _, _, _| Ok("verified".into()),
            |_, _, _| Ok("verified-rc-dev".into()),
            |_, _| Ok(()),
        )
        .unwrap();

        assert!(
            !cold_bin.join("cozy-runtime").exists(),
            "multi-call mode must not install redundant standalone cozy-runtime"
        );
        assert!(
            transport
                .downloads()
                .iter()
                .all(|u| !u.contains("cozy-runtime-")),
            "multi-call rc-dev refresh must not download standalone cozy-runtime"
        );
        assert_eq!(fs::read(cold_bin.join("cozy-llama")).unwrap(), b"sidecar-cozy-llama");
        assert_eq!(fs::read(cold_lib.join("libvarena.so")).unwrap(), newer_varena);
        assert_eq!(report.rc_dev_updated, vec!["libvarena.so".to_owned()]);
        assert!(
            check_completeness_with(&cold_dirs, "x86_64-unknown-linux-gnu", &sm89)
                .missing_runtime_items
                .is_empty()
        );
    }

    #[test]
    fn hub_software_endpoint_resolves_tag_and_falls_back_when_offline() {
        assert_eq!(
            normalize_hub_strassen_tag("0.1.0").as_deref(),
            Some("strassen-v0.1.0")
        );
        assert_eq!(
            normalize_hub_strassen_tag("v0.29.15").as_deref(),
            Some("strassen-v0.29.15")
        );
        assert_eq!(
            normalize_hub_strassen_tag("strassen-rc-0.29.0").as_deref(),
            Some("strassen-rc-0.29.0")
        );
        assert_eq!(normalize_hub_strassen_tag("../evil"), None);
        assert_eq!(normalize_hub_strassen_tag("   "), None);
        assert_eq!(normalize_hub_strassen_tag("none"), None);
        assert_eq!(normalize_hub_strassen_tag("latest"), None);
        assert_eq!(normalize_hub_strassen_tag("bogus"), None);
        assert_eq!(normalize_hub_strassen_tag("strassen-v"), None);
        assert_eq!(normalize_hub_strassen_tag("strassen-rc-bogus"), None);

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
        };
        let archive_bytes = make_zip(&[
            ("strassen-runtime/cozy-llama", b"verified-llama-v010"),
            ("strassen-runtime/libllama.so", b"llama"),
            ("strassen-runtime/libggml.so", b"ggml"),
            ("strassen-runtime/libggml-cuda.so", b"ggml-cuda"),
            ("strassen-runtime/libcudart.so.13", b"cudart"),
            ("strassen-runtime/libcublas.so.13", b"cublas"),
            ("strassen-runtime/libcublasLt.so.13", b"cublasLt"),
            ("strassen-runtime/libcudnn.so.9", b"cudnn"),
        ]);
        let archive_sha = sha256_bytes(&archive_bytes);
        let base_override = "https://example.test/releases/download";
        let hub_url = "https://tensorhub.test/v1/software";

        // 1. Hub `/v1/software` names `strassen: "0.1.0"` -> resolves to `strassen-v0.1.0`
        //    without hitting GitHub releases API.
        let transport = MockTransport::new();
        transport.set_text(
            hub_url,
            Ok(Some(r#"{"protocol_version":1,"cozy":"0.1.0","strassen":"0.1.0"}"#.into())),
        );
        let tag_base = format!("{base_override}/strassen-v0.1.0");
        transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS"),
            Ok(Some(format!(
                "{archive_sha}  strassen-runtime-x86_64-unknown-linux-gnu.tar.gz\n"
            ))),
        );
        transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"bundle\":true}\n".into())),
        );
        transport.set_blob(
            format!("{tag_base}/strassen-runtime-x86_64-unknown-linux-gnu.tar.gz"),
            archive_bytes.clone(),
        );

        let report = provision_legacy_llama_runtime_with(
            "x86_64-unknown-linux-gnu",
            &GpuBackend::Cuda(vec!["sm120".into()]),
            &select_release_channel("0.1.0", false),
            false,
            None,
            Some(hub_url),
            RELEASES_API_URL,
            Some(base_override),
            "https://example.test/rc-dev",
            false,
            &dirs,
            &staging_parent,
            &transport,
            |_, _, _, _| Ok("verified".into()),
            |_, _, _| Ok("unused".into()),
            |_, _| Ok(()),
        )
        .unwrap();
        assert_eq!(report.release_tag.as_deref(), Some("strassen-v0.1.0"));
        assert!(transport.text_requests().iter().all(|u| u != RELEASES_API_URL));
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), b"verified-llama-v010");

        // 2. When Hub `/v1/software` is offline, falls back cleanly to GitHub Releases API
        //    and selects `strassen-rc-0.29.0` on RcDev channel.
        fs::remove_file(bin_dir.join("cozy-llama")).unwrap();
        let fallback_transport = MockTransport::new();
        fallback_transport.set_text(
            hub_url,
            Err(ProvisionError::new("network_error", "connection refused")),
        );
        let releases_json = serde_json::json!([
            {
                "tag_name": "strassen-v0.28.9",
                "draft": false,
                "assets": [{"name": "STRASSEN-SHA256SUMS"}]
            },
            {
                "tag_name": "strassen-rc-0.29.0",
                "draft": false,
                "assets": [{"name": "STRASSEN-SHA256SUMS"}]
            }
        ])
        .to_string();
        fallback_transport.set_text(RELEASES_API_URL, Ok(Some(releases_json)));
        let rc_tag_base = format!("{base_override}/strassen-rc-0.29.0");
        fallback_transport.set_text(
            format!("{rc_tag_base}/STRASSEN-SHA256SUMS"),
            Ok(Some(format!(
                "{archive_sha}  strassen-runtime-x86_64-unknown-linux-gnu.tar.gz\n"
            ))),
        );
        fallback_transport.set_text(
            format!("{rc_tag_base}/STRASSEN-SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"bundle\":true}\n".into())),
        );
        fallback_transport.set_blob(
            format!("{rc_tag_base}/strassen-runtime-x86_64-unknown-linux-gnu.tar.gz"),
            archive_bytes,
        );

        let rc_report = provision_legacy_llama_runtime_with(
            "x86_64-unknown-linux-gnu",
            &GpuBackend::Cuda(vec!["sm120".into()]),
            &select_release_channel("0.29.0-dev+g12345678", false),
            false,
            None,
            Some(hub_url),
            RELEASES_API_URL,
            Some(base_override),
            "https://example.test/rc-dev",
            false,
            &dirs,
            &staging_parent,
            &fallback_transport,
            |_, _, _, _| Ok("verified".into()),
            |_, _, _| Ok("unused".into()),
            |_, _| Ok(()),
        )
        .unwrap();
        assert_eq!(rc_report.release_tag.as_deref(), Some("strassen-rc-0.29.0"));
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), b"verified-llama-v010");
    }

    #[test]
    fn offline_provisioning_fails_cleanly_without_touching_disk() {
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
        };

        let offline = MockTransport::new();
        offline.set_text(
            "https://tensorhub.test/v1/software",
            Err(ProvisionError::new("network_error", "offline")),
        );
        offline.set_text(
            RELEASES_API_URL,
            Err(ProvisionError::new("network_error", "offline")),
        );

        let err = provision_legacy_llama_runtime_with(
            "x86_64-unknown-linux-gnu",
            &GpuBackend::Cuda(vec!["sm89".into()]),
            &select_release_channel("0.1.0", false),
            false,
            None,
            Some("https://tensorhub.test/v1/software"),
            RELEASES_API_URL,
            None,
            "https://example.test/rc-dev",
            false,
            &dirs,
            &staging_parent,
            &offline,
            |_, _, _, _| Ok("unused".into()),
            |_, _, _| Ok("unused".into()),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, "network_error");
        assert!(fs::read_dir(&bin_dir).unwrap().next().is_none());
        assert!(fs::read_dir(&lib_dir).unwrap().next().is_none());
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
        assert!(ok_transport.text_requests().is_empty());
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
        assert!(warm_transport.text_requests().is_empty());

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
        assert!(unpinned_transport.text_requests().is_empty());

        // 6. macOS Apple Silicon `.metallib` pinned provisioning (`sm = "apple"`).
        let mac_tmp = tempfile::tempdir().unwrap();
        let mac_dirs = SidecarDirs {
            bin_dir: mac_tmp.path().to_path_buf(),
            lib_dir: mac_tmp.path().to_path_buf(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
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
    fn aarch64_completeness_requires_llama_libs_and_self_check_probe() {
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
        };
        let sm90 = GpuBackend::Cuda(vec!["sm90".into()]);

        // Missing everything on aarch64 requires cozy-llama + libllama/libggml/libggml-cuda + sm90.
        let empty = check_completeness_with(&dirs, "aarch64-unknown-linux-gnu", &sm90);
        assert!(empty.missing_runtime_items.contains(&"cozy-llama".to_owned()));
        assert!(empty.missing_runtime_items.contains(&"libllama.so".to_owned()));
        assert!(empty.missing_runtime_items.contains(&"libggml.so".to_owned()));
        assert!(empty.missing_runtime_items.contains(&"libggml-cuda.so".to_owned()));
        assert_eq!(empty.missing_sm_arches, vec!["sm90".to_owned()]);

        // Populate all required files; failing `--self-check` probe marks `cozy-llama` missing!
        fs::write(bin_dir.join("cozy-llama"), b"stub").unwrap();
        fs::write(lib_dir.join("libllama.so.0"), b"llama").unwrap();
        fs::write(lib_dir.join("libggml.so.0"), b"ggml").unwrap();
        fs::write(lib_dir.join("libggml-cuda.so.0"), b"cuda").unwrap();
        fs::write(lib_dir.join("libcudart.so.13"), b"cudart").unwrap();
        fs::write(lib_dir.join("libcublas.so.13"), b"cublas").unwrap();
        fs::write(lib_dir.join("libcublasLt.so.13"), b"cublasLt").unwrap();
        fs::write(lib_dir.join("libcudnn.so.9"), b"cudnn").unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm90.so"), b"sm90").unwrap();

        let bad_llama = check_completeness_with_probes(
            &dirs,
            "aarch64-unknown-linux-gnu",
            &sm90,
            |_, _| Ok(()),
            |_, _| Err("cozy-llama built without --features llama".into()),
        );
        assert_eq!(bad_llama.missing_runtime_items, vec!["cozy-llama".to_owned()]);
        assert!(bad_llama.missing_sm_arches.is_empty());

        let good = check_completeness_with_probes(
            &dirs,
            "aarch64-unknown-linux-gnu",
            &sm90,
            |_, _| Ok(()),
            |_, _| Ok(()),
        );
        assert!(good.is_complete(), "expected complete, got {good:?}");
    }

    #[test]
    fn force_provision_upgrades_outdated_runtime_and_sidecar_by_digest() {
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
        };
        let sm89 = GpuBackend::Cuda(vec!["sm89".into()]);

        // Pre-install an older complete set.
        fs::write(bin_dir.join("cozy-llama"), b"old-llama").unwrap();
        fs::write(lib_dir.join("libllama.so"), b"old-libllama").unwrap();
        fs::write(lib_dir.join("libggml.so"), b"old-libggml").unwrap();
        fs::write(lib_dir.join("libggml-cuda.so"), b"old-libggml-cuda").unwrap();
        fs::write(lib_dir.join("libcudart.so.13"), b"old-libcudart").unwrap();
        fs::write(lib_dir.join("libcublas.so.13"), b"old-libcublas").unwrap();
        fs::write(lib_dir.join("libcublasLt.so.13"), b"old-libcublasLt").unwrap();
        fs::write(lib_dir.join("libcudnn.so.9"), b"old-libcudnn").unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm89.so"), b"old-sm89").unwrap();

        let new_archive = make_zip(&[
            ("strassen-runtime/cozy-llama", b"new-llama"),
            ("strassen-runtime/libllama.so", b"new-libllama"),
            ("strassen-runtime/libggml.so", b"new-libggml"),
            ("strassen-runtime/libggml-cuda.so", b"new-libggml-cuda"),
            ("strassen-runtime/libcudart.so.13", b"new-libcudart"),
            ("strassen-runtime/libcublas.so.13", b"new-libcublas"),
            ("strassen-runtime/libcublasLt.so.13", b"new-libcublasLt"),
            ("strassen-runtime/libcudnn.so.9", b"new-libcudnn"),
        ]);
        let new_sm89 = b"new-sm89".to_vec();
        let tag = "strassen-v0.29.20";
        let base_override = "https://example.test/releases/download";
        let tag_base = format!("{base_override}/{tag}");

        let transport = MockTransport::new();
        transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS"),
            Ok(Some(format!(
                "{}  strassen-runtime-x86_64-unknown-linux-gnu.tar.gz\n\
                 {}  libstrassen_kernels_sm89-linux-x86_64.so\n",
                sha256_bytes(&new_archive),
                sha256_bytes(&new_sm89),
            ))),
        );
        transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"bundle\":true}\n".into())),
        );
        transport.set_blob(
            format!("{tag_base}/strassen-runtime-x86_64-unknown-linux-gnu.tar.gz"),
            new_archive,
        );
        transport.set_blob(
            format!("{tag_base}/libstrassen_kernels_sm89-linux-x86_64.so"),
            new_sm89.clone(),
        );

        let report = provision_legacy_llama_runtime(
            "x86_64-unknown-linux-gnu",
            &sm89,
            &select_release_channel("0.29.0", false),
            false,
            true,
            Some(tag),
            None,
            RELEASES_API_URL,
            Some(base_override),
            "https://example.test/rc-dev",
            false,
            &dirs,
            &staging_parent,
            &transport,
            |_, _, _, _| Ok("sigstore-signer".into()),
            |_, _, _| Ok("unused".into()),
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
        .unwrap();
        assert_eq!(report.release_tag.as_deref(), Some(tag));
        assert_eq!(report.signer.as_deref(), Some("sigstore-signer"));
        assert!(report.installed_items.contains(&"cozy-llama".to_owned()));
        assert!(!report.installed_items.contains(&"libstrassen_kernels_sm89.so".to_owned()));
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), b"new-llama");
        // Legacy llama track NEVER overwrites pinned CUDA sidecars.
        assert_eq!(fs::read(lib_dir.join("libstrassen_kernels_sm89.so")).unwrap(), b"old-sm89");

        // Second forced run against same tag downloads ZERO blobs (digest stamps match).
        let second_transport = MockTransport::new();
        second_transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS"),
            transport.get_text(&format!("{tag_base}/STRASSEN-SHA256SUMS")),
        );
        second_transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"bundle\":true}\n".into())),
        );
        let report2 = provision_legacy_llama_runtime(
            "x86_64-unknown-linux-gnu",
            &sm89,
            &select_release_channel("0.29.0", false),
            false,
            true,
            Some(tag),
            None,
            RELEASES_API_URL,
            Some(base_override),
            "https://example.test/rc-dev",
            false,
            &dirs,
            &staging_parent,
            &second_transport,
            |_, _, _, _| Ok("sigstore-signer".into()),
            |_, _, _| Ok("unused".into()),
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
        .unwrap();
        assert!(report2.installed_items.is_empty());
        assert!(second_transport.downloads().is_empty());
    }

    #[test]
    fn hub_unattested_tag_falls_back_to_newer_verified_github_release() {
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
        };
        let archive_v16 = make_zip(&[
            ("strassen-runtime/cozy-llama", b"verified-llama-v02916"),
            ("strassen-runtime/libllama.so", b"llama"),
            ("strassen-runtime/libggml.so", b"ggml"),
            ("strassen-runtime/libggml-cuda.so", b"ggml-cuda"),
            ("strassen-runtime/libcudart.so.13", b"cudart"),
            ("strassen-runtime/libcublas.so.13", b"cublas"),
            ("strassen-runtime/libcublasLt.so.13", b"cublasLt"),
            ("strassen-runtime/libcudnn.so.9", b"cudnn"),
        ]);
        let base_override = "https://example.test/releases/download";
        let hub_url = "https://tensorhub.test/v1/software";

        let transport = MockTransport::new();
        // TensorHub still points to older strassen-v0.29.15 whose attestation fails.
        transport.set_text(
            hub_url,
            Ok(Some(
                r#"{"protocol_version":1,"cozy":"0.29.0","strassen":"0.29.15"}"#.into(),
            )),
        );
        let v15_base = format!("{base_override}/strassen-v0.29.15");
        transport.set_text(
            format!("{v15_base}/STRASSEN-SHA256SUMS"),
            Ok(Some(format!(
                "{}  strassen-runtime-x86_64-unknown-linux-gnu.tar.gz\n",
                sha256_bytes(b"old-archive")
            ))),
        );
        transport.set_text(
            format!("{v15_base}/STRASSEN-SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"bad\":\"ref\"}\n".into())),
        );

        // GitHub releases has newer verified strassen-v0.29.16.
        let releases_json = serde_json::json!([
            {
                "tag_name": "strassen-v0.29.16",
                "draft": false,
                "assets": [{"name": "STRASSEN-SHA256SUMS"}]
            },
            {
                "tag_name": "strassen-v0.29.15",
                "draft": false,
                "assets": [{"name": "STRASSEN-SHA256SUMS"}]
            }
        ])
        .to_string();
        transport.set_text(RELEASES_API_URL, Ok(Some(releases_json)));
        let v16_base = format!("{base_override}/strassen-v0.29.16");
        transport.set_text(
            format!("{v16_base}/STRASSEN-SHA256SUMS"),
            Ok(Some(format!(
                "{}  strassen-runtime-x86_64-unknown-linux-gnu.tar.gz\n",
                sha256_bytes(&archive_v16)
            ))),
        );
        transport.set_text(
            format!("{v16_base}/STRASSEN-SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"good\":\"tag-ref\"}\n".into())),
        );
        transport.set_blob(
            format!("{v16_base}/strassen-runtime-x86_64-unknown-linux-gnu.tar.gz"),
            archive_v16,
        );

        let report = provision_legacy_llama_runtime_with(
            "x86_64-unknown-linux-gnu",
            &GpuBackend::Cuda(vec!["sm90".into()]),
            &select_release_channel("0.29.0", false),
            false,
            None,
            Some(hub_url),
            RELEASES_API_URL,
            Some(base_override),
            "https://example.test/rc-dev",
            false,
            &dirs,
            &staging_parent,
            &transport,
            |tag, _, _, _| {
                if tag == "strassen-v0.29.15" {
                    Err(ProvisionError::new(
                        "unattested",
                        "signed on refs/heads/rc/0.29.0 instead of refs/tags/strassen-v0.29.15",
                    ))
                } else {
                    Ok("verified-v16".into())
                }
            },
            |_, _, _| Ok("unused".into()),
            |_, _| Ok(()),
        )
        .expect("must fall back from unattested Hub tag to newer verified GitHub release");

        assert_eq!(report.release_tag.as_deref(), Some("strassen-v0.29.16"));
        assert!(report.installed_items.contains(&"cozy-llama".to_owned()));
        assert_eq!(
            fs::read(bin_dir.join("cozy-llama")).unwrap(),
            b"verified-llama-v02916"
        );
    }

    #[test]
    fn local_rc_dev_sync_ignores_kernel_sidecars_and_updates_only_legacy_llama_runtime() {
        let tmp = tempfile::tempdir().unwrap();
        let bin_dir = tmp.path().join("bin");
        let lib_dir = tmp.path().join("lib");
        let staging_parent = tmp.path().join("staging");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let baked_llama = b"baked-llama";
        let pinned_sm90 = b"pinned-sm90-untouched";
        let new_llama = b"fresh-llama-v2";
        fs::write(bin_dir.join("cozy-llama"), baked_llama).unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm90.so"), pinned_sm90).unwrap();

        let dirs = SidecarDirs {
            bin_dir: bin_dir.clone(),
            lib_dir: lib_dir.clone(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
        };
        let rc_base = "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev";
        let manifest = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "rc_branch": "rc/0.29.0",
            "commit": "abcdef12",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "cozy-llama": {
                    "sha256": sha256_bytes(new_llama),
                    "url": format!("{rc_base}/cozy-llama-abcdef12-linux-x86_64"),
                    "kind": "executable"
                },
                "libstrassen_kernels_sm90.so": {
                    "sha256": sha256_bytes(b"ignored-rc-dev-sm90"),
                    "url": format!("{rc_base}/libstrassen_kernels_sm90-abcdef12-linux-x86_64.so"),
                    "kind": "library"
                }
            }
        })
        .to_string();

        let transport = MockTransport::new();
        transport.set_text(format!("{rc_base}/{MANIFEST_ASSET}"), Ok(Some(manifest)));
        transport.set_text(
            format!("{rc_base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"bundle\":true}\n".into())),
        );
        transport.set_blob(
            format!("{rc_base}/cozy-llama-abcdef12-linux-x86_64"),
            new_llama.to_vec(),
        );

        let updated = sync_rc_dev_local(
            rc_base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            false,
            &dirs,
            &staging_parent,
            &transport,
            &|_, _, _| Ok("verified-rc-dev".into()),
            &|_, _| Ok(()),
        )
        .unwrap();

        assert_eq!(updated, vec!["cozy-llama"]);
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), new_llama);
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap(),
            pinned_sm90,
            "legacy strassen-rc-dev sync must never touch pinned CUDA sidecars"
        );
    }

    #[test]
    fn local_rc_dev_sync_refuses_cozy_llama_downgrade_and_preserves_modern_binary() {
        use super::super::binary::{check_cozy_llama_replacement_with, CozyLlamaCheck};

        let tmp = tempfile::tempdir().unwrap();
        let bin_dir = tmp.path().join("bin");
        let lib_dir = tmp.path().join("lib");
        let staging_parent = tmp.path().join("staging");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let modern_llama = b"modern-cozy-llama-with-self-check";
        let legacy_llama = b"legacy-cozy-llama-no-self-check";
        fs::write(bin_dir.join("cozy-llama"), modern_llama).unwrap();

        let dirs = SidecarDirs {
            bin_dir: bin_dir.clone(),
            lib_dir: lib_dir.clone(),
            extra_bin_dirs: Vec::new(),
            extra_lib_dirs: Vec::new(),
        };

        let rc_base = "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev";
        let manifest_json = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "rc_branch": "rc/0.29.0",
            "commit": "abcdef1234567890",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "cozy-llama": {
                    "sha256": sha256_bytes(legacy_llama),
                    "url": format!("{rc_base}/cozy-llama-legacy01-linux-x86_64"),
                    "kind": "executable"
                }
            }
        })
        .to_string();

        let transport = MockTransport::new();
        transport.set_text(format!("{rc_base}/{MANIFEST_ASSET}"), Ok(Some(manifest_json)));
        transport.set_text(
            format!("{rc_base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"mock\":\"bundle\"}\n".into())),
        );
        transport.set_blob(
            format!("{rc_base}/cozy-llama-legacy01-linux-x86_64"),
            legacy_llama.to_vec(),
        );

        let err = sync_rc_dev_local(
            rc_base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            false,
            &dirs,
            &staging_parent,
            &transport,
            &|_, _, _| Ok("verified-rc-dev".into()),
            &|item, _| {
                if item.name == "cozy-llama" {
                    check_cozy_llama_replacement_with(
                        &item.staged,
                        Some(&item.target),
                        |p| {
                            if fs::read(p).unwrap() == modern_llama {
                                Ok(CozyLlamaCheck::SelfCheck("ok".into()))
                            } else {
                                Ok(CozyLlamaCheck::LegacyVersionOnly("cozy-llama 0.29.0".into()))
                            }
                        },
                        |p| {
                            if fs::read(p).unwrap() == modern_llama {
                                Ok(CozyLlamaCheck::SelfCheck("ok".into()))
                            } else {
                                Ok(CozyLlamaCheck::LegacyVersionOnly("cozy-llama 0.29.0".into()))
                            }
                        },
                    )
                    .map(drop)
                    .map_err(|err| ProvisionError::new(err.code(), err.message()))
                } else {
                    Ok(())
                }
            },
        )
        .unwrap_err();
        assert_eq!(err.code, "llama_downgrade_refused");
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), modern_llama);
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
