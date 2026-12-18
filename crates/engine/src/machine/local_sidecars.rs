//! Automatic on-demand local GPU sidecar provisioning (`#4429` Phase 2).
//!
//! Regular users install one `cozy` binary and run it. When a local GPU is present
//! (`!rental && !gpus.is_empty()`), this module ensures the native C++/CUDA/Metal sidecars
//! matching **only this host** are present and verified:
//! - Linux / Windows NVIDIA: per-SM CUDA kernel sidecar (`libstrassen_kernels_sm{arch}.so` /
//!   `strassen_kernels_sm{arch}.dll` for the detected local GPU SM arch only),
//!   `cozy-llama` + `libllama`/`libggml-*`/`libmtmd`, and Windows CUDA redistrib DLLs.
//! - macOS Apple Silicon: `strassen_kernels_apple.metallib` + `cozy-llama` + Metal llama dylibs.
//! - CPU-only hosts: zero downloads and zero network traffic.
//!
//! Security & durability invariants:
//! - Every `strassen-v*` release verifies `STRASSEN-SHA256SUMS` against
//!   `STRASSEN-SHA256SUMS.sigstore.jsonl` (pinned to `strassen-publish.yaml`) before downloading.
//! - Every `strassen-rc-dev` refresh verifies `strassen-rc-dev-manifest.json` against
//!   `strassen-rc-dev-manifest.json.sigstore.jsonl` (pinned to `strassen-rc-dev.yaml`) before
//!   downloading.
//! - Every downloaded archive and per-SM sidecar is SHA-256 verified in a temporary staging
//!   directory, header/`--version` validated, and atomically swapped with full rollback on error.
//! - Always fail-open on offline / rate-limit / verification failure: logs a clear actionable
//!   warning and lets the machine continue booting.

use std::{
    collections::BTreeMap,
    fmt,
    fs::{self, File},
    io::{self, Write as _},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime},
};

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
    update::{backup_strassen_targets, swap_strassen_items, Paths, StrassenSwapItem, Updates},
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
    has_versioned_so_major, sidecar_asset_and_local_name, system_cuda_lib_dirs,
};
#[cfg(test)]
use ::api::sidecars::parse_sm_arch;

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
    pub(crate) unavailable_sm_arches: Vec<String>,
}

/// Resolved sidecar directory & GPU backend handed to executor environment setup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProvisionedEnv {
    pub(crate) lib_dir: PathBuf,
    pub(crate) backend: GpuBackend,
    pub(crate) target_os: &'static str,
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
/// The Strassen runtime is always embedded inside `cozy` (`cozy __cozy_runtime`, `cl-1359`), so:
/// - Standalone `cozy-runtime` / `cozy-runtime.exe` is NEVER required.
/// - Existing per-SM CUDA sidecars are probed with `check_strassen_sidecar_abi` so stale ABI
///   sidecars (e.g. missing `cozy_kernels_abi_version`) are flagged for automatic replacement.
/// - Existing `cozy-llama` binaries are probed with `check_cozy_llama_self_check` (`cr-361`) so
///   stub or broken binaries are flagged for automatic replacement.
pub(crate) fn check_completeness(
    dirs: &SidecarDirs,
    target: &str,
    backend: &GpuBackend,
) -> CompletenessReport {
    let require_gpu = matches!(backend, GpuBackend::Cuda(_)) && cuda_devices_visible();
    check_completeness_with_probes(
        dirs,
        target,
        backend,
        super::binary::check_strassen_sidecar_abi,
        |path, lib_dirs| super::binary::check_cozy_llama_self_check(path, lib_dirs, require_gpu).map(drop),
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
            if !has_any_file(&lib_dirs, &[STRASSEN_APPLE_METALLIB]) {
                missing_runtime.push(STRASSEN_APPLE_METALLIB.to_owned());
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

    if let GpuBackend::Cuda(sm_arches) = backend {
        for sm in sm_arches {
            if let Some((_, local_name)) = sidecar_asset_and_local_name(target, sm) {
                match find_existing_file(&lib_dirs, &local_name) {
                    None => missing_sm.push(sm.clone()),
                    Some(existing_path) => {
                        if let Err(why) = probe_sidecar_abi(&existing_path, &lib_dirs) {
                            tracing::warn!(
                                target: crate::config::MACHINE,
                                sm = %sm,
                                path = %existing_path.display(),
                                "installed CUDA kernel sidecar failed ABI check and will be replaced: {why}"
                            );
                            missing_sm.push(sm.clone());
                        }
                    }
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

/// Core testable local GPU sidecar provisioning engine (`cl-1370`):
/// 1. Checks completeness of installed native sidecars (`check_completeness_with_probes`).
/// 2. If any required llama/metallib/DLL or per-SM CUDA sidecar is missing (or `force` is true):
///    - Resolves the verified `strassen-v*` (or `strassen-rc-*`) release (pinned, Hub, or GitHub).
///    - Fetches & Sigstore-verifies `STRASSEN-SHA256SUMS`.
///    - Downloads ONLY what is missing (or whose digest changed when `force` is true) into a
///      temporary staging dir, verifying SHA-256 on every file.
///    - Validates every staged binary/library header (`cozy-llama --self-check` on `cozy-llama`,
///      `--check-sidecar-abi` on per-SM CUDA sidecars).
///    - Atomically commits with backup + rollback on mid-batch error.
/// 3. If on `ReleaseChannel::RcDev` on `x86_64-unknown-linux-gnu` and `run_rc_dev_refresh` is true:
///    - Fetches & Sigstore-verifies `strassen-rc-dev-manifest.json` and atomically updates only
///      changed `cozy-llama` / `libvarena.so` / per-SM sidecars.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn provision_with<VS, VM, VB>(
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
    provision_with_probes(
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
        |_, _| Ok(()),
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn provision_with_probe<VS, VM, VB, PA>(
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
    probe_sidecar_abi: PA,
) -> Result<ProvisionReport, ProvisionError>
where
    VS: Fn(&str, &str, &str, &str) -> Result<String, ProvisionError>,
    VM: Fn(&str, &str, &str) -> Result<String, ProvisionError>,
    VB: Fn(&StrassenSwapItem, &[&Path]) -> Result<(), ProvisionError>,
    PA: Fn(&Path, &[&Path]) -> Result<(), String>,
{
    provision_with_probes(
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
        probe_sidecar_abi,
        |_, _| Ok(()),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn provision_with_probes<VS, VM, VB, PA, PL>(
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
    probe_sidecar_abi: PA,
    probe_llama: PL,
) -> Result<ProvisionReport, ProvisionError>
where
    VS: Fn(&str, &str, &str, &str) -> Result<String, ProvisionError>,
    VM: Fn(&str, &str, &str) -> Result<String, ProvisionError>,
    VB: Fn(&StrassenSwapItem, &[&Path]) -> Result<(), ProvisionError>,
    PA: Fn(&Path, &[&Path]) -> Result<(), String>,
    PL: Fn(&Path, &[&Path]) -> Result<(), String>,
{
    let mut completeness = check_completeness_with_probes(
        dirs,
        target,
        backend,
        &probe_sidecar_abi,
        &probe_llama,
    );
    let mut report = ProvisionReport {
        release_tag: None,
        signer: None,
        installed_items: Vec::new(),
        rc_dev_updated: Vec::new(),
        unavailable_sm_arches: Vec::new(),
    };

    // Fast path on `-dev`/`-rc` Linux x86_64 when ONLY per-SM CUDA sidecars are missing/ABI-stale
    // and no explicit release tag is pinned: try the attested `strassen-rc-dev` manifest first so
    // an ABI bump published on `strassen-rc-dev` heals immediately without waiting for a new
    // immutable `strassen-v*` release.
    let mut rc_dev_sidecar_healed = false;
    if !force
        && !completeness.is_complete()
        && completeness.missing_runtime_items.is_empty()
        && !completeness.missing_sm_arches.is_empty()
        && pinned_tag.map(str::trim).filter(|s| !s.is_empty()).is_none()
        && run_rc_dev_refresh
        && target == "x86_64-unknown-linux-gnu"
    {
        if let ReleaseChannel::RcDev { rc_minor } = channel {
            match sync_rc_dev_local(
                rc_dev_base_url,
                target,
                backend,
                rc_minor.as_deref(),
                allow_http_loopback,
                Some(&completeness.missing_sm_arches),
                true,
                dirs,
                staging_parent,
                transport,
                &verify_rc_dev_manifest,
                &validate_item,
                &probe_sidecar_abi,
            ) {
                Ok(updated) if !updated.is_empty() => {
                    report.release_tag = Some("strassen-rc-dev".to_owned());
                    report.installed_items.extend(updated);
                    completeness = check_completeness_with_probes(
                        dirs,
                        target,
                        backend,
                        &probe_sidecar_abi,
                        &probe_llama,
                    );
                    rc_dev_sidecar_healed = completeness.is_complete();
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::debug!(
                        target: crate::config::MACHINE,
                        "strassen-rc-dev sidecar pre-check skipped (falling back to strassen-v*): {err}"
                    );
                }
            }
        }
    }

    // Phase A: Provision missing (or outdated when `force` is true) base llama/metallib/DLL and/or
    // per-SM CUDA sidecars from a verified `strassen-v*` (or pinned/Hub `strassen-rc-*`) release.
    if !completeness.is_complete() || force {
        let is_tag_fallback_error = |err: &ProvisionError| -> bool {
            matches!(
                err.code,
                "unattested"
                    | "sums_missing"
                    | "release_not_found"
                    | "sidecar_abi_mismatch"
                    | "binary_incompatible"
                    | "llama_downgrade_refused"
            )
        };

        let install_tag = |tag: String| -> Result<(String, String, Vec<String>, Vec<String>), ProvisionError> {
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
                "verified Strassen release STRASSEN-SHA256SUMS signature"
            );

            let staging_dir = create_staging_dir(staging_parent, "local-sidecars")?;
            let _cleanup = StagingCleanup(staging_dir.clone());
            let extract_dir = staging_dir.join("extracted");

            let mut runtime_items: Vec<StrassenSwapItem> = Vec::new();
            let mut sidecar_items: Vec<StrassenSwapItem> = Vec::new();
            let mut unavailable_sms: Vec<String> = Vec::new();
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

            let mut installed_runtime_sha: Option<String> = None;
            if need_runtime {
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
                for entry in extracted {
                    // Multi-call `cozy` embeds `cozy-runtime` behind `__cozy_runtime` (cl-1359)
                    // and `cozy-llm` alias is retired (cr-361).
                    if matches!(
                        entry.name.as_str(),
                        "cozy-runtime" | "cozy-runtime.exe" | "cozy-llm" | "cozy-llm.exe"
                    ) {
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
                installed_runtime_sha = Some(expected_sha);
            }

            let sm_candidates: Vec<String> = if force {
                match backend {
                    GpuBackend::Cuda(arches) => arches.clone(),
                    GpuBackend::Metal => Vec::new(),
                }
            } else {
                completeness.missing_sm_arches.clone()
            };
            for sm in &sm_candidates {
                let Some((remote_asset, local_name)) = sidecar_asset_and_local_name(target, sm) else {
                    continue;
                };
                let Some(expected_sha) = release::parse_sha256sums(&sums, &remote_asset) else {
                    tracing::warn!(
                        target: crate::config::MACHINE,
                        tag = %tag,
                        sm = %sm,
                        asset = %remote_asset,
                        "no prebuilt CUDA kernel sidecar `{remote_asset}` in Strassen release {tag}; skipping {sm}"
                    );
                    unavailable_sms.push(sm.clone());
                    continue;
                };
                let target_path = dirs.lib_dir.join(&local_name);
                if force && !completeness.missing_sm_arches.contains(sm) {
                    let already_exact = file_sha256(&target_path)
                        .ok()
                        .flatten()
                        .is_some_and(|local_sha| local_sha.eq_ignore_ascii_case(&expected_sha));
                    if already_exact {
                        continue;
                    }
                }
                let sidecar_url = format!("{base_url}/{remote_asset}");
                let staged_sidecar = staging_dir.join(&local_name);
                let actual_sha = transport.download_to_file(&sidecar_url, &staged_sidecar)?;
                if actual_sha != expected_sha {
                    return Err(ProvisionError::new(
                        "sha256_mismatch",
                        format!(
                            "{remote_asset}: downloaded sha256 {actual_sha} does not match STRASSEN-SHA256SUMS {expected_sha}"
                        ),
                    ));
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt as _;
                    fs::set_permissions(&staged_sidecar, fs::Permissions::from_mode(0o755)).map_err(
                        |e| {
                            ProvisionError::new(
                                "io_error",
                                format!("chmod {}: {e}", staged_sidecar.display()),
                            )
                        },
                    )?;
                }
                sidecar_items.push(StrassenSwapItem {
                    name: local_name.clone(),
                    kind: StrassenFileKind::Library,
                    staged: staged_sidecar,
                    symlink_target: None,
                    target: target_path,
                });
            }

            if !runtime_items.is_empty() || !sidecar_items.is_empty() {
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

                let mut runtime_err: Option<ProvisionError> = None;
                for item in &runtime_items {
                    if item.symlink_target.is_none() {
                        if let Err(err) = validate_item(item, &lib_dirs) {
                            runtime_err = Some(err);
                            break;
                        }
                    }
                }

                let mut valid_sidecars: Vec<StrassenSwapItem> = Vec::with_capacity(sidecar_items.len());
                let mut sidecar_err: Option<ProvisionError> = None;
                for item in sidecar_items {
                    if item.symlink_target.is_none() {
                        match validate_item(&item, &lib_dirs) {
                            Ok(()) => valid_sidecars.push(item),
                            Err(err) => {
                                tracing::warn!(
                                    target: crate::config::MACHINE,
                                    tag = %tag,
                                    item = %item.name,
                                    "skipping incompatible CUDA sidecar from Strassen release {tag}: {err}"
                                );
                                if sidecar_err.is_none() {
                                    sidecar_err = Some(err);
                                }
                            }
                        }
                    } else {
                        valid_sidecars.push(item);
                    }
                }

                let mut swap_items: Vec<StrassenSwapItem> = Vec::new();
                match runtime_err {
                    None => swap_items.extend(runtime_items),
                    Some(err) if !valid_sidecars.is_empty() => {
                        tracing::warn!(
                            target: crate::config::MACHINE,
                            tag = %tag,
                            "skipping incompatible runtime archive from Strassen release {tag}; installing valid CUDA sidecars only: {err}"
                        );
                        installed_runtime_sha = None;
                    }
                    Some(err) => return Err(err),
                }
                swap_items.extend(valid_sidecars);

                if swap_items.is_empty() {
                    if let Some(err) = sidecar_err {
                        return Err(err);
                    }
                    return Ok((tag, signer, Vec::new(), unavailable_sms));
                }

                let backups = backup_strassen_targets(&swap_items).map_err(|e| {
                    ProvisionError::new("swap_backup_failed", format!("backup before swap failed: {e}"))
                })?;
                swap_strassen_items(&swap_items, &backups).map_err(|e| {
                    ProvisionError::new("swap_failed", format!("atomic swap failed (rolled back): {e}"))
                })?;
                cleanup_strassen_backups(&swap_items);
                if let Some(sha) = installed_runtime_sha {
                    let _ = platform::durable::replace(&runtime_stamp, sha.as_bytes(), 0o644);
                }

                Ok((
                    tag,
                    signer,
                    swap_items.into_iter().map(|i| i.name).collect(),
                    unavailable_sms,
                ))
            } else {
                Ok((tag, signer, Vec::new(), unavailable_sms))
            }
        };

        let phase_a = (|| -> Result<(String, String, Vec<String>, Vec<String>), ProvisionError> {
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
                                "resolved Strassen sidecar release tag from TensorHub /v1/software"
                            );
                            match install_tag(resolved.clone()) {
                                Ok(ok) => return Ok(ok),
                                Err(err) if is_tag_fallback_error(&err) => {
                                    tracing::warn!(
                                        target: crate::config::MACHINE,
                                        tag = %resolved,
                                        "Strassen release {resolved} from TensorHub could not be used ({err}); checking GitHub releases for a newer verified release"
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
        })();

        match phase_a {
            Ok((tag, signer, items, unavailable_sms)) => {
                report.release_tag = Some(tag);
                report.signer = Some(signer);
                report.installed_items.extend(items);
                report.unavailable_sm_arches.extend(unavailable_sms);
            }
            Err(err)
                if is_tag_fallback_error(&err)
                    && !completeness.missing_sm_arches.is_empty()
                    && pinned_tag.map(str::trim).filter(|s| !s.is_empty()).is_none()
                    && target == "x86_64-unknown-linux-gnu" =>
            {
                // The latest `strassen-v*` release failed attestation/ABI/compatibility checks.
                // Fall back to attested `strassen-rc-dev` in `sidecars_only` mode (never touching
                // manually hot-swapped `cozy-llama`) when running on an RcDev channel.
                if let ReleaseChannel::RcDev { rc_minor } = channel {
                    let healed = sync_rc_dev_local(
                        rc_dev_base_url,
                        target,
                        backend,
                        rc_minor.as_deref(),
                        allow_http_loopback,
                        Some(&completeness.missing_sm_arches),
                        true,
                        dirs,
                        staging_parent,
                        transport,
                        &verify_rc_dev_manifest,
                        &validate_item,
                        &probe_sidecar_abi,
                    )?;
                    if healed.is_empty() {
                        return Err(err);
                    }
                    report.release_tag = Some("strassen-rc-dev".to_owned());
                    report.installed_items.extend(healed);
                    rc_dev_sidecar_healed = true;
                } else {
                    return Err(err);
                }
            }
            Err(err) => return Err(err),
        }
    }

    // Phase B: On `-dev`/`-rc` Linux x86_64 builds (when enabled and not overridden by a manual
    // `--strassen` hot-swap), also check moving `strassen-rc-dev` manifest for newer verified
    // `cozy-llama` / `libvarena.so` / per-SM sidecars.
    if run_rc_dev_refresh {
        if let ReleaseChannel::RcDev { rc_minor } = channel {
            if target == "x86_64-unknown-linux-gnu" {
                match sync_rc_dev_local(
                    rc_dev_base_url,
                    target,
                    backend,
                    rc_minor.as_deref(),
                    allow_http_loopback,
                    None,
                    false,
                    dirs,
                    staging_parent,
                    transport,
                    &verify_rc_dev_manifest,
                    &validate_item,
                    &probe_sidecar_abi,
                ) {
                    Ok(updated) => {
                        if rc_dev_sidecar_healed {
                            report.rc_dev_updated = updated
                                .into_iter()
                                .filter(|name| !report.installed_items.contains(name))
                                .collect();
                        } else {
                            report.rc_dev_updated = updated;
                        }
                    }
                    Err(err) => {
                        // If Phase A already installed base sidecars (or they were already present),
                        // a transient RC-dev manifest failure stays non-fatal.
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

#[allow(clippy::too_many_arguments)]
fn sync_rc_dev_local<VM, VB, PA>(
    base_url: &str,
    expected_target: &str,
    backend: &GpuBackend,
    expected_rc_minor: Option<&str>,
    allow_http_loopback: bool,
    only_sm_arches: Option<&[String]>,
    sidecars_only: bool,
    dirs: &SidecarDirs,
    staging_parent: &Path,
    transport: &dyn Transport,
    verify_rc_dev_manifest: &VM,
    validate_item: &VB,
    probe_sidecar_abi: &PA,
) -> Result<Vec<String>, ProvisionError>
where
    VM: Fn(&str, &str, &str) -> Result<String, ProvisionError>,
    VB: Fn(&StrassenSwapItem, &[&Path]) -> Result<(), ProvisionError>,
    PA: Fn(&Path, &[&Path]) -> Result<(), String>,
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
        "verified strassen-rc-dev manifest for local GPU host"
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

    let allowed_sidecars: Vec<String> = match only_sm_arches {
        Some(arches) => arches
            .iter()
            .filter_map(|sm| sidecar_asset_and_local_name(expected_target, sm).map(|(_, local)| local))
            .collect(),
        None => match backend {
            GpuBackend::Cuda(arches) => arches
                .iter()
                .filter_map(|sm| {
                    sidecar_asset_and_local_name(expected_target, sm).map(|(_, local)| local)
                })
                .collect(),
            GpuBackend::Metal => Vec::new(),
        },
    };
    let all_lib_dirs = dirs.all_lib_dirs();

    let mut pending = Vec::new();
    for (name, entry) in &manifest.binaries {
        if matches!(
            name.as_str(),
            "cozy-runtime" | "cozy-runtime.exe" | "cozy-llm" | "cozy-llm.exe"
        ) {
            continue;
        }
        let is_sidecar = super::rc_autoupdate::is_allowed_linux_cuda_sidecar(name);
        if sidecars_only && !is_sidecar {
            continue;
        }
        let kind = if is_sidecar {
            if !allowed_sidecars.iter().any(|allowed| allowed == name) {
                continue;
            }
            StrassenFileKind::Library
        } else {
            match name.as_str() {
                "cozy-llama" => StrassenFileKind::Executable,
                "libvarena.so" => StrassenFileKind::Library,
                _ => continue,
            }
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
                    // For per-SM sidecars, if the read-only system copy fails ABI check, DO NOT
                    // skip — install the ABI-compatible sidecar into writable `dirs.lib_dir`!
                    let shadowed_ok = if is_sidecar {
                        find_existing_file(&all_lib_dirs, name)
                            .is_some_and(|p| probe_sidecar_abi(&p, &all_lib_dirs).is_ok())
                    } else {
                        true
                    };
                    if shadowed_ok {
                        continue;
                    }
                }
                dirs.lib_dir.join(name)
            }
        };
        let local_sha = file_sha256(&dest).map_err(|e| {
            ProvisionError::new("local_hash_error", format!("cannot hash {}: {e}", dest.display()))
        })?;
        if local_sha.as_deref() == Some(entry.sha256.as_str()) {
            let abi_ok = !is_sidecar || probe_sidecar_abi(&dest, &all_lib_dirs).is_ok();
            if abi_ok {
                continue;
            }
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
    cleanup_strassen_backups(&valid_items);

    Ok(valid_items.into_iter().map(|i| i.name).collect())
}

/// Removes `.<name>-previous` backups left beside targets after an atomic swap has succeeded so
/// repeated refreshes do not accumulate stale multi-megabyte hidden binaries in `~/.cozy/bin`.
fn cleanup_strassen_backups(items: &[StrassenSwapItem]) {
    for item in items {
        let prev = item.target.with_file_name(format!(".{}-previous", item.name));
        let _ = fs::remove_file(&prev);
    }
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
    let sidecars_dir = home.sidecars_versioned(env!("CARGO_PKG_VERSION"));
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

    let _lock = match acquire_sidecars_lock(home) {
        Ok(lock) => lock,
        Err(err) => {
            tracing::warn!(
                target: crate::config::MACHINE,
                "GPU sidecar provisioning skipped (could not acquire sidecars lock): {err}"
            );
            let lib_dir = resolve_active_lib_dir(&dirs, release::TARGET, &backend);
            return Some(ProvisionedEnv {
                lib_dir,
                backend,
                target_os: std::env::consts::OS,
            });
        }
    };

    let channel = select_release_channel(::api::VERSION, dev);
    let manual_override = updates.has_manual_strassen_override();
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

    let initial = check_completeness(&dirs, release::TARGET, &backend);
    if initial.is_complete() {
        // Warm boot: never block `serve` or Calcifer's `InProcessHost::boot_local` on GitHub.
        // On non-rental `-dev`/`-rc` Linux x86_64 hosts, run Phase B refresh asynchronously in
        // the background (rentals already synced synchronously in `rc_autoupdate::sync_strassen_on_boot`).
        if !rental && allow_rc_dev {
            let rc_minor = channel.preferred_minor().map(str::to_owned);
            let bg_dirs = dirs.clone();
            let bg_home = home.clone();
            let bg_backend = backend.clone();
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
                    &bg_backend,
                    rc_minor.as_deref(),
                    false,
                    None,
                    false,
                    &bg_dirs,
                    &staging_parent,
                    &transport,
                    &|manifest, bundles_url, lines| {
                        release::strassen_rc_dev_manifest(manifest, bundles_url, lines)
                            .map_err(|e| ProvisionError::new(e.code, e.message))
                    },
                    &validate_staged_item,
                    &super::binary::check_strassen_sidecar_abi,
                ) {
                    Ok(updated) if !updated.is_empty() => {
                        bg_updates.invalidate_strassen_sha256();
                        tracing::info!(
                            target: crate::config::MACHINE,
                            "refreshed local GPU binaries from strassen-rc-dev [{}]",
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
        "provisioning missing or ABI-incompatible GPU sidecars on demand"
    );

    let transport = HttpTransport {
        runtime: runtime.clone(),
    };
    let hub_software_url = hub_origin
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|origin| format!("{}/v1/software", origin.trim_end_matches('/')));
    let require_gpu = matches!(backend, GpuBackend::Cuda(_)) && cuda_devices_visible();

    match provision_with_probes(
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
        super::binary::check_strassen_sidecar_abi,
        |path, lib_dirs| super::binary::check_cozy_llama_self_check(path, lib_dirs, require_gpu).map(drop),
    ) {
        Ok(report) => {
            if !report.installed_items.is_empty() || !report.rc_dev_updated.is_empty() {
                updates.invalidate_strassen_sha256();
            }
            if !report.installed_items.is_empty() {
                tracing::info!(
                    target: crate::config::MACHINE,
                    tag = report.release_tag.as_deref().unwrap_or("unknown"),
                    bin_dir = %dirs.bin_dir.display(),
                    lib_dir = %dirs.lib_dir.display(),
                    "provisioned GPU sidecars [{}]",
                    report.installed_items.join(", ")
                );
            }
            if !report.rc_dev_updated.is_empty() {
                tracing::info!(
                    target: crate::config::MACHINE,
                    "refreshed GPU binaries from strassen-rc-dev [{}]",
                    report.rc_dev_updated.join(", ")
                );
            }
            if !report.unavailable_sm_arches.is_empty() {
                tracing::warn!(
                    target: crate::config::MACHINE,
                    "no prebuilt CUDA kernel sidecar published for GPU arch(es) [{}]",
                    report.unavailable_sm_arches.join(", ")
                );
            }
        }
        Err(err) => {
            tracing::warn!(
                target: crate::config::MACHINE,
                "GPU sidecar provisioning skipped (offline or unavailable): {err}"
            );
        }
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
    let require_gpu = matches!(backend, GpuBackend::Cuda(_)) && cuda_devices_visible();

    let report = provision_with_probes(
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
        super::binary::check_strassen_sidecar_abi,
        |path, lib_dirs| super::binary::check_cozy_llama_self_check(path, lib_dirs, require_gpu).map(drop),
    )
    .map_err(provision_error_to_api)?;

    let mut installed_items = report.installed_items;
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
        unavailable_sm_arches: report.unavailable_sm_arches,
        unsupported_sm_arches: probe.unsupported_sm_arches,
        signer: report.signer,
        note: None,
    })
}

fn provision_error_to_api(err: ProvisionError) -> ::api::error::Error {
    use ::api::error::{Error, Kind};
    let kind = match err.code {
        "invalid_release_tag" => Kind::Usage,
        "release_not_found" | "sums_missing" => Kind::NotFound,
        "unattested"
        | "sha256_mismatch"
        | "binary_incompatible"
        | "llama_downgrade_refused"
        | "sidecar_abi_mismatch"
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
            state: Mutex::new(HealerState::default()),
        })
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
        if check_completeness(&dirs, release::TARGET, &self.backend).is_complete() {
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
        );
        let healed = if check_completeness(&dirs, release::TARGET, &self.backend).is_complete() {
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
        guard.last_env = env.clone();
        (env, healed)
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
        assert!(mac_r0
            .missing_runtime_items
            .contains(&STRASSEN_APPLE_METALLIB.to_owned()));
        assert!(mac_r0.missing_sm_arches.is_empty());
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
    fn atomic_install_provisions_only_matching_sm_and_rolls_back_on_sha256_mismatch() {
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

        // Build a valid runtime archive containing cozy-runtime + cozy-llama + libvarena + llama shared libs.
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
        ]);
        let sm89_bytes = b"verified-sm89-sidecar-bytes".to_vec();
        let archive_sha = sha256_bytes(&archive_bytes);
        let sm89_sha = sha256_bytes(&sm89_bytes);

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

        // 1. SHA-256 mismatch on per-SM sidecar MUST refuse before modifying bin_dir or lib_dir!
        fs::write(lib_dir.join("libvarena.so"), b"existing-varena").unwrap();
        let bad_transport = MockTransport::new();
        bad_transport.set_text(RELEASES_API_URL, Ok(Some(releases_json.clone())));
        let bad_sums = format!(
            "{archive_sha}  strassen-runtime-x86_64-unknown-linux-gnu.tar.gz\n\
             {bad_sha}  libstrassen_kernels_sm89-linux-x86_64.so\n",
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
        bad_transport.set_blob(
            format!("{tag_base}/libstrassen_kernels_sm89-linux-x86_64.so"),
            sm89_bytes.clone(),
        );

        let err = provision_with(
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
        // Original libvarena.so untouched; neither cozy-llama nor sm89 sidecar installed.
        assert_eq!(fs::read(lib_dir.join("libvarena.so")).unwrap(), b"existing-varena");
        assert!(!bin_dir.join("cozy-llama").exists());
        assert!(!lib_dir.join("libstrassen_kernels_sm89.so").exists());

        // 2. Valid SHA-256 + signature installs runtime + ONLY sm89 sidecar atomically (skipping standalone cozy-runtime).
        let ok_transport = MockTransport::new();
        ok_transport.set_text(RELEASES_API_URL, Ok(Some(releases_json)));
        let good_sums = format!(
            "{archive_sha}  strassen-runtime-x86_64-unknown-linux-gnu.tar.gz\n\
             {sm89_sha}  libstrassen_kernels_sm89-linux-x86_64.so\n\
             {other_sha}  libstrassen_kernels_sm120-linux-x86_64.so\n",
            other_sha = "1".repeat(64)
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
        ok_transport.set_blob(
            format!("{tag_base}/libstrassen_kernels_sm89-linux-x86_64.so"),
            sm89_bytes.clone(),
        );

        let report = provision_with(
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
        assert!(report
            .installed_items
            .contains(&"libstrassen_kernels_sm89.so".to_owned()));
        assert!(!bin_dir.join("cozy-runtime").exists());
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), b"new-cozy-llama");
        assert_eq!(fs::read(lib_dir.join("libvarena.so")).unwrap(), b"new-libvarena");
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm89.so")).unwrap(),
            sm89_bytes
        );
        // Temporary `.*-previous` backup files are cleaned up after successful swap.
        assert!(!lib_dir.join(".libvarena.so-previous").exists());
        // Never fetched sm120 (not present on this RTX 4070 host).
        assert!(ok_transport
            .downloads()
            .iter()
            .all(|u| !u.contains("sm120")));

        // 3. Second boot on Stable channel is now complete -> ZERO network calls!
        let second_transport = MockTransport::new();
        let report2 = provision_with(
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
        let skipped = provision_with(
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

        let report = provision_with(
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
        let sm89_bytes = b"not-an-elf-header".to_vec();
        let sm89_sha = sha256_bytes(&sm89_bytes);
        let tag = "strassen-v0.29.14";
        let base_override = "https://example.test/releases/download";
        let tag_base = format!("{base_override}/{tag}");

        // Runtime already complete; only sm89 sidecar missing.
        fs::write(bin_dir.join("cozy-runtime"), b"runtime").unwrap();
        fs::write(bin_dir.join("cozy-llama"), b"llama").unwrap();
        fs::write(lib_dir.join("libllama.so"), b"llama").unwrap();
        fs::write(lib_dir.join("libggml.so"), b"ggml").unwrap();
        fs::write(lib_dir.join("libggml-cuda.so"), b"ggml-cuda").unwrap();
        fs::write(lib_dir.join("libcudart.so.13"), b"cudart").unwrap();
        fs::write(lib_dir.join("libcublas.so.13"), b"cublas").unwrap();
        fs::write(lib_dir.join("libcublasLt.so.13"), b"cublasLt").unwrap();
        fs::write(lib_dir.join("libcudnn.so.9"), b"cudnn").unwrap();

        let transport = MockTransport::new();
        transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS"),
            Ok(Some(format!(
                "{sm89_sha}  libstrassen_kernels_sm89-linux-x86_64.so\n"
            ))),
        );
        transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"bundle\":true}\n".into())),
        );
        transport.set_blob(
            format!("{tag_base}/libstrassen_kernels_sm89-linux-x86_64.so"),
            sm89_bytes,
        );

        let err = provision_with(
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
        assert!(!lib_dir.join("libstrassen_kernels_sm89.so").exists());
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

        let report = provision_with(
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
                .is_complete()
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
        // Base runtime already installed; only sm120 sidecar missing.
        fs::write(bin_dir.join("cozy-llama"), b"llama").unwrap();
        fs::write(lib_dir.join("libvarena.so"), b"varena").unwrap();
        fs::write(lib_dir.join("libllama.so.0"), b"llama").unwrap();
        fs::write(lib_dir.join("libggml.so.0"), b"ggml").unwrap();
        fs::write(lib_dir.join("libggml-cuda.so.0"), b"ggml-cuda").unwrap();
        fs::write(lib_dir.join("libcudart.so.13"), b"cudart").unwrap();
        fs::write(lib_dir.join("libcublas.so.13"), b"cublas").unwrap();
        fs::write(lib_dir.join("libcublasLt.so.13"), b"cublasLt").unwrap();
        fs::write(lib_dir.join("libcudnn.so.9"), b"cudnn").unwrap();

        let dirs = SidecarDirs {
            bin_dir,
            lib_dir: lib_dir.clone(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
        };
        let sm120_bytes = b"verified-sm120-v010".to_vec();
        let sm120_sha = sha256_bytes(&sm120_bytes);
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
                "{sm120_sha}  libstrassen_kernels_sm120-linux-x86_64.so\n"
            ))),
        );
        transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"bundle\":true}\n".into())),
        );
        transport.set_blob(
            format!("{tag_base}/libstrassen_kernels_sm120-linux-x86_64.so"),
            sm120_bytes.clone(),
        );

        let report = provision_with(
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
        assert_eq!(fs::read(lib_dir.join("libstrassen_kernels_sm120.so")).unwrap(), sm120_bytes);

        // 2. When Hub `/v1/software` is offline, falls back cleanly to GitHub Releases API
        //    and selects `strassen-rc-0.29.0` on RcDev channel.
        fs::remove_file(lib_dir.join("libstrassen_kernels_sm120.so")).unwrap();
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
                "{sm120_sha}  libstrassen_kernels_sm120-linux-x86_64.so\n"
            ))),
        );
        fallback_transport.set_text(
            format!("{rc_tag_base}/STRASSEN-SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"bundle\":true}\n".into())),
        );
        fallback_transport.set_blob(
            format!("{rc_tag_base}/libstrassen_kernels_sm120-linux-x86_64.so"),
            sm120_bytes.clone(),
        );

        let rc_report = provision_with(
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
        assert_eq!(fs::read(lib_dir.join("libstrassen_kernels_sm120.so")).unwrap(), sm120_bytes);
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

        let err = provision_with(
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
    fn abi_probe_failure_marks_existing_sidecar_incomplete_and_self_heals() {
        let tmp = tempfile::tempdir().unwrap();
        let bin_dir = tmp.path().join("bin");
        let lib_dir = tmp.path().join("lib");
        let staging_parent = tmp.path().join("staging");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let old_sm90 = b"stale-abi-v0-sm90".to_vec();
        let new_sm90 = b"verified-abi-v1-sm90".to_vec();
        fs::write(bin_dir.join("cozy-llama"), b"llama").unwrap();
        fs::write(lib_dir.join("libllama.so.0"), b"llama").unwrap();
        fs::write(lib_dir.join("libggml.so.0"), b"ggml").unwrap();
        fs::write(lib_dir.join("libggml-cuda.so.0"), b"ggml-cuda").unwrap();
        fs::write(lib_dir.join("libcudart.so.13"), b"cudart").unwrap();
        fs::write(lib_dir.join("libcublas.so.13"), b"cublas").unwrap();
        fs::write(lib_dir.join("libcublasLt.so.13"), b"cublasLt").unwrap();
        fs::write(lib_dir.join("libcudnn.so.9"), b"cudnn").unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm90.so"), &old_sm90).unwrap();

        let dirs = SidecarDirs {
            bin_dir,
            lib_dir: lib_dir.clone(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
        };
        let backend = GpuBackend::Cuda(vec!["sm90".into()]);
        let probe = |path: &Path, _libs: &[&Path]| -> Result<(), String> {
            let bytes = fs::read(path).map_err(|e| e.to_string())?;
            if bytes == new_sm90 {
                Ok(())
            } else {
                Err("missing required cozy_kernels_abi_version export (expected v1)".into())
            }
        };

        // Existing ABI-v0 sidecar on disk is flagged incomplete even though file exists.
        let initial = check_completeness_with_probe(
            &dirs,
            "x86_64-unknown-linux-gnu",
            &backend,
            probe,
        );
        assert!(initial.missing_runtime_items.is_empty());
        assert_eq!(initial.missing_sm_arches, vec!["sm90".to_owned()]);

        let tag = "strassen-v0.29.16";
        let base_override = "https://example.test/releases/download";
        let tag_base = format!("{base_override}/{tag}");
        let transport = MockTransport::new();
        transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS"),
            Ok(Some(format!(
                "{}  libstrassen_kernels_sm90-linux-x86_64.so\n",
                sha256_bytes(&new_sm90)
            ))),
        );
        transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"bundle\":true}\n".into())),
        );
        transport.set_blob(
            format!("{tag_base}/libstrassen_kernels_sm90-linux-x86_64.so"),
            new_sm90.clone(),
        );

        let report = provision_with_probe(
            "x86_64-unknown-linux-gnu",
            &backend,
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
            |_, _| Ok(()),
            probe,
        )
        .unwrap();

        assert_eq!(report.installed_items, vec!["libstrassen_kernels_sm90.so".to_owned()]);
        assert_eq!(fs::read(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap(), new_sm90);
        assert!(check_completeness_with_probe(
            &dirs,
            "x86_64-unknown-linux-gnu",
            &backend,
            probe
        )
        .is_complete());
    }

    #[test]
    fn sidecar_abi_mismatch_in_release_falls_back_to_rc_dev_without_touching_manual_override() {
        let tmp = tempfile::tempdir().unwrap();
        let bin_dir = tmp.path().join("bin");
        let lib_dir = tmp.path().join("lib");
        let staging_parent = tmp.path().join("staging");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let custom_llama = b"manual-hotswapped-cozy-llama".to_vec();
        let old_sm90 = b"stale-abi-v0-sm90".to_vec();
        let new_sm90 = b"fresh-rc-dev-abi-v1-sm90".to_vec();
        fs::write(bin_dir.join("cozy-llama"), &custom_llama).unwrap();
        fs::write(lib_dir.join("libllama.so.0"), b"llama").unwrap();
        fs::write(lib_dir.join("libggml.so.0"), b"ggml").unwrap();
        fs::write(lib_dir.join("libggml-cuda.so.0"), b"ggml-cuda").unwrap();
        fs::write(lib_dir.join("libcudart.so.13"), b"cudart").unwrap();
        fs::write(lib_dir.join("libcublas.so.13"), b"cublas").unwrap();
        fs::write(lib_dir.join("libcublasLt.so.13"), b"cublasLt").unwrap();
        fs::write(lib_dir.join("libcudnn.so.9"), b"cudnn").unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm90.so"), &old_sm90).unwrap();

        let dirs = SidecarDirs {
            bin_dir: bin_dir.clone(),
            lib_dir: lib_dir.clone(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
        };
        let backend = GpuBackend::Cuda(vec!["sm90".into()]);
        let tag = "strassen-v0.29.15";
        let base_override = "https://example.test/releases/download";
        let tag_base = format!("{base_override}/{tag}");
        let rc_base = "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev";
        let releases_json = serde_json::json!([
            {
                "tag_name": tag,
                "draft": false,
                "assets": [{ "name": "STRASSEN-SHA256SUMS" }]
            }
        ])
        .to_string();

        let transport = MockTransport::new();
        transport.set_text(RELEASES_API_URL, Ok(Some(releases_json)));
        transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS"),
            Ok(Some(format!(
                "{}  libstrassen_kernels_sm90-linux-x86_64.so\n",
                sha256_bytes(&old_sm90)
            ))),
        );
        transport.set_text(
            format!("{tag_base}/STRASSEN-SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"bundle\":true}\n".into())),
        );
        transport.set_blob(
            format!("{tag_base}/libstrassen_kernels_sm90-linux-x86_64.so"),
            old_sm90.clone(),
        );
        let rc_manifest = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "rc_branch": "rc/0.29.0",
            "commit": "abcdef1234567890abcdef1234567890abcdef12",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "cozy-llama": {
                    "sha256": sha256_bytes(b"different-rc-dev-llama"),
                    "url": format!("{rc_base}/cozy-llama-abcdef12-linux-x86_64"),
                    "kind": "executable"
                },
                "libstrassen_kernels_sm90.so": {
                    "sha256": sha256_bytes(&new_sm90),
                    "url": format!("{rc_base}/libstrassen_kernels_sm90-abcdef12-linux-x86_64.so"),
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
            format!("{rc_base}/libstrassen_kernels_sm90-abcdef12-linux-x86_64.so"),
            new_sm90.clone(),
        );

        let probe = |path: &Path, _libs: &[&Path]| -> Result<(), String> {
            let bytes = fs::read(path).map_err(|e| e.to_string())?;
            if bytes == new_sm90 {
                Ok(())
            } else {
                Err("missing required cozy_kernels_abi_version export".into())
            }
        };
        let validate = |item: &StrassenSwapItem, libs: &[&Path]| -> Result<(), ProvisionError> {
            if release::is_strassen_sidecar_name(&item.name) {
                probe(&item.staged, libs)
                    .map_err(|why| ProvisionError::new("sidecar_abi_mismatch", why))
            } else {
                Ok(())
            }
        };

        // Even with `run_rc_dev_refresh = false` (manual `--strassen` override active), ABI
        // mismatch in `strassen-v*` heals ONLY the sm90 sidecar from `strassen-rc-dev` while
        // preserving the manually hot-swapped `cozy-llama` untouched!
        let report = provision_with_probe(
            "x86_64-unknown-linux-gnu",
            &backend,
            &select_release_channel("0.29.0-dev+g12345678", false),
            false,
            None,
            None,
            RELEASES_API_URL,
            Some(base_override),
            rc_base,
            false,
            &dirs,
            &staging_parent,
            &transport,
            |_, _, _, _| Ok("verified".into()),
            |_, _, _| Ok("verified-rc-dev".into()),
            validate,
            probe,
        )
        .unwrap();

        assert_eq!(report.release_tag.as_deref(), Some("strassen-rc-dev"));
        assert_eq!(report.installed_items, vec!["libstrassen_kernels_sm90.so".to_owned()]);
        assert_eq!(fs::read(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap(), new_sm90);
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), custom_llama);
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

        let report = provision_with_probes(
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
            |_, _| Ok(()),
        )
        .unwrap();
        assert_eq!(report.release_tag.as_deref(), Some(tag));
        assert_eq!(report.signer.as_deref(), Some("sigstore-signer"));
        assert!(report.installed_items.contains(&"cozy-llama".to_owned()));
        assert!(report.installed_items.contains(&"libstrassen_kernels_sm89.so".to_owned()));
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), b"new-llama");
        assert_eq!(fs::read(lib_dir.join("libstrassen_kernels_sm89.so")).unwrap(), new_sm89);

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
        let report2 = provision_with_probes(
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
        fs::write(bin_dir.join("cozy-llama"), b"llama").unwrap();
        fs::write(lib_dir.join("libllama.so.0"), b"llama").unwrap();
        fs::write(lib_dir.join("libggml.so.0"), b"ggml").unwrap();
        fs::write(lib_dir.join("libggml-cuda.so.0"), b"ggml-cuda").unwrap();
        fs::write(lib_dir.join("libcudart.so.13"), b"cudart").unwrap();
        fs::write(lib_dir.join("libcublas.so.13"), b"cublas").unwrap();
        fs::write(lib_dir.join("libcublasLt.so.13"), b"cublasLt").unwrap();
        fs::write(lib_dir.join("libcudnn.so.9"), b"cudnn").unwrap();

        let dirs = SidecarDirs {
            bin_dir,
            lib_dir: lib_dir.clone(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
        };
        let sm90_v16 = b"verified-sm90-v02916".to_vec();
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
                "{}  libstrassen_kernels_sm90-linux-x86_64.so\n",
                sha256_bytes(b"old-sm90")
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
                "{}  libstrassen_kernels_sm90-linux-x86_64.so\n",
                sha256_bytes(&sm90_v16)
            ))),
        );
        transport.set_text(
            format!("{v16_base}/STRASSEN-SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"good\":\"tag-ref\"}\n".into())),
        );
        transport.set_blob(
            format!("{v16_base}/libstrassen_kernels_sm90-linux-x86_64.so"),
            sm90_v16.clone(),
        );

        let report = provision_with(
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
        assert_eq!(report.installed_items, vec!["libstrassen_kernels_sm90.so"]);
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap(),
            sm90_v16
        );
    }

    #[test]
    fn incompatible_cozy_llama_in_rc_dev_does_not_block_valid_sm_sidecar() {
        let tmp = tempfile::tempdir().unwrap();
        let bin_dir = tmp.path().join("bin");
        let lib_dir = tmp.path().join("lib");
        let staging_parent = tmp.path().join("staging");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let baked_llama = b"baked-llama";
        let old_sm90 = b"stale-sm90";
        let bad_llama = b"incompatible-llama";
        let good_sm90 = b"good-sm90-v1";
        fs::write(bin_dir.join("cozy-llama"), baked_llama).unwrap();
        fs::write(lib_dir.join("libllama.so.0"), b"llama").unwrap();
        fs::write(lib_dir.join("libggml.so.0"), b"ggml").unwrap();
        fs::write(lib_dir.join("libggml-cuda.so.0"), b"ggml-cuda").unwrap();
        fs::write(lib_dir.join("libcudart.so.13"), b"cudart").unwrap();
        fs::write(lib_dir.join("libcublas.so.13"), b"cublas").unwrap();
        fs::write(lib_dir.join("libcublasLt.so.13"), b"cublasLt").unwrap();
        fs::write(lib_dir.join("libcudnn.so.9"), b"cudnn").unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm90.so"), old_sm90).unwrap();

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
                    "sha256": sha256_bytes(bad_llama),
                    "url": format!("{rc_base}/cozy-llama-abcdef12-linux-x86_64"),
                    "kind": "executable"
                },
                "libstrassen_kernels_sm90.so": {
                    "sha256": sha256_bytes(good_sm90),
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
            bad_llama.to_vec(),
        );
        transport.set_blob(
            format!("{rc_base}/libstrassen_kernels_sm90-abcdef12-linux-x86_64.so"),
            good_sm90.to_vec(),
        );

        let updated = sync_rc_dev_local(
            rc_base,
            "x86_64-unknown-linux-gnu",
            &GpuBackend::Cuda(vec!["sm90".into()]),
            Some("0.29.0"),
            false,
            None,
            false,
            &dirs,
            &staging_parent,
            &transport,
            &|_, _, _| Ok("verified-rc-dev".into()),
            &|item, _| {
                if item.name == "cozy-llama" {
                    Err(ProvisionError::new(
                        "binary_incompatible",
                        "cozy-llama: unexpected argument '--self-check'",
                    ))
                } else {
                    Ok(())
                }
            },
            &|_, _| Ok(()),
        )
        .expect("incompatible cozy-llama must not block valid SM90 sidecar");

        assert_eq!(updated, vec!["libstrassen_kernels_sm90.so"]);
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap(),
            good_sm90
        );
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), baked_llama);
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
            "sidecar_abi_version": 2,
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
            &GpuBackend::Cuda(vec!["sm90".to_owned()]),
            Some("0.29.0"),
            false,
            None,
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
            &|_, _| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, "llama_downgrade_refused");
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), modern_llama);
    }
}
