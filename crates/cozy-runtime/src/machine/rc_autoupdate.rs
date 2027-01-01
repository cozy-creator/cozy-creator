//! Pod-startup RC auto-updater for the `cozy` Engine binary (`rc-<x.y.z>` `SHA256SUMS`), plus the
//! pinned-kernel staging it shares with `cozy machine update`.
//!
//! Runs on rented pods (`Lifetime::Rental`) booting on an RC channel before marking ready:
//! - Checks the rolling release index and verifies its Sigstore build provenance.
//! - Verifies the downloaded binary's SHA-256 and `--version`, then swaps it in together with its
//!   `KERNEL_PINS` sidecars, with rollback on error.
//! - Always fails open on offline / GitHub rate-limit / missing index / verification errors:
//!   logs a clear warning and continues running the baked-in Docker image binaries.

use std::{
    fmt,
    fs::{self, File},
    io::{self, Read as _, Write as _},
    path::{Path, PathBuf},
    time::Duration,
};

use futures_util::StreamExt as _;
use platform::release::{self, StrassenFileKind};
use sha2::{Digest as _, Sha256};

use super::update::{Paths, StrassenSwapItem, Updates};
use crate::{origin::Machine, stop::Stop};
use tensorfs::err::{Code, Refusal};

/// Per-read silence bound for index lookups and binary downloads (category a, design/liveness.md §4 a):
/// resets on every received byte so slow links never fail whole binary transfers.
const READ_SILENCE: Duration = tensorfs::fetch::STALL;
/// Maximum size of a single binary download (2 GiB safety cap).
const MAX_BINARY_BYTES: u64 = 2 << 30;
/// Maximum size of a checksum index text file (4 MiB).
const MAX_TEXT_BYTES: usize = 4 << 20;

/// Machine-readable error from RC boot auto-update (always handled fail-open at boot).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AutoUpdateError {
    pub(crate) code: &'static str,
    pub(crate) message: String,
}

impl AutoUpdateError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl fmt::Display for AutoUpdateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for AutoUpdateError {}

/// Abstraction over HTTP fetching for offline unit testing.
pub(crate) trait Transport {
    /// Fetches UTF-8 text from `url`. Returns `Ok(None)` on HTTP 404, `Err` on network/429/5xx.
    fn get_text(&self, url: &str) -> Result<Option<String>, AutoUpdateError>;
    /// Streams `url` into `dest`, returning the lowercase hex SHA-256 digest of the written bytes.
    fn download_to_file(&self, url: &str, dest: &Path) -> Result<String, AutoUpdateError>;
}

/// Production HTTP transport built on `tensorfs::fetch::http` and Engine's tokio runtime handle.
struct HttpTransport {
    runtime: tokio::runtime::Handle,
}

impl HttpTransport {
    fn client(&self, read_silence: Duration) -> Result<reqwest::Client, AutoUpdateError> {
        let builder = tensorfs::fetch::http(&[])
            .map_err(|e| AutoUpdateError::new("http_client_error", e.to_string()))?;
        builder
            .read_timeout(read_silence)
            .build()
            .map_err(|e| AutoUpdateError::new("http_client_error", e.to_string()))
    }
}

impl Transport for HttpTransport {
    fn get_text(&self, url: &str) -> Result<Option<String>, AutoUpdateError> {
        let client = self.client(READ_SILENCE)?;
        let url_owned = url.to_owned();
        self.runtime.block_on(async move {
            let response = client
                .get(&url_owned)
                .send()
                .await
                .map_err(|e| AutoUpdateError::new("network_error", format!("{url_owned}: {e}")))?;
            if response.status() == reqwest::StatusCode::NOT_FOUND {
                return Ok(None);
            }
            if response.status() == reqwest::StatusCode::TOO_MANY_REQUESTS
                || response.status() == reqwest::StatusCode::FORBIDDEN
            {
                return Err(AutoUpdateError::new(
                    "rate_limited",
                    format!("{url_owned}: HTTP {}", response.status().as_u16()),
                ));
            }
            let response = response.error_for_status().map_err(|e| {
                AutoUpdateError::new("http_error", format!("{url_owned}: {e}"))
            })?;
            let mut buf = Vec::new();
            let mut stream = response.bytes_stream();
            while let Some(chunk) = stream.next().await {
                let chunk = chunk.map_err(|e| {
                    AutoUpdateError::new("network_error", format!("{url_owned}: {e}"))
                })?;
                if buf.len().saturating_add(chunk.len()) > MAX_TEXT_BYTES {
                    return Err(AutoUpdateError::new(
                        "response_too_large",
                        format!("{url_owned}: exceeds {MAX_TEXT_BYTES} bytes"),
                    ));
                }
                buf.extend_from_slice(&chunk);
            }
            let text = String::from_utf8(buf).map_err(|e| {
                AutoUpdateError::new("invalid_utf8", format!("{url_owned}: {e}"))
            })?;
            Ok(Some(text))
        })
    }

    fn download_to_file(&self, url: &str, dest: &Path) -> Result<String, AutoUpdateError> {
        let client = self.client(READ_SILENCE)?;
        let url_owned = url.to_owned();
        let dest_owned = dest.to_path_buf();
        self.runtime.block_on(async move {
            let response = client
                .get(&url_owned)
                .send()
                .await
                .map_err(|e| AutoUpdateError::new("network_error", format!("{url_owned}: {e}")))?;
            if response.status() == reqwest::StatusCode::TOO_MANY_REQUESTS
                || response.status() == reqwest::StatusCode::FORBIDDEN
            {
                return Err(AutoUpdateError::new(
                    "rate_limited",
                    format!("{url_owned}: HTTP {}", response.status().as_u16()),
                ));
            }
            let response = response.error_for_status().map_err(|e| {
                AutoUpdateError::new("http_error", format!("{url_owned}: {e}"))
            })?;
            let mut file = File::create(&dest_owned).map_err(|e| {
                AutoUpdateError::new("io_error", format!("{}: {e}", dest_owned.display()))
            })?;
            let mut hash = Sha256::new();
            let mut written = 0u64;
            let mut stream = response.bytes_stream();
            while let Some(chunk) = stream.next().await {
                let chunk = chunk.map_err(|e| {
                    AutoUpdateError::new("network_error", format!("{url_owned}: {e}"))
                })?;
                written = written.saturating_add(chunk.len() as u64);
                if written > MAX_BINARY_BYTES {
                    return Err(AutoUpdateError::new(
                        "binary_too_large",
                        format!("{url_owned}: exceeds {MAX_BINARY_BYTES} bytes"),
                    ));
                }
                hash.update(&chunk);
                file.write_all(&chunk).map_err(|e| {
                    AutoUpdateError::new("io_error", format!("{}: {e}", dest_owned.display()))
                })?;
            }
            file.sync_all().map_err(|e| {
                AutoUpdateError::new("io_error", format!("{}: {e}", dest_owned.display()))
            })?;
            Ok(hex_lower(&hash.finalize()))
        })
    }
}

/// Whether `version` belongs to an RC/dev channel (`0.29.0-dev+g...`, `0.29.0+dev.g...`, `0.29.0-rc.1`).
pub(crate) fn is_rc_version(version: &str) -> bool {
    ::api::prerelease::dev(version) || version.contains("-rc")
}

/// Derives the `X.Y.0` minor channel from any `X.Y[.Z...]` version string (ignoring `v` prefix).
fn minor_from_any_version(version: &str) -> Option<String> {
    let clean = version.trim().trim_start_matches('v');
    let mut parts = clean.split(['.', '-', '+']);
    let major: u64 = parts.next()?.parse().ok()?;
    let minor: u64 = parts.next()?.parse().ok()?;
    Some(format!("{major}.{minor}.0"))
}

/// Derives the `X.Y.0` RC minor channel from an RC/dev version string, or `None` for plain releases.
pub(crate) fn rc_minor_from_version(version: &str) -> Option<String> {
    if !is_rc_version(version) {
        return None;
    }
    minor_from_any_version(version)
}

/// Strictly validates and normalizes `COZY_RC_CHANNEL` (strips optional `rc/` or `rc-` prefix and
/// requires exact `X.Y.Z` ASCII-digit segments, rejecting traversal/separators).
pub(crate) fn normalize_rc_channel(raw: &str) -> Result<String, AutoUpdateError> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("rc/")
        .or_else(|| trimmed.strip_prefix("rc-"))
        .unwrap_or(trimmed);
    let mut parts = stripped.split('.');
    let valid = matches!(
        (parts.next(), parts.next(), parts.next(), parts.next()),
        (Some(a), Some(b), Some(c), None)
            if !a.is_empty()
                && !b.is_empty()
                && !c.is_empty()
                && a.bytes().all(|x| x.is_ascii_digit())
                && b.bytes().all(|x| x.is_ascii_digit())
                && c.bytes().all(|x| x.is_ascii_digit())
    );
    if !valid {
        return Err(AutoUpdateError::new(
            "rc_channel_invalid",
            format!("invalid RC channel {raw:?} (expected X.Y.Z, rc/X.Y.Z, or rc-X.Y.Z)"),
        ));
    }
    Ok(stripped.to_owned())
}

/// Resolves the target RC minor (`X.Y.0`) for boot auto-update:
/// 1. Explicit `COZY_RC_CHANNEL` (strictly validated/normalized).
/// 2. RC/dev version string (`0.29.0-dev+...`, `0.29.0-rc.1`).
/// 3. When explicitly opted in (`COZY_RC_AUTOUPDATE=1` or `dev=true`), derives `X.Y.0` from a
///    plain release version (e.g. baked `0.29.0` -> `0.29.0`), returning an error if unparseable.
pub(crate) fn resolve_rc_minor(
    version: &str,
    opt_in: bool,
    env_channel: Option<&str>,
) -> Result<Option<String>, AutoUpdateError> {
    if let Some(raw) = env_channel.map(str::trim).filter(|s| !s.is_empty()) {
        return normalize_rc_channel(raw).map(Some);
    }
    if let Some(minor) = rc_minor_from_version(version) {
        return Ok(Some(minor));
    }
    if opt_in {
        return minor_from_any_version(version).map(Some).ok_or_else(|| {
            AutoUpdateError::new(
                "rc_channel_unparseable",
                format!("cannot derive RC minor channel from version {version:?}"),
            )
        });
    }
    Ok(None)
}

/// Returns the required `KERNEL_PINS` target keys (e.g. `["sm90"]` on NVIDIA, `["apple"]` on
/// macOS Apple Silicon) matching `gpus` on `target`.
pub(super) fn required_kernel_sms_for_gpus(
    gpus: &[super::receipt::Gpu],
    target: &str,
) -> Vec<String> {
    let target_os = if target.contains("windows") {
        "windows"
    } else if target.contains("darwin") {
        "macos"
    } else {
        "linux"
    };
    let Some(backend) = super::local_sidecars::detect_gpu_backend(gpus, target_os) else {
        return Vec::new();
    };
    ::api::sidecars::kernel_pin_targets_for_backend(target, &backend)
}

/// Validates that an asset filename from `SHA256SUMS` is a single safe path segment.
pub(crate) fn validate_safe_filename(name: &str) -> Result<(), AutoUpdateError> {
    if name.is_empty()
        || name.contains(['/', '\\', '\0'])
        || name.contains("..")
        || name.starts_with('.')
    {
        return Err(AutoUpdateError::new(
            "invalid_asset_name",
            format!("refusing unsafe release asset filename {name:?}"),
        ));
    }
    Ok(())
}

/// Whether pod boot RC auto-update should run for this process.
pub(crate) fn should_autoupdate_on_boot(rental: bool, version: &str) -> bool {
    rental && is_rc_version(version)
}

/// Fails unless the program at `launch_path` can be replaced: on a read-only disk the update would be fetched for nothing.
pub(crate) fn check_launch_writable(launch_path: &Path) -> io::Result<()> {
    let parent = launch_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("launch path {} has no parent directory", launch_path.display()),
            )
        })?;
    super::grant::check_dir_writable(parent)?;
    #[cfg(unix)]
    {
        // Also catch a single-file read-only bind mount inside an otherwise writable parent dir,
        // while allowing symlinks inside a writable directory (renaming over a symlink replaces
        // the directory entry without writing to the symlink target's filesystem).
        let is_symlink = fs::symlink_metadata(launch_path)
            .is_ok_and(|meta| meta.file_type().is_symlink());
        if !is_symlink
            && rustix::fs::statvfs(launch_path)
                .is_ok_and(|stat| stat.f_flag.contains(rustix::fs::StatVfsMountFlags::RDONLY))
        {
            return Err(io::Error::from(rustix::io::Errno::ROFS));
        }
    }
    #[cfg(not(unix))]
    {
        if fs::metadata(launch_path)
            .is_ok_and(|meta| meta.is_file() && meta.permissions().readonly())
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "executable is read-only",
            ));
        }
    }
    Ok(())
}

/// Computes the streaming lowercase hex SHA-256 of `path`, or `Ok(None)` if the file does not exist.
pub(crate) fn file_sha256(path: &Path) -> io::Result<Option<String>> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut hash = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(Some(hex_lower(&hash.finalize())))
}

/// A candidate `cozy`'s kernels, checked and ready for its own folder. Its temporary directory goes on drop.
#[derive(Debug)]
pub(super) struct StagedSidecarsForEngine {
    pub(super) items: Vec<StrassenSwapItem>,
    staging_dir: Option<PathBuf>,
    /// The candidate's own folder, if it has a list of its kernels.
    own: Option<PathBuf>,
}

impl StagedSidecarsForEngine {
    pub(super) fn empty() -> Self {
        Self {
            items: Vec::new(),
            staging_dir: None,
            own: None,
        }
    }

    /// Puts them there, before the candidate takes the running program's place, which they don't touch: their names. They stay while
    /// this process runs.
    pub(super) fn lay(mut self) -> Result<Vec<String>, AutoUpdateError> {
        let failed = |target: &Path, e: io::Error| AutoUpdateError::new("io_error", format!("{}: {e}", target.display()));
        for item in &self.items {
            let folder = item.target.parent().unwrap_or(Path::new("."));
            fs::create_dir_all(folder).map_err(|e| failed(folder, e))?;
            platform::durable::place_program(&item.target, &item.staged).map_err(|e| failed(&item.target, e))?;
        }
        if let Some(folder) = self.own.take() { super::local_sidecars::uses(&folder); }
        Ok(self.items.drain(..).map(|item| item.name).collect())
    }
}

impl Drop for StagedSidecarsForEngine {
    fn drop(&mut self) {
        if let Some(dir) = &self.staging_dir {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

/// Pre-drain / pre-swap pinned kernel co-install guard (`cr-404`), working uniformly across **all**
/// channels (stable `v*`, rolling `rc-*`) and platforms (Linux x86_64/aarch64, Windows x86_64,
/// macOS Apple Silicon):
/// 1. CPU-only host (`required_sms.is_empty()`): immediate no-op with zero network calls.
/// 2. Queries `<candidate_exe> __gpu_worker --print-kernel-pins` to inspect the candidate's
///    compiled-in content-addressed `KERNEL_PINS` (fails closed if missing/unsupported).
/// 3. For each required SM (or `"apple"` on macOS), skipping any `local_name` in `skip_local_names`
///    (when `--engine` and `--strassen <local.so>` are pushed together):
///    - If `manual_strassen_override`: verifies installed file against `candidate_exe` without
///      overwriting; refuses on mismatch/missing.
///    - If pinned (`is_valid_sha256_hex(pin.sha256)` && matching `schema_hash`):
///      - Warm match already in `install_lib_dir` (`file_sha256 == pin.sha256` + passing header/ABI
///        check) -> **0 network calls**, no swap needed.
///      - Valid matching blob found in a previous versioned sidecar directory (not yet in
///        `install_lib_dir`) -> **0 network calls**, copied/staged for atomic swap into
///        `install_lib_dir` so the new runtime finds it immediately while preserving the old dir.
///      - Otherwise downloads from `pin.url` (honoring `COZY_DOWNLOAD_URL`), verifies
///        `actual_sha256 == pin.sha256`, `chmod 0755`, checks header + `check_strassen_sidecar_abi_with_exe`,
///        and stages for atomic rollback-protected co-swap alongside `candidate_exe`.
///    - If unpinned local dev candidate (`!report.strict`): validates installed file against
///      `candidate_exe` with zero network calls (staging into `install_lib_dir` if found only in a
///      previous versioned dir).
#[allow(clippy::too_many_arguments)]
fn stage_candidate_pinned_kernels_with<PP, PA, CH>(
    candidate_exe: &Path,
    candidate_version: &str,
    target: &str,
    required_sms: &[String],
    skip_local_names: &[String],
    lib_search_dirs: &[PathBuf],
    install_lib_dir: Option<&Path>,
    kernel_sets: &Path,
    manual_strassen_override: bool,
    download_url_override: Option<&str>,
    allow_http_loopback: bool,
    paths: &Paths,
    transport: &dyn Transport,
    probe_pins: PP,
    probe_sidecar_abi: PA,
    check_header: CH,
) -> Result<StagedSidecarsForEngine, AutoUpdateError>
where
    PP: Fn(&Path) -> Result<strassen_kernels::pins::KernelPinsReport, String>,
    PA: Fn(&Path, &Path, &[&Path]) -> Result<(), String>,
    CH: Fn(&Path, &str) -> Result<(), String>,
{
    if required_sms.is_empty() {
        return Ok(StagedSidecarsForEngine::empty());
    }

    let report = probe_pins(candidate_exe).map_err(|why| {
        AutoUpdateError::new(
            "kernel_pins_probe_failed",
            format!("cannot inspect kernel pins of candidate cozy {candidate_version}: {why}"),
        )
    })?;

    let expected_schema_hash = ::api::sidecars::parse_schema_hash_hex(&report.schema_hash)
        .ok_or_else(|| {
            AutoUpdateError::new(
                "kernel_pins_probe_failed",
                format!(
                    "candidate cozy {candidate_version} reported unparseable schema_hash {:?}",
                    report.schema_hash
                ),
            )
        })?;

    let own = ::api::sidecars::kernel_set(&report, target).filter(|_| !manual_strassen_override).map(|set| kernel_sets.join(set));
    let install_lib_dir = own.as_deref().or(install_lib_dir);
    let lib_dirs: Vec<&Path> = lib_search_dirs.iter().map(PathBuf::as_path).collect();
    let validate_with_candidate = |path: &Path, local_name: &str, dirs: &[&Path]| -> Result<(), String> {
        check_header(path, local_name)?;
        if local_name != release::STRASSEN_APPLE_METALLIB {
            probe_sidecar_abi(candidate_exe, path, dirs)?;
        }
        Ok(())
    };

    struct LocalStageItem {
        local_name: String,
        source_path: PathBuf,
        expected_sha256: Option<String>,
    }

    let mut to_stage_local: Vec<LocalStageItem> = Vec::new();
    let mut to_download: Vec<&strassen_kernels::pins::OwnedKernelPin> = Vec::new();
    for sm in required_sms {
        let pin = report.pins.iter().find(|p| p.target == target && p.sm == *sm);
        let local_name = pin
            .map(|p| p.local_name.clone())
            .or_else(|| ::api::sidecars::sidecar_asset_and_local_name(target, sm).map(|(_, l)| l))
            .ok_or_else(|| {
                AutoUpdateError::new(
                    "unsupported_target",
                    format!("no kernel sidecar mapping for ({target}, {sm})"),
                )
            })?;
        if skip_local_names.iter().any(|skip| skip == &local_name) {
            continue;
        }
        let target_path = install_lib_dir.map(|dir| dir.join(&local_name));
        let existing = lib_search_dirs
            .iter()
            .map(|dir| dir.join(&local_name))
            .find(|p| p.is_file());

        if manual_strassen_override {
            match existing {
                Some(path) => {
                    validate_with_candidate(&path, &local_name, &lib_dirs).map_err(|why| {
                        AutoUpdateError::new(
                            "sidecar_abi_mismatch",
                            format!(
                                "refusing engine update to {candidate_version}: installed {} is incompatible with candidate ABI ({why}) and manual --strassen override prevents auto-syncing pinned kernels",
                                path.display()
                            ),
                        )
                    })?;
                    continue;
                }
                None => {
                    return Err(AutoUpdateError::new(
                        "sidecar_abi_mismatch",
                        format!(
                            "refusing engine update to {candidate_version}: required kernel sidecar {local_name} is missing and manual --strassen override prevents auto-syncing pinned kernels"
                        ),
                    ));
                }
            }
        }

        let valid_pin = pin.filter(|p| {
            strassen_kernels::pins::is_valid_sha256_hex(&p.sha256)
                && p.schema_hash == expected_schema_hash
        });
        if let Some(pin) = valid_pin {
            let is_metal = pin.local_name == release::STRASSEN_APPLE_METALLIB;
            if !is_metal && !release::is_exact_cuda_sidecar_filename(&pin.local_name) {
                return Err(AutoUpdateError::new(
                    "strassen_sidecar_protected",
                    format!("candidate cozy {candidate_version} pins unsafe filename {:?}", pin.local_name),
                ));
            }
            // Fast warm path: valid matching blob already present in the candidate's target dir.
            if let Some(ref dest_path) = target_path {
                if dest_path.is_file()
                    && file_sha256(dest_path)
                        .ok()
                        .flatten()
                        .is_some_and(|sha| sha.eq_ignore_ascii_case(&pin.sha256))
                    && validate_with_candidate(dest_path, &pin.local_name, &lib_dirs).is_ok()
                {
                    continue;
                }
            }
            // Offline reuse path: scan all search dirs (including previous versioned sidecar dirs)
            // for a verified matching blob and stage a copy into the candidate's target dir.
            let reusable = lib_search_dirs
                .iter()
                .map(|dir| dir.join(&pin.local_name))
                .find(|p| {
                    p.is_file()
                        && target_path.as_ref().is_none_or(|dest| p != dest)
                        && file_sha256(p)
                            .ok()
                            .flatten()
                            .is_some_and(|sha| sha.eq_ignore_ascii_case(&pin.sha256))
                        && validate_with_candidate(p, &pin.local_name, &lib_dirs).is_ok()
                });
            if let Some(source_path) = reusable {
                to_stage_local.push(LocalStageItem {
                    local_name: pin.local_name.clone(),
                    source_path,
                    expected_sha256: Some(pin.sha256.clone()),
                });
                continue;
            }
            to_download.push(pin);
        } else if report.strict {
            return Err(AutoUpdateError::new(
                "kernel_pin_invalid",
                format!(
                    "refusing engine update to {candidate_version}: strict KERNEL_PINS missing valid pin for ({target}, {sm})"
                ),
            ));
        } else {
            // Unpinned local dev candidate (`cargo build`): verify existing sidecar without network.
            match existing {
                Some(path) => {
                    validate_with_candidate(&path, &local_name, &lib_dirs).map_err(|why| {
                        AutoUpdateError::new(
                            "sidecar_abi_mismatch",
                            format!(
                                "refusing unpinned dev engine update to {candidate_version}: installed {} failed candidate ABI check ({why}); push matching sidecar together via `--strassen <path>` or rebuild via `cmake --preset {sm}`",
                                path.display()
                            ),
                        )
                    })?;
                    if let Some(ref dest_path) = target_path {
                        if path != *dest_path {
                            to_stage_local.push(LocalStageItem {
                                local_name,
                                source_path: path,
                                expected_sha256: None,
                            });
                        }
                    }
                }
                None => {
                    return Err(AutoUpdateError::new(
                        "sidecar_abi_mismatch",
                        format!(
                            "refusing unpinned dev engine update to {candidate_version}: required kernel sidecar {local_name} is missing; push it via `--strassen <path>` or build via `cmake --preset {sm}`"
                        ),
                    ));
                }
            }
        }
    }

    if to_stage_local.is_empty() && to_download.is_empty() {
        return Ok(StagedSidecarsForEngine { items: vec![], staging_dir: None, own });
    }

    let target_dir = install_lib_dir.map(Path::to_path_buf).ok_or_else(|| {
        AutoUpdateError::new(
            "sidecar_abi_mismatch",
            format!(
                "refusing engine update to {candidate_version}: no writable sidecar directory available to stage pinned kernels"
            ),
        )
    })?;
    let rand_suffix = super::identity::random::<8>()
        .map(|bytes| hex_lower(&bytes))
        .unwrap_or_else(|_| format!("{}", std::process::id()));
    let staging_dir = paths.update(&format!("kernel-pins-staging-{rand_suffix}"));
    fs::create_dir_all(&staging_dir).map_err(|e| {
        AutoUpdateError::new(
            "io_error",
            format!("cannot create {}: {e}", staging_dir.display()),
        )
    })?;

    let mut staged = StagedSidecarsForEngine {
        items: Vec::with_capacity(to_stage_local.len() + to_download.len()),
        staging_dir: Some(staging_dir.clone()),
        own,
    };
    let mut probe_lib_dirs = Vec::with_capacity(lib_dirs.len() + 1);
    probe_lib_dirs.push(staging_dir.as_path());
    probe_lib_dirs.extend_from_slice(&lib_dirs);

    for item in to_stage_local {
        let staged_path = staging_dir.join(&item.local_name);
        fs::copy(&item.source_path, &staged_path).map_err(|e| {
            AutoUpdateError::new(
                "io_error",
                format!(
                    "cannot copy {} to {}: {e}",
                    item.source_path.display(),
                    staged_path.display()
                ),
            )
        })?;
        if let Some(ref expected_sha) = item.expected_sha256 {
            let actual_sha = file_sha256(&staged_path)
                .map_err(|e| {
                    AutoUpdateError::new(
                        "io_error",
                        format!("cannot hash staged {}: {e}", staged_path.display()),
                    )
                })?
                .unwrap_or_default();
            if !actual_sha.eq_ignore_ascii_case(expected_sha) {
                return Err(AutoUpdateError::new(
                    "sha256_mismatch",
                    format!(
                        "{}: staged local copy sha256 {actual_sha} does not match candidate pin {expected_sha}",
                        item.local_name
                    ),
                ));
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            fs::set_permissions(&staged_path, fs::Permissions::from_mode(0o755)).map_err(|e| {
                AutoUpdateError::new("io_error", format!("chmod {}: {e}", staged_path.display()))
            })?;
        }
        validate_with_candidate(&staged_path, &item.local_name, &probe_lib_dirs).map_err(
            |why| {
                AutoUpdateError::new(
                    "sidecar_abi_mismatch",
                    format!(
                        "refusing engine update to {candidate_version}: staged kernel {} failed verification ({why})",
                        item.local_name
                    ),
                )
            },
        )?;
        staged.items.push(StrassenSwapItem {
            name: item.local_name.clone(),
            kind: StrassenFileKind::Library,
            staged: staged_path,
            symlink_target: None,
            target: target_dir.join(&item.local_name),
        });
    }

    for pin in to_download {
        let url = ::api::sidecars::resolve_pin_download_url(pin, download_url_override);
        let loopback_ok = allow_http_loopback
            && (url.starts_with("http://127.0.0.1:")
                || url.starts_with("http://127.0.0.1/")
                || url.starts_with("http://localhost:")
                || url.starts_with("http://localhost/"));
        if !(url.starts_with("https://") || loopback_ok) {
            return Err(AutoUpdateError::new(
                "kernel_pin_invalid",
                format!("pinned kernel {} URL must use https:// (got {url:?})", pin.local_name),
            ));
        }
        let staged_path = staging_dir.join(&pin.local_name);
        let actual_sha = transport.download_to_file(&url, &staged_path)?;
        if !actual_sha.eq_ignore_ascii_case(&pin.sha256) {
            return Err(AutoUpdateError::new(
                "sha256_mismatch",
                format!(
                    "{}: downloaded sha256 {actual_sha} does not match candidate pin {}",
                    pin.local_name, pin.sha256
                ),
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            fs::set_permissions(&staged_path, fs::Permissions::from_mode(0o755)).map_err(|e| {
                AutoUpdateError::new("io_error", format!("chmod {}: {e}", staged_path.display()))
            })?;
        }
        validate_with_candidate(&staged_path, &pin.local_name, &probe_lib_dirs).map_err(|why| {
            AutoUpdateError::new(
                "sidecar_abi_mismatch",
                format!(
                    "refusing engine update to {candidate_version}: pinned kernel {} failed verification ({why})",
                    pin.local_name
                ),
            )
        })?;
        staged.items.push(StrassenSwapItem {
            name: pin.local_name.clone(),
            kind: StrassenFileKind::Library,
            staged: staged_path,
            symlink_target: None,
            target: target_dir.join(&pin.local_name),
        });
    }

    Ok(staged)
}

/// Host-level entry for `update.rs` (`cozy machine update`) and `sync_cozy_on_boot` staging any
/// missing or mismatched pinned kernel sidecars for `candidate_exe` across all OSes and channels
/// (`cr-404`).
#[allow(clippy::too_many_arguments)]
pub(super) fn stage_candidate_pinned_kernels(
    candidate_exe: &Path,
    candidate_version: &str,
    paths: &Paths,
    home: &platform::paths::Home,
    required_sms: &[String],
    skip_local_names: &[String],
    manual_strassen_override: bool,
    runtime: &tokio::runtime::Handle,
) -> Result<StagedSidecarsForEngine, AutoUpdateError> {
    if required_sms.is_empty() {
        return Ok(StagedSidecarsForEngine::empty());
    }
    let (lib_search_dirs, install_lib_dir): (Vec<PathBuf>, Option<PathBuf>) =
        match super::local_sidecars::resolve_dirs_for_version(paths, home, candidate_version) {
            Ok(dirs) => {
                let mut search: Vec<PathBuf> = dirs
                    .all_lib_dirs()
                    .into_iter()
                    .map(Path::to_path_buf)
                    .collect();
                if let Ok(cur) = super::local_sidecars::resolve_dirs(paths, home) {
                    for d in cur.all_lib_dirs() {
                        let p = d.to_path_buf();
                        if !search.contains(&p) {
                            search.push(p);
                        }
                    }
                }
                // What's of the same digest in another build's folder needn't be downloaded.
                search.extend(fs::read_dir(home.kernel_sets()).into_iter().flatten().flatten().map(|entry| entry.path()));
                if let Ok(entries) = fs::read_dir(home.sidecars()) {
                    let mut version_dirs: Vec<PathBuf> = entries
                        .flatten()
                        .filter_map(|e| {
                            let is_ver = e.file_name().to_str().is_some_and(|s| s.starts_with('v'));
                            let path = e.path();
                            (is_ver && path.is_dir()).then_some(path)
                        })
                        .collect();
                    version_dirs.sort();
                    for dir in version_dirs {
                        if !search.contains(&dir) {
                            search.push(dir);
                        }
                    }
                }
                (search, Some(dirs.lib_dir))
            }
            Err(_) => {
                let fallback = paths.strassen_lib_dir();
                let search = fallback.iter().cloned().collect();
                (search, fallback)
            }
        };
    let download_url_override = ::api::env::environment()
        .get("COZY_DOWNLOAD_URL")
        .map(String::as_str);
    let transport = HttpTransport {
        runtime: runtime.clone(),
    };
    stage_candidate_pinned_kernels_with(
        candidate_exe,
        candidate_version,
        release::TARGET,
        required_sms,
        skip_local_names,
        &lib_search_dirs,
        install_lib_dir.as_deref(),
        &home.kernel_sets(),
        manual_strassen_override,
        download_url_override,
        false,
        paths,
        &transport,
        super::binary::probe_cozy_kernel_pins,
        super::binary::check_strassen_sidecar_abi_with_exe,
        super::local_sidecars::check_kernel_file_header,
    )
}

/// Checks `rc-<x.y.z>` `SHA256SUMS` (Sigstore-verified via `api::prerelease::verify_rc_sums` and
/// `api::prerelease::verify_rc_build`, xs-248) for a newer `cozy` Engine binary on boot, staging
/// and atomically co-swapping its pinned kernels (`cr-404`) under `pending.json` rollback
/// protection. Returns `Ok(Some(version))` if swapped (caller exits `EXEC_EXIT`).
fn sync_cozy_on_boot(
    rc_minor: &str,
    paths: &Paths,
    home: &platform::paths::Home,
    updates: &Updates,
    runtime: &tokio::runtime::Handle,
    allow_unpinned_kernels: bool,
    transport: &dyn Transport,
) -> Result<Option<String>, AutoUpdateError> {
    let Some(launch) = super::binary::launch() else {
        return Ok(None);
    };
    let rc_minor = normalize_rc_channel(rc_minor)?;
    let base_url = ::api::prerelease::rc("cozy-creator", &rc_minor);
    let platform = format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH);
    let manual_strassen_override =
        updates.has_manual_strassen_override() || allow_unpinned_kernels;
    let required_sms: Vec<String> = ::api::sidecars::detect_local_gpus()
        .backend
        .map(|b| ::api::sidecars::kernel_pin_targets_for_backend(release::TARGET, &b))
        .unwrap_or_default();
    sync_cozy_on_boot_with(
        &base_url,
        &rc_minor,
        &platform,
        ::api::version(),
        &launch.path,
        paths,
        updates,
        transport,
        sums_signer,
        build_signer,
        super::binary::check,
        |staged_cozy, candidate_version| {
            let _lock = super::local_sidecars::acquire_sidecars_lock(home).map_err(|e| {
                AutoUpdateError::new(
                    "sidecar_lock_failed",
                    format!("could not lock sidecars directory during boot swap: {e}"),
                )
            })?;
            stage_candidate_pinned_kernels(
                staged_cozy,
                candidate_version,
                paths,
                home,
                &required_sms,
                &[],
                manual_strassen_override,
                runtime,
            )
        },
    )
}

/// The RC's `SHA256SUMS`, signed by its workflow.
fn signed_sums(
    base_url: &str,
    rc_minor: &str,
    transport: &dyn Transport,
    verify_sums: impl Fn(&str, &str, &str, &str) -> Result<String, AutoUpdateError>,
) -> Result<::api::prerelease::ResolvedRcSums, AutoUpdateError> {
    ::api::prerelease::resolve_rc_sums_with(
        base_url,
        rc_minor,
        |url| transport.get_text(url),
        verify_sums,
        |base| {
            AutoUpdateError::new(
                "manifest_missing",
                format!(
                    "{base}/{} (and {}) returned 404",
                    ::api::prerelease::RC_SUMS,
                    ::api::prerelease::RC_SUMS_OLD
                ),
            )
        },
        |base| {
            AutoUpdateError::new(
                "unattested",
                format!(
                    "missing Sigstore bundle for RC SHA256SUMS: {base}/{} (and {}) returned 404",
                    ::api::prerelease::RC_SUMS_BUNDLES,
                    ::api::prerelease::RC_SUMS_BUNDLES_OLD
                ),
            )
        },
    )
}

/// `build` in `dir`, held to its own signature, its sha256 and the version it says it is.
fn fetch_build(
    base_url: &str,
    rc_minor: &str,
    build: &::api::prerelease::Build,
    dir: &Path,
    transport: &dyn Transport,
    verify_build: impl Fn(&str, &::api::prerelease::Build, &str, &str) -> Result<String, AutoUpdateError>,
    check_cozy: impl Fn(&Path) -> Result<String, String>,
) -> Result<PathBuf, AutoUpdateError> {
    validate_safe_filename(&build.file)?;
    let build_bundles_url = format!(
        "{base_url}/{}",
        ::api::prerelease::rc_build_bundle_asset(&build.file)
    );
    let build_bundles_text = transport.get_text(&build_bundles_url)?.ok_or_else(|| {
        AutoUpdateError::new(
            "unattested",
            format!("rolling RC build {} has no Sigstore bundle at {build_bundles_url}", build.file),
        )
    })?;
    let _build_signer = verify_build(rc_minor, build, &build_bundles_url, &build_bundles_text)?;

    let staged = dir.join(super::update::BINARY);
    let url = format!("{base_url}/{}", build.file);
    let actual_sha = transport.download_to_file(&url, &staged)?;
    if actual_sha != build.sha256 {
        return Err(AutoUpdateError::new(
            "sha256_mismatch",
            format!(
                "cozy {}: downloaded sha256 {actual_sha} does not match SHA256SUMS {}",
                build.version, build.sha256
            ),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&staged, fs::Permissions::from_mode(0o755)).map_err(|e| {
            AutoUpdateError::new("io_error", format!("chmod {}: {e}", staged.display()))
        })?;
    }
    let reported = check_cozy(&staged).map_err(|why| {
        AutoUpdateError::new("binary_incompatible", format!("cozy {}: {why}", build.version))
    })?;
    if reported != build.version {
        return Err(AutoUpdateError::new(
            "binary_mismatch",
            format!("downloaded cozy reports {reported}, expected {}", build.version),
        ));
    }
    Ok(staged)
}

/// An update's downloads: asked again by the one retry rule, ended by the update's cancel.
struct UpdateTransport<'a> {
    machine: &'a Machine,
    stop: &'a Stop,
}

impl Transport for UpdateTransport<'_> {
    fn get_text(&self, url: &str) -> Result<Option<String>, AutoUpdateError> {
        match super::fetch::text(self.machine, self.stop, url.to_owned()) {
            Ok(text) => Ok(Some(text)),
            Err(refusal) if refusal.code == Code::REF_NOT_FOUND => Ok(None),
            Err(refusal) => Err(AutoUpdateError::new("network_error", refusal.to_string())),
        }
    }

    fn download_to_file(&self, url: &str, dest: &Path) -> Result<String, AutoUpdateError> {
        // An earlier build's: this one doesn't go on from it.
        let _ = fs::remove_file(dest);
        let (url, dest) = (url.to_owned(), dest.to_owned());
        let fetched = self.machine.block(self.stop, async move {
            let failed = |detail| Refusal { code: Code::TRANSFER_FAILED, detail };
            let (file, sha256) = tensorfs::fetch::get_pinned_into(&url, &dest, &mut |_| {}).await.map_err(failed)?;
            file.sync_all().map_err(|e| failed(format!("{}: {e}", dest.display())))?;
            Ok(sha256)
        });
        fetched.map_err(|refusal| AutoUpdateError::new("network_error", refusal.to_string()))
    }
}

/// The open RC's build `version` for this machine, fetched into `dir` and checked as its own start checks one: what `cozy machine
/// update` asks for by its version.
pub(super) fn candidate(version: &str, dir: &Path, machine: &Machine, stop: &Stop) -> Result<PathBuf, AutoUpdateError> {
    let rc = rc_minor_from_version(version).ok_or_else(|| AutoUpdateError::new("rc_build_absent", format!("cozy {version} is no RC build")))?;
    let base = ::api::prerelease::rc("cozy-creator", &rc);
    let transport = UpdateTransport { machine, stop };
    let platform = format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH);
    let sums = signed_sums(&base, &rc, &transport, sums_signer)?.sums;
    let build = (::api::prerelease::rc_builds(&sums, "cozy", &platform).into_iter())
        .find(|build| build.version == version)
        .ok_or_else(|| AutoUpdateError::new("rc_build_absent", format!("rc-{rc} has no cozy {version} for {platform}")))?;
    fs::create_dir_all(dir).map_err(|e| AutoUpdateError::new("io_error", format!("cannot create {}: {e}", dir.display())))?;
    fetch_build(&base, &rc, &build, dir, &transport, build_signer, super::binary::check)
}

fn sums_signer(rc: &str, sums: &str, bundles_url: &str, bundles: &str) -> Result<String, AutoUpdateError> {
    ::api::prerelease::verify_rc_sums(rc, sums, bundles_url, bundles).map(|v| v.signer).map_err(api_verify_error)
}

fn build_signer(rc: &str, build: &::api::prerelease::Build, bundles_url: &str, bundles: &str) -> Result<String, AutoUpdateError> {
    ::api::prerelease::verify_rc_build(rc, build, bundles_url, bundles).map(|v| v.signer).map_err(api_verify_error)
}

fn api_verify_error(e: ::api::error::Error) -> AutoUpdateError {
    let code = match e.code.as_str() {
        "unattested" => "unattested",
        "rc_tag_invalid" => "rc_channel_invalid",
        _ => "rc_verify_failed",
    };
    AutoUpdateError::new(code, e.message.clone())
}

#[allow(clippy::too_many_arguments)]
fn sync_cozy_on_boot_with<F, G, C, S>(
    base_url: &str,
    rc_minor: &str,
    platform: &str,
    current_version: &str,
    launch_path: &Path,
    paths: &Paths,
    updates: &Updates,
    transport: &dyn Transport,
    verify_sums: F,
    verify_build: G,
    check_cozy: C,
    stage_kernels: S,
) -> Result<Option<String>, AutoUpdateError>
where
    F: Fn(&str, &str, &str, &str) -> Result<String, AutoUpdateError>,
    G: Fn(&str, &::api::prerelease::Build, &str, &str) -> Result<String, AutoUpdateError>,
    C: Fn(&Path) -> Result<String, String>,
    S: Fn(&Path, &str) -> Result<StagedSidecarsForEngine, AutoUpdateError>,
{
    if updates.has_pending_activation() {
        return Ok(None);
    }
    if let Err(err) = check_launch_writable(launch_path) {
        tracing::info!(
            target: crate::config::MACHINE,
            path = %launch_path.display(),
            error = %err,
            "rc-dev cozy boot auto-update skipped: executable is not writable"
        );
        return Ok(None);
    }
    let rc_minor = normalize_rc_channel(rc_minor)?;
    let resolved = signed_sums(base_url, &rc_minor, transport, verify_sums)?;
    let sums_text = resolved.sums;
    let all_builds = ::api::prerelease::rc_builds(&sums_text, "cozy", platform);
    let Some(build) = all_builds.first().cloned() else {
        return Ok(None);
    };
    let from_old_index = resolved.index == ::api::prerelease::RC_SUMS_OLD;
    if !::api::prerelease::moves_onto_rc(&all_builds, current_version, from_old_index) {
        return Ok(None);
    }
    if let Ok(Some(local_sha)) = file_sha256(launch_path) {
        if local_sha == build.sha256 {
            return Ok(None);
        }
    }
    let operation = format!("rc-boot-{}", &build.sha256[..12.min(build.sha256.len())]);
    if updates.rc_boot_attempted_failed(&operation) {
        tracing::warn!(
            target: crate::config::MACHINE,
            operation = %operation,
            version = %build.version,
            "skipping rc-dev cozy boot auto-update: candidate previously failed or rolled back"
        );
        return Ok(None);
    }

    let rand_suffix = super::identity::random::<8>()
        .map(|bytes| hex_lower(&bytes))
        .unwrap_or_else(|_| format!("{}", std::process::id()));
    let staging_dir = paths.update(&format!("cozy-rc-boot-staging-{rand_suffix}"));
    fs::create_dir_all(&staging_dir).map_err(|e| {
        AutoUpdateError::new(
            "io_error",
            format!("cannot create {}: {e}", staging_dir.display()),
        )
    })?;
    struct StagingCleanup(PathBuf);
    impl Drop for StagingCleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = StagingCleanup(staging_dir.clone());

    let staged = fetch_build(base_url, &rc_minor, &build, &staging_dir, transport, verify_build, check_cozy)?;
    stage_kernels(&staged, &build.version)?.lay()?;
    updates
        .begin_boot_cozy_swap(
            &operation,
            launch_path,
            &staged,
            &build.version,
        )
        .map_err(|e| AutoUpdateError::new("swap_failed", format!("cozy boot swap failed: {e}")))?;
    Ok(Some(build.version))
}

/// Pod-boot RC auto-update: checks `rc-<x.y.z>` `SHA256SUMS` for a newer `cozy`
/// Engine binary, co-stages its pinned kernels (`cr-404`), and immediately re-execs before GPU
/// discovery so the rest of boot runs on the newest binary + matching kernel pair. Always fails open.
pub(crate) fn sync_cozy_on_boot_entry(
    paths: &Paths,
    home: &platform::paths::Home,
    updates: &Updates,
    runtime: &tokio::runtime::Handle,
    rental: bool,
    _dev: bool,
    allow_unpinned_kernels: bool,
) {
    if !should_autoupdate_on_boot(rental, ::api::version()) {
        return;
    }

    let resolved_minor = match resolve_rc_minor(::api::version(), false, None) {
        Ok(minor) => minor,
        Err(err) => {
            tracing::warn!(
                target: crate::config::MACHINE,
                "rc-dev boot auto-update skipped, channel resolution failed: {err}"
            );
            return;
        }
    };

    if updates.has_manual_engine_override() {
        tracing::info!(
            target: crate::config::MACHINE,
            "rc-dev cozy boot auto-update skipped: manual --engine override is active"
        );
        return;
    }

    let Some(rc_minor) = resolved_minor.as_deref() else {
        return;
    };
    let transport = HttpTransport {
        runtime: runtime.clone(),
    };
    match sync_cozy_on_boot(
        rc_minor,
        paths,
        home,
        updates,
        runtime,
        allow_unpinned_kernels,
        &transport,
    ) {
        Ok(Some(version)) => {
            tracing::info!(
                target: crate::config::MACHINE,
                "rc-dev boot auto-update: swapped cozy to {version}; restarting service"
            );
            super::supervise::leave(super::binary::EXEC_EXIT);
        }
        Ok(None) => {}
        Err(err) => {
            tracing::warn!(
                target: crate::config::MACHINE,
                "rc-dev cozy boot auto-update skipped, continuing with baked-in cozy {}: {err}",
                ::api::version()
            );
        }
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
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    fn sha256_bytes(data: &[u8]) -> String {
        hex_lower(&Sha256::digest(data))
    }

    struct MockTransport {
        texts: Mutex<BTreeMap<String, Result<Option<String>, AutoUpdateError>>>,
        blobs: Mutex<BTreeMap<String, Result<Vec<u8>, AutoUpdateError>>>,
        text_urls: Arc<Mutex<Vec<String>>>,
        downloaded_urls: Arc<Mutex<Vec<String>>>,
    }

    impl MockTransport {
        fn new() -> Self {
            Self {
                texts: Mutex::new(BTreeMap::new()),
                blobs: Mutex::new(BTreeMap::new()),
                text_urls: Arc::new(Mutex::new(Vec::new())),
                downloaded_urls: Arc::new(Mutex::new(Vec::new())),
            }
        }
        fn set_text(&self, url: impl Into<String>, value: Result<Option<String>, AutoUpdateError>) {
            self.texts.lock().unwrap().insert(url.into(), value);
        }
        fn set_blob(&self, url: impl Into<String>, bytes: Vec<u8>) {
            self.blobs.lock().unwrap().insert(url.into(), Ok(bytes));
        }
        fn text_requests(&self) -> Vec<String> {
            self.text_urls.lock().unwrap().clone()
        }
        fn downloads(&self) -> Vec<String> {
            self.downloaded_urls.lock().unwrap().clone()
        }
    }

    impl Transport for MockTransport {
        fn get_text(&self, url: &str) -> Result<Option<String>, AutoUpdateError> {
            self.text_urls.lock().unwrap().push(url.to_owned());
            match self.texts.lock().unwrap().get(url) {
                Some(res) => res.clone(),
                None => Ok(None),
            }
        }
        fn download_to_file(&self, url: &str, dest: &Path) -> Result<String, AutoUpdateError> {
            self.downloaded_urls.lock().unwrap().push(url.to_owned());
            let bytes = match self.blobs.lock().unwrap().get(url) {
                Some(Ok(bytes)) => bytes.clone(),
                Some(Err(err)) => return Err(err.clone()),
                None => {
                    return Err(AutoUpdateError::new(
                        "http_error",
                        format!("unexpected download URL: {url}"),
                    ))
                }
            };
            fs::write(dest, &bytes)
                .map_err(|e| AutoUpdateError::new("io_error", e.to_string()))?;
            Ok(sha256_bytes(&bytes))
        }
    }

    #[test]
    fn rc_channel_gating_rules() {
        // Never runs on local machines, even on -dev or -rc versions.
        assert!(!should_autoupdate_on_boot(false, "0.29.0-dev+g12345678"));
        assert!(!should_autoupdate_on_boot(false, "0.29.0-rc.1"));
        assert!(!should_autoupdate_on_boot(false, "0.29.0-rc.18+g12345678"));

        // Runs on rented pods on -dev or -rc versions automatically.
        assert!(should_autoupdate_on_boot(true, "0.29.0-dev+g12345678"));
        assert!(should_autoupdate_on_boot(true, "0.29.0-rc.1"));
        assert!(should_autoupdate_on_boot(true, "0.29.0-rc.18+g12345678"));
        assert!(should_autoupdate_on_boot(true, "0.29.0+dev.g12345678"));

        // Stable production release does NOT auto-update (`cl-1380`: no dev/env opt-in).
        assert!(!should_autoupdate_on_boot(true, "0.29.0"));

        // Minor extraction for rc-<x.y.z>.
        assert_eq!(rc_minor_from_version("0.29.0-dev+g12345678").as_deref(), Some("0.29.0"));
        assert_eq!(rc_minor_from_version("0.29.0-rc.18+g12345678").as_deref(), Some("0.29.0"));
        assert_eq!(rc_minor_from_version("0.29.3-rc.1").as_deref(), Some("0.29.0"));
        assert_eq!(rc_minor_from_version("0.29.0"), None);
    }

    #[test]
    fn rc_channel_normalization_and_traversal_rejection() {
        assert_eq!(normalize_rc_channel("0.29.0").unwrap(), "0.29.0");
        assert_eq!(normalize_rc_channel("rc/0.29.0").unwrap(), "0.29.0");
        assert_eq!(normalize_rc_channel("rc-0.29.0").unwrap(), "0.29.0");
        assert_eq!(normalize_rc_channel("  rc/1.2.3  ").unwrap(), "1.2.3");

        for bad in [
            "",
            "   ",
            "../evil",
            "0.29.0/../../evil",
            "rc/0.29.0/extra",
            "0.29",
            "0.29.0.1",
            "0.29.0-dev",
            "0.29.0\\x",
            "v0.29.0",
            "foo.bar.baz",
        ] {
            let err = normalize_rc_channel(bad).unwrap_err();
            assert_eq!(err.code, "rc_channel_invalid", "expected rejection for {bad:?}");
        }

        // `build.file` filename safety validation.
        assert!(validate_safe_filename("cozy-0.29.0-dev+gdeadbeef-linux-x86_64").is_ok());
        for bad_file in ["", "../cozy", "dir/cozy", "a\\b", ".hidden", "a\0b"] {
            let err = validate_safe_filename(bad_file).unwrap_err();
            assert_eq!(
                err.code, "invalid_asset_name",
                "expected rejection for asset filename {bad_file:?}"
            );
        }
    }

    #[test]
    fn opt_in_baked_stable_version_derives_rc_minor_channel() {
        // Plain stable baked image (`0.29.0`) without opt-in resolves to None.
        assert_eq!(resolve_rc_minor("0.29.0", false, None).unwrap(), None);

        // Plain stable baked image (`0.29.0`) WITH opt-in (`COZY_RC_AUTOUPDATE=1` or `dev=true`)
        // derives `0.29.0` instead of silently skipping `sync_cozy_on_boot`.
        assert_eq!(
            resolve_rc_minor("0.29.0", true, None).unwrap().as_deref(),
            Some("0.29.0")
        );
        assert_eq!(
            resolve_rc_minor("0.29.4", true, None).unwrap().as_deref(),
            Some("0.29.0")
        );

        // Unparseable version under opt-in fails loudly with `rc_channel_unparseable`.
        let err = resolve_rc_minor("dev-custom", true, None).unwrap_err();
        assert_eq!(err.code, "rc_channel_unparseable");

        // Explicit `COZY_RC_CHANNEL` takes precedence and is normalized/validated.
        assert_eq!(
            resolve_rc_minor("0.28.0", true, Some("rc/0.29.0"))
                .unwrap()
                .as_deref(),
            Some("0.29.0")
        );
        let err = resolve_rc_minor("0.29.0", true, Some("../evil")).unwrap_err();
        assert_eq!(err.code, "rc_channel_invalid");
    }

    #[test]
    fn manual_engine_override_marker_protects_custom_hotswap() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        fs::create_dir_all(&engine_dir).unwrap();
        let paths = Paths::new(&engine_dir, dir.path());
        let store = crate::storage::open(&dir.path().join("store")).expect("open store");
        let exec = crate::execution::Engine::open(&engine_dir, store)
            .expect("open execution engine");
        let updates = Updates::open(paths.clone(), exec, None, None).unwrap();

        assert!(!updates.has_manual_engine_override());

        let fake_launch = dir.path().join("usr/local/bin/cozy");
        fs::create_dir_all(fake_launch.parent().unwrap()).unwrap();
        fs::write(&fake_launch, b"fake-cozy").unwrap();

        // Committing a staged manual `--engine <local-path>` activation (`manual_engine: true`)
        // writes the `manual-engine-override` marker via `Updates::commit()`.
        let pending_manual = serde_json::json!({
            "status": {
                "operation": "op-manual-engine",
                "state": "starting",
                "from": { "runtime": "", "tensorfs": "" },
                "to": { "runtime": "", "tensorfs": "" }
            },
            "binary": fake_launch,
            "dev": true,
            "manual_engine": true
        });
        fs::write(
            paths.update("pending.json"),
            serde_json::to_vec(&pending_manual).unwrap(),
        )
        .unwrap();
        updates.commit().expect("commit manual engine activation");
        assert!(
            updates.has_manual_engine_override(),
            "commit_pending must persist manual-engine-override when manual_engine=true"
        );

        // Committing a non-manual release/RC activation (`manual_engine: false`) clears the override.
        let pending_release = serde_json::json!({
            "status": {
                "operation": "op-release-engine",
                "state": "starting",
                "from": { "runtime": "", "tensorfs": "" },
                "to": { "runtime": "", "tensorfs": "" }
            },
            "binary": fake_launch,
            "dev": false,
            "manual_engine": false
        });
        fs::write(
            paths.update("pending.json"),
            serde_json::to_vec(&pending_release).unwrap(),
        )
        .unwrap();
        updates.commit().expect("commit release engine activation");
        assert!(
            !updates.has_manual_engine_override(),
            "commit_pending must clear manual-engine-override when manual_engine=false"
        );
    }

    #[test]
    fn sync_cozy_on_boot_refuses_unsigned_and_tampered_rc_builds() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        fs::create_dir_all(&engine_dir).unwrap();
        let paths = Paths::new(&engine_dir, dir.path());
        let store = crate::storage::open(&dir.path().join("store")).expect("open store");
        let exec = crate::execution::Engine::open(&engine_dir, store)
            .expect("open execution engine");
        let updates = Updates::open(paths.clone(), exec, None, None).unwrap();
        let launch_path = dir.path().join("cozy");
        fs::write(&launch_path, b"baked-cozy").unwrap();

        let new_cozy = b"#!/bin/sh\necho cozy 0.29.0-dev+gdeadbeef\n";
        let new_sha = sha256_bytes(new_cozy);
        let asset = "cozy-0.29.0-dev+gdeadbeef-linux-x86_64";
        let sums = format!("{new_sha}  {asset}\n");
        let base = "https://example.invalid/rc-0.29.0";

        let real_verify_sums = |rc: &str, sums: &str, url: &str, lines: &str| {
            ::api::prerelease::verify_rc_sums(rc, sums, url, lines)
                .map(|v| v.signer)
                .map_err(api_verify_error)
        };
        let real_verify_build = |rc: &str, build: &::api::prerelease::Build, url: &str, lines: &str| {
            ::api::prerelease::verify_rc_build(rc, build, url, lines)
                .map(|v| v.signer)
                .map_err(api_verify_error)
        };

        // 1. Missing SHA256SUMS.sigstore.jsonl -> refused with `unattested`, zero binary download.
        let transport = MockTransport::new();
        transport.set_text(format!("{base}/SHA256SUMS"), Ok(Some(sums.clone())));
        transport.set_blob(format!("{base}/{asset}"), new_cozy.to_vec());
        let err = sync_cozy_on_boot_with(
            base,
            "0.29.0",
            "linux/x86_64",
            "0.29.0-dev+g00000000",
            &launch_path,
            &paths,
            &updates,
            &transport,
            real_verify_sums,
            real_verify_build,
            super::super::binary::check,
            |_, _| Ok(StagedSidecarsForEngine::empty()),
        )
        .unwrap_err();
        assert_eq!(err.code, "unattested");
        assert!(transport.downloads().is_empty(), "must never download unsigned RC binary");
        assert_eq!(fs::read(&launch_path).unwrap(), b"baked-cozy");

        // 2. Tampered / forged SHA256SUMS.sigstore.jsonl -> refused with `unattested`.
        transport.set_text(
            format!("{base}/SHA256SUMS.sigstore.jsonl"),
            Ok(Some("{\"mediaType\":\"forged\"}\n".into())),
        );
        let err = sync_cozy_on_boot_with(
            base,
            "0.29.0",
            "linux/x86_64",
            "0.29.0-dev+g00000000",
            &launch_path,
            &paths,
            &updates,
            &transport,
            real_verify_sums,
            real_verify_build,
            super::super::binary::check,
            |_, _| Ok(StagedSidecarsForEngine::empty()),
        )
        .unwrap_err();
        assert_eq!(err.code, "unattested");
        assert!(transport.downloads().is_empty());

        // 3. Even if SHA256SUMS verified, missing per-file `<asset>.sigstore.jsonl` -> refused with `unattested`.
        let err = sync_cozy_on_boot_with(
            base,
            "0.29.0",
            "linux/x86_64",
            "0.29.0-dev+g00000000",
            &launch_path,
            &paths,
            &updates,
            &transport,
            |_rc, _s, _u, _l| Ok("mock-sums".into()),
            real_verify_build,
            super::super::binary::check,
            |_, _| Ok(StagedSidecarsForEngine::empty()),
        )
        .unwrap_err();
        assert_eq!(err.code, "unattested");
        assert!(transport.downloads().is_empty());

        // 4. Forged per-file `<asset>.sigstore.jsonl` -> refused with `unattested`.
        transport.set_text(
            format!("{base}/{asset}.sigstore.jsonl"),
            Ok(Some("{\"mediaType\":\"forged\"}\n".into())),
        );
        let err = sync_cozy_on_boot_with(
            base,
            "0.29.0",
            "linux/x86_64",
            "0.29.0-dev+g00000000",
            &launch_path,
            &paths,
            &updates,
            &transport,
            |_rc, _s, _u, _l| Ok("mock-sums".into()),
            real_verify_build,
            super::super::binary::check,
            |_, _| Ok(StagedSidecarsForEngine::empty()),
        )
        .unwrap_err();
        assert_eq!(err.code, "unattested");
        assert!(transport.downloads().is_empty());
        assert_eq!(fs::read(&launch_path).unwrap(), b"baked-cozy");
    }

    #[test]
    fn a_boot_update_lays_its_kernels_beside_those_in_use_and_respects_manual_override() {
        let dir = tempfile::tempdir().unwrap();
        let sets = dir.path().join("kernels");
        let engine_dir = dir.path().join("engine");
        let bin_dir = dir.path().join("usr/local/bin");
        let lib_dir = dir.path().join("usr/local/lib/cozy/strassen");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let paths = Paths::new(&engine_dir, dir.path())
            .with_strassen_dirs(bin_dir.clone(), lib_dir.clone());
        let store = crate::storage::open(&dir.path().join("store")).expect("open store");
        let exec = crate::execution::Engine::open(&engine_dir, store)
            .expect("open execution engine");
        let updates = Updates::open(paths.clone(), exec, None, None).unwrap();

        let launch_path = bin_dir.join("cozy");
        let baked_cozy = b"baked-v2-cozy";
        let candidate_cozy = b"candidate-v3-cozy";
        let old_sm90 = b"sidecar-schema-old";
        let new_sm90 = b"sidecar-schema-new";
        fs::write(&launch_path, baked_cozy).unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm90.so"), old_sm90).unwrap();

        let rc_base = "https://example.invalid/rc-0.29.0";
        let candidate_version = "0.29.0-rc.18+gdeadbeef";
        let asset = format!("cozy-{candidate_version}-linux-x86_64");
        let sums = format!("{}  {asset}\n", sha256_bytes(candidate_cozy));
        let schema_hash: u64 = 0xabcd_ef01_2345_6789;
        let pin_url = "https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-cafebabe1234/libstrassen_kernels_sm90-cafebabe1234.so";
        let pins_report = strassen_kernels::pins::KernelPinsReport {
            abi_version: 3,
            schema_hash: format!("0x{schema_hash:016x}"),
            kernel_input_hash: "cafebabe1234".into(),
            strict: true,
            pins: vec![strassen_kernels::pins::OwnedKernelPin {
                target: "x86_64-unknown-linux-gnu".into(),
                os: "linux".into(),
                arch: "x86_64".into(),
                sm: "sm90".into(),
                local_name: "libstrassen_kernels_sm90.so".into(),
                asset_name: "libstrassen_kernels_sm90-cafebabe1234.so".into(),
                sha256: sha256_bytes(new_sm90),
                schema_hash,
                kernel_input_hash: "cafebabe1234".into(),
                url: pin_url.into(),
            }],
        };

        let setup_transport = |kernel_blob: Option<&[u8]>| {
            let t = MockTransport::new();
            t.set_text(format!("{rc_base}/SHA256SUMS"), Ok(Some(sums.clone())));
            t.set_text(
                format!("{rc_base}/SHA256SUMS.sigstore.jsonl"),
                Ok(Some("{\"mock\":\"sums\"}\n".into())),
            );
            t.set_text(
                format!("{rc_base}/{asset}.sigstore.jsonl"),
                Ok(Some("{\"mock\":\"build\"}\n".into())),
            );
            t.set_blob(format!("{rc_base}/{asset}"), candidate_cozy.to_vec());
            if let Some(bytes) = kernel_blob {
                t.set_blob(pin_url, bytes.to_vec());
            }
            t
        };

        let probe_new = |_exe: &Path, sidecar: &Path, _libs: &[&Path]| {
            if fs::read(sidecar).unwrap_or_default() == new_sm90 {
                Ok(())
            } else {
                Err("sidecar ABI schema_hash mismatch".into())
            }
        };

        // 1. Manual `--strassen` override with incompatible installed sidecar -> refuses swap cleanly.
        let t_manual = setup_transport(None);
        let err = sync_cozy_on_boot_with(
            rc_base,
            "0.29.0",
            "linux/x86_64",
            "0.29.0-dev+g00000000",
            &launch_path,
            &paths,
            &updates,
            &t_manual,
            |_, _, _, _| Ok("mock".into()),
            |_, _, _, _| Ok("mock".into()),
            |_| Ok(candidate_version.to_owned()),
            |staged, ver| {
                stage_candidate_pinned_kernels_with(
                    staged,
                    ver,
                    "x86_64-unknown-linux-gnu",
                    &["sm90".into()],
                    &[],
                    std::slice::from_ref(&lib_dir),
                    Some(&lib_dir),
                    &sets,
                    true,
                    None,
                    false,
                    &paths,
                    &t_manual,
                    |_| Ok(pins_report.clone()),
                    probe_new,
                    |_, _| Ok(()),
                )
            },
        )
        .unwrap_err();
        assert_eq!(err.code, "sidecar_abi_mismatch");
        assert!(err.message.contains("manual --strassen override"));
        assert_eq!(fs::read(&launch_path).unwrap(), baked_cozy);
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap(),
            old_sm90
        );

        // 2. Older RC candidate never downgrades a newer pod (`rc.19` skips `rc.18`).
        let t_downgrade = setup_transport(Some(new_sm90));
        let skipped = sync_cozy_on_boot_with(
            rc_base,
            "0.29.0",
            "linux/x86_64",
            "0.29.0-rc.19+g99999999",
            &launch_path,
            &paths,
            &updates,
            &t_downgrade,
            |_, _, _, _| Ok("mock".into()),
            |_, _, _, _| Ok("mock".into()),
            |_| Ok(candidate_version.to_owned()),
            |_, _| panic!("downgrade must never stage kernels"),
        )
        .expect("downgrade guard returns Ok(None)");
        assert!(skipped.is_none());
        assert!(t_downgrade.downloads().is_empty());

        // 3. The new `cozy` is in place, and its kernels in their own folder: what lay there before is as it was.
        let t_ok = setup_transport(Some(new_sm90));
        let swapped = sync_cozy_on_boot_with(
            rc_base,
            "0.29.0",
            "linux/x86_64",
            "0.29.0-rc.17+g11111111",
            &launch_path,
            &paths,
            &updates,
            &t_ok,
            |_, _, _, _| Ok("mock".into()),
            |_, _, _, _| Ok("mock".into()),
            |_| Ok(candidate_version.to_owned()),
            |staged, ver| {
                stage_candidate_pinned_kernels_with(
                    staged,
                    ver,
                    "x86_64-unknown-linux-gnu",
                    &["sm90".into()],
                    &[],
                    std::slice::from_ref(&lib_dir),
                    Some(&lib_dir),
                    &sets,
                    false,
                    None,
                    false,
                    &paths,
                    &t_ok,
                    |_| Ok(pins_report.clone()),
                    probe_new,
                    |_, _| Ok(()),
                )
            },
        )
        .expect("pinned kernel co-swap must succeed");
        assert_eq!(swapped.as_deref(), Some(candidate_version));
        assert_eq!(fs::read(&launch_path).unwrap(), candidate_cozy);
        let own = sets.join(::api::sidecars::kernel_set(&pins_report, "x86_64-unknown-linux-gnu").unwrap());
        let [new, old] = [&own, &lib_dir].map(|folder| fs::read(folder.join("libstrassen_kernels_sm90.so")).unwrap());
        assert_eq!((new.as_slice(), old.as_slice()), (&new_sm90[..], &old_sm90[..]));
    }

    #[test]
    fn stage_candidate_pinned_kernels_works_across_stable_rc_windows_macos_and_dev_skip() {
        let dir = tempfile::tempdir().unwrap();
        let sets = dir.path().join("kernels");
        let engine_dir = dir.path().join("engine");
        let lib_dir = dir.path().join("lib");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();
        let paths = Paths::new(&engine_dir, dir.path())
            .with_strassen_dirs(lib_dir.clone(), lib_dir.clone());
        let candidate_cozy = dir.path().join("cozy-candidate");
        fs::write(&candidate_cozy, b"candidate").unwrap();

        let schema_hash: u64 = 0x55aa_1234_5678_9abc;
        let win_dll = b"MZ-pinned-sm120-dll";
        let mac_metallib = b"MTLB-pinned-apple-metallib";
        let win_url = "https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-111111111111/strassen_kernels_sm120-111111111111.dll";
        let mac_url = "https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-111111111111/strassen_kernels_apple-111111111111.metallib";

        let report = strassen_kernels::pins::KernelPinsReport {
            abi_version: 3,
            schema_hash: format!("0x{schema_hash:016x}"),
            kernel_input_hash: "111111111111".into(),
            strict: true,
            pins: vec![
                strassen_kernels::pins::OwnedKernelPin {
                    target: "x86_64-pc-windows-msvc".into(),
                    os: "windows".into(),
                    arch: "x86_64".into(),
                    sm: "sm120".into(),
                    local_name: "strassen_kernels_sm120.dll".into(),
                    asset_name: "strassen_kernels_sm120-111111111111.dll".into(),
                    sha256: sha256_bytes(win_dll),
                    schema_hash,
                    kernel_input_hash: "111111111111".into(),
                    url: win_url.into(),
                },
                strassen_kernels::pins::OwnedKernelPin {
                    target: "aarch64-apple-darwin".into(),
                    os: "macos".into(),
                    arch: "aarch64".into(),
                    sm: "apple".into(),
                    local_name: release::STRASSEN_APPLE_METALLIB.into(),
                    asset_name: "strassen_kernels_apple-111111111111.metallib".into(),
                    sha256: sha256_bytes(mac_metallib),
                    schema_hash,
                    kernel_input_hash: "111111111111".into(),
                    url: mac_url.into(),
                },
            ],
        };

        // 1. Stable release `0.30.0` on Windows stages pinned `.dll` cleanly!
        let t_win = MockTransport::new();
        t_win.set_blob(win_url, win_dll.to_vec());
        let staged_win = stage_candidate_pinned_kernels_with(
            &candidate_cozy,
            "0.30.0",
            "x86_64-pc-windows-msvc",
            &["sm120".into()],
            &[],
            std::slice::from_ref(&lib_dir),
            Some(&lib_dir),
            &sets,
            false,
            None,
            false,
            &paths,
            &t_win,
            |_| Ok(report.clone()),
            |_, _, _| Ok(()),
            |_, _| Ok(()),
        )
        .unwrap();
        assert_eq!(staged_win.lay().unwrap(), ["strassen_kernels_sm120.dll"]);

        // 2. Warm match on Windows performs ZERO network calls!
        let t_warm = MockTransport::new();
        let warm = stage_candidate_pinned_kernels_with(
            &candidate_cozy,
            "0.30.0",
            "x86_64-pc-windows-msvc",
            &["sm120".into()],
            &[],
            std::slice::from_ref(&lib_dir),
            Some(&lib_dir),
            &sets,
            false,
            None,
            false,
            &paths,
            &t_warm,
            |_| Ok(report.clone()),
            |_, _, _| Ok(()),
            |_, _| Ok(()),
        )
        .unwrap();
        assert!(warm.items.is_empty());
        assert!(t_warm.downloads().is_empty());

        // 3. Combined `--engine` + `--strassen strassen_kernels_sm120.dll` skips auto-fetching that SM!
        fs::remove_dir_all(&sets).unwrap();
        let skipped = stage_candidate_pinned_kernels_with(
            &candidate_cozy,
            "0.30.0",
            "x86_64-pc-windows-msvc",
            &["sm120".into()],
            &["strassen_kernels_sm120.dll".into()],
            std::slice::from_ref(&lib_dir),
            Some(&lib_dir),
            &sets,
            false,
            None,
            false,
            &paths,
            &t_warm,
            |_| Ok(report.clone()),
            |_, _, _| Ok(()),
            |_, _| Ok(()),
        )
        .unwrap();
        assert!(skipped.items.is_empty());
        assert!(t_warm.downloads().is_empty());

        // 4. macOS Apple Silicon stages pinned `strassen_kernels_apple.metallib` with MTLB check!
        let t_mac = MockTransport::new();
        t_mac.set_blob(mac_url, mac_metallib.to_vec());
        let staged_mac = stage_candidate_pinned_kernels_with(
            &candidate_cozy,
            "0.30.0",
            "aarch64-apple-darwin",
            &["apple".into()],
            &[],
            std::slice::from_ref(&lib_dir),
            Some(&lib_dir),
            &sets,
            false,
            None,
            false,
            &paths,
            &t_mac,
            |_| Ok(report.clone()),
            |_, _, _| panic!("CUDA ABI probe must not run for macOS .metallib"),
            super::super::local_sidecars::check_kernel_file_header,
        )
        .unwrap();
        assert_eq!(staged_mac.items.len(), 1);
        assert_eq!(staged_mac.items[0].name, release::STRASSEN_APPLE_METALLIB);
    }

    #[test]
    fn an_upgrade_copies_a_kernel_that_is_here_and_never_changes_where_it_lay() {
        let dir = tempfile::tempdir().unwrap();
        let sets = dir.path().join("kernels");
        let engine_dir = dir.path().join("engine");
        let old_ver_dir = dir.path().join("sidecars").join("v0.29.0");
        let new_ver_dir = dir.path().join("sidecars").join("v0.30.0");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&old_ver_dir).unwrap();
        fs::create_dir_all(&new_ver_dir).unwrap();
        let paths = Paths::new(&engine_dir, dir.path());
        let candidate_cozy = dir.path().join("cozy-0.30.0");
        fs::write(&candidate_cozy, b"candidate-0.30.0").unwrap();

        let schema_hash: u64 = 0x9988_7766_5544_3322;
        let sm89_blob = b"verified-sm89-shared-across-versions".to_vec();
        let sm89_url = "https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-beef/libstrassen_kernels_sm89-beef.so";

        // Matching blob exists ONLY in previous versioned sidecar dir (`v0.29.0`).
        fs::write(old_ver_dir.join("libstrassen_kernels_sm89.so"), &sm89_blob).unwrap();

        let report = strassen_kernels::pins::KernelPinsReport {
            abi_version: 3,
            schema_hash: format!("0x{schema_hash:016x}"),
            kernel_input_hash: "beef".into(),
            strict: true,
            pins: vec![strassen_kernels::pins::OwnedKernelPin {
                target: "x86_64-unknown-linux-gnu".into(),
                os: "linux".into(),
                arch: "x86_64".into(),
                sm: "sm89".into(),
                local_name: "libstrassen_kernels_sm89.so".into(),
                asset_name: "libstrassen_kernels_sm89-beef.so".into(),
                sha256: sha256_bytes(&sm89_blob),
                schema_hash,
                kernel_input_hash: "beef".into(),
                url: sm89_url.into(),
            }],
        };

        // 1. Offline upgrade (empty transport -> any network call fails!):
        //    it's copied with no network call.
        let offline_transport = MockTransport::new();
        let search_dirs = vec![new_ver_dir.clone(), old_ver_dir.clone()];
        let staged = stage_candidate_pinned_kernels_with(
            &candidate_cozy,
            "0.30.0",
            "x86_64-unknown-linux-gnu",
            &["sm89".into()],
            &[],
            &search_dirs,
            Some(&new_ver_dir),
            &sets,
            false,
            None,
            false,
            &paths,
            &offline_transport,
            |_| Ok(report.clone()),
            |_, _, _| Ok(()),
            |_, _| Ok(()),
        )
        .expect("offline upgrade must reuse valid matching blob from previous version dir");
        assert!(offline_transport.downloads().is_empty());
        assert_eq!(staged.lay().unwrap(), ["libstrassen_kernels_sm89.so"]);
        let own = sets.join(::api::sidecars::kernel_set(&report, "x86_64-unknown-linux-gnu").unwrap()).join("libstrassen_kernels_sm89.so");
        let lie = || [&own, &old_ver_dir.join("libstrassen_kernels_sm89.so")].map(|file| fs::read(file).unwrap()) == [sm89_blob.clone(), sm89_blob.clone()];
        assert!(lie());

        // 2. A damaged file there is put right from the one that isn't.
        fs::write(&own, b"stale-corrupted").unwrap();
        let staged_repair = stage_candidate_pinned_kernels_with(
            &candidate_cozy,
            "0.30.0",
            "x86_64-unknown-linux-gnu",
            &["sm89".into()],
            &[],
            &search_dirs,
            Some(&new_ver_dir),
            &sets,
            false,
            None,
            false,
            &paths,
            &offline_transport,
            |_| Ok(report.clone()),
            |_, _, _| Ok(()),
            |_, _| Ok(()),
        )
        .expect("offline upgrade must repair stale target dir from valid previous dir");
        assert!(offline_transport.downloads().is_empty());
        staged_repair.lay().unwrap();
        assert!(lie());

        // 3. Candidate lacking `--print-kernel-pins` fails closed instead of silently skipping!
        let err = stage_candidate_pinned_kernels_with(
            &candidate_cozy,
            "0.30.0",
            "x86_64-unknown-linux-gnu",
            &["sm89".into()],
            &[],
            &search_dirs,
            Some(&new_ver_dir),
            &sets,
            false,
            None,
            false,
            &paths,
            &offline_transport,
            |_| Err("error: unexpected argument '--print-kernel-pins' found".into()),
            |_, _, _| Ok(()),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, "kernel_pins_probe_failed");
    }

    #[test]
    fn sync_cozy_on_boot_skips_unwritable_executable_with_zero_network_calls() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let bin_dir = dir.path().join("usr/local/bin");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();

        let paths = Paths::new(&engine_dir, dir.path());
        let store = crate::storage::open(&dir.path().join("store")).expect("open store");
        let exec = crate::execution::Engine::open(&engine_dir, store)
            .expect("open execution engine");
        let updates = Updates::open(paths.clone(), exec, None, None).unwrap();

        let launch_path = bin_dir.join("cozy");
        fs::write(&launch_path, b"baked-cozy").unwrap();

        let base = "https://example.invalid/rc-0.30.0";

        // On Unix, when non-root: `chmod 0555` parent dir causes
        //    `check_launch_writable` + `sync_cozy_on_boot_with` to skip with zero network traffic.
        #[cfg(unix)]
        if rustix::process::geteuid().as_raw() != 0 {
            use std::os::unix::fs::{PermissionsExt as _, symlink};

            assert!(check_launch_writable(&launch_path).is_ok());
            // A symlink inside a writable parent directory remains swappable (rename replaces the
            // link entry in the writable dir, even if its target is elsewhere).
            let link_path = bin_dir.join("cozy-link");
            symlink(&launch_path, &link_path).unwrap();
            assert!(check_launch_writable(&link_path).is_ok());
            fs::set_permissions(&bin_dir, fs::Permissions::from_mode(0o555)).unwrap();
            let err = check_launch_writable(&launch_path).unwrap_err();
            let transport_real = MockTransport::new();
            let skipped = sync_cozy_on_boot_with(
                base,
                "0.30.0",
                "linux/x86_64",
                "0.30.0-dev+g00000000",
                &launch_path,
                &paths,
                &updates,
                &transport_real,
                |_, _, _, _| panic!("must not verify sums when parent dir is 0555"),
                |_, _, _, _| panic!("must not verify build when parent dir is 0555"),
                |_| panic!("must not check binary when parent dir is 0555"),
                |_, _| panic!("must not stage kernels when parent dir is 0555"),
            );
            fs::set_permissions(&bin_dir, fs::Permissions::from_mode(0o755)).unwrap();

            assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
            assert_eq!(skipped.expect("real unwritable dir skips cleanly"), None);
            assert!(transport_real.text_requests().is_empty());
            assert!(transport_real.downloads().is_empty());
        }
    }
}
