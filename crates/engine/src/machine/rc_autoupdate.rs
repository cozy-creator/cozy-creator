//! Pod-startup RC auto-updater for both the `cozy` Engine binary (`rc-<x.y.z>` `SHA256SUMS`) and
//! native Strassen runtime binaries (`strassen-rc-dev` `strassen-rc-dev-manifest.json`:
//! `cozy-runtime`, `libvarena.so`, and `cozy-llama`).
//!
//! Runs on rented pods (`Lifetime::Rental`) booting on an RC channel before marking ready:
//! - Checks the rolling release index with short bounded timeouts.
//! - Verifies Sigstore build provenance on `strassen-rc-dev-manifest.json` (pinned to
//!   `strassen-rc-dev.yaml` in `cozy-creator/cozy-creator` on `refs/heads/rc/*`).
//! - Diffs per-binary SHA-256 digests against local `/usr/local/bin/{cozy-runtime,cozy-llama}`
//!   and `/usr/local/lib[/cozy/strassen]/libvarena.so`, downloading **only** changed binaries.
//! - Verifies every downloaded binary's SHA-256 and native header/`--version` before atomically
//!   swapping in place with rollback on error.
//! - Always fails open on offline / GitHub rate-limit / missing manifest / verification errors:
//!   logs a clear warning and continues running the baked-in Docker image binaries.

use std::{
    collections::BTreeMap,
    fmt,
    fs::{self, File},
    io::{self, Read as _, Write as _},
    path::{Path, PathBuf},
    time::Duration,
};

use futures_util::StreamExt as _;
use platform::release::{self, StrassenFileKind};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use super::update::{
    backup_strassen_targets, swap_strassen_items, Paths, StrassenSwapItem, Updates,
};

/// Manifest asset name on the `strassen-rc-dev` GitHub prerelease.
pub(crate) const MANIFEST_ASSET: &str = "strassen-rc-dev-manifest.json";
/// Fallback manifest asset name during atomic rename swap in `strassen-rc-dev.yaml`.
pub(crate) const MANIFEST_ASSET_OLD: &str = "strassen-rc-dev-manifest.json.old";
/// Sigstore attestation bundle asset name for `strassen-rc-dev-manifest.json`.
pub(crate) const MANIFEST_BUNDLES_ASSET: &str = "strassen-rc-dev-manifest.json.sigstore.jsonl";
/// Fallback attestation bundle asset name during atomic rename swap.
pub(crate) const MANIFEST_BUNDLES_ASSET_OLD: &str =
    "strassen-rc-dev-manifest.json.sigstore.jsonl.old";

/// Per-read silence bound for manifest lookups and binary downloads (category a, design/liveness.md §4 a):
/// resets on every received byte so slow links never fail whole binary transfers.
const READ_SILENCE: Duration = tensorfs::fetch::STALL;
/// Maximum size of a single Strassen binary download (2 GiB safety cap).
const MAX_BINARY_BYTES: u64 = 2 << 30;
/// Maximum size of a manifest or checksum index text file (4 MiB).
const MAX_TEXT_BYTES: usize = 4 << 20;

/// Strict allowlist of Strassen binaries managed by `strassen-rc-dev`.
const ALLOWED_BINARIES: &[(&str, StrassenFileKind)] = &[
    ("cozy-runtime", StrassenFileKind::Executable),
    ("cozy-llama", StrassenFileKind::Executable),
    ("libvarena.so", StrassenFileKind::Library),
];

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

/// Moving `strassen-rc-dev-manifest.json` published by `.github/workflows/strassen-rc-dev.yaml`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct StrassenRcManifest {
    pub(crate) schema_version: u32,
    pub(crate) channel: String,
    #[serde(default)]
    pub(crate) rc_branch: String,
    #[serde(default)]
    pub(crate) commit: String,
    pub(crate) target: String,
    #[serde(default)]
    pub(crate) published_at: String,
    #[serde(default)]
    pub(crate) sidecar_abi_version: Option<u32>,
    pub(crate) binaries: BTreeMap<String, StrassenRcBinary>,
}

/// One binary entry inside [`StrassenRcManifest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct StrassenRcBinary {
    pub(crate) sha256: String,
    pub(crate) url: String,
    #[serde(default)]
    pub(crate) size: Option<u64>,
    #[serde(default)]
    pub(crate) commit: Option<String>,
    #[serde(default)]
    pub(crate) kind: String,
}

/// One binary determined to differ from what is currently installed on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PlannedBinary {
    pub(crate) name: String,
    pub(crate) kind: StrassenFileKind,
    pub(crate) target: PathBuf,
    pub(crate) url: String,
    pub(crate) expected_sha256: String,
    pub(crate) local_sha256: Option<String>,
}

/// Result of diffing a [`StrassenRcManifest`] against local installed binaries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DiffPlan {
    pub(crate) changed: Vec<PlannedBinary>,
    pub(crate) up_to_date: Vec<String>,
}

/// Summary returned by a successful Strassen RC-dev sync.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StrassenSyncReport {
    pub(crate) commit: String,
    pub(crate) updated: Vec<String>,
    pub(crate) skipped: Vec<String>,
}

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

/// Whether `name` is an exact, safe single-segment Linux per-SM CUDA kernel sidecar filename
/// (`libstrassen_kernels_sm{arch}.so` with 2–4 ASCII digit arch) eligible for attested
/// `strassen-rc-dev` sync.
pub(super) fn is_allowed_linux_cuda_sidecar(name: &str) -> bool {
    if validate_safe_filename(name).is_err() || !release::is_strassen_sidecar_name(name) {
        return false;
    }
    let Some(arch) = name
        .strip_prefix("libstrassen_kernels_sm")
        .and_then(|rest| rest.strip_suffix(".so"))
    else {
        return false;
    };
    (2..=4).contains(&arch.len()) && arch.bytes().all(|b| b.is_ascii_digit())
}

/// Returns the sorted, deduplicated per-SM CUDA sidecar filenames (e.g.
/// `["libstrassen_kernels_sm90.so"]`) matching `gpus` on `target`.
pub(super) fn detected_sidecar_names_for_gpus(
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
    let Some(super::local_sidecars::GpuBackend::Cuda(sms)) =
        super::local_sidecars::detect_gpu_backend(gpus, target_os)
    else {
        return Vec::new();
    };
    sms.iter()
        .filter_map(|sm| {
            ::api::sidecars::sidecar_asset_and_local_name(target, sm).map(|(_, local)| local)
        })
        .collect()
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

/// Parses and strictly validates `strassen-rc-dev-manifest.json`.
///
/// - `expected_target`: must match `manifest.target` (e.g. `x86_64-unknown-linux-gnu`).
/// - `expected_rc_minor`: when `Some(minor)` and `manifest.rc_branch` is non-empty, requires
///   `manifest.rc_branch == format!("rc/{minor}")` so cross-minor pods never pull mismatched ABI.
/// - `expected_url_prefix`: when `Some(prefix)` (production default:
///   `https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev/`), every
///   binary URL must start with that prefix.
pub(crate) fn parse_manifest(
    raw: &str,
    expected_target: &str,
    expected_rc_minor: Option<&str>,
    expected_url_prefix: Option<&str>,
    allow_http_loopback: bool,
) -> Result<StrassenRcManifest, AutoUpdateError> {
    let mut manifest: StrassenRcManifest = serde_json::from_str(raw).map_err(|e| {
        AutoUpdateError::new("manifest_invalid", format!("invalid manifest JSON: {e}"))
    })?;
    if manifest.schema_version != 1 {
        return Err(AutoUpdateError::new(
            "manifest_unsupported_schema",
            format!(
                "unsupported strassen-rc-dev manifest schema_version {} (expected 1)",
                manifest.schema_version
            ),
        ));
    }
    if manifest.target != expected_target {
        return Err(AutoUpdateError::new(
            "manifest_target_mismatch",
            format!(
                "manifest target {:?} does not match host target {expected_target:?}",
                manifest.target
            ),
        ));
    }
    if let Some(minor) = expected_rc_minor {
        let expected_branch = format!("rc/{minor}");
        if !manifest.rc_branch.is_empty() && manifest.rc_branch != expected_branch {
            return Err(AutoUpdateError::new(
                "manifest_branch_mismatch",
                format!(
                    "manifest rc_branch {:?} does not match pod RC channel {expected_branch:?}",
                    manifest.rc_branch
                ),
            ));
        }
    }
    if manifest.binaries.is_empty() {
        return Err(AutoUpdateError::new(
            "manifest_empty",
            "strassen-rc-dev manifest lists no binaries",
        ));
    }
    let normalized_prefix = expected_url_prefix
        .map(|p| format!("{}/", p.trim_end_matches('/')));
    let mut kept_binaries = BTreeMap::new();
    for (name, mut entry) in manifest.binaries {
        if name.contains(['/', '\\', '\0']) || name.contains("..") || name.starts_with('.') {
            return Err(AutoUpdateError::new(
                "strassen_sidecar_protected",
                format!("manifest attempts to target protected or unsafe path `{name}`"),
            ));
        }
        let expected_kind = if let Some(&(_, kind)) =
            ALLOWED_BINARIES.iter().find(|(n, _)| *n == name.as_str())
        {
            kind
        } else if expected_target == "x86_64-unknown-linux-gnu"
            && is_allowed_linux_cuda_sidecar(&name)
        {
            StrassenFileKind::Library
        } else {
            tracing::warn!(
                target: crate::config::MACHINE,
                binary = %name,
                target_triple = %expected_target,
                "ignoring unrecognized or non-matching binary in strassen-rc-dev manifest"
            );
            continue;
        };
        if !entry.kind.is_empty() {
            let kind_matches = match expected_kind {
                StrassenFileKind::Executable => entry.kind == "executable",
                StrassenFileKind::Library => entry.kind == "library",
            };
            if !kind_matches {
                return Err(AutoUpdateError::new(
                    "manifest_invalid",
                    format!("manifest binary `{name}` has unexpected kind {:?}", entry.kind),
                ));
            }
        }
        let sha = entry.sha256.trim().to_ascii_lowercase();
        if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(AutoUpdateError::new(
                "manifest_invalid_sha256",
                format!("manifest binary `{name}` has invalid sha256 {:?}", entry.sha256),
            ));
        }
        entry.sha256 = sha;

        let url = entry.url.trim().to_owned();
        let loopback_ok = allow_http_loopback
            && (url.starts_with("http://127.0.0.1:")
                || url.starts_with("http://127.0.0.1/")
                || url.starts_with("http://localhost:")
                || url.starts_with("http://localhost/"));
        let scheme_ok = url.starts_with("https://") || loopback_ok;
        if !scheme_ok {
            return Err(AutoUpdateError::new(
                "manifest_invalid_url",
                format!("manifest binary `{name}` URL must use https:// (got {url:?})"),
            ));
        }
        if let Some(ref prefix) = normalized_prefix {
            if !url.starts_with(prefix.as_str()) {
                return Err(AutoUpdateError::new(
                    "manifest_invalid_url",
                    format!(
                        "manifest binary `{name}` URL {url:?} is outside allowed prefix {prefix:?}"
                    ),
                ));
            }
        }
        entry.url = url;
        kept_binaries.insert(name, entry);
    }
    manifest.binaries = kept_binaries;
    Ok(manifest)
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

/// Compares each binary in `manifest` against its installed local file under `paths`, returning
/// only those whose local file is missing or has a different SHA-256 digest.
///
/// The Strassen runtime is always embedded inside `cozy` (`cozy __cozy_runtime`, `cl-1359`), so
/// standalone `cozy-runtime` / `cozy-runtime.exe` entries are always skipped and pods sync only
/// external native sidecars (`cozy-llama`, `libvarena.so`, and per-SM CUDA sidecars).
///
/// Per-SM CUDA sidecars (`libstrassen_kernels_sm{arch}.so`) are filtered strictly to
/// `detected_sidecars` so each host downloads only the sidecar matching its own GPU architecture(s).
pub(crate) fn diff_binaries(
    manifest: &StrassenRcManifest,
    paths: &Paths,
    detected_sidecars: &[String],
) -> Result<DiffPlan, AutoUpdateError> {
    let mut changed = Vec::new();
    let mut up_to_date = Vec::new();
    for (name, entry) in &manifest.binaries {
        if matches!(name.as_str(), "cozy-runtime" | "cozy-runtime.exe") {
            continue;
        }
        let (kind, target) = if is_allowed_linux_cuda_sidecar(name) {
            if !detected_sidecars.iter().any(|allowed| allowed == name) {
                continue;
            }
            let lib_dir = paths.strassen_lib_dir().ok_or_else(|| {
                AutoUpdateError::new(
                    "target_path_error",
                    format!("cannot resolve library directory for `{name}`"),
                )
            })?;
            (StrassenFileKind::Library, lib_dir.join(name))
        } else {
            let Some(&(_, kind)) = ALLOWED_BINARIES.iter().find(|(n, _)| *n == name.as_str()) else {
                tracing::warn!(
                    target: crate::config::MACHINE,
                    binary = %name,
                    "skipping unrecognized binary in strassen-rc-dev diff"
                );
                continue;
            };
            let target = paths.strassen_target(name, kind).map_err(|e| {
                AutoUpdateError::new(
                    "target_path_error",
                    format!("cannot resolve target path for `{name}`: {e}"),
                )
            })?;
            (kind, target)
        };
        let local_sha256 = file_sha256(&target).map_err(|e| {
            AutoUpdateError::new(
                "local_hash_error",
                format!("cannot hash {}: {e}", target.display()),
            )
        })?;
        if local_sha256.as_deref() == Some(entry.sha256.as_str()) {
            up_to_date.push(name.clone());
        } else {
            changed.push(PlannedBinary {
                name: name.clone(),
                kind,
                target,
                url: entry.url.clone(),
                expected_sha256: entry.sha256.clone(),
                local_sha256,
            });
        }
    }
    Ok(DiffPlan {
        changed,
        up_to_date,
    })
}

/// Fetches a text asset from `base_url` trying `primary` first, then `fallback` (atomic rename
/// swap window on GitHub Releases).
fn fetch_with_fallback(
    transport: &dyn Transport,
    base_url: &str,
    primary: &str,
    fallback: &str,
) -> Result<(String, String), AutoUpdateError> {
    let base = base_url.trim_end_matches('/');
    for asset in [primary, fallback] {
        let url = format!("{base}/{asset}");
        if let Some(text) = transport.get_text(&url)? {
            return Ok((url, text));
        }
    }
    Err(AutoUpdateError::new(
        "manifest_missing",
        format!("{base}/{primary} (and {fallback}) returned 404"),
    ))
}

/// Core testable Strassen RC-dev sync engine:
/// 1. Fetches manifest + attestation bundles (`.old` fallback).
/// 2. Verifies manifest signature via `verify_manifest`.
/// 3. Parses & validates manifest against `expected_target` and strict binary allowlist.
/// 4. Diffs per-binary SHA-256 against installed files on disk.
/// 5. Downloads ONLY changed binaries into a temporary staging dir.
/// 6. Verifies each downloaded binary's SHA-256 (refusing with `sha256_mismatch` before touching disk).
/// 7. Validates each staged binary via `validate_binary`.
/// 8. Atomically backs up and swaps all changed binaries with rollback on mid-batch error.
#[allow(clippy::too_many_arguments)]
fn sync_strassen_with<V, B>(
    base_url: &str,
    expected_target: &str,
    expected_rc_minor: Option<&str>,
    expected_url_prefix: Option<&str>,
    allow_http_loopback: bool,
    detected_sidecars: &[String],
    paths: &Paths,
    transport: &dyn Transport,
    verify_manifest: V,
    validate_binary: B,
) -> Result<StrassenSyncReport, AutoUpdateError>
where
    V: Fn(&str, &str, &str) -> Result<String, AutoUpdateError>,
    B: Fn(&StrassenSwapItem, &[&Path]) -> Result<(), AutoUpdateError>,
{
    let (_manifest_url, manifest_text) =
        fetch_with_fallback(transport, base_url, MANIFEST_ASSET, MANIFEST_ASSET_OLD)?;
    let (bundles_url, bundles_text) = fetch_with_fallback(
        transport,
        base_url,
        MANIFEST_BUNDLES_ASSET,
        MANIFEST_BUNDLES_ASSET_OLD,
    )?;
    let signer = verify_manifest(&manifest_text, &bundles_url, &bundles_text)?;
    tracing::debug!(signer = %signer, "verified strassen-rc-dev manifest signature");

    let manifest = parse_manifest(
        &manifest_text,
        expected_target,
        expected_rc_minor,
        expected_url_prefix,
        allow_http_loopback,
    )?;
    let plan = diff_binaries(&manifest, paths, detected_sidecars)?;
    if plan.changed.is_empty() {
        return Ok(StrassenSyncReport {
            commit: manifest.commit,
            updated: Vec::new(),
            skipped: plan.up_to_date,
        });
    }

    let rand_suffix = super::identity::random::<8>()
        .map(|bytes| hex_lower(&bytes))
        .unwrap_or_else(|_| format!("{}", std::process::id()));
    let staging_dir = paths.update(&format!("strassen-rc-dev-staging-{rand_suffix}"));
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

    let mut swap_items = Vec::with_capacity(plan.changed.len());
    let mut first_err: Option<AutoUpdateError> = None;
    for item in &plan.changed {
        let staged = staging_dir.join(&item.name);
        let actual_sha256 = match transport.download_to_file(&item.url, &staged) {
            Ok(sha) => sha,
            Err(err) => {
                let _ = fs::remove_file(&staged);
                tracing::warn!(
                    target: crate::config::MACHINE,
                    item = %item.name,
                    "skipping strassen-rc-dev item whose download failed during boot sync: {err}"
                );
                if first_err.is_none() {
                    first_err = Some(err);
                }
                continue;
            }
        };
        if actual_sha256 != item.expected_sha256 {
            let _ = fs::remove_file(&staged);
            let err = AutoUpdateError::new(
                "sha256_mismatch",
                format!(
                    "{}: downloaded sha256 {actual_sha256} does not match manifest {}",
                    item.name, item.expected_sha256
                ),
            );
            tracing::warn!(
                target: crate::config::MACHINE,
                item = %item.name,
                "rejecting strassen-rc-dev item with sha256 mismatch during boot sync: {err}"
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
                AutoUpdateError::new("io_error", format!("chmod {}: {e}", staged.display()))
            })?;
        }
        swap_items.push(StrassenSwapItem {
            name: item.name.clone(),
            kind: item.kind,
            staged,
            symlink_target: None,
            target: item.target.clone(),
        });
    }

    let mut lib_dir_bufs = vec![staging_dir.clone()];
    if let Some(lib_dir) = paths.strassen_lib_dir() {
        lib_dir_bufs.push(lib_dir);
    }
    if let Some(bin_dir) = paths.strassen_bin_dir() {
        if !lib_dir_bufs.contains(&bin_dir) {
            lib_dir_bufs.push(bin_dir);
        }
    }
    #[cfg(unix)]
    for std_lib in ["/usr/local/lib/cozy/strassen", "/usr/local/lib"] {
        let candidate = PathBuf::from(std_lib);
        if candidate.is_dir() && !lib_dir_bufs.contains(&candidate) {
            lib_dir_bufs.push(candidate);
        }
    }
    let lib_dirs: Vec<&Path> = lib_dir_bufs.iter().map(PathBuf::as_path).collect();
    let mut valid_items = Vec::with_capacity(swap_items.len());
    for swap_item in swap_items {
        match validate_binary(&swap_item, &lib_dirs) {
            Ok(()) => valid_items.push(swap_item),
            Err(err) => {
                tracing::warn!(
                    target: crate::config::MACHINE,
                    item = %swap_item.name,
                    "skipping incompatible strassen-rc-dev item during boot sync: {err}"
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
        return Ok(StrassenSyncReport {
            commit: manifest.commit,
            updated: Vec::new(),
            skipped: plan.up_to_date,
        });
    }

    let backups = backup_strassen_targets(&valid_items).map_err(|e| {
        AutoUpdateError::new("swap_backup_failed", format!("backup before swap failed: {e}"))
    })?;
    swap_strassen_items(&valid_items, &backups).map_err(|e| {
        AutoUpdateError::new("swap_failed", format!("atomic swap failed (rolled back): {e}"))
    })?;

    Ok(StrassenSyncReport {
        commit: manifest.commit,
        updated: valid_items.into_iter().map(|i| i.name).collect(),
        skipped: plan.up_to_date,
    })
}

/// Production binary validator for Strassen executables, shared libraries, and per-SM CUDA sidecars.
fn validate_native_strassen_binary(
    item: &StrassenSwapItem,
    lib_dirs: &[&Path],
) -> Result<(), AutoUpdateError> {
    match item.kind {
        StrassenFileKind::Executable => {
            if matches!(item.name.as_str(), "cozy-llama" | "cozy-llama.exe") {
                super::binary::check_cozy_llama_replacement(
                    &item.staged,
                    Some(&item.target),
                    lib_dirs,
                    super::local_sidecars::cuda_devices_visible(),
                )
                .map(drop)
                .map_err(|err| {
                    AutoUpdateError::new(err.code(), format!("{}: {}", item.name, err.message()))
                })
            } else {
                super::binary::check_strassen_executable(&item.staged, lib_dirs)
                    .map(drop)
                    .map_err(|why| {
                        AutoUpdateError::new("binary_incompatible", format!("{}: {why}", item.name))
                    })
            }
        }
        StrassenFileKind::Library => {
            super::binary::check_native_header(&item.staged).map_err(|why| {
                AutoUpdateError::new("binary_incompatible", format!("{}: {why}", item.name))
            })?;
            if release::is_strassen_sidecar_name(&item.name) {
                super::binary::check_strassen_sidecar_abi(&item.staged, lib_dirs).map_err(
                    |why| {
                        AutoUpdateError::new(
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

/// Discovers installed Linux per-SM CUDA sidecar libraries (`libstrassen_kernels_sm*.so`) under
/// `paths.strassen_lib_dir()` (and standard system library directories outside unit tests).
fn discover_installed_cuda_sidecars(paths: &Paths) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(lib_dir) = paths.strassen_lib_dir() {
        dirs.push(lib_dir);
    }
    #[cfg(all(unix, not(test)))]
    for std_lib in ["/usr/local/lib/cozy/strassen", "/usr/local/lib"] {
        let candidate = PathBuf::from(std_lib);
        if candidate.is_dir() && !dirs.contains(&candidate) {
            dirs.push(candidate);
        }
    }
    let mut found = BTreeMap::<String, PathBuf>::new();
    for dir in dirs {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            if is_allowed_linux_cuda_sidecar(&name) && entry.path().is_file() {
                found.entry(name).or_insert_with(|| entry.path());
            }
        }
    }
    found.into_values().collect()
}

/// Pre-activation sidecar ABI guard for `rc-dev` `cozy` boot auto-update (`cl-1433`):
///
/// Ensures the host will have an ABI-compatible per-SM CUDA kernel sidecar before swapping
/// `cozy` to a newer RC build:
/// 1. No installed per-SM CUDA sidecars (e.g. CPU-only host): allows the swap.
/// 2. Fast path: probes an installed sidecar with `<staged_cozy> __cozy_runtime --check-sidecar-abi`.
///    If compatible (or candidate does not support CUDA sidecar ABI probing), allows immediately.
/// 3. Installed sidecar is incompatible: verifies Sigstore-attested `strassen-rc-dev-manifest.json`
///    (short-circuiting if `sidecar_abi_version` mismatches) and probes a downloaded candidate
///    sidecar with `<staged_cozy> __cozy_runtime --check-sidecar-abi`. Refuses with
///    `sidecar_abi_mismatch` if no matching sidecar is available so the pod stays on its working pair.
#[allow(clippy::too_many_arguments)]
fn verify_cozy_sidecar_compat_with<VM, PA, PS>(
    staged_cozy: &Path,
    candidate_version: &str,
    rc_minor: &str,
    strassen_base_url: &str,
    expected_target: &str,
    expected_url_prefix: Option<&str>,
    allow_http_loopback: bool,
    manual_strassen_override: bool,
    paths: &Paths,
    staging_dir: &Path,
    transport: &dyn Transport,
    verify_strassen_manifest: VM,
    probe_candidate_abi: PA,
    probe_sidecar_with_candidate: PS,
) -> Result<(), AutoUpdateError>
where
    VM: Fn(&str, &str, &str) -> Result<String, AutoUpdateError>,
    PA: Fn(&Path) -> Option<u32>,
    PS: Fn(&Path, &Path, &[&Path]) -> Result<(), String>,
{
    if expected_target != "x86_64-unknown-linux-gnu" {
        return Ok(());
    }
    let installed_sidecars = discover_installed_cuda_sidecars(paths);
    if installed_sidecars.is_empty() {
        return Ok(());
    }

    let representative = installed_sidecars
        .iter()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some("libstrassen_kernels_sm90.so"))
        .unwrap_or(&installed_sidecars[0]);
    let rep_name = representative
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("libstrassen_kernels_sm90.so");

    let mut lib_dir_bufs = Vec::new();
    if let Some(parent) = representative.parent() {
        lib_dir_bufs.push(parent.to_path_buf());
    }
    if let Some(lib_dir) = paths.strassen_lib_dir() {
        if !lib_dir_bufs.contains(&lib_dir) {
            lib_dir_bufs.push(lib_dir);
        }
    }
    #[cfg(all(unix, not(test)))]
    for std_lib in ["/usr/local/lib/cozy/strassen", "/usr/local/lib"] {
        let candidate = PathBuf::from(std_lib);
        if candidate.is_dir() && !lib_dir_bufs.contains(&candidate) {
            lib_dir_bufs.push(candidate);
        }
    }
    let lib_dirs: Vec<&Path> = lib_dir_bufs.iter().map(PathBuf::as_path).collect();

    let installed_err = match probe_sidecar_with_candidate(staged_cozy, representative, &lib_dirs) {
        Ok(()) => return Ok(()),
        Err(why) if super::binary::is_sidecar_abi_probe_unsupported(&why) => {
            tracing::debug!(
                target: crate::config::MACHINE,
                version = %candidate_version,
                "skipping pre-activation sidecar ABI probe: {why}"
            );
            return Ok(());
        }
        Err(why) => why,
    };

    if manual_strassen_override {
        return Err(AutoUpdateError::new(
            "sidecar_abi_mismatch",
            format!(
                "refusing rc-dev cozy swap to {candidate_version}: installed {rep_name} is incompatible ({installed_err}) and manual --strassen override prevents sidecar refresh"
            ),
        ));
    }

    let (_manifest_url, manifest_text) =
        fetch_with_fallback(transport, strassen_base_url, MANIFEST_ASSET, MANIFEST_ASSET_OLD)
            .map_err(|err| {
                AutoUpdateError::new(
                    "sidecar_abi_mismatch",
                    format!(
                        "refusing rc-dev cozy swap to {candidate_version}: installed {rep_name} is incompatible ({installed_err}) and strassen-rc-dev manifest is unavailable ({err})"
                    ),
                )
            })?;
    let (bundles_url, bundles_text) = fetch_with_fallback(
        transport,
        strassen_base_url,
        MANIFEST_BUNDLES_ASSET,
        MANIFEST_BUNDLES_ASSET_OLD,
    )
    .map_err(|err| {
        AutoUpdateError::new(
            "sidecar_abi_mismatch",
            format!(
                "refusing rc-dev cozy swap to {candidate_version}: installed {rep_name} is incompatible ({installed_err}) and strassen-rc-dev attestation bundle is unavailable ({err})"
            ),
        )
    })?;
    verify_strassen_manifest(&manifest_text, &bundles_url, &bundles_text).map_err(|err| {
        AutoUpdateError::new(
            "sidecar_abi_mismatch",
            format!(
                "refusing rc-dev cozy swap to {candidate_version}: installed {rep_name} is incompatible ({installed_err}) and strassen-rc-dev manifest failed attestation ({err})"
            ),
        )
    })?;
    let manifest = parse_manifest(
        &manifest_text,
        expected_target,
        Some(rc_minor),
        expected_url_prefix,
        allow_http_loopback,
    )
    .map_err(|err| {
        AutoUpdateError::new(
            "sidecar_abi_mismatch",
            format!(
                "refusing rc-dev cozy swap to {candidate_version}: installed {rep_name} is incompatible ({installed_err}) and strassen-rc-dev manifest is invalid ({err})"
            ),
        )
    })?;

    let required_abi = probe_candidate_abi(staged_cozy)
        .or_else(|| super::binary::parse_expected_abi_from_error(&installed_err));
    if let (Some(req), Some(published)) = (required_abi, manifest.sidecar_abi_version) {
        if published != req {
            return Err(AutoUpdateError::new(
                "sidecar_abi_mismatch",
                format!(
                    "refusing rc-dev cozy swap to {candidate_version}: candidate requires sidecar ABI v{req}, installed {rep_name} is incompatible ({installed_err}), and published strassen-rc-dev manifest has sidecar ABI v{published}"
                ),
            ));
        }
    }

    let Some((candidate_sidecar_name, entry)) = manifest
        .binaries
        .get_key_value(rep_name)
        .or_else(|| {
            manifest
                .binaries
                .iter()
                .find(|(name, _)| is_allowed_linux_cuda_sidecar(name))
        })
    else {
        return Err(AutoUpdateError::new(
            "sidecar_abi_mismatch",
            format!(
                "refusing rc-dev cozy swap to {candidate_version}: installed {rep_name} is incompatible ({installed_err}) and strassen-rc-dev manifest lists no per-SM CUDA sidecars"
            ),
        ));
    };

    let probe_sidecar = staging_dir.join(format!("probe-{candidate_sidecar_name}"));
    let actual_sha = transport
        .download_to_file(&entry.url, &probe_sidecar)
        .map_err(|err| {
            AutoUpdateError::new(
                "sidecar_abi_mismatch",
                format!(
                    "refusing rc-dev cozy swap to {candidate_version}: installed {rep_name} is incompatible ({installed_err}) and failed to fetch {candidate_sidecar_name} from strassen-rc-dev ({err})"
                ),
            )
        })?;
    if actual_sha != entry.sha256 {
        let _ = fs::remove_file(&probe_sidecar);
        return Err(AutoUpdateError::new(
            "sidecar_abi_mismatch",
            format!(
                "refusing rc-dev cozy swap to {candidate_version}: downloaded {candidate_sidecar_name} sha256 {actual_sha} does not match manifest {}",
                entry.sha256
            ),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = fs::set_permissions(&probe_sidecar, fs::Permissions::from_mode(0o755));
    }
    let mut probe_lib_dirs = vec![staging_dir];
    probe_lib_dirs.extend_from_slice(&lib_dirs);
    probe_sidecar_with_candidate(staged_cozy, &probe_sidecar, &probe_lib_dirs).map_err(|why| {
        AutoUpdateError::new(
            "sidecar_abi_mismatch",
            format!(
                "refusing rc-dev cozy swap to {candidate_version}: neither installed {rep_name} ({installed_err}) nor published strassen-rc-dev {candidate_sidecar_name} ({why}) matches candidate sidecar ABI"
            ),
        )
    })?;

    Ok(())
}

/// Per-SM CUDA sidecars staged to swap atomically alongside a candidate `cozy` engine during
/// `cozy machine update` when the installed sidecar(s) do not satisfy the candidate engine's ABI
/// (`xs-272`). Automatically removes its temporary staging directory on drop.
#[derive(Debug)]
pub(super) struct StagedSidecarsForEngine {
    pub(super) items: Vec<StrassenSwapItem>,
    staging_dir: Option<PathBuf>,
    pub(super) commit: Option<String>,
}

impl StagedSidecarsForEngine {
    pub(super) fn empty() -> Self {
        Self {
            items: Vec::new(),
            staging_dir: None,
            commit: None,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

impl Drop for StagedSidecarsForEngine {
    fn drop(&mut self) {
        if let Some(dir) = &self.staging_dir {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

/// Pre-drain candidate engine ↔ Strassen CUDA sidecar ABI guard for `cozy machine update`
/// (`xs-272`), reusing `#4899`'s `--check-sidecar-abi`, `--sidecar-abi-version`, and manifest
/// `sidecar_abi_version` checks:
/// - CPU-only / non-CUDA hosts (`detected_sidecars.is_empty()`): immediate no-op.
/// - Installed sidecar(s) already pass `<candidate_cozy> __cozy_runtime --check-sidecar-abi`
///   (or candidate predates `--check-sidecar-abi`): zero network traffic, empty staged set.
/// - Any missing/incompatible sidecar: refuses if `manual_strassen_override` is active; otherwise
///   fetches & Sigstore-verifies `strassen-rc-dev-manifest.json`, short-circuits on
///   `sidecar_abi_version` mismatch or identical local SHA-256 without downloading, downloads &
///   probes matching sidecar(s) against `candidate_cozy`, and returns them for atomic
///   rollback-protected co-update alongside `candidate_cozy`.
#[allow(clippy::too_many_arguments)]
fn ensure_candidate_engine_sidecar_abi_with<V, PA, P, H>(
    candidate_cozy: &Path,
    candidate_version: &str,
    detected_sidecars: &[String],
    lib_search_dirs: &[PathBuf],
    install_lib_dir: Option<&Path>,
    manual_strassen_override: bool,
    rc_minor: Option<&str>,
    base_url: &str,
    expected_target: &str,
    expected_url_prefix: Option<&str>,
    allow_http_loopback: bool,
    paths: &Paths,
    transport: &dyn Transport,
    verify_manifest: V,
    probe_candidate_abi: PA,
    probe_sidecar_abi: P,
    check_header: H,
) -> Result<StagedSidecarsForEngine, AutoUpdateError>
where
    V: Fn(&str, &str, &str) -> Result<String, AutoUpdateError>,
    PA: Fn(&Path) -> Option<u32>,
    P: Fn(&Path, &Path, &[&Path]) -> Result<(), String>,
    H: Fn(&Path) -> Result<(), String>,
{
    if detected_sidecars.is_empty() {
        return Ok(StagedSidecarsForEngine::empty());
    }

    let lib_dirs: Vec<&Path> = lib_search_dirs.iter().map(PathBuf::as_path).collect();
    let mut incompatible: Vec<(String, Option<PathBuf>, String)> = Vec::new();
    for sidecar_name in detected_sidecars {
        let existing = lib_search_dirs
            .iter()
            .map(|dir| dir.join(sidecar_name))
            .find(|p| p.is_file());
        match existing {
            Some(path) => match probe_sidecar_abi(candidate_cozy, &path, &lib_dirs) {
                Ok(()) => {}
                Err(why) if super::binary::is_sidecar_abi_probe_unsupported(&why) => {
                    tracing::debug!(
                        target: crate::config::MACHINE,
                        version = %candidate_version,
                        "skipping pre-drain sidecar ABI probe: {why}"
                    );
                    return Ok(StagedSidecarsForEngine::empty());
                }
                Err(why) => incompatible.push((sidecar_name.clone(), Some(path), why)),
            },
            None => incompatible.push((
                sidecar_name.clone(),
                None,
                "sidecar file not installed".to_owned(),
            )),
        }
    }

    if incompatible.is_empty() {
        return Ok(StagedSidecarsForEngine::empty());
    }

    let label_for = |name: &str, existing: &Option<PathBuf>| -> String {
        existing
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| name.to_owned())
    };

    if manual_strassen_override {
        let (name, existing, why) = &incompatible[0];
        let label = label_for(name, existing);
        return Err(AutoUpdateError::new(
            "sidecar_abi_mismatch",
            format!(
                "skipping engine update to {candidate_version}: installed sidecar {label} is incompatible with candidate engine ABI ({why}); manual --strassen override prevents auto-syncing matching sidecars"
            ),
        ));
    }

    let target_dir = install_lib_dir.ok_or_else(|| {
        let (name, existing, why) = &incompatible[0];
        let label = label_for(name, existing);
        AutoUpdateError::new(
            "sidecar_abi_mismatch",
            format!(
                "skipping engine update to {candidate_version}: installed sidecar {label} is incompatible with candidate engine ABI ({why}) and no writable sidecar directory was resolved"
            ),
        )
    })?;

    let manifest = (|| -> Result<StrassenRcManifest, AutoUpdateError> {
        let (_manifest_url, manifest_text) =
            fetch_with_fallback(transport, base_url, MANIFEST_ASSET, MANIFEST_ASSET_OLD)?;
        let (bundles_url, bundles_text) = fetch_with_fallback(
            transport,
            base_url,
            MANIFEST_BUNDLES_ASSET,
            MANIFEST_BUNDLES_ASSET_OLD,
        )?;
        let signer = verify_manifest(&manifest_text, &bundles_url, &bundles_text)?;
        tracing::debug!(
            signer = %signer,
            "verified strassen-rc-dev manifest signature for candidate engine ABI guard"
        );
        parse_manifest(
            &manifest_text,
            expected_target,
            rc_minor,
            expected_url_prefix,
            allow_http_loopback,
        )
    })()
    .map_err(|fetch_err| {
        let (name, existing, why) = &incompatible[0];
        let label = label_for(name, existing);
        AutoUpdateError::new(
            "sidecar_abi_mismatch",
            format!(
                "skipping engine update to {candidate_version}: installed sidecar {label} is incompatible with candidate engine ABI ({why}) and strassen-rc-dev sync failed ({fetch_err}); waiting for matching strassen-rc-dev publish"
            ),
        )
    })?;

    let required_abi = probe_candidate_abi(candidate_cozy)
        .or_else(|| super::binary::parse_expected_abi_from_error(&incompatible[0].2));
    if let (Some(req), Some(published)) = (required_abi, manifest.sidecar_abi_version) {
        if published != req {
            let (name, existing, why) = &incompatible[0];
            let label = label_for(name, existing);
            return Err(AutoUpdateError::new(
                "sidecar_abi_mismatch",
                format!(
                    "skipping engine update to {candidate_version}: candidate requires sidecar ABI v{req}, installed sidecar {label} is incompatible ({why}), and published strassen-rc-dev manifest has sidecar ABI v{published}; waiting for matching strassen-rc-dev publish"
                ),
            ));
        }
    }

    let short_commit = &manifest.commit[..8.min(manifest.commit.len())];
    let rand_suffix = super::identity::random::<8>()
        .map(|bytes| hex_lower(&bytes))
        .unwrap_or_else(|_| format!("{}", std::process::id()));
    let staging_dir = paths.update(&format!("strassen-abi-staging-{rand_suffix}"));
    fs::create_dir_all(&staging_dir).map_err(|e| {
        AutoUpdateError::new(
            "io_error",
            format!("cannot create {}: {e}", staging_dir.display()),
        )
    })?;

    let mut staged = StagedSidecarsForEngine {
        items: Vec::with_capacity(incompatible.len()),
        staging_dir: Some(staging_dir.clone()),
        commit: Some(manifest.commit.clone()),
    };

    let mut probe_lib_dirs = Vec::with_capacity(lib_dirs.len() + 1);
    probe_lib_dirs.push(staging_dir.as_path());
    probe_lib_dirs.extend_from_slice(&lib_dirs);

    for (sidecar_name, existing_path, initial_why) in &incompatible {
        let label = label_for(sidecar_name, existing_path);
        let Some(entry) = manifest.binaries.get(sidecar_name) else {
            return Err(AutoUpdateError::new(
                "sidecar_abi_mismatch",
                format!(
                    "skipping engine update to {candidate_version}: installed sidecar {label} is incompatible with candidate engine ABI ({initial_why}) and strassen-rc-dev ({short_commit}) does not publish {sidecar_name}; waiting for matching strassen-rc-dev publish"
                ),
            ));
        };
        if let Some(existing) = existing_path {
            if let Ok(Some(local_sha)) = file_sha256(existing) {
                if local_sha == entry.sha256 {
                    return Err(AutoUpdateError::new(
                        "sidecar_abi_mismatch",
                        format!(
                            "skipping engine update to {candidate_version}: installed sidecar {} already matches latest strassen-rc-dev ({short_commit}) and is incompatible with candidate engine ABI ({initial_why}); waiting for matching strassen-rc-dev publish",
                            existing.display()
                        ),
                    ));
                }
            }
        }
        let staged_path = staging_dir.join(sidecar_name);
        let actual_sha = transport
            .download_to_file(&entry.url, &staged_path)
            .map_err(|dl_err| {
                AutoUpdateError::new(
                    "sidecar_abi_mismatch",
                    format!(
                        "skipping engine update to {candidate_version}: failed downloading matching strassen-rc-dev sidecar {sidecar_name} ({dl_err}); waiting for matching strassen-rc-dev publish"
                    ),
                )
            })?;
        if actual_sha != entry.sha256 {
            return Err(AutoUpdateError::new(
                "sha256_mismatch",
                format!(
                    "{sidecar_name}: downloaded sha256 {actual_sha} does not match manifest {}",
                    entry.sha256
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
        if let Err(hdr_err) = check_header(&staged_path) {
            return Err(AutoUpdateError::new(
                "sidecar_abi_mismatch",
                format!(
                    "skipping engine update to {candidate_version}: strassen-rc-dev sidecar {sidecar_name} ({short_commit}) failed header check ({hdr_err}); waiting for matching strassen-rc-dev publish"
                ),
            ));
        }
        match probe_sidecar_abi(candidate_cozy, &staged_path, &probe_lib_dirs) {
            Ok(()) => {}
            Err(why) if super::binary::is_sidecar_abi_probe_unsupported(&why) => {}
            Err(probe_why) => {
                return Err(AutoUpdateError::new(
                    "sidecar_abi_mismatch",
                    format!(
                        "skipping engine update to {candidate_version}: strassen-rc-dev sidecar {sidecar_name} ({short_commit}) is incompatible with candidate engine ABI ({probe_why}); waiting for matching strassen-rc-dev publish"
                    ),
                ));
            }
        }
        staged.items.push(StrassenSwapItem {
            name: sidecar_name.clone(),
            kind: StrassenFileKind::Library,
            staged: staged_path,
            symlink_target: None,
            target: target_dir.join(sidecar_name),
        });
    }

    Ok(staged)
}

/// Host-level entry for `update.rs` (`cozy machine update`) verifying candidate engine ↔ Strassen
/// sidecar ABI compatibility before draining and staging matching `strassen-rc-dev` sidecars for
/// atomic co-update (`xs-272`).
#[allow(clippy::too_many_arguments)]
pub(super) fn ensure_candidate_engine_sidecar_abi_for_update(
    candidate_cozy: &Path,
    candidate_version: &str,
    paths: &Paths,
    home: &platform::paths::Home,
    gpus: &[super::receipt::Gpu],
    manual_strassen_override: bool,
    runtime: &tokio::runtime::Handle,
) -> Result<StagedSidecarsForEngine, AutoUpdateError> {
    let detected_sidecars = detected_sidecar_names_for_gpus(gpus, release::TARGET);
    if detected_sidecars.is_empty() {
        return Ok(StagedSidecarsForEngine::empty());
    }
    // Stable releases and non-Linux-x86_64 targets (e.g. Windows) do not use the moving
    // `strassen-rc-dev` channel; instead, the new binary provisions its matching immutable
    // `strassen-v*` sidecars on boot via `local_sidecars::ensure_on_boot` (and into its own
    // versioned sidecars directory on user installs). Blocking them here against the previous
    // binary's installed sidecar would block cross-ABI stable and Windows upgrades.
    if !is_rc_version(candidate_version) || release::TARGET != "x86_64-unknown-linux-gnu" {
        return Ok(StagedSidecarsForEngine::empty());
    }

    let (lib_search_dirs, install_lib_dir): (Vec<PathBuf>, Option<PathBuf>) =
        match super::local_sidecars::resolve_dirs(paths, home) {
            Ok(dirs) => {
                let search = dirs
                    .all_lib_dirs()
                    .into_iter()
                    .map(Path::to_path_buf)
                    .collect();
                (search, Some(dirs.lib_dir))
            }
            Err(_) => {
                let fallback = paths.strassen_lib_dir();
                let search = fallback.iter().cloned().collect();
                (search, fallback)
            }
        };

    let rc_minor = rc_minor_from_version(candidate_version)
        .or_else(|| rc_minor_from_version(::api::VERSION));
    let base_url = release::strassen_rc_dev_dir();
    let pinned_prefix = release::strassen_rc_dev_dir();
    let transport = HttpTransport {
        runtime: runtime.clone(),
    };

    ensure_candidate_engine_sidecar_abi_with(
        candidate_cozy,
        candidate_version,
        &detected_sidecars,
        &lib_search_dirs,
        install_lib_dir.as_deref(),
        manual_strassen_override,
        rc_minor.as_deref(),
        &base_url,
        release::TARGET,
        Some(&pinned_prefix),
        false,
        paths,
        &transport,
        |manifest, bundles_url, lines| {
            release::strassen_rc_dev_manifest(manifest, bundles_url, lines)
                .map_err(|e| AutoUpdateError::new(e.code, e.message))
        },
        super::binary::probe_cozy_required_sidecar_abi,
        super::binary::check_strassen_sidecar_abi_with_exe,
        super::binary::check_native_header,
    )
}

/// Checks `rc-<x.y.z>` `SHA256SUMS` (Sigstore-verified via `api::prerelease::verify_rc_sums` and
/// `api::prerelease::verify_rc_build`, xs-248) for a newer `cozy` Engine binary on boot.
/// Returns `Ok(Some(version))` if a new `cozy` binary was staged & swapped (caller must exit
/// `EXEC_EXIT` so the supervisor execs it), or `Ok(None)` if already current/skipped.
fn sync_cozy_on_boot(
    rc_minor: &str,
    paths: &Paths,
    updates: &Updates,
    transport: &dyn Transport,
) -> Result<Option<String>, AutoUpdateError> {
    let Some(launch) = super::binary::launch() else {
        return Ok(None);
    };
    let rc_minor = normalize_rc_channel(rc_minor)?;
    let base_url = ::api::prerelease::rc("cozy-creator", &rc_minor);
    let strassen_base = release::strassen_rc_dev_dir();
    let platform = format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH);
    let manual_strassen_override = updates.has_manual_strassen_override();
    sync_cozy_on_boot_with(
        &base_url,
        &rc_minor,
        &platform,
        &launch.path,
        paths,
        updates,
        transport,
        |rc, sums, bundles_url, bundles_text| {
            ::api::prerelease::verify_rc_sums(rc, sums, bundles_url, bundles_text)
                .map(|v| v.signer)
                .map_err(api_verify_error)
        },
        |rc, build, bundles_url, bundles_text| {
            ::api::prerelease::verify_rc_build(rc, build, bundles_url, bundles_text)
                .map(|v| v.signer)
                .map_err(api_verify_error)
        },
        super::binary::check,
        |staged_cozy, candidate_version, staging_dir| {
            verify_cozy_sidecar_compat_with(
                staged_cozy,
                candidate_version,
                &rc_minor,
                &strassen_base,
                release::TARGET,
                Some(&strassen_base),
                false,
                manual_strassen_override,
                paths,
                staging_dir,
                transport,
                |manifest, bundles_url, lines| {
                    release::strassen_rc_dev_manifest(manifest, bundles_url, lines)
                        .map_err(|e| AutoUpdateError::new(e.code, e.message))
                },
                super::binary::probe_cozy_required_sidecar_abi,
                super::binary::check_strassen_sidecar_abi_with_exe,
            )
        },
    )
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
    launch_path: &Path,
    paths: &Paths,
    updates: &Updates,
    transport: &dyn Transport,
    verify_sums: F,
    verify_build: G,
    check_cozy: C,
    verify_sidecar_compat: S,
) -> Result<Option<String>, AutoUpdateError>
where
    F: Fn(&str, &str, &str, &str) -> Result<String, AutoUpdateError>,
    G: Fn(&str, &::api::prerelease::Build, &str, &str) -> Result<String, AutoUpdateError>,
    C: Fn(&Path) -> Result<String, String>,
    S: Fn(&Path, &str, &Path) -> Result<(), AutoUpdateError>,
{
    if updates.has_pending_activation() {
        return Ok(None);
    }
    let rc_minor = normalize_rc_channel(rc_minor)?;
    let resolved = ::api::prerelease::resolve_rc_sums_with(
        base_url,
        &rc_minor,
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
    )?;
    let sums_text = resolved.sums;
    let Some(build) = ::api::prerelease::rc_build(&sums_text, "cozy", platform) else {
        return Ok(None);
    };
    validate_safe_filename(&build.file)?;
    if build.version == ::api::VERSION {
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
    let _build_signer = verify_build(&rc_minor, &build, &build_bundles_url, &build_bundles_text)?;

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

    let staged = staging_dir.join(super::update::BINARY);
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
    verify_sidecar_compat(&staged, &build.version, &staging_dir)?;
    updates
        .begin_boot_cozy_swap(&operation, launch_path, &staged, &build.version)
        .map_err(|e| AutoUpdateError::new("swap_failed", format!("cozy boot swap failed: {e}")))?;
    Ok(Some(build.version))
}

/// Phase 1 of pod-boot RC auto-update: checks `rc-<x.y.z>` `SHA256SUMS` for a newer `cozy`
/// Engine binary and immediately re-execs before GPU discovery so the rest of boot runs on the
/// newest binary. Always fails open.
pub(crate) fn sync_cozy_on_boot_entry(
    paths: &Paths,
    updates: &Updates,
    runtime: &tokio::runtime::Handle,
    rental: bool,
    _dev: bool,
) {
    if !should_autoupdate_on_boot(rental, ::api::VERSION) {
        return;
    }

    let resolved_minor = match resolve_rc_minor(::api::VERSION, false, None) {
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
    match sync_cozy_on_boot(rc_minor, paths, updates, &transport) {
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
                ::api::VERSION
            );
        }
    }
}

/// Phase 2 of pod-boot RC auto-update (called after GPU discovery): syncs `cozy-llama`,
/// `libvarena.so`, and ONLY the per-SM CUDA kernel sidecars (`libstrassen_kernels_sm{arch}.so`)
/// matching `gpus` from attested `strassen-rc-dev-manifest.json` under the shared sidecars lock.
/// Always fails open.
pub(crate) fn sync_strassen_on_boot(
    paths: &Paths,
    home: &platform::paths::Home,
    updates: &Updates,
    gpus: &[super::receipt::Gpu],
    runtime: &tokio::runtime::Handle,
    rental: bool,
    _dev: bool,
) {
    if !should_autoupdate_on_boot(rental, ::api::VERSION) {
        return;
    }

    let resolved_minor = match resolve_rc_minor(::api::VERSION, false, None) {
        Ok(minor) => minor,
        Err(err) => {
            tracing::warn!(
                target: crate::config::MACHINE,
                "strassen-rc-dev boot auto-update skipped, channel resolution failed: {err}"
            );
            return;
        }
    };

    if updates.has_manual_strassen_override() {
        tracing::info!(
            target: crate::config::MACHINE,
            "strassen-rc-dev boot auto-update skipped: manual --strassen override is active"
        );
        return;
    }

    let _lock = match super::local_sidecars::acquire_sidecars_lock(home) {
        Ok(lock) => lock,
        Err(err) => {
            tracing::warn!(
                target: crate::config::MACHINE,
                "strassen-rc-dev boot auto-update skipped, could not lock sidecars directory: {err}"
            );
            return;
        }
    };

    let transport = HttpTransport {
        runtime: runtime.clone(),
    };
    let base_url = release::strassen_rc_dev_dir();
    let pinned_prefix = release::strassen_rc_dev_dir();
    let detected_sidecars = detected_sidecar_names_for_gpus(gpus, release::TARGET);
    let result = sync_strassen_with(
        &base_url,
        release::TARGET,
        resolved_minor.as_deref(),
        Some(&pinned_prefix),
        false,
        &detected_sidecars,
        paths,
        &transport,
        |manifest, bundles_url, lines| {
            release::strassen_rc_dev_manifest(manifest, bundles_url, lines)
                .map_err(|e| AutoUpdateError::new(e.code, e.message))
        },
        validate_native_strassen_binary,
    );
    match result {
        Ok(report) if !report.updated.is_empty() => {
            updates.invalidate_strassen_sha256();
            let short_commit = &report.commit[..8.min(report.commit.len())];
            tracing::info!(
                target: crate::config::MACHINE,
                "strassen-rc-dev boot auto-update: updated [{}] (unchanged: [{}]) from commit {short_commit}",
                report.updated.join(", "),
                report.skipped.join(", ")
            );
        }
        Ok(report) => {
            let short_commit = &report.commit[..8.min(report.commit.len())];
            tracing::info!(
                target: crate::config::MACHINE,
                "strassen-rc-dev boot auto-update: all binaries up to date ([{}], commit {short_commit})",
                report.skipped.join(", ")
            );
        }
        Err(err) => {
            tracing::warn!(
                target: crate::config::MACHINE,
                "strassen-rc-dev boot auto-update skipped, continuing with baked-in Docker binaries: {err}"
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
    use std::sync::{Arc, Mutex};

    fn sha256_bytes(data: &[u8]) -> String {
        hex_lower(&Sha256::digest(data))
    }

    struct MockTransport {
        texts: Mutex<BTreeMap<String, Result<Option<String>, AutoUpdateError>>>,
        blobs: Mutex<BTreeMap<String, Result<Vec<u8>, AutoUpdateError>>>,
        downloaded_urls: Arc<Mutex<Vec<String>>>,
    }

    impl MockTransport {
        fn new() -> Self {
            Self {
                texts: Mutex::new(BTreeMap::new()),
                blobs: Mutex::new(BTreeMap::new()),
                downloaded_urls: Arc::new(Mutex::new(Vec::new())),
            }
        }
        fn set_text(&self, url: impl Into<String>, value: Result<Option<String>, AutoUpdateError>) {
            self.texts.lock().unwrap().insert(url.into(), value);
        }
        fn set_blob(&self, url: impl Into<String>, bytes: Vec<u8>) {
            self.blobs.lock().unwrap().insert(url.into(), Ok(bytes));
        }
        fn downloads(&self) -> Vec<String> {
            self.downloaded_urls.lock().unwrap().clone()
        }
    }

    impl Transport for MockTransport {
        fn get_text(&self, url: &str) -> Result<Option<String>, AutoUpdateError> {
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

    fn make_manifest_json(
        target: &str,
        runtime_sha: &str,
        varena_sha: &str,
        llama_sha: &str,
    ) -> String {
        serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "rc_branch": "rc/0.29.0",
            "commit": "abcdef1234567890abcdef1234567890abcdef12",
            "target": target,
            "published_at": "2026-12-10T09:00:00Z",
            "binaries": {
                "cozy-runtime": {
                    "sha256": runtime_sha,
                    "url": "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev/cozy-runtime-abcdef12-linux-x86_64",
                    "size": 100,
                    "commit": "abcdef1234567890abcdef1234567890abcdef12",
                    "kind": "executable"
                },
                "libvarena.so": {
                    "sha256": varena_sha,
                    "url": "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev/libvarena-abcdef12-linux-x86_64.so",
                    "size": 200,
                    "commit": "1111111111111111111111111111111111111111",
                    "kind": "library"
                },
                "cozy-llama": {
                    "sha256": llama_sha,
                    "url": "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev/cozy-llama-abcdef12-linux-x86_64",
                    "size": 300,
                    "commit": "2222222222222222222222222222222222222222",
                    "kind": "executable"
                }
            }
        })
        .to_string()
    }

    #[test]
    fn manifest_parsing_validates_schema_target_sha_url_and_sidecar_protection() {
        let sha = "a".repeat(64);
        let pinned_prefix = release::strassen_rc_dev_dir();
        let valid = make_manifest_json("x86_64-unknown-linux-gnu", &sha, &sha, &sha);
        let parsed = parse_manifest(
            &valid,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned_prefix),
            false,
        )
        .unwrap();
        assert_eq!(parsed.schema_version, 1);
        assert_eq!(parsed.binaries.len(), 3);
        assert_eq!(parsed.binaries["cozy-runtime"].sha256, sha);

        // Cross-minor rc_branch rejected so pods never pull mismatched ABI.
        let err = parse_manifest(
            &valid,
            "x86_64-unknown-linux-gnu",
            Some("0.30.0"),
            Some(&pinned_prefix),
            false,
        )
        .unwrap_err();
        assert_eq!(err.code, "manifest_branch_mismatch");

        // Wrong target rejected.
        let err = parse_manifest(
            &valid,
            "aarch64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned_prefix),
            false,
        )
        .unwrap_err();
        assert_eq!(err.code, "manifest_target_mismatch");

        // Unsupported schema version rejected.
        let bad_schema = valid.replace("\"schema_version\":1", "\"schema_version\":2");
        let err = parse_manifest(
            &bad_schema,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned_prefix),
            false,
        )
        .unwrap_err();
        assert_eq!(err.code, "manifest_unsupported_schema");

        // Attested Linux per-SM CUDA sidecars are accepted as library entries on linux-x86_64.
        let sidecar_manifest = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "libstrassen_kernels_sm89.so": {
                    "sha256": sha,
                    "url": format!("{pinned_prefix}/libstrassen_kernels_sm89-abcdef12-linux-x86_64.so"),
                    "kind": "library"
                }
            }
        })
        .to_string();
        let parsed_sidecar = parse_manifest(
            &sidecar_manifest,
            "x86_64-unknown-linux-gnu",
            None,
            Some(&pinned_prefix),
            false,
        )
        .unwrap();
        assert!(parsed_sidecar.binaries.contains_key("libstrassen_kernels_sm89.so"));

        // Path-traversal sidecar names remain explicitly refused.
        for bad_sidecar in [
            "../libstrassen_kernels_sm89.so",
            "sub/libstrassen_kernels_sm89.so",
        ] {
            let bad = serde_json::json!({
                "schema_version": 1,
                "channel": "strassen-rc-dev",
                "target": "x86_64-unknown-linux-gnu",
                "binaries": {
                    bad_sidecar: {
                        "sha256": sha,
                        "url": format!("{pinned_prefix}/libstrassen_kernels_sm89.so"),
                        "kind": "library"
                    }
                }
            })
            .to_string();
            let err = parse_manifest(
                &bad,
                "x86_64-unknown-linux-gnu",
                None,
                Some(&pinned_prefix),
                false,
            )
            .unwrap_err();
            assert_eq!(
                err.code, "strassen_sidecar_protected",
                "expected refusal for sidecar {bad_sidecar:?}"
            );
        }

        // Unrecognized or non-matching binary/sidecar names in a Sigstore-attested manifest are
        // ignored with a warning rather than aborting sync of recognized binaries.
        let with_unknown = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "libvarena.so": {
                    "sha256": sha,
                    "url": format!("{pinned_prefix}/libvarena-abcdef12-linux-x86_64.so"),
                    "kind": "library"
                },
                "strassen_kernels_sm89.dll": {
                    "sha256": sha,
                    "url": format!("{pinned_prefix}/strassen_kernels_sm89.dll"),
                    "kind": "library"
                },
                "libstrassen_kernels_smBAD.so": {
                    "sha256": sha,
                    "url": format!("{pinned_prefix}/libstrassen_kernels_smBAD.so"),
                    "kind": "library"
                },
                "cozy-future-helper": {
                    "sha256": sha,
                    "url": format!("{pinned_prefix}/cozy-future-helper"),
                    "kind": "executable"
                }
            }
        })
        .to_string();
        let parsed_unknown = parse_manifest(
            &with_unknown,
            "x86_64-unknown-linux-gnu",
            None,
            Some(&pinned_prefix),
            false,
        )
        .unwrap();
        assert_eq!(parsed_unknown.binaries.len(), 1);
        assert!(parsed_unknown.binaries.contains_key("libvarena.so"));

        // Path traversal explicitly refused.
        let traversal = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "../cozy-runtime": {
                    "sha256": sha,
                    "url": format!("{pinned_prefix}/cozy-runtime"),
                    "kind": "executable"
                }
            }
        })
        .to_string();
        let err = parse_manifest(
            &traversal,
            "x86_64-unknown-linux-gnu",
            None,
            Some(&pinned_prefix),
            false,
        )
        .unwrap_err();
        assert_eq!(err.code, "strassen_sidecar_protected");

        // Invalid SHA-256 rejected.
        let bad_sha = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "cozy-runtime": {
                    "sha256": "not-a-real-sha",
                    "url": format!("{pinned_prefix}/cozy-runtime"),
                    "kind": "executable"
                }
            }
        })
        .to_string();
        let err = parse_manifest(
            &bad_sha,
            "x86_64-unknown-linux-gnu",
            None,
            Some(&pinned_prefix),
            false,
        )
        .unwrap_err();
        assert_eq!(err.code, "manifest_invalid_sha256");

        // Plain http:// rejected in production mode.
        let bad_url = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "cozy-runtime": {
                    "sha256": sha,
                    "url": "http://evil.example/cozy-runtime",
                    "kind": "executable"
                }
            }
        })
        .to_string();
        let err = parse_manifest(
            &bad_url,
            "x86_64-unknown-linux-gnu",
            None,
            Some(&pinned_prefix),
            false,
        )
        .unwrap_err();
        assert_eq!(err.code, "manifest_invalid_url");

        // Third-party https:// host outside pinned strassen-rc-dev prefix is rejected.
        let third_party = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "cozy-runtime": {
                    "sha256": sha,
                    "url": "https://evil.example/cozy-runtime",
                    "kind": "executable"
                }
            }
        })
        .to_string();
        let err = parse_manifest(
            &third_party,
            "x86_64-unknown-linux-gnu",
            None,
            Some(&pinned_prefix),
            false,
        )
        .unwrap_err();
        assert_eq!(err.code, "manifest_invalid_url");

        // Loopback host-boundary bypass (`http://localhost.evil.com/...`) rejected even with loopback enabled.
        let loopback_bypass = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "cozy-runtime": {
                    "sha256": sha,
                    "url": "http://localhost.evil.com/cozy-runtime",
                    "kind": "executable"
                }
            }
        })
        .to_string();
        let err = parse_manifest(
            &loopback_bypass,
            "x86_64-unknown-linux-gnu",
            None,
            None,
            true,
        )
        .unwrap_err();
        assert_eq!(err.code, "manifest_invalid_url");

        // Leading/trailing whitespace in URL is trimmed back into `entry.url`.
        let padded_url = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "cozy-runtime": {
                    "sha256": sha,
                    "url": format!("  {pinned_prefix}/cozy-runtime-12345678-linux-x86_64  "),
                    "kind": "executable"
                }
            }
        })
        .to_string();
        let trimmed = parse_manifest(
            &padded_url,
            "x86_64-unknown-linux-gnu",
            None,
            Some(&pinned_prefix),
            false,
        )
        .unwrap();
        assert_eq!(
            trimmed.binaries["cozy-runtime"].url,
            format!("{pinned_prefix}/cozy-runtime-12345678-linux-x86_64")
        );
    }

    #[test]
    fn per_binary_diffing_downloads_and_swaps_only_changed_binaries() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let bin_dir = dir.path().join("usr/local/bin");
        let lib_dir = dir.path().join("usr/local/lib");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let unused_runtime = b"ignored-standalone-runtime";
        let same_varena = b"baked-libvarena-unchanged";
        let old_llama = b"baked-cozy-llama-v1";
        let new_llama = b"updated-cozy-llama-v2";

        fs::write(lib_dir.join("libvarena.so"), same_varena).unwrap();
        fs::write(bin_dir.join("cozy-llama"), old_llama).unwrap();

        let manifest_json = make_manifest_json(
            "x86_64-unknown-linux-gnu",
            &sha256_bytes(unused_runtime),
            &sha256_bytes(same_varena),
            &sha256_bytes(new_llama),
        );

        let base = "https://example.invalid/strassen-rc-dev";
        let transport = MockTransport::new();
        transport.set_text(format!("{base}/{MANIFEST_ASSET}"), Ok(Some(manifest_json)));
        transport.set_text(
            format!("{base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"mock\":\"bundle\"}\n".into())),
        );
        transport.set_blob(
            "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev/cozy-llama-abcdef12-linux-x86_64",
            new_llama.to_vec(),
        );

        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir.clone(), lib_dir.clone());
        let pinned = release::strassen_rc_dev_dir();
        let report = sync_strassen_with(
            base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
            &[],
            &paths,
            &transport,
            |_m, _u, _l| Ok("mock-signer".into()),
            |_item, _libs| Ok(()),
        )
        .unwrap();

        assert_eq!(report.updated, vec!["cozy-llama"]);
        assert_eq!(report.skipped, vec!["libvarena.so"]);
        // ONLY cozy-llama was downloaded — libvarena.so and standalone cozy-runtime were never fetched!
        assert_eq!(transport.downloads().len(), 1);
        assert!(transport.downloads()[0].contains("cozy-llama-abcdef12"));

        // Verify atomic swap replaced cozy-llama, preserved unchanged libvarena.so, and never created cozy-runtime.
        assert!(!bin_dir.join("cozy-runtime").exists());
        assert_eq!(fs::read(lib_dir.join("libvarena.so")).unwrap(), same_varena);
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), new_llama);

        // Second run with the same manifest downloads ZERO binaries!
        let report2 = sync_strassen_with(
            base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
            &[],
            &paths,
            &transport,
            |_m, _u, _l| Ok("mock-signer".into()),
            |_item, _libs| Ok(()),
        )
        .unwrap();
        assert!(report2.updated.is_empty());
        assert_eq!(report2.skipped, vec!["cozy-llama", "libvarena.so"]);
        assert_eq!(transport.downloads().len(), 1, "second sync must download zero files");
    }

    #[test]
    fn sha256_mismatch_refuses_swap_and_preserves_baked_binaries() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let bin_dir = dir.path().join("usr/local/bin");
        let lib_dir = dir.path().join("usr/local/lib");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let unused_runtime = b"unused-runtime";
        let same_varena = b"baked-libvarena";
        let baked_llama = b"baked-cozy-llama-safe";
        let expected_new_llama = b"legit-cozy-llama-v2";
        let tampered_llama = b"TAMPERED-MALICIOUS-BYTES";

        fs::write(lib_dir.join("libvarena.so"), same_varena).unwrap();
        fs::write(bin_dir.join("cozy-llama"), baked_llama).unwrap();

        let manifest_json = make_manifest_json(
            "x86_64-unknown-linux-gnu",
            &sha256_bytes(unused_runtime),
            &sha256_bytes(same_varena),
            &sha256_bytes(expected_new_llama),
        );

        let base = "https://example.invalid/strassen-rc-dev";
        let transport = MockTransport::new();
        transport.set_text(format!("{base}/{MANIFEST_ASSET}"), Ok(Some(manifest_json)));
        transport.set_text(
            format!("{base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"mock\":\"bundle\"}\n".into())),
        );
        // Server returns tampered bytes whose SHA-256 does NOT match the manifest!
        transport.set_blob(
            "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev/cozy-llama-abcdef12-linux-x86_64",
            tampered_llama.to_vec(),
        );

        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir.clone(), lib_dir.clone());
        let pinned = release::strassen_rc_dev_dir();
        let err = sync_strassen_with(
            base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
            &[],
            &paths,
            &transport,
            |_m, _u, _l| Ok("mock-signer".into()),
            |_item, _libs| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, "sha256_mismatch");
        // Baked binary MUST remain completely untouched on disk!
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), baked_llama);
    }

    #[test]
    fn fallback_manifest_old_and_offline_rate_limit_errors_preserve_baked_binaries() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let bin_dir = dir.path().join("usr/local/bin");
        let lib_dir = dir.path().join("usr/local/lib");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let unused_runtime = b"unused-runtime";
        let baked_varena = b"baked-varena";
        let baked_llama = b"baked-llama";
        let new_llama = b"fresh-llama";
        fs::write(lib_dir.join("libvarena.so"), baked_varena).unwrap();
        fs::write(bin_dir.join("cozy-llama"), baked_llama).unwrap();

        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir.clone(), lib_dir.clone());
        let pinned = release::strassen_rc_dev_dir();
        let base = "https://example.invalid/strassen-rc-dev";

        // 1. Rate-limited (429) fails cleanly without touching baked binaries.
        let rate_limited = MockTransport::new();
        rate_limited.set_text(
            format!("{base}/{MANIFEST_ASSET}"),
            Err(AutoUpdateError::new("rate_limited", "HTTP 429")),
        );
        let err = sync_strassen_with(
            base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
            &[],
            &paths,
            &rate_limited,
            |_m, _u, _l| Ok("mock".into()),
            |_item, _libs| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, "rate_limited");
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), baked_llama);

        // 2. Missing manifest (404 on both primary and .old) returns manifest_missing.
        let missing = MockTransport::new();
        let err = sync_strassen_with(
            base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
            &[],
            &paths,
            &missing,
            |_m, _u, _l| Ok("mock".into()),
            |_item, _libs| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, "manifest_missing");

        // 3. During atomic GitHub rename swap (primary 404, .old present), reads .old cleanly!
        let swap_window = MockTransport::new();
        let manifest_json = make_manifest_json(
            "x86_64-unknown-linux-gnu",
            &sha256_bytes(unused_runtime),
            &sha256_bytes(baked_varena),
            &sha256_bytes(new_llama),
        );
        swap_window.set_text(format!("{base}/{MANIFEST_ASSET}"), Ok(None));
        swap_window.set_text(format!("{base}/{MANIFEST_ASSET_OLD}"), Ok(Some(manifest_json)));
        swap_window.set_text(format!("{base}/{MANIFEST_BUNDLES_ASSET}"), Ok(None));
        swap_window.set_text(
            format!("{base}/{MANIFEST_BUNDLES_ASSET_OLD}"),
            Ok(Some("{\"mock\":\"bundle\"}\n".into())),
        );
        swap_window.set_blob(
            "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev/cozy-llama-abcdef12-linux-x86_64",
            new_llama.to_vec(),
        );
        let report = sync_strassen_with(
            base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
            &[],
            &paths,
            &swap_window,
            |_m, _u, _l| Ok("mock".into()),
            |_item, _libs| Ok(()),
        )
        .unwrap();
        assert_eq!(report.updated, vec!["cozy-llama"]);
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), new_llama);
    }

    #[test]
    fn signature_verification_failure_blocks_download_and_preserves_baked_binaries() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let bin_dir = dir.path().join("usr/local/bin");
        let lib_dir = dir.path().join("usr/local/lib");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let baked = b"baked-llama";
        fs::write(bin_dir.join("cozy-llama"), baked).unwrap();
        let sha = "b".repeat(64);
        let manifest_json = make_manifest_json("x86_64-unknown-linux-gnu", &sha, &sha, &sha);

        let base = "https://example.invalid/strassen-rc-dev";
        let transport = MockTransport::new();
        transport.set_text(format!("{base}/{MANIFEST_ASSET}"), Ok(Some(manifest_json)));
        transport.set_text(
            format!("{base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("not-a-valid-sigstore-bundle\n".into())),
        );

        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir.clone(), lib_dir);
        let pinned = release::strassen_rc_dev_dir();
        let err = sync_strassen_with(
            base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
            &[],
            &paths,
            &transport,
            |manifest, bundles_url, lines| {
                release::strassen_rc_dev_manifest(manifest, bundles_url, lines)
                    .map_err(|e| AutoUpdateError::new(e.code, e.message))
            },
            |_item, _libs| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, "unattested");
        assert!(transport.downloads().is_empty(), "must never download unattested binaries");
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), baked);
    }

    #[test]
    fn rc_channel_gating_rules() {
        // Never runs on local machines, even on -dev or -rc versions.
        assert!(!should_autoupdate_on_boot(false, "0.29.0-dev+g12345678"));
        assert!(!should_autoupdate_on_boot(false, "0.29.0-rc.1"));

        // Runs on rented pods on -dev or -rc versions automatically.
        assert!(should_autoupdate_on_boot(true, "0.29.0-dev+g12345678"));
        assert!(should_autoupdate_on_boot(true, "0.29.0-rc.1"));
        assert!(should_autoupdate_on_boot(true, "0.29.0+dev.g12345678"));

        // Stable production release does NOT auto-update (`cl-1380`: no dev/env opt-in).
        assert!(!should_autoupdate_on_boot(true, "0.29.0"));

        // Minor extraction for rc-<x.y.z>.
        assert_eq!(rc_minor_from_version("0.29.0-dev+g12345678").as_deref(), Some("0.29.0"));
        assert_eq!(rc_minor_from_version("0.29.3-rc.1").as_deref(), Some("0.29.0"));
        assert_eq!(rc_minor_from_version("0.29.0"), None);
    }

    #[test]
    fn atomic_swap_replaces_sidecar_binaries_in_place_including_flat_usr_local_lib() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let bin_dir = dir.path().join("usr/local/bin");
        let lib_dir = dir.path().join("usr/local/lib");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        fs::write(lib_dir.join("libvarena.so"), b"old-var").unwrap();
        fs::write(bin_dir.join("cozy-llama"), b"old-llm").unwrap();

        let new_rt = b"ignored-rt-bytes";
        let new_var = b"new-var-bytes";
        let new_llm = b"new-llm-bytes";
        let manifest_json = make_manifest_json(
            "x86_64-unknown-linux-gnu",
            &sha256_bytes(new_rt),
            &sha256_bytes(new_var),
            &sha256_bytes(new_llm),
        );

        let base = "https://example.invalid/strassen-rc-dev";
        let transport = MockTransport::new();
        transport.set_text(format!("{base}/{MANIFEST_ASSET}"), Ok(Some(manifest_json)));
        transport.set_text(
            format!("{base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"mock\":\"bundle\"}\n".into())),
        );
        transport.set_blob(
            "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev/libvarena-abcdef12-linux-x86_64.so",
            new_var.to_vec(),
        );
        transport.set_blob(
            "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev/cozy-llama-abcdef12-linux-x86_64",
            new_llm.to_vec(),
        );

        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir.clone(), lib_dir.clone());
        let pinned = release::strassen_rc_dev_dir();
        let report = sync_strassen_with(
            base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
            &[],
            &paths,
            &transport,
            |_m, _u, _l| Ok("mock".into()),
            |_item, _libs| Ok(()),
        )
        .unwrap();

        assert_eq!(report.updated, vec!["cozy-llama", "libvarena.so"]);
        assert!(report.skipped.is_empty());
        assert!(!bin_dir.join("cozy-runtime").exists());
        assert_eq!(fs::read(lib_dir.join("libvarena.so")).unwrap(), new_var);
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), new_llm);
    }

    #[test]
    fn validator_refusal_blocks_swap_and_cleans_staging() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let bin_dir = dir.path().join("usr/local/bin");
        let lib_dir = dir.path().join("usr/local/lib");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let unused_rt = b"unused-rt";
        let same_var = b"same-var";
        let baked_llm = b"baked-llm-original";
        let new_llm = b"broken-elf-llm";
        fs::write(lib_dir.join("libvarena.so"), same_var).unwrap();
        fs::write(bin_dir.join("cozy-llama"), baked_llm).unwrap();

        let manifest_json = make_manifest_json(
            "x86_64-unknown-linux-gnu",
            &sha256_bytes(unused_rt),
            &sha256_bytes(same_var),
            &sha256_bytes(new_llm),
        );
        let base = "https://example.invalid/strassen-rc-dev";
        let transport = MockTransport::new();
        transport.set_text(format!("{base}/{MANIFEST_ASSET}"), Ok(Some(manifest_json)));
        transport.set_text(
            format!("{base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"mock\":\"bundle\"}\n".into())),
        );
        transport.set_blob(
            "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev/cozy-llama-abcdef12-linux-x86_64",
            new_llm.to_vec(),
        );

        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir.clone(), lib_dir);
        let pinned = release::strassen_rc_dev_dir();
        let err = sync_strassen_with(
            base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
            &[],
            &paths,
            &transport,
            |_m, _u, _l| Ok("mock".into()),
            |item, _libs| {
                Err(AutoUpdateError::new(
                    "binary_incompatible",
                    format!("{}: mock version probe failed", item.name),
                ))
            },
        )
        .unwrap_err();
        assert_eq!(err.code, "binary_incompatible");
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), baked_llm);
        // Staging directory must have been cleaned up on Drop.
        let update_dir = paths.update("");
        if update_dir.is_dir() {
            let leftover = fs::read_dir(&update_dir)
                .unwrap()
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with("strassen-rc-dev-staging-"))
                .count();
            assert_eq!(leftover, 0, "staging directory leaked after validator error");
        }
    }

    #[test]
    fn mid_batch_swap_error_rolls_back_already_swapped_binaries() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let bin_dir = dir.path().join("usr/local/bin");
        let lib_dir = dir.path().join("usr/local/lib");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let unused_runtime = b"unused-runtime";
        let baked_llama = b"baked-cozy-llama";
        let baked_varena = b"baked-libvarena";
        fs::write(bin_dir.join("cozy-llama"), baked_llama).unwrap();
        fs::write(lib_dir.join("libvarena.so"), baked_varena).unwrap();

        let new_llama = b"new-cozy-llama";
        let new_varena = b"new-libvarena";
        let manifest_json = make_manifest_json(
            "x86_64-unknown-linux-gnu",
            &sha256_bytes(unused_runtime),
            &sha256_bytes(new_varena),
            &sha256_bytes(new_llama),
        );
        let base = "https://example.invalid/strassen-rc-dev";
        let transport = MockTransport::new();
        transport.set_text(format!("{base}/{MANIFEST_ASSET}"), Ok(Some(manifest_json)));
        transport.set_text(
            format!("{base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"mock\":\"bundle\"}\n".into())),
        );
        transport.set_blob(
            "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev/cozy-llama-abcdef12-linux-x86_64",
            new_llama.to_vec(),
        );
        transport.set_blob(
            "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev/libvarena-abcdef12-linux-x86_64.so",
            new_varena.to_vec(),
        );

        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir.clone(), lib_dir.clone());
        let pinned = release::strassen_rc_dev_dir();
        // Remove the staged `libvarena.so` file right after validation so `cozy-llama` (sorted
        // first) swaps on disk, `libvarena.so` fails mid-batch, and rollback restores `cozy-llama`!
        let err = sync_strassen_with(
            base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
            &[],
            &paths,
            &transport,
            |_m, _u, _l| Ok("mock".into()),
            |item, _libs| {
                if item.name == "libvarena.so" {
                    fs::remove_file(&item.staged).unwrap();
                }
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(err.code, "swap_failed");
        // Both `cozy-llama` (already swapped before error) and `libvarena.so` MUST hold original bytes!
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), baked_llama);
        assert_eq!(fs::read(lib_dir.join("libvarena.so")).unwrap(), baked_varena);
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
            "sdk_before": null,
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
            "sdk_before": null,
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
    fn multi_call_mode_skips_standalone_cozy_runtime_and_syncs_only_sidecars() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let bin_dir = dir.path().join("usr/local/bin");
        let lib_dir = dir.path().join("usr/local/lib");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let old_varena = b"old-varena";
        let new_varena = b"new-varena-rc-dev";
        let same_llama = b"same-cozy-llama";
        let new_runtime = b"unused-standalone-cozy-runtime";

        fs::write(lib_dir.join("libvarena.so"), old_varena).unwrap();
        fs::write(bin_dir.join("cozy-llama"), same_llama).unwrap();

        let manifest_json = make_manifest_json(
            "x86_64-unknown-linux-gnu",
            &sha256_bytes(new_runtime),
            &sha256_bytes(new_varena),
            &sha256_bytes(same_llama),
        );
        let paths = Paths::new(&engine_dir, dir.path()).with_strassen_dirs(bin_dir.clone(), lib_dir.clone());
        let pinned = release::strassen_rc_dev_dir();
        let manifest = parse_manifest(
            &manifest_json,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
        )
        .unwrap();

        // 1. `diff_binaries` always skips standalone `cozy-runtime` even when absent on disk
        //    (the runtime is embedded in `cozy __cozy_runtime`, cl-1359).
        let mc_plan = diff_binaries(&manifest, &paths, &[]).unwrap();
        assert_eq!(
            mc_plan.changed.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(),
            vec!["libvarena.so"]
        );
        assert_eq!(mc_plan.up_to_date, vec!["cozy-llama"]);

        // 2. `sync_strassen_with` downloads & swaps ONLY `libvarena.so` and
        //    never fetches or writes standalone `cozy-runtime`.
        let base = "https://example.invalid/strassen-rc-dev";
        let transport = MockTransport::new();
        transport.set_text(format!("{base}/{MANIFEST_ASSET}"), Ok(Some(manifest_json)));
        transport.set_text(
            format!("{base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"mock\":\"bundle\"}\n".into())),
        );
        transport.set_blob(
            "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev/libvarena-abcdef12-linux-x86_64.so",
            new_varena.to_vec(),
        );
        transport.set_blob(
            "https://github.com/cozy-creator/cozy-creator/releases/download/strassen-rc-dev/cozy-runtime-abcdef12-linux-x86_64",
            new_runtime.to_vec(),
        );

        let mc_report = sync_strassen_with(
            base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
            &[],
            &paths,
            &transport,
            |_m, _u, _l| Ok("mock".into()),
            |_item, _libs| Ok(()),
        )
        .unwrap();
        assert_eq!(mc_report.updated, vec!["libvarena.so"]);
        assert_eq!(mc_report.skipped, vec!["cozy-llama"]);
        assert!(!bin_dir.join("cozy-runtime").exists());
        assert_eq!(fs::read(lib_dir.join("libvarena.so")).unwrap(), new_varena);
        assert_eq!(transport.downloads().len(), 1);
        assert!(transport.downloads()[0].contains("libvarena-abcdef12"));
    }

    #[test]
    fn per_sm_sidecars_filter_to_detected_gpus_and_reject_abi_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let bin_dir = dir.path().join("usr/local/bin");
        let lib_dir = dir.path().join("usr/local/lib/cozy/strassen");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let same_llama = b"same-llama";
        let old_sm90 = b"baked-abi-v0-sm90";
        let new_sm90 = b"new-abi-v1-sm90";
        let unused_sm89 = b"unused-sm89";
        fs::write(bin_dir.join("cozy-llama"), same_llama).unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm90.so"), old_sm90).unwrap();

        let pinned = release::strassen_rc_dev_dir();
        let manifest_json = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "rc_branch": "rc/0.29.0",
            "commit": "abcdef1234567890abcdef1234567890abcdef12",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "cozy-llama": {
                    "sha256": sha256_bytes(same_llama),
                    "url": format!("{pinned}/cozy-llama-abcdef12-linux-x86_64"),
                    "kind": "executable"
                },
                "libstrassen_kernels_sm89.so": {
                    "sha256": sha256_bytes(unused_sm89),
                    "url": format!("{pinned}/libstrassen_kernels_sm89-abcdef12-linux-x86_64.so"),
                    "kind": "library"
                },
                "libstrassen_kernels_sm90.so": {
                    "sha256": sha256_bytes(new_sm90),
                    "url": format!("{pinned}/libstrassen_kernels_sm90-abcdef12-linux-x86_64.so"),
                    "kind": "library"
                }
            }
        })
        .to_string();

        let base = "https://example.invalid/strassen-rc-dev";
        let transport = MockTransport::new();
        transport.set_text(format!("{base}/{MANIFEST_ASSET}"), Ok(Some(manifest_json.clone())));
        transport.set_text(
            format!("{base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"mock\":\"bundle\"}\n".into())),
        );
        transport.set_blob(
            format!("{pinned}/libstrassen_kernels_sm90-abcdef12-linux-x86_64.so"),
            new_sm90.to_vec(),
        );

        let paths = Paths::new(&engine_dir, dir.path())
            .with_strassen_dirs(bin_dir.clone(), lib_dir.clone());
        let detected = vec!["libstrassen_kernels_sm90.so".to_owned()];

        // 1. ABI validation failure blocks swap and preserves baked sm90 sidecar.
        let err = sync_strassen_with(
            base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
            &detected,
            &paths,
            &transport,
            |_m, _u, _l| Ok("mock".into()),
            |item, _libs| {
                Err(AutoUpdateError::new(
                    "sidecar_abi_mismatch",
                    format!("{}: missing cozy_kernels_abi_version", item.name),
                ))
            },
        )
        .unwrap_err();
        assert_eq!(err.code, "sidecar_abi_mismatch");
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap(),
            old_sm90
        );

        // 2. Passing ABI validation downloads and swaps ONLY sm90, skipping sm89 completely.
        let ok_transport = MockTransport::new();
        ok_transport.set_text(format!("{base}/{MANIFEST_ASSET}"), Ok(Some(manifest_json)));
        ok_transport.set_text(
            format!("{base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"mock\":\"bundle\"}\n".into())),
        );
        ok_transport.set_blob(
            format!("{pinned}/libstrassen_kernels_sm90-abcdef12-linux-x86_64.so"),
            new_sm90.to_vec(),
        );
        let report = sync_strassen_with(
            base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
            &detected,
            &paths,
            &ok_transport,
            |_m, _u, _l| Ok("mock".into()),
            |_item, _libs| Ok(()),
        )
        .unwrap();
        assert_eq!(report.updated, vec!["libstrassen_kernels_sm90.so"]);
        assert_eq!(report.skipped, vec!["cozy-llama"]);
        assert_eq!(ok_transport.downloads().len(), 1);
        assert!(ok_transport.downloads()[0].contains("sm90"));
        assert!(!lib_dir.join("libstrassen_kernels_sm89.so").exists());
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap(),
            new_sm90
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
            &launch_path,
            &paths,
            &updates,
            &transport,
            real_verify_sums,
            real_verify_build,
            super::super::binary::check,
            |_, _, _| Ok(()),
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
            &launch_path,
            &paths,
            &updates,
            &transport,
            real_verify_sums,
            real_verify_build,
            super::super::binary::check,
            |_, _, _| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, "unattested");
        assert!(transport.downloads().is_empty());

        // 3. Even if SHA256SUMS verified, missing per-file `<asset>.sigstore.jsonl` -> refused with `unattested`.
        let err = sync_cozy_on_boot_with(
            base,
            "0.29.0",
            "linux/x86_64",
            &launch_path,
            &paths,
            &updates,
            &transport,
            |_rc, _s, _u, _l| Ok("mock-sums".into()),
            real_verify_build,
            super::super::binary::check,
            |_, _, _| Ok(()),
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
            &launch_path,
            &paths,
            &updates,
            &transport,
            |_rc, _s, _u, _l| Ok("mock-sums".into()),
            real_verify_build,
            super::super::binary::check,
            |_, _, _| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, "unattested");
        assert!(transport.downloads().is_empty());
        assert_eq!(fs::read(&launch_path).unwrap(), b"baked-cozy");
    }

    #[test]
    fn incompatible_cozy_llama_does_not_block_valid_cuda_sidecar_swap() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let bin_dir = dir.path().join("usr/local/bin");
        let lib_dir = dir.path().join("usr/local/lib");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let baked_llama = b"baked-cozy-llama";
        let old_sm90 = b"stale-sm90";
        let bad_llama = b"incompatible-cozy-llama";
        let good_sm90 = b"valid-abi-v1-sm90";
        fs::write(bin_dir.join("cozy-llama"), baked_llama).unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm90.so"), old_sm90).unwrap();

        let pinned = release::strassen_rc_dev_dir();
        let manifest_json = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "rc_branch": "rc/0.29.0",
            "commit": "abcdef1234567890",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "cozy-llama": {
                    "sha256": sha256_bytes(bad_llama),
                    "url": format!("{pinned}/cozy-llama-abcdef12-linux-x86_64"),
                    "kind": "executable"
                },
                "libstrassen_kernels_sm90.so": {
                    "sha256": sha256_bytes(good_sm90),
                    "url": format!("{pinned}/libstrassen_kernels_sm90-abcdef12-linux-x86_64.so"),
                    "kind": "library"
                }
            }
        })
        .to_string();

        let base = "https://example.invalid/strassen-rc-dev";
        let transport = MockTransport::new();
        transport.set_text(format!("{base}/{MANIFEST_ASSET}"), Ok(Some(manifest_json)));
        transport.set_text(
            format!("{base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"mock\":\"bundle\"}\n".into())),
        );
        transport.set_blob(
            format!("{pinned}/cozy-llama-abcdef12-linux-x86_64"),
            bad_llama.to_vec(),
        );
        transport.set_blob(
            format!("{pinned}/libstrassen_kernels_sm90-abcdef12-linux-x86_64.so"),
            good_sm90.to_vec(),
        );

        let paths = Paths::new(&engine_dir, dir.path())
            .with_strassen_dirs(bin_dir.clone(), lib_dir.clone());
        let report = sync_strassen_with(
            base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
            &["libstrassen_kernels_sm90.so".to_owned()],
            &paths,
            &transport,
            |_m, _u, _l| Ok("mock".into()),
            |item, _libs| {
                if item.name == "cozy-llama" {
                    Err(AutoUpdateError::new(
                        "binary_incompatible",
                        "cozy-llama: unexpected argument '--self-check'",
                    ))
                } else {
                    Ok(())
                }
            },
        )
        .expect("valid SM90 sidecar must still install even when cozy-llama fails validation");

        assert_eq!(report.updated, vec!["libstrassen_kernels_sm90.so"]);
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap(),
            good_sm90
        );
        assert_eq!(
            fs::read(bin_dir.join("cozy-llama")).unwrap(),
            baked_llama,
            "failing cozy-llama must be skipped without overwriting the existing binary"
        );
    }

    #[test]
    fn manifest_parses_optional_sidecar_abi_version() {
        let sha = "c".repeat(64);
        let pinned = release::strassen_rc_dev_dir();

        let with_abi = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "rc_branch": "rc/0.29.0",
            "target": "x86_64-unknown-linux-gnu",
            "sidecar_abi_version": 2,
            "binaries": {
                "libstrassen_kernels_sm90.so": {
                    "sha256": sha,
                    "url": format!("{pinned}/libstrassen_kernels_sm90-deadbeef-linux-x86_64.so"),
                    "kind": "library"
                }
            }
        })
        .to_string();
        let parsed = parse_manifest(
            &with_abi,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
        )
        .unwrap();
        assert_eq!(parsed.sidecar_abi_version, Some(2));

        let without_abi = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "rc_branch": "rc/0.29.0",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "libstrassen_kernels_sm90.so": {
                    "sha256": sha,
                    "url": format!("{pinned}/libstrassen_kernels_sm90-deadbeef-linux-x86_64.so"),
                    "kind": "library"
                }
            }
        })
        .to_string();
        let parsed_legacy = parse_manifest(
            &without_abi,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
        )
        .unwrap();
        assert_eq!(parsed_legacy.sidecar_abi_version, None);
    }

    #[test]
    fn sync_strassen_refuses_cozy_llama_downgrade_while_allowing_matched_sidecars() {
        use super::super::binary::{check_cozy_llama_replacement_with, CozyLlamaCheck};

        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let bin_dir = dir.path().join("usr/local/bin");
        let lib_dir = dir.path().join("usr/local/lib/cozy/strassen");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let modern_llama = b"modern-self-check-cozy-llama-6.4mb";
        let legacy_llama = b"older-legacy-cozy-llama-3.9mb";
        let old_sm90 = b"stale-v1-sm90";
        let new_sm90 = b"fresh-v2-sm90";
        fs::write(bin_dir.join("cozy-llama"), modern_llama).unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm90.so"), old_sm90).unwrap();

        let pinned = release::strassen_rc_dev_dir();
        let manifest_only_llama = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "rc_branch": "rc/0.29.0",
            "commit": "abcdef1234567890",
            "target": "x86_64-unknown-linux-gnu",
            "sidecar_abi_version": 2,
            "binaries": {
                "cozy-llama": {
                    "sha256": sha256_bytes(legacy_llama),
                    "url": format!("{pinned}/cozy-llama-old12345-linux-x86_64"),
                    "kind": "executable"
                }
            }
        })
        .to_string();

        let base = "https://example.invalid/strassen-rc-dev";
        let paths = Paths::new(&engine_dir, dir.path())
            .with_strassen_dirs(bin_dir.clone(), lib_dir.clone());

        let anti_downgrade_validator = |item: &StrassenSwapItem, _libs: &[&Path]| {
            if item.name == "cozy-llama" {
                check_cozy_llama_replacement_with(
                    &item.staged,
                    Some(&item.target),
                    |p| {
                        let bytes = fs::read(p).unwrap();
                        if bytes == modern_llama {
                            Ok(CozyLlamaCheck::SelfCheck("ok".into()))
                        } else {
                            Ok(CozyLlamaCheck::LegacyVersionOnly("cozy-llama 0.29.0".into()))
                        }
                    },
                    |p| {
                        let bytes = fs::read(p).unwrap();
                        if bytes == modern_llama {
                            Ok(CozyLlamaCheck::SelfCheck("ok".into()))
                        } else {
                            Ok(CozyLlamaCheck::LegacyVersionOnly("cozy-llama 0.29.0".into()))
                        }
                    },
                )
                .map(drop)
                .map_err(|err| AutoUpdateError::new(err.code(), err.message()))
            } else {
                Ok(())
            }
        };

        // 1. Sole candidate is an older legacy cozy-llama -> refused with `llama_downgrade_refused`,
        //    preserving the installed modern cozy-llama untouched!
        let t1 = MockTransport::new();
        t1.set_text(format!("{base}/{MANIFEST_ASSET}"), Ok(Some(manifest_only_llama)));
        t1.set_text(
            format!("{base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"mock\":\"bundle\"}\n".into())),
        );
        t1.set_blob(
            format!("{pinned}/cozy-llama-old12345-linux-x86_64"),
            legacy_llama.to_vec(),
        );
        let err = sync_strassen_with(
            base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
            &[],
            &paths,
            &t1,
            |_m, _u, _l| Ok("mock".into()),
            anti_downgrade_validator,
        )
        .unwrap_err();
        assert_eq!(err.code, "llama_downgrade_refused");
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), modern_llama);

        // 2. Manifest contains BOTH older legacy cozy-llama AND valid v2 sm90 sidecar ->
        //    refuses cozy-llama downgrade while STILL installing v2 sm90 sidecar!
        let manifest_both = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "rc_branch": "rc/0.29.0",
            "commit": "abcdef1234567890",
            "target": "x86_64-unknown-linux-gnu",
            "sidecar_abi_version": 2,
            "binaries": {
                "cozy-llama": {
                    "sha256": sha256_bytes(legacy_llama),
                    "url": format!("{pinned}/cozy-llama-old12345-linux-x86_64"),
                    "kind": "executable"
                },
                "libstrassen_kernels_sm90.so": {
                    "sha256": sha256_bytes(new_sm90),
                    "url": format!("{pinned}/libstrassen_kernels_sm90-abcdef12-linux-x86_64.so"),
                    "kind": "library"
                }
            }
        })
        .to_string();
        let t2 = MockTransport::new();
        t2.set_text(format!("{base}/{MANIFEST_ASSET}"), Ok(Some(manifest_both)));
        t2.set_text(
            format!("{base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"mock\":\"bundle\"}\n".into())),
        );
        t2.set_blob(
            format!("{pinned}/cozy-llama-old12345-linux-x86_64"),
            legacy_llama.to_vec(),
        );
        t2.set_blob(
            format!("{pinned}/libstrassen_kernels_sm90-abcdef12-linux-x86_64.so"),
            new_sm90.to_vec(),
        );
        let report = sync_strassen_with(
            base,
            "x86_64-unknown-linux-gnu",
            Some("0.29.0"),
            Some(&pinned),
            false,
            &["libstrassen_kernels_sm90.so".to_owned()],
            &paths,
            &t2,
            |_m, _u, _l| Ok("mock".into()),
            anti_downgrade_validator,
        )
        .expect("v2 sidecar must still install when cozy-llama downgrade is refused");
        assert_eq!(report.updated, vec!["libstrassen_kernels_sm90.so"]);
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), modern_llama);
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap(),
            new_sm90
        );
    }

    #[test]
    fn sync_cozy_on_boot_refuses_sidecar_abi_skew_and_accepts_matched_upgrades() {
        let dir = tempfile::tempdir().unwrap();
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
        let baked_cozy = b"baked-v1-cozy";
        let candidate_cozy = b"candidate-v2-cozy";
        let v1_sidecar = b"sidecar-abi-v1";
        let v2_sidecar = b"sidecar-abi-v2";
        fs::write(&launch_path, baked_cozy).unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm90.so"), v1_sidecar).unwrap();

        let rc_base = "https://example.invalid/rc-0.29.0";
        let strassen_base = "https://example.invalid/strassen-rc-dev";
        let pinned = release::strassen_rc_dev_dir();
        let candidate_version = "0.29.0-dev+gdeadbeef";
        let asset = format!("cozy-{candidate_version}-linux-x86_64");
        let sums = format!("{}  {asset}\n", sha256_bytes(candidate_cozy));

        let setup_rc_transport = |strassen_manifest: Option<String>, sidecar_blob: Option<(&str, &[u8])>| {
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
            if let Some(m) = strassen_manifest {
                t.set_text(format!("{strassen_base}/{MANIFEST_ASSET}"), Ok(Some(m)));
                t.set_text(
                    format!("{strassen_base}/{MANIFEST_BUNDLES_ASSET}"),
                    Ok(Some("{\"mock\":\"strassen\"}\n".into())),
                );
            }
            if let Some((url, bytes)) = sidecar_blob {
                t.set_blob(url, bytes.to_vec());
            }
            t
        };

        let probe_v2_sidecar = |_cozy: &Path, sidecar: &Path, _libs: &[&Path]| {
            if fs::read(sidecar).unwrap_or_default() == v2_sidecar {
                Ok(())
            } else {
                Err(
                    "sidecar is missing required `kernel_table` export (expected v2)".into(),
                )
            }
        };

        // 1. Installed v1 sidecar + strassen-rc-dev manifest still at ABI v1 ->
        //    refused with `sidecar_abi_mismatch` WITHOUT downloading the sidecar; baked cozy stays!
        let v1_manifest = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "rc_branch": "rc/0.29.0",
            "target": "x86_64-unknown-linux-gnu",
            "sidecar_abi_version": 1,
            "binaries": {
                "libstrassen_kernels_sm90.so": {
                    "sha256": sha256_bytes(v1_sidecar),
                    "url": format!("{pinned}/libstrassen_kernels_sm90-11111111-linux-x86_64.so"),
                    "kind": "library"
                }
            }
        })
        .to_string();
        let t1 = setup_rc_transport(Some(v1_manifest), None);
        let err = sync_cozy_on_boot_with(
            rc_base,
            "0.29.0",
            "linux/x86_64",
            &launch_path,
            &paths,
            &updates,
            &t1,
            |_, _, _, _| Ok("mock".into()),
            |_, _, _, _| Ok("mock".into()),
            |_| Ok(candidate_version.to_owned()),
            |staged, ver, staging_dir| {
                verify_cozy_sidecar_compat_with(
                    staged,
                    ver,
                    "0.29.0",
                    strassen_base,
                    "x86_64-unknown-linux-gnu",
                    Some(&pinned),
                    false,
                    false,
                    &paths,
                    staging_dir,
                    &t1,
                    |_, _, _| Ok("mock".into()),
                    |_| Some(2),
                    probe_v2_sidecar,
                )
            },
        )
        .unwrap_err();
        assert_eq!(err.code, "sidecar_abi_mismatch");
        assert!(err.message.contains("sidecar ABI v1"));
        assert_eq!(
            t1.downloads().len(),
            1,
            "must short-circuit on manifest sidecar_abi_version mismatch without downloading sidecar"
        );
        assert_eq!(fs::read(&launch_path).unwrap(), baked_cozy);

        // 2. Installed v1 sidecar + manual `--strassen` override active ->
        //    refused with `sidecar_abi_mismatch` so manual sidecars are never broken.
        let t_manual = setup_rc_transport(None, None);
        let err = sync_cozy_on_boot_with(
            rc_base,
            "0.29.0",
            "linux/x86_64",
            &launch_path,
            &paths,
            &updates,
            &t_manual,
            |_, _, _, _| Ok("mock".into()),
            |_, _, _, _| Ok("mock".into()),
            |_| Ok(candidate_version.to_owned()),
            |staged, ver, staging_dir| {
                verify_cozy_sidecar_compat_with(
                    staged,
                    ver,
                    "0.29.0",
                    strassen_base,
                    "x86_64-unknown-linux-gnu",
                    Some(&pinned),
                    false,
                    true,
                    &paths,
                    staging_dir,
                    &t_manual,
                    |_, _, _| Ok("mock".into()),
                    |_| Some(2),
                    probe_v2_sidecar,
                )
            },
        )
        .unwrap_err();
        assert_eq!(err.code, "sidecar_abi_mismatch");
        assert!(err.message.contains("manual --strassen override"));
        assert_eq!(fs::read(&launch_path).unwrap(), baked_cozy);

        // 3. Installed v1 sidecar + strassen-rc-dev manifest has matching ABI v2 sidecar
        //    that passes candidate cozy's probe -> ACCEPTED and swaps cozy cleanly!
        let v2_sidecar_url = format!("{pinned}/libstrassen_kernels_sm90-22222222-linux-x86_64.so");
        let v2_manifest = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "rc_branch": "rc/0.29.0",
            "target": "x86_64-unknown-linux-gnu",
            "sidecar_abi_version": 2,
            "binaries": {
                "libstrassen_kernels_sm90.so": {
                    "sha256": sha256_bytes(v2_sidecar),
                    "url": v2_sidecar_url,
                    "kind": "library"
                }
            }
        })
        .to_string();
        let t2 = setup_rc_transport(Some(v2_manifest), Some((&v2_sidecar_url, v2_sidecar)));
        let swapped = sync_cozy_on_boot_with(
            rc_base,
            "0.29.0",
            "linux/x86_64",
            &launch_path,
            &paths,
            &updates,
            &t2,
            |_, _, _, _| Ok("mock".into()),
            |_, _, _, _| Ok("mock".into()),
            |_| Ok(candidate_version.to_owned()),
            |staged, ver, staging_dir| {
                verify_cozy_sidecar_compat_with(
                    staged,
                    ver,
                    "0.29.0",
                    strassen_base,
                    "x86_64-unknown-linux-gnu",
                    Some(&pinned),
                    false,
                    false,
                    &paths,
                    staging_dir,
                    &t2,
                    |_, _, _| Ok("mock".into()),
                    |_| Some(2),
                    probe_v2_sidecar,
                )
            },
        )
        .expect("matched v2 sidecar in strassen-rc-dev must allow cozy boot swap");
        assert_eq!(swapped.as_deref(), Some(candidate_version));
        assert_eq!(fs::read(&launch_path).unwrap(), candidate_cozy);

        // 4. Fast path: installed sidecar ALREADY matches v2 -> allows swap with ZERO
        //    strassen-rc-dev network traffic!
        let dir_fast = tempfile::tempdir().unwrap();
        let engine_fast = dir_fast.path().join("engine");
        let bin_fast = dir_fast.path().join("usr/local/bin");
        let lib_fast = dir_fast.path().join("usr/local/lib/cozy/strassen");
        fs::create_dir_all(&engine_fast).unwrap();
        fs::create_dir_all(&bin_fast).unwrap();
        fs::create_dir_all(&lib_fast).unwrap();
        let paths_fast = Paths::new(&engine_fast, dir_fast.path())
            .with_strassen_dirs(bin_fast.clone(), lib_fast.clone());
        let store_fast = crate::storage::open(&dir_fast.path().join("store")).unwrap();
        let exec_fast = crate::execution::Engine::open(&engine_fast, store_fast).unwrap();
        let updates_fast = Updates::open(paths_fast.clone(), exec_fast, None, None).unwrap();
        let launch_fast = bin_fast.join("cozy");
        fs::write(&launch_fast, baked_cozy).unwrap();
        fs::write(lib_fast.join("libstrassen_kernels_sm90.so"), v2_sidecar).unwrap();

        let t_fast = setup_rc_transport(None, None);
        let swapped_fast = sync_cozy_on_boot_with(
            rc_base,
            "0.29.0",
            "linux/x86_64",
            &launch_fast,
            &paths_fast,
            &updates_fast,
            &t_fast,
            |_, _, _, _| Ok("mock".into()),
            |_, _, _, _| Ok("mock".into()),
            |_| Ok(candidate_version.to_owned()),
            |staged, ver, staging_dir| {
                verify_cozy_sidecar_compat_with(
                    staged,
                    ver,
                    "0.29.0",
                    strassen_base,
                    "x86_64-unknown-linux-gnu",
                    Some(&pinned),
                    false,
                    false,
                    &paths_fast,
                    staging_dir,
                    &t_fast,
                    |_, _, _| panic!("fast path must not touch strassen-rc-dev manifest"),
                    |_| Some(2),
                    probe_v2_sidecar,
                )
            },
        )
        .expect("already-matched installed v2 sidecar must allow swap via fast path");
        assert_eq!(swapped_fast.as_deref(), Some(candidate_version));
        assert_eq!(t_fast.downloads().len(), 1);
        assert_eq!(fs::read(&launch_fast).unwrap(), candidate_cozy);
    }

    #[test]
    fn machine_update_abi_guard_short_circuits_and_stages_atomic_co_update() {
        let dir = tempfile::tempdir().unwrap();
        let engine_dir = dir.path().join("engine");
        let bin_dir = dir.path().join("usr/local/bin");
        let lib_dir = dir.path().join("usr/local/lib/cozy/strassen");
        fs::create_dir_all(&engine_dir).unwrap();
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();

        let paths = Paths::new(&engine_dir, dir.path())
            .with_strassen_dirs(bin_dir.clone(), lib_dir.clone());
        let candidate_cozy = bin_dir.join("cozy-candidate");
        fs::write(&candidate_cozy, b"candidate-v2-cozy").unwrap();

        let v1_sidecar = b"sidecar-abi-v1-sm86";
        let v1_rebuild = b"sidecar-abi-v1-sm86-rebuild";
        let v2_sidecar = b"sidecar-abi-v2-sm86";
        let installed = lib_dir.join("libstrassen_kernels_sm86.so");
        fs::write(&installed, v1_sidecar).unwrap();

        let candidate_ver = "0.29.0-dev+gc0d15309";
        let rc_dev_base = "https://example.invalid/strassen-rc-dev";
        let pinned = release::strassen_rc_dev_dir();
        let detected = vec!["libstrassen_kernels_sm86.so".to_owned()];

        let v2_probe = |_exe: &Path, sidecar: &Path, _libs: &[&Path]| -> Result<(), String> {
            let bytes = fs::read(sidecar).map_err(|e| e.to_string())?;
            if bytes.starts_with(b"sidecar-abi-v2-") {
                Ok(())
            } else {
                Err(format!(
                    "sidecar {} is missing required `kernel_table` export (expected v2)",
                    sidecar.display()
                ))
            }
        };

        let make_manifest = |commit: &str, abi: Option<u32>, bytes: &[u8], file: &str| {
            let mut obj = serde_json::json!({
                "schema_version": 1,
                "channel": "strassen-rc-dev",
                "rc_branch": "rc/0.29.0",
                "commit": commit,
                "target": "x86_64-unknown-linux-gnu",
                "binaries": {
                    "libstrassen_kernels_sm86.so": {
                        "sha256": sha256_bytes(bytes),
                        "url": format!("{pinned}/{file}"),
                        "kind": "library"
                    }
                }
            });
            if let Some(v) = abi {
                obj["sidecar_abi_version"] = serde_json::json!(v);
            }
            obj.to_string()
        };

        // 1. Manifest `sidecar_abi_version: 1` short-circuits with ZERO binary download.
        let t_abi1 = MockTransport::new();
        t_abi1.set_text(
            format!("{rc_dev_base}/{MANIFEST_ASSET}"),
            Ok(Some(make_manifest(
                "0efc56fd12345678",
                Some(1),
                v1_rebuild,
                "libstrassen_kernels_sm86-0efc56fd-linux-x86_64.so",
            ))),
        );
        t_abi1.set_text(
            format!("{rc_dev_base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"mock\":\"manifest\"}\n".into())),
        );
        let err = ensure_candidate_engine_sidecar_abi_with(
            &candidate_cozy,
            candidate_ver,
            &detected,
            std::slice::from_ref(&lib_dir),
            Some(&lib_dir),
            false,
            Some("0.29.0"),
            rc_dev_base,
            "x86_64-unknown-linux-gnu",
            Some(&pinned),
            false,
            &paths,
            &t_abi1,
            |_m, _u, _l| Ok("mock".into()),
            |_| Some(2),
            v2_probe,
            |_| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, "sidecar_abi_mismatch");
        assert!(err.message.contains("sidecar ABI v1"));
        assert!(t_abi1.downloads().is_empty());

        // 2. Manual `--strassen` override refuses without fetching manifest.
        let err = ensure_candidate_engine_sidecar_abi_with(
            &candidate_cozy,
            candidate_ver,
            &detected,
            std::slice::from_ref(&lib_dir),
            Some(&lib_dir),
            true,
            Some("0.29.0"),
            rc_dev_base,
            "x86_64-unknown-linux-gnu",
            Some(&pinned),
            false,
            &paths,
            &MockTransport::new(),
            |_m, _u, _l| panic!("must not fetch manifest under manual --strassen override"),
            |_| Some(2),
            v2_probe,
            |_| Ok(()),
        )
        .unwrap_err();
        assert_eq!(err.code, "sidecar_abi_mismatch");
        assert!(err.message.contains("manual --strassen override"));

        // 3. Matching v2 sidecar is staged for atomic swap, then staging dir is cleaned on Drop.
        let t_v2 = MockTransport::new();
        t_v2.set_text(
            format!("{rc_dev_base}/{MANIFEST_ASSET}"),
            Ok(Some(make_manifest(
                "c0d15309abcdef01",
                Some(2),
                v2_sidecar,
                "libstrassen_kernels_sm86-c0d15309-linux-x86_64.so",
            ))),
        );
        t_v2.set_text(
            format!("{rc_dev_base}/{MANIFEST_BUNDLES_ASSET}"),
            Ok(Some("{\"mock\":\"manifest\"}\n".into())),
        );
        t_v2.set_blob(
            format!("{pinned}/libstrassen_kernels_sm86-c0d15309-linux-x86_64.so"),
            v2_sidecar.to_vec(),
        );
        let staged = ensure_candidate_engine_sidecar_abi_with(
            &candidate_cozy,
            candidate_ver,
            &detected,
            std::slice::from_ref(&lib_dir),
            Some(&lib_dir),
            false,
            Some("0.29.0"),
            rc_dev_base,
            "x86_64-unknown-linux-gnu",
            Some(&pinned),
            false,
            &paths,
            &t_v2,
            |_m, _u, _l| Ok("mock".into()),
            |_| Some(2),
            v2_probe,
            |_| Ok(()),
        )
        .expect("matching v2 sidecar must be staged cleanly");
        assert_eq!(staged.items.len(), 1);
        assert_eq!(staged.items[0].name, "libstrassen_kernels_sm86.so");
        assert_eq!(staged.items[0].target, installed);
        let staging_dir = staged.items[0].staged.parent().unwrap().to_path_buf();
        assert!(staging_dir.is_dir());

        let backups = backup_strassen_targets(&staged.items).unwrap();
        swap_strassen_items(&staged.items, &backups).unwrap();
        drop(staged);
        assert!(!staging_dir.exists(), "StagedSidecarsForEngine Drop must remove staging dir");
        assert_eq!(fs::read(&installed).unwrap(), v2_sidecar);

        // 4. Same-ABI fast path succeeds with zero network traffic once v2 is installed.
        let fast = ensure_candidate_engine_sidecar_abi_with(
            &candidate_cozy,
            candidate_ver,
            &detected,
            std::slice::from_ref(&lib_dir),
            Some(&lib_dir),
            false,
            Some("0.29.0"),
            rc_dev_base,
            "x86_64-unknown-linux-gnu",
            Some(&pinned),
            false,
            &paths,
            &MockTransport::new(),
            |_m, _u, _l| panic!("fast path must not touch manifest"),
            |_| Some(2),
            v2_probe,
            |_| Ok(()),
        )
        .unwrap();
        assert!(fast.is_empty());
    }
}
