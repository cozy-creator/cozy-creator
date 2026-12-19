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
    backup_strassen_targets, cleanup_strassen_backups, swap_strassen_items, Paths,
    StrassenSwapItem, Updates,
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

/// Moving `strassen-rc-dev-manifest.json` published by `.github/workflows/strassen-rc-dev.yaml`
/// (`// LEGACY(cr-401)`: manages `cozy-llama` / `libvarena.so` only; kernel sidecars are pinned
/// directly inside every `cozy` binary via `KERNEL_PINS`).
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
        let Some(&(_, expected_kind)) = ALLOWED_BINARIES.iter().find(|(n, _)| *n == name.as_str())
        else {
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

/// Compares each legacy binary (`cozy-llama`, `libvarena.so`) in `manifest` against its installed
/// local file under `paths`, returning only those whose local file is missing or has a different
/// SHA-256 digest (`// LEGACY(cr-401)`). Never touches kernel sidecars.
pub(crate) fn diff_binaries(
    manifest: &StrassenRcManifest,
    paths: &Paths,
) -> Result<DiffPlan, AutoUpdateError> {
    let mut changed = Vec::new();
    let mut up_to_date = Vec::new();
    for (name, entry) in &manifest.binaries {
        if matches!(name.as_str(), "cozy-runtime" | "cozy-runtime.exe") {
            continue;
        }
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
// LEGACY(cr-401): Syncs `cozy-llama` / `libvarena.so` only from `strassen-rc-dev-manifest.json`.
// Never touches per-SM CUDA sidecars or macOS `.metallib`.
#[allow(clippy::too_many_arguments)]
fn sync_strassen_with<V, B>(
    base_url: &str,
    expected_target: &str,
    expected_rc_minor: Option<&str>,
    expected_url_prefix: Option<&str>,
    allow_http_loopback: bool,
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
    let plan = diff_binaries(&manifest, paths)?;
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
    cleanup_strassen_backups(&backups);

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
            Ok(())
        }
    }
}

/// Pinned kernel sidecars staged to swap atomically alongside a candidate `cozy` engine during
/// `cozy machine update` or pod boot auto-update (`cr-404`). Automatically removes its temporary
/// staging directory on drop.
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

/// Pre-drain / pre-swap pinned kernel co-install guard (`cr-404`), working uniformly across **all**
/// channels (stable `v*`, rolling `rc-*`) and platforms (Linux x86_64/aarch64, Windows x86_64,
/// macOS Apple Silicon):
/// 1. CPU-only host (`required_sms.is_empty()`): immediate no-op with zero network calls.
/// 2. Queries `<candidate_exe> __cozy_runtime --print-kernel-pins` to inspect the candidate's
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
        return Ok(StagedSidecarsForEngine::empty());
    }

    let target_dir = install_lib_dir.ok_or_else(|| {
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
        commit: (!report.kernel_input_hash.is_empty()).then_some(report.kernel_input_hash.clone()),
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
        ::api::VERSION,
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

fn api_verify_error(e: ::api::error::Error) -> AutoUpdateError {
    let code = match e.code.as_str() {
        "unattested" => "unattested",
        "rc_tag_invalid" => "rc_channel_invalid",
        _ => "rc_verify_failed",
    };
    AutoUpdateError::new(code, e.message.clone())
}

/// Whether pod-boot RC auto-update should replace `current` with `candidate`.
/// - Already running `candidate` -> `false`.
/// - Running an RC/dev build (`0.29.0-dev+g...`, `0.29.0-rc.18+g...`) -> only move strictly
///   forward (`VersionMove::Up`), so a mid-swap `SHA256SUMS.old` or older RC never downgrades.
/// - Running a plain stable baked image (`0.29.0`) that explicitly opted into RC auto-update ->
///   move onto the RC channel unless served from `SHA256SUMS.old`.
fn should_boot_update_cozy(
    candidate: &str,
    current: &str,
    ordered_versions: &[String],
    from_old_index: bool,
) -> bool {
    match ::api::prerelease::compare_rc_build(candidate, current, ordered_versions, from_old_index)
    {
        ::api::prerelease::VersionMove::Up => true,
        ::api::prerelease::VersionMove::Stay => false,
        ::api::prerelease::VersionMove::Down => !is_rc_version(current) && !from_old_index,
    }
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
    let all_builds = ::api::prerelease::rc_builds(&sums_text, "cozy", platform);
    let Some(build) = all_builds.first().cloned() else {
        return Ok(None);
    };
    validate_safe_filename(&build.file)?;
    let ordered_versions: Vec<String> = all_builds.iter().map(|b| b.version.clone()).collect();
    let from_old_index = resolved.index == ::api::prerelease::RC_SUMS_OLD;
    if !should_boot_update_cozy(&build.version, current_version, &ordered_versions, from_old_index) {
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
    let staged_kernels = stage_kernels(&staged, &build.version)?;
    updates
        .begin_boot_cozy_swap(
            &operation,
            launch_path,
            &staged,
            &build.version,
            &staged_kernels.items,
        )
        .map_err(|e| AutoUpdateError::new("swap_failed", format!("cozy boot swap failed: {e}")))?;
    drop(staged_kernels);
    Ok(Some(build.version))
}

/// Phase 1 of pod-boot RC auto-update: checks `rc-<x.y.z>` `SHA256SUMS` for a newer `cozy`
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
                ::api::VERSION
            );
        }
    }
}

/// Phase 2 of pod-boot RC auto-update (`// LEGACY(cr-401)`): syncs `cozy-llama` and
/// `libvarena.so` ONLY from attested `strassen-rc-dev-manifest.json` under the shared sidecars
/// lock. Kernel sidecars are provisioned exclusively via `KERNEL_PINS`. Always fails open.
pub(crate) fn sync_strassen_on_boot(
    paths: &Paths,
    home: &platform::paths::Home,
    updates: &Updates,
    _gpus: &[super::receipt::Gpu],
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
    let result = sync_strassen_with(
        &base_url,
        release::TARGET,
        resolved_minor.as_deref(),
        Some(&pinned_prefix),
        false,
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

        // Per-SM CUDA sidecars in legacy strassen-rc-dev manifests are ignored (kernels are pinned
        // directly inside every `cozy` binary via `KERNEL_PINS`, `cr-404`).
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
        assert!(!parsed_sidecar.binaries.contains_key("libstrassen_kernels_sm89.so"));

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

        // SemVer progression & downgrade guard for boot RC auto-updates.
        let ordered = vec![
            "0.29.0-rc.18+g22222222".to_owned(),
            "0.29.0-rc.17+g11111111".to_owned(),
            "0.29.0-dev+g00000000".to_owned(),
        ];
        assert!(should_boot_update_cozy(
            "0.29.0-rc.18+g22222222",
            "0.29.0-dev+g00000000",
            &ordered,
            false
        ));
        assert!(should_boot_update_cozy(
            "0.29.0-rc.18+g22222222",
            "0.29.0-rc.17+g11111111",
            &ordered,
            false
        ));
        assert!(!should_boot_update_cozy(
            "0.29.0-rc.18+g22222222",
            "0.29.0-rc.18+g22222222",
            &ordered,
            false
        ));
        assert!(!should_boot_update_cozy(
            "0.29.0-rc.17+g11111111",
            "0.29.0-rc.18+g22222222",
            &ordered,
            false
        ));
        assert!(!should_boot_update_cozy(
            "0.29.0-dev+g00000000",
            "0.29.0-rc.18+g22222222",
            &ordered,
            false
        ));
        // Opted-in stable baked image moves onto RC unless served from `.old`.
        assert!(should_boot_update_cozy(
            "0.29.0-rc.18+g22222222",
            "0.29.0",
            &ordered,
            false
        ));
        assert!(!should_boot_update_cozy(
            "0.29.0-rc.18+g22222222",
            "0.29.0",
            &ordered,
            true
        ));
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
        let mc_plan = diff_binaries(&manifest, &paths).unwrap();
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
    fn sync_strassen_refuses_cozy_llama_downgrade_and_ignores_kernel_sidecars() {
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
        let pinned_sm90 = b"pinned-sm90-untouched";
        fs::write(bin_dir.join("cozy-llama"), modern_llama).unwrap();
        fs::write(lib_dir.join("libstrassen_kernels_sm90.so"), pinned_sm90).unwrap();

        let pinned = release::strassen_rc_dev_dir();
        let manifest_with_llama_and_sidecar = serde_json::json!({
            "schema_version": 1,
            "channel": "strassen-rc-dev",
            "rc_branch": "rc/0.29.0",
            "commit": "abcdef1234567890",
            "target": "x86_64-unknown-linux-gnu",
            "binaries": {
                "cozy-llama": {
                    "sha256": sha256_bytes(legacy_llama),
                    "url": format!("{pinned}/cozy-llama-old12345-linux-x86_64"),
                    "kind": "executable"
                },
                "libstrassen_kernels_sm90.so": {
                    "sha256": sha256_bytes(b"ignored-manifest-sm90"),
                    "url": format!("{pinned}/libstrassen_kernels_sm90-abcdef12-linux-x86_64.so"),
                    "kind": "library"
                }
            }
        })
        .to_string();

        let base = "https://example.invalid/strassen-rc-dev";
        let paths = Paths::new(&engine_dir, dir.path())
            .with_strassen_dirs(bin_dir.clone(), lib_dir.clone());

        let t1 = MockTransport::new();
        t1.set_text(
            format!("{base}/{MANIFEST_ASSET}"),
            Ok(Some(manifest_with_llama_and_sidecar)),
        );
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
            &paths,
            &t1,
            |_m, _u, _l| Ok("mock".into()),
            |item, _libs| {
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
                    .map_err(|err| AutoUpdateError::new(err.code(), err.message()))
                } else {
                    Ok(())
                }
            },
        )
        .unwrap_err();
        assert_eq!(err.code, "llama_downgrade_refused");
        assert_eq!(fs::read(bin_dir.join("cozy-llama")).unwrap(), modern_llama);
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap(),
            pinned_sm90,
            "legacy sync_strassen_with must never download or overwrite kernel sidecars"
        );
    }

    #[test]
    fn sync_cozy_on_boot_atomically_co_swaps_pinned_kernels_and_respects_manual_override() {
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

        // 3. Pinned kernel blob verified against sha256 + candidate ABI -> atomically swaps BOTH
        //    `cozy` AND `libstrassen_kernels_sm90.so` under `pending.json` rollback protection!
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
        assert_eq!(
            fs::read(lib_dir.join("libstrassen_kernels_sm90.so")).unwrap(),
            new_sm90
        );
    }

    #[test]
    fn stage_candidate_pinned_kernels_works_across_stable_rc_windows_macos_and_dev_skip() {
        let dir = tempfile::tempdir().unwrap();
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
        assert_eq!(staged_win.items.len(), 1);
        assert_eq!(staged_win.items[0].name, "strassen_kernels_sm120.dll");
        let backups = backup_strassen_targets(&staged_win.items).unwrap();
        swap_strassen_items(&staged_win.items, &backups).unwrap();
        drop(staged_win);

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
        assert!(warm.is_empty());
        assert!(t_warm.downloads().is_empty());

        // 3. Combined `--engine` + `--strassen strassen_kernels_sm120.dll` skips auto-fetching that SM!
        fs::remove_file(lib_dir.join("strassen_kernels_sm120.dll")).unwrap();
        let skipped = stage_candidate_pinned_kernels_with(
            &candidate_cozy,
            "0.30.0",
            "x86_64-pc-windows-msvc",
            &["sm120".into()],
            &["strassen_kernels_sm120.dll".into()],
            std::slice::from_ref(&lib_dir),
            Some(&lib_dir),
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
        assert!(skipped.is_empty());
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
    fn offline_upgrade_stages_matching_blob_from_previous_version_dir_into_new_target_dir() {
        let dir = tempfile::tempdir().unwrap();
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
        //    MUST stage a copy into `v0.30.0` with ZERO network calls!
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
        assert_eq!(staged.items.len(), 1);
        assert_eq!(
            staged.items[0].target,
            new_ver_dir.join("libstrassen_kernels_sm89.so")
        );

        let backups = backup_strassen_targets(&staged.items).unwrap();
        swap_strassen_items(&staged.items, &backups).unwrap();
        drop(staged);

        // New runtime immediately finds the blob in `v0.30.0`, while `v0.29.0` stays intact!
        assert_eq!(
            fs::read(new_ver_dir.join("libstrassen_kernels_sm89.so")).unwrap(),
            sm89_blob
        );
        assert_eq!(
            fs::read(old_ver_dir.join("libstrassen_kernels_sm89.so")).unwrap(),
            sm89_blob
        );

        // 2. Even if `v0.30.0` has a stale/corrupted file while `v0.29.0` has the valid blob,
        //    offline upgrade STILL stages from `v0.29.0` with 0 network calls and repairs `v0.30.0`!
        fs::write(new_ver_dir.join("libstrassen_kernels_sm89.so"), b"stale-corrupted").unwrap();
        let staged_repair = stage_candidate_pinned_kernels_with(
            &candidate_cozy,
            "0.30.0",
            "x86_64-unknown-linux-gnu",
            &["sm89".into()],
            &[],
            &search_dirs,
            Some(&new_ver_dir),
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
        assert_eq!(staged_repair.items.len(), 1);
        let backups = backup_strassen_targets(&staged_repair.items).unwrap();
        swap_strassen_items(&staged_repair.items, &backups).unwrap();
        drop(staged_repair);
        assert_eq!(
            fs::read(new_ver_dir.join("libstrassen_kernels_sm89.so")).unwrap(),
            sm89_blob
        );

        // 3. Candidate lacking `--print-kernel-pins` fails closed instead of silently skipping!
        let err = stage_candidate_pinned_kernels_with(
            &candidate_cozy,
            "0.30.0",
            "x86_64-unknown-linux-gnu",
            &["sm89".into()],
            &[],
            &search_dirs,
            Some(&new_ver_dir),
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
}
