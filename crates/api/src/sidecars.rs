//! On-demand local GPU runtime sidecar detection, verification, and atomic installation
//! (`#4429` Phase 2 & `strassen 0.1` standalone usability).
//!
//! Used by `cozy doctor`, `cozy doctor --install-gpu`, and `cozy update --sidecars` to inspect
//! and provision native GPU sidecars without requiring the CUDA Toolkit:
//! - Matching per-SM CUDA kernel sidecar (`libstrassen_kernels_sm{arch}.so` / `.dll`),
//! - Windows CUDA redistrib DLLs,
//! - `cozy-llama` + `libllama` / `libggml-*` / `libmtmd`, or macOS `strassen_kernels_apple.metallib`.
//!
//! Security & durability invariants:
//! - CPU-only hosts perform zero network calls and zero downloads.
//! - Every Strassen release verifies `STRASSEN-SHA256SUMS` against
//!   `STRASSEN-SHA256SUMS.sigstore.jsonl` (Sigstore pinned to `strassen-publish.yaml`).
//! - Every downloaded archive or sidecar is verified against its SHA-256 digest in a staging
//!   directory, checked for native header and `cozy_kernels_abi_version()` compatibility, and
//!   atomically swapped into place with full rollback on error.

use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{self, Read as _},
    path::{Path, PathBuf},
};

use platform::paths::Home;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::error::{Error, Kind};

/// Optional environment variable pinning a specific verified Strassen release tag.
pub const ENV_STRASSEN_RELEASE_TAG: &str = "COZY_STRASSEN_RELEASE_TAG";

/// Filename of the universal Apple Silicon Metal shader library bundled in macOS Strassen releases.
pub const STRASSEN_APPLE_METALLIB: &str = "strassen_kernels_apple.metallib";

include!(concat!(env!("OUT_DIR"), "/sidecars.rs"));

/// All architectures with published CUDA sidecars across supported platforms.
pub const SUPPORTED_CUDA_SM_ARCHES: &[&str] = LINUX_SMS;

fn published_sms(os: &str) -> &'static [&'static str] {
    match os {
        "linux" => LINUX_SMS,
        "windows" => WINDOWS_SMS,
        _ => &[],
    }
}

/// One locally detected GPU (from `nvidia-smi` or Apple Silicon host probe).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedGpu {
    pub name: String,
    pub compute_cap: String,
}

/// Detected local GPU execution backend driving sidecar selection.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "sm_arches", rename_all = "snake_case")]
pub enum GpuBackend {
    /// NVIDIA CUDA host with normalized supported SM architecture tags (e.g. `["sm89"]`).
    Cuda(Vec<String>),
    /// Apple Silicon Metal host (uses universal `strassen_kernels_apple.metallib`).
    Metal,
}

/// Result of probing local GPUs without requiring the CUDA Toolkit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LocalGpuProbe {
    pub gpus: Vec<DetectedGpu>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<GpuBackend>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unsupported_sm_arches: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Writable install directories plus read-only fallback search directories for local sidecars.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SidecarDirs {
    pub bin_dir: PathBuf,
    pub lib_dir: PathBuf,
    pub extra_bin_dirs: Vec<PathBuf>,
    pub extra_lib_dirs: Vec<PathBuf>,
}

impl SidecarDirs {
    pub fn all_bin_dirs(&self) -> Vec<&Path> {
        let mut dirs: Vec<&Path> = vec![self.bin_dir.as_path()];
        for dir in &self.extra_bin_dirs {
            if !dirs.contains(&dir.as_path()) {
                dirs.push(dir.as_path());
            }
        }
        dirs
    }

    pub fn all_lib_dirs(&self) -> Vec<&Path> {
        let mut dirs: Vec<&Path> = vec![self.lib_dir.as_path()];
        if self.bin_dir != self.lib_dir {
            dirs.push(self.bin_dir.as_path());
        }
        for dir in &self.extra_lib_dirs {
            if !dirs.contains(&dir.as_path()) {
                dirs.push(dir.as_path());
            }
        }
        dirs
    }
}

/// Missing runtime binaries/libraries and per-SM CUDA sidecars on this host.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CompletenessReport {
    pub missing_runtime_items: Vec<String>,
    pub missing_sm_arches: Vec<String>,
}

impl CompletenessReport {
    pub fn is_complete(&self) -> bool {
        self.missing_runtime_items.is_empty() && self.missing_sm_arches.is_empty()
    }

    /// Human-readable list of all missing filenames / SM tags.
    pub fn missing_summary(&self, target: &str) -> Vec<String> {
        let mut items = self.missing_runtime_items.clone();
        for sm in &self.missing_sm_arches {
            if let Some((_, local_name)) = sidecar_asset_and_local_name(target, sm) {
                items.push(local_name);
            } else {
                items.push(sm.clone());
            }
        }
        items
    }
}

/// Pure local (offline) inspection of GPU presence and installed sidecar completeness.
#[derive(Clone, Debug)]
pub struct LocalSidecarStatus {
    pub probe: LocalGpuProbe,
    pub dirs: Option<SidecarDirs>,
    pub completeness: Option<CompletenessReport>,
}

/// Normalizes a CUDA compute capability string into a canonical `sm{arch}` tag.
///
/// Examples:
/// - `"8.6"` -> `Some("sm86")`
/// - `"8.9"` -> `Some("sm89")`
/// - `"9.0a"` -> `Some("sm90")`
/// - `"10.0a"` -> `Some("sm100")`
/// - `"12.0"` -> `Some("sm120")`
/// - `"sm_89"` -> `Some("sm89")`
/// - `"apple9"`, `""`, `"cpu"` -> `None`
pub fn parse_sm_arch(compute_cap: &str) -> Option<String> {
    let trimmed = compute_cap.trim().to_ascii_lowercase();
    if trimmed.is_empty() || trimmed.starts_with("apple") {
        return None;
    }
    if let Some((maj_raw, min_raw)) = trimmed.split_once('.') {
        if maj_raw.is_empty() || !maj_raw.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let digit_len = min_raw.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digit_len == 0 {
            return None;
        }
        let suffix = &min_raw[digit_len..];
        if suffix.len() > 1
            || (!suffix.is_empty() && !suffix.bytes().all(|b| b.is_ascii_alphabetic()))
        {
            return None;
        }
        let major: u32 = maj_raw.parse().ok()?;
        let minor: u32 = min_raw[..digit_len].parse().ok()?;
        if major == 0 || minor > 9 {
            return None;
        }
        let code = major.checked_mul(10)?.checked_add(minor)?;
        if !(50..=999).contains(&code) {
            return None;
        }
        return Some(format!("sm{code}"));
    }

    let rest = trimmed
        .strip_prefix("sm_")
        .or_else(|| trimmed.strip_prefix("sm"))
        .unwrap_or(&trimmed);
    let digit_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if !(2..=3).contains(&digit_len) {
        return None;
    }
    let suffix = &rest[digit_len..];
    if suffix.len() > 1 || (!suffix.is_empty() && !suffix.bytes().all(|b| b.is_ascii_alphabetic()))
    {
        return None;
    }
    let code: u32 = rest[..digit_len].parse().ok()?;
    if !(50..=999).contains(&code) {
        return None;
    }
    Some(format!("sm{code}"))
}

/// Whether `sm` is in the supported published Strassen CUDA SM matrix across all platforms.
pub fn is_supported_cuda_sm(sm: &str) -> bool {
    SUPPORTED_CUDA_SM_ARCHES.contains(&sm)
}

/// Parses `nvidia-smi --query-gpu=compute_cap,name --format=csv,noheader,nounits` stdout lines.
pub fn parse_nvidia_smi_output(stdout: &str) -> Vec<DetectedGpu> {
    let mut out = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((cap_raw, name_raw)) = trimmed.split_once(',') else {
            continue;
        };
        let cap = cap_raw.trim();
        let name = name_raw.trim();
        if parse_sm_arch(cap).is_none() {
            continue;
        }
        out.push(DetectedGpu {
            name: if name.is_empty() {
                "NVIDIA GPU".to_owned()
            } else {
                name.to_owned()
            },
            compute_cap: cap.to_owned(),
        });
    }
    out
}

/// Classifies detected GPUs into `(backend, unsupported_sm_arches)`.
///
/// Returns `(None, [])` on CPU-only hosts so zero sidecars are downloaded.
pub fn detect_gpu_backend_from_gpus(
    gpus: &[DetectedGpu],
    target_os: &str,
) -> (Option<GpuBackend>, Vec<String>) {
    classify_gpu_capabilities(gpus.iter().map(|g| g.compute_cap.as_str()), target_os)
}

/// Classify the same capability strings regardless of whether the engine or the CLI probed them.
pub fn classify_gpu_capabilities<'a>(
    capabilities: impl IntoIterator<Item = &'a str>,
    target_os: &str,
) -> (Option<GpuBackend>, Vec<String>) {
    let mut supported = BTreeSet::new();
    let mut unsupported = BTreeSet::new();
    for cap in capabilities {
        if target_os == "macos" || cap.trim().to_ascii_lowercase().starts_with("apple") {
            return (Some(GpuBackend::Metal), Vec::new());
        }
        if let Some(sm) = parse_sm_arch(cap) {
            if published_sms(target_os).contains(&sm.as_str()) {
                supported.insert(sm);
            } else {
                unsupported.insert(sm);
            }
        }
    }
    let backend = if !supported.is_empty() {
        Some(GpuBackend::Cuda(supported.into_iter().collect()))
    } else {
        None
    };
    (backend, unsupported.into_iter().collect())
}

/// Detects local GPUs without requiring the CUDA Toolkit (`nvidia-smi` on Linux/Windows,
/// `/proc/driver/nvidia/version` diagnostic check on Linux, Apple Silicon detection on macOS).
pub fn detect_local_gpus() -> LocalGpuProbe {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let gpus = vec![DetectedGpu {
            name: "Apple Silicon GPU".to_owned(),
            compute_cap: "apple".to_owned(),
        }];
        return LocalGpuProbe {
            gpus,
            backend: Some(GpuBackend::Metal),
            unsupported_sm_arches: Vec::new(),
            note: None,
        };
    }

    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        use std::process::{Command, Stdio};
        let smi = Command::new("nvidia-smi")
            .args([
                "--query-gpu=compute_cap,name",
                "--format=csv,noheader,nounits",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output();
        match smi {
            Ok(out) if out.status.success() => {
                let text = String::from_utf8_lossy(&out.stdout);
                let gpus = parse_nvidia_smi_output(&text);
                let (backend, unsupported_sm_arches) =
                    detect_gpu_backend_from_gpus(&gpus, std::env::consts::OS);
                let note = if gpus.is_empty() {
                    Some("nvidia-smi reported no CUDA GPUs".to_owned())
                } else if backend.is_none() && !unsupported_sm_arches.is_empty() {
                    Some(format!(
                        "detected GPU architecture(s) [{}] are not in the supported Strassen CUDA set [{}]",
                        unsupported_sm_arches.join(", "),
                        published_sms(std::env::consts::OS).join(", ")
                    ))
                } else {
                    None
                };
                LocalGpuProbe {
                    gpus,
                    backend,
                    unsupported_sm_arches,
                    note,
                }
            }
            Ok(out) => {
                let err = String::from_utf8_lossy(&out.stderr).trim().to_owned();
                let note = if cfg!(target_os = "linux")
                    && Path::new("/proc/driver/nvidia/version").exists()
                {
                    Some(format!(
                        "NVIDIA driver is loaded (/proc/driver/nvidia/version exists) but nvidia-smi failed: {err}"
                    ))
                } else {
                    None
                };
                LocalGpuProbe {
                    gpus: Vec::new(),
                    backend: None,
                    unsupported_sm_arches: Vec::new(),
                    note,
                }
            }
            Err(_) => {
                let note = if cfg!(target_os = "linux")
                    && Path::new("/proc/driver/nvidia/version").exists()
                {
                    Some(
                        "NVIDIA driver is loaded (/proc/driver/nvidia/version exists) but `nvidia-smi` was not found on PATH"
                            .to_owned(),
                    )
                } else {
                    None
                };
                LocalGpuProbe {
                    gpus: Vec::new(),
                    backend: None,
                    unsupported_sm_arches: Vec::new(),
                    note,
                }
            }
        }
    }
}

/// Current target triple matching `platform::release::TARGET`.
pub const CURRENT_TARGET: &str = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
    "x86_64-unknown-linux-gnu"
} else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
    "aarch64-unknown-linux-gnu"
} else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
    "aarch64-apple-darwin"
} else if cfg!(all(windows, target_arch = "x86_64")) {
    "x86_64-pc-windows-msvc"
} else if cfg!(all(windows, target_arch = "aarch64")) {
    "aarch64-pc-windows-msvc"
} else {
    "unreleased"
};

/// Returns the `strassen-runtime-<target>.<ext>` release asset filename for `target`.
pub fn runtime_archive_asset(target: &str) -> Option<&'static str> {
    match target {
        "x86_64-unknown-linux-gnu" => Some("strassen-runtime-x86_64-unknown-linux-gnu.tar.gz"),
        "aarch64-unknown-linux-gnu" => Some("strassen-runtime-aarch64-unknown-linux-gnu.tar.gz"),
        "x86_64-pc-windows-msvc" => Some("strassen-runtime-x86_64-pc-windows-msvc.zip"),
        "aarch64-apple-darwin" => Some("strassen-runtime-aarch64-apple-darwin.tar.gz"),
        _ => None,
    }
}

/// Maps `(target, sm_arch)` to `(remote_release_asset_name, local_installed_filename)`.
pub fn sidecar_asset_and_local_name(target: &str, sm_arch: &str) -> Option<(String, String)> {
    let digits = sm_arch.strip_prefix("sm")?;
    if !(2..=3).contains(&digits.len()) || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    match target {
        "x86_64-unknown-linux-gnu" => Some((
            format!("libstrassen_kernels_{sm_arch}-linux-x86_64.so"),
            format!("libstrassen_kernels_{sm_arch}.so"),
        )),
        "aarch64-unknown-linux-gnu" => Some((
            format!("libstrassen_kernels_{sm_arch}-linux-aarch64.so"),
            format!("libstrassen_kernels_{sm_arch}.so"),
        )),
        "x86_64-pc-windows-msvc" => Some((
            format!("strassen_kernels_{sm_arch}-windows-x86_64.dll"),
            format!("strassen_kernels_{sm_arch}.dll"),
        )),
        _ => None,
    }
}

/// Whether `tag` is a syntactically valid Strassen release tag (`strassen-v*` or `strassen-rc-*`).
pub fn strassen_tag_valid(tag: &str) -> bool {
    let tail = tag
        .strip_prefix("strassen-v")
        .or_else(|| tag.strip_prefix("strassen-rc-"));
    tail.is_some_and(|rest| {
        !rest.is_empty()
            && !tag.contains("..")
            && tag
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
    })
}

/// Normalizes a Strassen version or tag (e.g. `"0.1.0"`, `"v0.29.15"`, `"strassen-v0.1.0"`,
/// `"strassen-rc-0.29.0"`) into a validated semver Strassen release tag.
///
/// Rejects non-version sentinels such as `"none"`, `"latest"`, `"bogus"`, `"strassen-v"`, or
/// path traversal strings.
pub fn normalize_hub_strassen_tag(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with("strassen-v") {
        return (strassen_tag_valid(trimmed) && parse_strassen_v_semver(trimmed).is_some())
            .then(|| trimmed.to_owned());
    }
    if trimmed.starts_with("strassen-rc-") {
        return (strassen_tag_valid(trimmed) && parse_strassen_rc_semver(trimmed).is_some())
            .then(|| trimmed.to_owned());
    }
    let bare = trimmed.strip_prefix('v').unwrap_or(trimmed);
    if bare.is_empty() {
        return None;
    }
    let tag = format!("strassen-v{bare}");
    (strassen_tag_valid(&tag) && parse_strassen_v_semver(&tag).is_some()).then_some(tag)
}

/// Extracts and validates `Software.strassen` from a TensorHub `GET /v1/software` JSON response.
pub fn resolve_tag_from_hub_software(software_json: &str) -> Option<String> {
    #[derive(Deserialize)]
    struct SoftwareSnippet {
        #[serde(default)]
        strassen: Option<String>,
    }
    let parsed: SoftwareSnippet = serde_json::from_str(software_json).ok()?;
    normalize_hub_strassen_tag(parsed.strassen.as_deref()?)
}

/// Selects the best verified Strassen release tag from GitHub's releases JSON array.
///
/// Only considers non-draft releases whose `assets` include `STRASSEN-SHA256SUMS`.
/// Prefers `strassen-v*` matching `preferred_minor`, then `strassen-rc-*` matching
/// `preferred_minor` when `allow_rc` is true, then highest `strassen-v*` overall.
pub fn select_best_strassen_tag(
    releases_json: &str,
    preferred_minor: Option<&str>,
    allow_rc: bool,
) -> Result<String, Error> {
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
        Error::new(
            Kind::Unavailable,
            "releases_json_invalid",
            format!("invalid GitHub releases JSON: {e}"),
        )
    })?;

    let mut v_candidates: Vec<((u64, u64, u64, bool), String)> = Vec::new();
    let mut rc_candidates: Vec<((u64, u64, u64), String)> = Vec::new();

    for r in releases {
        if r.draft
            || !r.assets.iter().any(|a| a.name == "STRASSEN-SHA256SUMS")
            || !strassen_tag_valid(&r.tag_name)
        {
            continue;
        }
        if r.tag_name.starts_with("strassen-v")
            && let Some(ver) = parse_strassen_v_semver(&r.tag_name)
        {
            v_candidates.push((ver, r.tag_name));
        } else if r.tag_name.starts_with("strassen-rc-")
            && let Some(ver) = parse_strassen_rc_semver(&r.tag_name)
        {
            rc_candidates.push((ver, r.tag_name));
        }
    }

    v_candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    rc_candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

    if let Some(pref) = preferred_minor.and_then(parse_major_minor) {
        if let Some((_, tag)) = v_candidates
            .iter()
            .find(|((maj, min, _, _), _)| (*maj, *min) == pref)
        {
            return Ok(tag.clone());
        }
        if allow_rc
            && let Some((_, tag)) = rc_candidates
                .iter()
                .find(|((maj, min, _), _)| (*maj, *min) == pref)
        {
            return Ok(tag.clone());
        }
    }

    if let Some((_, tag)) = v_candidates.first() {
        return Ok(tag.clone());
    }
    if allow_rc && let Some((_, tag)) = rc_candidates.first() {
        return Ok(tag.clone());
    }

    Err(Error::new(
        Kind::NotFound,
        "release_not_found",
        "no published Strassen release with STRASSEN-SHA256SUMS found in GitHub releases",
    ))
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

/// Resolves writable destination directories and fallback search directories matching
/// Engine's `local_sidecars::resolve_dirs` conventions.
///
/// Reserves `~/.cozy/sidecars/v<ver>/` strictly for native GPU sidecars on standard user installs
/// (`~/.local/bin/cozy`, legacy `~/.cozy/bin/cozy`, or read-only system installs such as
/// `/usr/local/bin` / Homebrew). Dedicated writable pod/custom prefixes keep their split layout.
pub fn resolve_dirs(home: &Home, installed_exe: Option<&Path>) -> io::Result<SidecarDirs> {
    let sidecars_dir = home.sidecars_versioned(env!("CARGO_PKG_VERSION"));
    let legacy_user_bin = home.root().join("bin");
    let canonical_user_bin = home.binary().parent().map(Path::to_path_buf);
    let primary_bin = installed_exe.and_then(|p| p.parent().map(Path::to_path_buf));
    let primary_lib = primary_bin.as_deref().map(resolve_strassen_lib_dir);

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

fn resolve_strassen_lib_dir(bin_dir: &Path) -> PathBuf {
    #[cfg(unix)]
    {
        let split = bin_dir.join("../lib/cozy/strassen");
        let flat = bin_dir.join("../lib");
        let has_strassen_lib = |dir: &Path| {
            dir.join("libvarena.so").is_file()
                || dir.join("libvarena.dylib").is_file()
                || dir.join("libllama.so").is_file()
                || dir.join("libllama.dylib").is_file()
                || dir.join(STRASSEN_APPLE_METALLIB).is_file()
        };
        if split.is_dir() && (has_strassen_lib(&split) || !has_strassen_lib(&flat)) {
            return fs::canonicalize(&split).unwrap_or(split);
        }
        if has_strassen_lib(&flat) || (!split.is_dir() && flat.is_dir()) {
            return fs::canonicalize(&flat).unwrap_or(flat);
        }
    }
    bin_dir.to_path_buf()
}

fn is_dir_writable(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    tempfile::Builder::new()
        .prefix(".cozy-sidecar-probe-")
        .tempfile_in(dir)
        .is_ok()
}

/// Checks whether all required native sidecars for `(target, backend)` are installed.
pub fn check_completeness_with(
    dirs: &SidecarDirs,
    target: &str,
    backend: &GpuBackend,
    require_standalone_runtime: bool,
) -> CompletenessReport {
    let bin_dirs = dirs.all_bin_dirs();
    let lib_dirs = dirs.all_lib_dirs();
    let mut missing_runtime = Vec::new();
    let mut missing_sm = Vec::new();

    match target {
        "x86_64-unknown-linux-gnu" => {
            if require_standalone_runtime && !has_any_file(&bin_dirs, &["cozy-runtime"]) {
                missing_runtime.push("cozy-runtime".to_owned());
            }
            if !has_any_file(&bin_dirs, &["cozy-llama", "cozy-llm"]) {
                missing_runtime.push("cozy-llama".to_owned());
            }
            for lib in ["libllama", "libggml", "libggml-cuda"] {
                if !has_shared_lib_prefix(&lib_dirs, lib, ".so") {
                    missing_runtime.push(format!("{lib}.so"));
                }
            }
        }
        "aarch64-unknown-linux-gnu" => {
            if require_standalone_runtime && !has_any_file(&bin_dirs, &["cozy-runtime"]) {
                missing_runtime.push("cozy-runtime".to_owned());
            }
            if !has_any_file(&bin_dirs, &["cozy-llama", "cozy-llm"]) {
                missing_runtime.push("cozy-llm".to_owned());
            }
        }
        "x86_64-pc-windows-msvc" => {
            if require_standalone_runtime && !has_any_file(&bin_dirs, &["cozy-runtime.exe"]) {
                missing_runtime.push("cozy-runtime.exe".to_owned());
            }
            if !has_any_file(&bin_dirs, &["cozy-llama.exe", "cozy-llm.exe"]) {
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
        }
        "aarch64-apple-darwin" => {
            if require_standalone_runtime && !has_any_file(&bin_dirs, &["cozy-runtime"]) {
                missing_runtime.push("cozy-runtime".to_owned());
            }
            if !has_any_file(&bin_dirs, &["cozy-llama", "cozy-llm"]) {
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
        }
        _ => {}
    }

    if let GpuBackend::Cuda(sm_arches) = backend {
        for sm in sm_arches {
            if let Some((_, local_name)) = sidecar_asset_and_local_name(target, sm)
                && !has_any_file(&lib_dirs, &[local_name.as_str()])
            {
                missing_sm.push(sm.clone());
            }
        }
    }

    CompletenessReport {
        missing_runtime_items: missing_runtime,
        missing_sm_arches: missing_sm,
    }
}

/// Pure offline inspection of local GPU presence and installed native sidecar completeness.
pub fn inspect_local(home: &Home, installed_exe: Option<&Path>) -> LocalSidecarStatus {
    let probe = detect_local_gpus();
    let Some(backend) = probe.backend.as_ref() else {
        return LocalSidecarStatus {
            probe,
            dirs: None,
            completeness: None,
        };
    };
    let Ok(dirs) = resolve_dirs(home, installed_exe) else {
        return LocalSidecarStatus {
            probe,
            dirs: None,
            completeness: None,
        };
    };
    let completeness = check_completeness_with(&dirs, CURRENT_TARGET, backend, false);
    LocalSidecarStatus {
        probe,
        dirs: Some(dirs),
        completeness: Some(completeness),
    }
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
                    name == exact || (name.starts_with(&dot_prefix) && name.ends_with(".dylib"))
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

/// Computes the lowercase hex SHA-256 of `path`, returning `Ok(None)` when absent.
pub fn file_sha256(path: &Path) -> io::Result<Option<String>> {
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(Some(hex::encode(hasher.finalize())))
}

/// Fail-closed SHA-256 verification of a staged file against `expected_hex`.
pub fn verify_file_sha256(path: &Path, expected_hex: &str, label: &str) -> Result<String, Error> {
    let actual = file_sha256(path)
        .map_err(|e| {
            Error::new(
                Kind::Internal,
                "sidecar_io_error",
                format!("reading staged {label} at {}: {e}", path.display()),
            )
        })?
        .ok_or_else(|| {
            Error::new(
                Kind::Internal,
                "sidecar_missing",
                format!("staged {label} disappeared at {}", path.display()),
            )
        })?;
    if !actual.eq_ignore_ascii_case(expected_hex) {
        return Err(Error::new(
            Kind::Validation,
            "sha256_mismatch",
            format!(
                "{label}: downloaded sha256 {actual} does not match expected {expected_hex}; refusing corrupted file"
            ),
        ));
    }
    Ok(actual)
}

/// One verified staged file or symlink ready for atomic swap into its final destination.
#[derive(Clone, Debug)]
pub struct StagedSwap {
    pub name: String,
    pub staged: PathBuf,
    pub target: PathBuf,
    pub symlink_target: Option<String>,
    pub executable: bool,
}

/// Atomically installs `items` into their target paths with symlink-safe backup, `sync_dir`,
/// and full rollback on error.
pub fn atomic_commit_swaps(items: &[StagedSwap]) -> io::Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SWAP_SEQ: AtomicU64 = AtomicU64::new(0);

    let mut backups: Vec<(PathBuf, Option<PathBuf>)> = Vec::with_capacity(items.len());
    let backup_result: io::Result<()> = (|| {
        for item in items {
            let parent = item.target.parent().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("target {} has no parent directory", item.target.display()),
                )
            })?;
            fs::create_dir_all(parent)?;
            let seq = SWAP_SEQ.fetch_add(1, Ordering::Relaxed);
            let backup = item.target.with_file_name(format!(
                ".{}.{}.{seq}.previous",
                item.name,
                std::process::id()
            ));
            let had_existing = match fs::symlink_metadata(&item.target) {
                Ok(meta) => {
                    match fs::remove_file(&backup) {
                        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
                        _ => {}
                    }
                    if meta.file_type().is_symlink() {
                        let link_target = fs::read_link(&item.target)?;
                        platform::durable::symlink(&link_target, &backup)
                            .map_err(io::Error::from)?;
                    } else {
                        fs::hard_link(&item.target, &backup)
                            .or_else(|_| fs::copy(&item.target, &backup).map(drop))?;
                    }
                    Some(backup)
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                Err(e) => return Err(e),
            };
            backups.push((item.target.clone(), had_existing));
        }
        Ok(())
    })();

    if let Err(err) = backup_result {
        for (_, backup) in &backups {
            if let Some(prev) = backup {
                let _ = fs::remove_file(prev);
            }
        }
        return Err(err);
    }

    for (idx, item) in items.iter().enumerate() {
        let swapped = (|| -> io::Result<()> {
            let dir = item.target.parent().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("target {} has no parent directory", item.target.display()),
                )
            })?;
            if let Some(ref link_target) = item.symlink_target {
                let seq = SWAP_SEQ.fetch_add(1, Ordering::Relaxed);
                let temp_link =
                    dir.join(format!(".{}.{}.{seq}.link", item.name, std::process::id()));
                platform::durable::symlink(Path::new(link_target), &temp_link)
                    .map_err(io::Error::from)?;
                if let Err(e) = fs::rename(&temp_link, &item.target) {
                    let _ = fs::remove_file(&temp_link);
                    return Err(e);
                }
                platform::durable::sync_dir(dir).map_err(io::Error::from)?;
            } else {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt as _;
                    let mode = if item.executable { 0o755 } else { 0o644 };
                    fs::set_permissions(&item.staged, fs::Permissions::from_mode(mode))?;
                }
                platform::durable::replace_program(&item.target, &item.staged)?;
                platform::durable::sync_dir(dir).map_err(io::Error::from)?;
            }
            Ok(())
        })();
        if let Err(err) = swapped {
            for (target, backup) in backups[..=idx].iter().rev() {
                match backup {
                    Some(prev) => {
                        if fs::rename(prev, target).is_ok()
                            && let Some(dir) = target.parent()
                        {
                            let _ = platform::durable::sync_dir(dir);
                        }
                    }
                    None => {
                        if fs::remove_file(target).is_ok()
                            && let Some(dir) = target.parent()
                        {
                            let _ = platform::durable::sync_dir(dir);
                        }
                    }
                }
            }
            for (_, backup) in &backups {
                if let Some(prev) = backup {
                    let _ = fs::remove_file(prev);
                }
            }
            return Err(err);
        }
    }

    let mut synced_dirs = BTreeSet::new();
    for (target, backup) in &backups {
        if let Some(prev) = backup {
            let _ = fs::remove_file(prev);
            if let Some(dir) = target.parent() {
                synced_dirs.insert(dir.to_path_buf());
            }
        }
    }
    for dir in synced_dirs {
        let _ = platform::durable::sync_dir(&dir);
    }
    Ok(())
}

#[cfg(feature = "update")]
mod provision {
    use super::*;
    use platform::release::{self, StrassenFileKind};
    use std::time::Duration;

    const RELEASES_API_URL: &str =
        "https://api.github.com/repos/cozy-creator/cozy-creator/releases?per_page=100";
    const INDEX_TIMEOUT: Duration = Duration::from_secs(12);
    const MAX_TEXT_BYTES: usize = 4 << 20;

    /// Options controlling explicit local GPU sidecar installation / refresh.
    #[derive(Clone, Debug, Default)]
    pub struct ProvisionOptions {
        /// Optional explicit Strassen release tag or version (e.g. `strassen-v0.1.0` or `0.1.0`).
        pub target_tag: Option<String>,
        /// Optional TensorHub origin for `GET /v1/software` version lookup.
        pub hub_origin: Option<String>,
        /// When true, also re-check installed sidecars against the resolved release and upgrade
        /// any whose digest changed (used by `cozy update --sidecars`).
        pub force: bool,
        /// Whether this build / config tracks RC/dev releases.
        pub dev: bool,
    }

    /// Outcome classification for CLI / JSON rendering.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ProvisionStatus {
        NoGpu,
        UpToDate,
        Installed,
    }

    /// Structured summary returned by [`provision_local`].
    #[derive(Clone, Debug, Serialize)]
    pub struct ProvisionOutcome {
        pub status: ProvisionStatus,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub release_tag: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub backend: Option<GpuBackend>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub bin_dir: Option<PathBuf>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub lib_dir: Option<PathBuf>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        pub installed_items: Vec<String>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        pub unavailable_sm_arches: Vec<String>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        pub unsupported_sm_arches: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub signer: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub note: Option<String>,
    }

    /// Detects local GPU(s), verifies completeness, and downloads/verifies/atomically installs
    /// missing (or outdated when `opts.force`) native GPU sidecars with live progress callbacks.
    pub async fn provision_local(
        home: &Home,
        installed_exe: Option<&Path>,
        opts: &ProvisionOptions,
        moved: &mut (dyn FnMut(&str, u64) + Send),
        say: &(dyn Fn(&str) + Sync),
    ) -> Result<ProvisionOutcome, Error> {
        let probe = detect_local_gpus();
        let Some(backend) = probe.backend.clone() else {
            if !probe.unsupported_sm_arches.is_empty() {
                return Err(Error::new(
                    Kind::Validation,
                    "unsupported_gpu_arch",
                    format!(
                        "Detected NVIDIA GPU architecture(s) [{}] are not supported by prebuilt Strassen CUDA sidecars (supported: {}).",
                        probe.unsupported_sm_arches.join(", "),
                        published_sms(std::env::consts::OS).join(", ")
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

        let dirs = resolve_dirs(home, installed_exe).map_err(|e| {
            Error::new(
                Kind::Internal,
                "sidecar_dir_unwritable",
                format!("Cannot prepare local GPU sidecar directory: {e}"),
            )
        })?;

        let completeness = check_completeness_with(&dirs, release::TARGET, &backend, false);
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

        let allow_rc =
            opts.dev || crate::prerelease::dev(crate::VERSION) || crate::VERSION.contains("-rc");
        let preferred_minor = minor_from_version(crate::VERSION);

        let tag = resolve_release_tag(opts, preferred_minor.as_deref(), allow_rc).await?;
        let base_url = release::strassen_dir(&tag).map_err(refused)?;

        say(&format!("verifying Strassen release {tag}"));
        let sums_url = format!("{base_url}/STRASSEN-SHA256SUMS");
        let sums = fetch_text(&sums_url).await?;
        let bundles_url = format!("{base_url}/STRASSEN-SHA256SUMS.sigstore.jsonl");
        let bundles = fetch_text(&bundles_url).await?;
        let signer =
            release::strassen_sums(&tag, &sums, &bundles_url, &bundles).map_err(refused)?;

        let tmp_dir = home.tmp_dir();
        fs::create_dir_all(&tmp_dir).map_err(|e| {
            Error::new(
                Kind::Internal,
                "sidecar_staging_failed",
                format!(
                    "Cannot create Cozy temp staging directory {}: {e}",
                    tmp_dir.display()
                ),
            )
        })?;
        let staging_root = tempfile::tempdir_in(&tmp_dir).map_err(|e| {
            Error::new(
                Kind::Internal,
                "sidecar_staging_failed",
                format!(
                    "Cannot create staging directory in {}: {e}",
                    tmp_dir.display()
                ),
            )
        })?;
        let extract_dir = staging_root.path().join("extracted");

        let mut swaps: Vec<StagedSwap> = Vec::new();
        let mut unavailable_sm_arches: Vec<String> = Vec::new();

        // 1. Base runtime archive (`cozy-llama` + llama/ggml/mtmd libs, Windows CUDA DLLs, or Apple .metallib).
        let runtime_stamp = dirs.lib_dir.join(".strassen-runtime.sha256");
        let need_runtime = if !completeness.missing_runtime_items.is_empty() {
            true
        } else if opts.force {
            if let Some(archive_name) = runtime_archive_asset(release::TARGET)
                && let Some(expected_sha) = release::parse_sha256sums(&sums, archive_name)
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
            let archive_name = runtime_archive_asset(release::TARGET).ok_or_else(|| {
                Error::new(
                    Kind::Unavailable,
                    "unsupported_target",
                    format!(
                        "No Strassen GPU sidecar release archive exists for target {}",
                        release::TARGET
                    ),
                )
            })?;
            let expected_sha = release::parse_sha256sums(&sums, archive_name).ok_or_else(|| {
                Error::new(
                    Kind::NotFound,
                    "release_not_found",
                    format!(
                        "Strassen release {tag} STRASSEN-SHA256SUMS is missing `{archive_name}`"
                    ),
                )
            })?;
            let archive_url = format!("{base_url}/{archive_name}");
            let staged_archive = staging_root.path().join(archive_name);
            say(&format!("downloading {archive_name}"));
            let mut progress = |at: u64| moved(archive_name, at);
            let (file, actual_sha) =
                tensorfs::fetch::get_pinned_into(&archive_url, &staged_archive, &mut progress)
                    .await
                    .map_err(|e| unavailable(&archive_url, e))?;
            drop(file);
            if !actual_sha.eq_ignore_ascii_case(&expected_sha) {
                return Err(Error::new(
                    Kind::Validation,
                    "sha256_mismatch",
                    format!(
                        "{archive_name}: downloaded sha256 {actual_sha} does not match STRASSEN-SHA256SUMS {expected_sha}"
                    ),
                ));
            }
            let extracted = release::extract_strassen_archive(&staged_archive, &extract_dir, true)
                .map_err(refused)?;
            for entry in extracted {
                // Multi-call `cozy` embeds `cozy-runtime` behind `__cozy_runtime` (#4429).
                if matches!(entry.name.as_str(), "cozy-runtime" | "cozy-runtime.exe") {
                    continue;
                }
                let (target_path, executable) = match entry.kind {
                    StrassenFileKind::Executable => (dirs.bin_dir.join(&entry.name), true),
                    StrassenFileKind::Library => (dirs.lib_dir.join(&entry.name), false),
                };
                if entry.symlink_target.is_none() {
                    validate_native_file(&entry.name, &entry.path)?;
                }
                swaps.push(StagedSwap {
                    name: entry.name,
                    staged: entry.path,
                    target: target_path,
                    symlink_target: entry.symlink_target,
                    executable,
                });
            }
            installed_runtime_sha = Some(expected_sha);
        }

        // 2. Per-SM CUDA kernel sidecars matching detected local GPU(s) ONLY.
        if let GpuBackend::Cuda(ref sm_arches) = backend {
            for sm in sm_arches {
                let Some((remote_asset, local_name)) =
                    sidecar_asset_and_local_name(release::TARGET, sm)
                else {
                    continue;
                };
                let Some(expected_sha) = release::parse_sha256sums(&sums, &remote_asset) else {
                    unavailable_sm_arches.push(sm.clone());
                    continue;
                };
                let target_path = dirs.lib_dir.join(&local_name);
                let already_exact = file_sha256(&target_path)
                    .ok()
                    .flatten()
                    .is_some_and(|local_sha| local_sha.eq_ignore_ascii_case(&expected_sha));
                if already_exact {
                    continue;
                }
                if !opts.force && !completeness.missing_sm_arches.contains(sm) {
                    continue;
                }
                let sidecar_url = format!("{base_url}/{remote_asset}");
                let staged_sidecar = staging_root.path().join(&local_name);
                say(&format!("downloading {remote_asset}"));
                let mut progress = |at: u64| moved(&remote_asset, at);
                let (file, actual_sha) =
                    tensorfs::fetch::get_pinned_into(&sidecar_url, &staged_sidecar, &mut progress)
                        .await
                        .map_err(|e| unavailable(&sidecar_url, e))?;
                drop(file);
                if !actual_sha.eq_ignore_ascii_case(&expected_sha) {
                    return Err(Error::new(
                        Kind::Validation,
                        "sha256_mismatch",
                        format!(
                            "{remote_asset}: downloaded sha256 {actual_sha} does not match STRASSEN-SHA256SUMS {expected_sha}"
                        ),
                    ));
                }
                validate_native_file(&local_name, &staged_sidecar)?;
                let mut probe_dirs = Vec::new();
                if extract_dir.is_dir() {
                    probe_dirs.push(extract_dir.as_path());
                }
                probe_dirs.push(staging_root.path());
                for dir in dirs.all_lib_dirs() {
                    if !probe_dirs.contains(&dir) {
                        probe_dirs.push(dir);
                    }
                }
                verify_sidecar_abi(&staged_sidecar, &probe_dirs).await?;
                swaps.push(StagedSwap {
                    name: local_name,
                    staged: staged_sidecar,
                    target: target_path,
                    symlink_target: None,
                    executable: true,
                });
            }
        }

        if swaps.is_empty() {
            return Ok(ProvisionOutcome {
                status: ProvisionStatus::UpToDate,
                release_tag: Some(tag),
                backend: Some(backend),
                bin_dir: Some(dirs.bin_dir),
                lib_dir: Some(dirs.lib_dir),
                installed_items: Vec::new(),
                unavailable_sm_arches,
                unsupported_sm_arches: probe.unsupported_sm_arches,
                signer: Some(signer),
                note: None,
            });
        }

        atomic_commit_swaps(&swaps).map_err(|e| {
            Error::new(
                Kind::Internal,
                "sidecar_install_failed",
                format!("Atomic installation of GPU sidecars failed (rolled back): {e}"),
            )
        })?;
        if let Some(sha) = installed_runtime_sha {
            let _ = platform::durable::replace(&runtime_stamp, sha.as_bytes(), 0o644);
        }

        Ok(ProvisionOutcome {
            status: ProvisionStatus::Installed,
            release_tag: Some(tag),
            backend: Some(backend),
            bin_dir: Some(dirs.bin_dir),
            lib_dir: Some(dirs.lib_dir),
            installed_items: swaps.into_iter().map(|s| s.name).collect(),
            unavailable_sm_arches,
            unsupported_sm_arches: probe.unsupported_sm_arches,
            signer: Some(signer),
            note: None,
        })
    }

    async fn resolve_release_tag(
        opts: &ProvisionOptions,
        preferred_minor: Option<&str>,
        allow_rc: bool,
    ) -> Result<String, Error> {
        let env_tag = crate::config::env_non_empty(ENV_STRASSEN_RELEASE_TAG);
        if let Some(raw) = opts.target_tag.as_deref().or(env_tag.as_deref()) {
            return normalize_hub_strassen_tag(raw).ok_or_else(|| {
                Error::new(
                    Kind::Usage,
                    "invalid_release_tag",
                    format!(
                        "Invalid Strassen release tag {raw:?} (expected e.g. `strassen-v0.1.0`, `strassen-rc-0.29.0`, or `0.1.0`)."
                    ),
                )
            });
        }

        if let Some(origin) = opts
            .hub_origin
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let software_url = format!("{}/v1/software", origin.trim_end_matches('/'));
            if let Ok(body) = fetch_text(&software_url).await
                && let Some(tag) = resolve_tag_from_hub_software(&body)
            {
                return Ok(tag);
            }
        }

        let releases_json = fetch_text(RELEASES_API_URL).await?;
        select_best_strassen_tag(&releases_json, preferred_minor, allow_rc)
    }

    async fn fetch_text(url: &str) -> Result<String, Error> {
        let client = tensorfs::fetch::http(&[])
            .map_err(|e| unavailable(url, e))?
            .timeout(INDEX_TIMEOUT)
            .build()
            .map_err(|e| unavailable(url, e))?;
        let response = client
            .get(url)
            .send()
            .await
            .map_err(|e| unavailable(url, e))?;
        if response.status() == reqwest::StatusCode::NOT_FOUND {
            return Err(Error::new(
                Kind::NotFound,
                "release_not_found",
                format!("Cozy couldn't find {url} (HTTP 404)."),
            ));
        }
        let mut response = response
            .error_for_status()
            .map_err(|e| unavailable(url, e))?;
        let mut buf = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(|e| unavailable(url, e))? {
            if buf.len().saturating_add(chunk.len()) > MAX_TEXT_BYTES {
                return Err(Error::new(
                    Kind::Unavailable,
                    "sidecars_unavailable",
                    format!(
                        "{url} exceeded maximum metadata response size ({MAX_TEXT_BYTES} bytes)"
                    ),
                ));
            }
            buf.extend_from_slice(&chunk);
        }
        String::from_utf8(buf).map_err(|e| unavailable(url, e))
    }

    fn validate_native_file(name: &str, path: &Path) -> Result<(), Error> {
        let mut head = [0u8; 4];
        let mut file = File::open(path).map_err(|e| {
            Error::new(
                Kind::Internal,
                "sidecar_io_error",
                format!("Cannot open staged {name}: {e}"),
            )
        })?;
        file.read_exact(&mut head).map_err(|e| {
            Error::new(
                Kind::Validation,
                "binary_incompatible",
                format!("Staged {name} is truncated or unreadable: {e}"),
            )
        })?;
        let ok = if name == STRASSEN_APPLE_METALLIB {
            &head == b"MTLB"
        } else if cfg!(target_os = "linux") {
            &head == b"\x7fELF"
        } else if cfg!(target_os = "macos") {
            head == [0xcf, 0xfa, 0xed, 0xfe]
        } else if cfg!(windows) {
            &head[..2] == b"MZ"
        } else {
            true
        };
        if !ok {
            return Err(Error::new(
                Kind::Validation,
                "binary_incompatible",
                format!("Staged {name} does not have a valid native binary header for this OS"),
            ));
        }
        Ok(())
    }

    /// Runs `<current_exe> __cozy_runtime --check-sidecar-abi <path>` on the blocking pool in a
    /// crash-isolated, time-bounded child process to verify `cozy_kernels_abi_version()` matches
    /// `SIDECAR_ABI_VERSION`. Fails closed on missing executable, timeout, or ABI mismatch.
    async fn verify_sidecar_abi(staged_sidecar: &Path, lib_dirs: &[&Path]) -> Result<(), Error> {
        let staged = staged_sidecar.to_path_buf();
        let owned_lib_dirs: Vec<PathBuf> = lib_dirs.iter().map(|p| (*p).to_path_buf()).collect();
        tokio::task::spawn_blocking(move || verify_sidecar_abi_blocking(&staged, &owned_lib_dirs))
            .await
            .map_err(|e| {
                Error::new(
                    Kind::Internal,
                    "sidecar_abi_probe_failed",
                    format!("Sidecar ABI probe worker failed: {e}"),
                )
            })?
    }

    fn verify_sidecar_abi_blocking(
        staged_sidecar: &Path,
        lib_dirs: &[PathBuf],
    ) -> Result<(), Error> {
        use std::process::{Command, Stdio};
        const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
        const MAX_PIPE_BYTES: u64 = 64 * 1024;

        let exe = platform::exe::running()
            .or_else(|_| std::env::current_exe())
            .map_err(|e| {
                Error::new(
                    Kind::Internal,
                    "sidecar_abi_probe_failed",
                    format!(
                        "Cannot locate current cozy executable to verify sidecar ABI for {}: {e}",
                        staged_sidecar.display()
                    ),
                )
            })?;
        let mut cmd = Command::new(&exe);
        cmd.args([
            std::ffi::OsStr::new("__cozy_runtime"),
            std::ffi::OsStr::new("--check-sidecar-abi"),
            staged_sidecar.as_os_str(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

        if !lib_dirs.is_empty() {
            #[cfg(target_os = "linux")]
            let var = "LD_LIBRARY_PATH";
            #[cfg(target_os = "macos")]
            let var = "DYLD_LIBRARY_PATH";
            #[cfg(windows)]
            let var = "PATH";
            #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
            let var = "LD_LIBRARY_PATH";

            let mut paths: Vec<PathBuf> = lib_dirs.to_vec();
            if let Some(existing) = std::env::var_os(var) {
                paths.extend(std::env::split_paths(&existing));
            }
            if let Ok(joined) = std::env::join_paths(paths) {
                cmd.env(var, joined);
            }
        }

        let mut child = cmd.spawn().map_err(|e| {
            Error::new(
                Kind::Internal,
                "sidecar_abi_probe_failed",
                format!(
                    "Cannot spawn sidecar ABI check for {}: {e}",
                    staged_sidecar.display()
                ),
            )
        })?;
        let mut stdout_pipe = child.stdout.take();
        let mut stderr_pipe = child.stderr.take();
        let (status, _stdout, stderr) = std::thread::scope(|scope| -> Result<_, Error> {
            let out_t = scope.spawn(move || {
                let mut buf = Vec::new();
                if let Some(ref mut pipe) = stdout_pipe {
                    let _ = pipe.take(MAX_PIPE_BYTES).read_to_end(&mut buf);
                }
                buf
            });
            let err_t = scope.spawn(move || {
                let mut buf = Vec::new();
                if let Some(ref mut pipe) = stderr_pipe {
                    let _ = pipe.take(MAX_PIPE_BYTES).read_to_end(&mut buf);
                }
                buf
            });
            let deadline = std::time::Instant::now() + PROBE_TIMEOUT;
            let status = loop {
                match child.try_wait() {
                    Ok(Some(status)) => break status,
                    Ok(None) => {}
                    Err(e) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err(Error::new(
                            Kind::Internal,
                            "sidecar_abi_probe_failed",
                            format!(
                                "Waiting on sidecar ABI probe for {} failed: {e}",
                                staged_sidecar.display()
                            ),
                        ));
                    }
                }
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(Error::new(
                        Kind::Validation,
                        "sidecar_abi_probe_timeout",
                        format!(
                            "Sidecar ABI probe for {} timed out after {}s",
                            staged_sidecar.display(),
                            PROBE_TIMEOUT.as_secs()
                        ),
                    ));
                }
                std::thread::sleep(Duration::from_millis(25));
            };
            Ok((
                status,
                out_t.join().unwrap_or_default(),
                err_t.join().unwrap_or_default(),
            ))
        })?;
        if status.success() {
            return Ok(());
        }
        let stderr = String::from_utf8_lossy(&stderr).trim().to_owned();
        Err(Error::new(
            Kind::Validation,
            "sidecar_abi_mismatch",
            format!(
                "Staged CUDA kernel sidecar {} failed ABI verification: {}",
                staged_sidecar.display(),
                if stderr.is_empty() {
                    status.to_string()
                } else {
                    stderr
                }
            ),
        )
        .remedy("Ensure your `cozy` binary and Strassen sidecar release are from compatible minor versions (see docs/VERSIONING.md)."))
    }

    fn minor_from_version(version: &str) -> Option<String> {
        let (maj, min) = parse_major_minor(version)?;
        Some(format!("{maj}.{min}.0"))
    }

    fn refused(e: release::Refused) -> Error {
        let kind = match e.code {
            "release_not_found" => Kind::NotFound,
            "unattested" | "strassen_sidecar_protected" | "strassen_file_refused" => {
                Kind::Validation
            }
            _ => Kind::Unavailable,
        };
        Error::new(kind, e.code, e.message)
    }

    fn unavailable(url: &str, error: impl std::fmt::Display) -> Error {
        Error::new(
            Kind::Unavailable,
            "sidecars_unavailable",
            format!("Cozy couldn't download GPU sidecar metadata/assets from {url}: {error}"),
        )
        .remedy(
            "Check your network connection and try again, or pin a release with COZY_STRASSEN_RELEASE_TAG=strassen-v...",
        )
        .next("cozy doctor --install-gpu")
    }
}

#[cfg(feature = "update")]
pub use provision::{ProvisionOptions, ProvisionOutcome, ProvisionStatus, provision_local};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_cuda_targets_are_installable_on_their_platforms() {
        for (cap, tag) in [
            ("8.0", "sm80"), ("8.6", "sm86"), ("8.9", "sm89"), ("9.0", "sm90"),
            ("10.0", "sm100"), ("10.3a", "sm103"), ("12.0", "sm120"), ("12.1", "sm121"),
        ] {
            let gpu = parse_nvidia_smi_output(&format!("{cap}, device"));
            let supported = (Some(GpuBackend::Cuda(vec![tag.to_owned()])), vec![]);
            assert_eq!(detect_gpu_backend_from_gpus(&gpu, "linux"), supported, "{cap}");
            for arch in ["x86_64", "aarch64"] {
                let target = format!("{arch}-unknown-linux-gnu");
                let (asset, local) = sidecar_asset_and_local_name(&target, tag).unwrap();
                assert_eq!(asset, format!("libstrassen_kernels_{tag}-linux-{arch}.so"));
                assert_eq!(local, format!("libstrassen_kernels_{tag}.so"));
            }
            let windows = detect_gpu_backend_from_gpus(&gpu, "windows");
            if matches!(tag, "sm86" | "sm89" | "sm120") {
                assert_eq!(windows, supported);
            } else {
                assert_eq!(windows, (None, vec![tag.to_owned()]));
            }
        }
        let mixed = parse_nvidia_smi_output("10.3, first\n12.1, second\n10.3, duplicate\n8.9, third");
        assert_eq!(
            detect_gpu_backend_from_gpus(&mixed, "linux"),
            (Some(GpuBackend::Cuda(vec!["sm103".into(), "sm121".into(), "sm89".into()])), vec![])
        );
        assert_eq!(
            detect_gpu_backend_from_gpus(&mixed, "windows"),
            (Some(GpuBackend::Cuda(vec!["sm89".into()])), vec!["sm103".into(), "sm121".into()])
        );
    }

    #[test]
    fn parse_sm_arch_maps_nvidia_compute_capabilities_and_rejects_non_cuda() {
        assert_eq!(parse_sm_arch("8.0").as_deref(), Some("sm80"));
        assert_eq!(parse_sm_arch("8.6").as_deref(), Some("sm86"));
        assert_eq!(parse_sm_arch("8.9").as_deref(), Some("sm89"));
        assert_eq!(parse_sm_arch("9.0a").as_deref(), Some("sm90"));
        assert_eq!(parse_sm_arch("10.0a").as_deref(), Some("sm100"));
        assert_eq!(parse_sm_arch("12.0").as_deref(), Some("sm120"));
        assert_eq!(parse_sm_arch("SM_89").as_deref(), Some("sm89"));
        assert_eq!(parse_sm_arch("apple9"), None);
        assert_eq!(parse_sm_arch(""), None);
        assert_eq!(parse_sm_arch("cpu"), None);
        assert_eq!(parse_sm_arch("8.99"), None);
    }

    #[test]
    fn nvidia_smi_csv_parsing_handles_single_multi_and_unsupported_gpus() {
        let single = "8.9, NVIDIA GeForce RTX 4090\n";
        let gpus = parse_nvidia_smi_output(single);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].compute_cap, "8.9");
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4090");
        let (backend, unsupported) = detect_gpu_backend_from_gpus(&gpus, "linux");
        assert_eq!(backend, Some(GpuBackend::Cuda(vec!["sm89".into()])));
        assert!(unsupported.is_empty());

        // Mixed multi-GPU rig: supported RTX 5090 + unsupported Turing RTX 2080 Ti.
        let mixed = "12.0, NVIDIA GeForce RTX 5090\n7.5, NVIDIA GeForce RTX 2080 Ti\n";
        let mixed_gpus = parse_nvidia_smi_output(mixed);
        let (backend, unsupported) = detect_gpu_backend_from_gpus(&mixed_gpus, "linux");
        assert_eq!(backend, Some(GpuBackend::Cuda(vec!["sm120".into()])));
        assert_eq!(unsupported, vec!["sm75".to_owned()]);

        // Unsupported-only host returns backend=None and surfaces unsupported_sm_arches.
        let old_only = parse_nvidia_smi_output("6.1, NVIDIA GTX 1080\n");
        let (backend, unsupported) = detect_gpu_backend_from_gpus(&old_only, "linux");
        assert_eq!(backend, None);
        assert_eq!(unsupported, vec!["sm61".to_owned()]);

        // CPU-only / empty output returns None with zero downloads.
        assert_eq!(detect_gpu_backend_from_gpus(&[], "linux"), (None, vec![]));
    }

    #[test]
    fn hub_software_and_github_release_resolution_support_v01_and_rc_channels() {
        assert_eq!(
            resolve_tag_from_hub_software(r#"{"cozy":"0.1.0","strassen":"0.1.0"}"#).as_deref(),
            Some("strassen-v0.1.0")
        );
        assert_eq!(
            resolve_tag_from_hub_software(r#"{"cozy":"0.29.0","strassen":"strassen-rc-0.29.0"}"#)
                .as_deref(),
            Some("strassen-rc-0.29.0")
        );
        assert_eq!(
            resolve_tag_from_hub_software(r#"{"cozy":"0.1.0","strassen":""}"#),
            None
        );

        let releases = serde_json::json!([
            {
                "tag_name": "strassen-v0.1.0",
                "draft": false,
                "assets": [{"name": "STRASSEN-SHA256SUMS"}]
            },
            {
                "tag_name": "strassen-v0.1.2",
                "draft": false,
                "assets": [{"name": "STRASSEN-SHA256SUMS"}]
            },
            {
                "tag_name": "strassen-v0.1.3",
                "draft": true,
                "assets": [{"name": "STRASSEN-SHA256SUMS"}]
            },
            {
                "tag_name": "strassen-rc-0.29.0",
                "draft": false,
                "assets": [{"name": "STRASSEN-SHA256SUMS"}]
            }
        ])
        .to_string();

        assert_eq!(
            select_best_strassen_tag(&releases, Some("0.1.0"), false).unwrap(),
            "strassen-v0.1.2"
        );
        assert_eq!(
            select_best_strassen_tag(&releases, Some("0.29.0"), true).unwrap(),
            "strassen-rc-0.29.0"
        );
        // Stable channel ignores strassen-rc-* and picks highest published strassen-v*.
        assert_eq!(
            select_best_strassen_tag(&releases, Some("0.29.0"), false).unwrap(),
            "strassen-v0.1.2"
        );
    }

    #[test]
    fn sha256_verification_fails_closed_on_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("libstrassen_kernels_sm89.so");
        let payload = b"valid-sidecar-bytes";
        fs::write(&path, payload).unwrap();
        let expected = hex::encode(Sha256::digest(payload));

        assert_eq!(
            verify_file_sha256(&path, &expected, "sm89").unwrap(),
            expected
        );

        // Tamper 1 byte -> fail closed with sha256_mismatch.
        fs::write(&path, b"valid-sidecar-byte!").unwrap();
        let err = verify_file_sha256(&path, &expected, "sm89").unwrap_err();
        assert_eq!(err.code, "sha256_mismatch");
        assert_eq!(err.kind, Kind::Validation);
    }

    #[test]
    fn atomic_commit_swaps_installs_cleanly_and_rolls_back_on_error() {
        let dir = tempfile::tempdir().unwrap();
        let staging = dir.path().join("staging");
        let dest = dir.path().join("bin");
        fs::create_dir_all(&staging).unwrap();
        fs::create_dir_all(&dest).unwrap();

        let existing = dest.join("libllama.so");
        fs::write(&existing, b"old-llama").unwrap();

        let staged_llama = staging.join("libllama.so");
        let staged_sm89 = staging.join("libstrassen_kernels_sm89.so");
        fs::write(&staged_llama, b"new-llama").unwrap();
        fs::write(&staged_sm89, b"new-sm89").unwrap();

        // 1. Mid-batch failure (missing staged file for second item) rolls back first item!
        let bad_batch = vec![
            StagedSwap {
                name: "libllama.so".into(),
                staged: staged_llama.clone(),
                target: existing.clone(),
                symlink_target: None,
                executable: false,
            },
            StagedSwap {
                name: "missing.so".into(),
                staged: staging.join("does-not-exist.so"),
                target: dest.join("missing.so"),
                symlink_target: None,
                executable: false,
            },
        ];
        assert!(atomic_commit_swaps(&bad_batch).is_err());
        assert_eq!(fs::read(&existing).unwrap(), b"old-llama");
        assert!(
            fs::read_dir(&dest)
                .unwrap()
                .flatten()
                .all(|e| !e.file_name().to_string_lossy().contains(".previous"))
        );
        assert!(!dest.join("missing.so").exists());

        // 2. Clean batch atomically commits all files and cleans up `.previous` backups.
        let good_batch = vec![
            StagedSwap {
                name: "libllama.so".into(),
                staged: staged_llama,
                target: existing.clone(),
                symlink_target: None,
                executable: false,
            },
            StagedSwap {
                name: "libstrassen_kernels_sm89.so".into(),
                staged: staged_sm89,
                target: dest.join("libstrassen_kernels_sm89.so"),
                symlink_target: None,
                executable: true,
            },
        ];
        atomic_commit_swaps(&good_batch).unwrap();
        assert_eq!(fs::read(&existing).unwrap(), b"new-llama");
        assert_eq!(
            fs::read(dest.join("libstrassen_kernels_sm89.so")).unwrap(),
            b"new-sm89"
        );
        assert!(
            fs::read_dir(&dest)
                .unwrap()
                .flatten()
                .all(|e| !e.file_name().to_string_lossy().contains(".previous"))
        );
    }

    #[test]
    fn completeness_report_checks_multi_call_linux_sidecars() {
        let dir = tempfile::tempdir().unwrap();
        let dirs = SidecarDirs {
            bin_dir: dir.path().to_path_buf(),
            lib_dir: dir.path().to_path_buf(),
            extra_bin_dirs: vec![],
            extra_lib_dirs: vec![],
        };
        let sm89 = GpuBackend::Cuda(vec!["sm89".into()]);
        let empty = check_completeness_with(&dirs, "x86_64-unknown-linux-gnu", &sm89, false);
        assert!(!empty.is_complete());
        assert!(!empty.missing_runtime_items.contains(&"libvarena.so".into()));
        assert!(empty.missing_runtime_items.contains(&"cozy-llama".into()));
        assert!(empty.missing_runtime_items.contains(&"libllama.so".into()));
        assert_eq!(empty.missing_sm_arches, vec!["sm89".to_owned()]);

        for file in [
            "cozy-llama",
            "libllama.so.0",
            "libggml.so.0",
            "libggml-cuda.so.0",
            "libstrassen_kernels_sm89.so",
        ] {
            fs::write(dir.path().join(file), b"ok").unwrap();
        }
        let full = check_completeness_with(&dirs, "x86_64-unknown-linux-gnu", &sm89, false);
        assert!(full.is_complete());
    }

    #[test]
    fn normalize_hub_strassen_tag_rejects_non_version_sentinels() {
        assert_eq!(
            normalize_hub_strassen_tag("0.1.0").as_deref(),
            Some("strassen-v0.1.0")
        );
        assert_eq!(
            normalize_hub_strassen_tag("v0.29.15").as_deref(),
            Some("strassen-v0.29.15")
        );
        assert_eq!(
            normalize_hub_strassen_tag("strassen-v0.1.0-rc.1").as_deref(),
            Some("strassen-v0.1.0-rc.1")
        );
        assert_eq!(
            normalize_hub_strassen_tag("strassen-rc-0.29.0").as_deref(),
            Some("strassen-rc-0.29.0")
        );
        for sentinel in [
            "",
            "   ",
            "none",
            "latest",
            "bogus",
            "v",
            "vv0.1.0",
            "strassen-v",
            "strassen-vnone",
            "strassen-rc-",
            "strassen-rc-bogus",
            "../evil",
        ] {
            assert_eq!(
                normalize_hub_strassen_tag(sentinel),
                None,
                "sentinel {sentinel:?} must be rejected"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn atomic_commit_swaps_preserves_and_rolls_back_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let staging = dir.path().join("staging");
        let dest = dir.path().join("lib");
        fs::create_dir_all(&staging).unwrap();
        fs::create_dir_all(&dest).unwrap();

        let old_target = dest.join("libllama.so.0.1");
        fs::write(&old_target, b"old-llama").unwrap();
        let link_path = dest.join("libllama.so");
        platform::durable::symlink(Path::new("libllama.so.0.1"), &link_path).unwrap();

        // Mid-batch failure after replacing symlink must restore original symlink target verbatim.
        let bad_batch = vec![
            StagedSwap {
                name: "libllama.so".into(),
                staged: staging.join("libllama.so"),
                target: link_path.clone(),
                symlink_target: Some("libllama.so.0.2".into()),
                executable: false,
            },
            StagedSwap {
                name: "missing.so".into(),
                staged: staging.join("does-not-exist.so"),
                target: dest.join("missing.so"),
                symlink_target: None,
                executable: false,
            },
        ];
        assert!(atomic_commit_swaps(&bad_batch).is_err());
        assert!(
            fs::symlink_metadata(&link_path)
                .unwrap()
                .file_type()
                .is_symlink(),
            "restored target must remain a symlink"
        );
        assert_eq!(
            fs::read_link(&link_path).unwrap(),
            Path::new("libllama.so.0.1")
        );

        // Clean symlink swap updates target atomically and leaves zero leftover backup files.
        let good_batch = vec![StagedSwap {
            name: "libllama.so".into(),
            staged: staging.join("libllama.so"),
            target: link_path.clone(),
            symlink_target: Some("libllama.so.0.2".into()),
            executable: false,
        }];
        atomic_commit_swaps(&good_batch).unwrap();
        assert_eq!(
            fs::read_link(&link_path).unwrap(),
            Path::new("libllama.so.0.2")
        );
        let leftovers: Vec<_> = fs::read_dir(&dest)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".previous"))
            .collect();
        assert!(leftovers.is_empty(), "leftover backups: {leftovers:?}");
    }

    #[test]
    fn resolve_dirs_uses_versioned_sidecars_dir_for_user_installs() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        let local_exe = home.binary();
        fs::create_dir_all(local_exe.parent().unwrap()).unwrap();
        fs::write(&local_exe, b"cozy").unwrap();

        let expected = home.sidecars_versioned(env!("CARGO_PKG_VERSION"));
        let dirs = resolve_dirs(&home, Some(&local_exe)).unwrap();
        assert_eq!(dirs.bin_dir, expected);
        assert_eq!(dirs.lib_dir, expected);
        assert!(expected.is_dir());
    }
}
