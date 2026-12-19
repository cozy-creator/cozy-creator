//! On-demand local GPU kernel sidecar & legacy runtime detection and resolution (`cr-404`).
//!
//! Used by `cozy doctor`, `cozy doctor --install-gpu`, `cozy update`, and Engine boot to inspect
//! and provision native GPU sidecars without requiring the CUDA Toolkit:
//! - **Kernel Sidecars Track (100% `KERNEL_PINS`-driven):** per-SM CUDA kernel sidecar
//!   (`libstrassen_kernels_sm{arch}.so` / `.dll`) or macOS Apple Silicon Metal shader library
//!   (`strassen_kernels_apple.metallib`), pinned by exact SHA-256 + `SIDECAR_SCHEMA_HASH` inside
//!   every shipped `cozy` binary.
//! - **Legacy Runtime Track (`// LEGACY(cr-401)`):** `cozy-llama` + `libllama`/`libggml-*`/`libmtmd`
//!   + CUDA/cuDNN redistrib runtime libs until `cr-401` deletes `crates/llm`.
//!
//! Security & durability invariants:
//! - CPU-only hosts perform zero network calls and zero downloads.
//! - Pinned kernel blobs are verified directly against compiled-in SHA-256 + `SIDECAR_SCHEMA_HASH`
//!   and probed out-of-process with `--check-sidecar-abi` before atomic swap.

use std::{
    collections::BTreeSet,
    fs,
    io,
    path::{Path, PathBuf},
};

use platform::paths::Home;
use serde::{Deserialize, Serialize};
use strassen_kernels::catalog::{ARCH_SPECS, ArchSpec};

/// Filename of the universal Apple Silicon Metal shader library bundled in macOS Strassen releases.
pub const STRASSEN_APPLE_METALLIB: &str = "strassen_kernels_apple.metallib";

#[derive(Clone, Copy)]
enum ShipPlatform {
    LinuxX86_64,
    LinuxAarch64,
    LinuxAny,
    WindowsX86_64,
    Any,
}

const fn ships_on(spec: &ArchSpec, platform: ShipPlatform) -> bool {
    match platform {
        ShipPlatform::LinuxX86_64 => spec.ship_linux_x86_64,
        ShipPlatform::LinuxAarch64 => spec.ship_linux_aarch64,
        ShipPlatform::LinuxAny => spec.ship_linux_x86_64 || spec.ship_linux_aarch64,
        ShipPlatform::WindowsX86_64 => spec.ship_windows_x86_64,
        ShipPlatform::Any => {
            spec.ship_linux_x86_64 || spec.ship_linux_aarch64 || spec.ship_windows_x86_64
        }
    }
}

const fn count_sms(platform: ShipPlatform) -> usize {
    let mut count = 0;
    let mut i = 0;
    while i < ARCH_SPECS.len() {
        if ships_on(&ARCH_SPECS[i], platform) {
            count += 1;
        }
        i += 1;
    }
    count
}

const fn collect_sms<const N: usize>(platform: ShipPlatform) -> [&'static str; N] {
    let mut out = [""; N];
    let mut out_i = 0;
    let mut i = 0;
    while i < ARCH_SPECS.len() {
        if ships_on(&ARCH_SPECS[i], platform) {
            out[out_i] = ARCH_SPECS[i].arch.as_str();
            out_i += 1;
        }
        i += 1;
    }
    assert!(out_i == N);
    out
}

const LINUX_X86_64_SMS: [&str; count_sms(ShipPlatform::LinuxX86_64)] =
    collect_sms(ShipPlatform::LinuxX86_64);
const LINUX_AARCH64_SMS: [&str; count_sms(ShipPlatform::LinuxAarch64)] =
    collect_sms(ShipPlatform::LinuxAarch64);
const LINUX_SMS: [&str; count_sms(ShipPlatform::LinuxAny)] = collect_sms(ShipPlatform::LinuxAny);
const WINDOWS_SMS: [&str; count_sms(ShipPlatform::WindowsX86_64)] =
    collect_sms(ShipPlatform::WindowsX86_64);
const ALL_SHIPPED_SMS: [&str; count_sms(ShipPlatform::Any)] = collect_sms(ShipPlatform::Any);

/// All architectures with published CUDA sidecars across supported platforms.
pub const SUPPORTED_CUDA_SM_ARCHES: &[&str] = &ALL_SHIPPED_SMS;

/// Published CUDA SM targets for `os` (`"linux"` or `"windows"`), derived directly from
/// [`strassen_kernels::catalog::ARCH_SPECS`].
pub fn published_sms(os: &str) -> &'static [&'static str] {
    match os {
        "linux" => &LINUX_SMS,
        "windows" => &WINDOWS_SMS,
        _ => &[],
    }
}

/// Published CUDA SM targets for a concrete Rust target triple (`x86_64-unknown-linux-gnu`,
/// `aarch64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`), derived from [`ARCH_SPECS`].
pub fn published_sms_for_target(target: &str) -> &'static [&'static str] {
    match target {
        "x86_64-unknown-linux-gnu" => &LINUX_X86_64_SMS,
        "aarch64-unknown-linux-gnu" => &LINUX_AARCH64_SMS,
        "x86_64-pc-windows-msvc" => &WINDOWS_SMS,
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
            if let Some(pin) = strassen_kernels::pins::kernel_pin(target, sm) {
                items.push(pin.local_name.to_owned());
            } else if sm == "apple" {
                items.push(STRASSEN_APPLE_METALLIB.to_owned());
            } else if let Some((_, local_name)) = sidecar_asset_and_local_name(target, sm) {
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

/// Maps `(target, backend)` to the list of `KERNEL_PINS` `sm` keys required on this host
/// (e.g. `["sm89", "sm120"]` on NVIDIA hosts, `["apple"]` on macOS Apple Silicon).
pub fn kernel_pin_targets_for_backend(target: &str, backend: &GpuBackend) -> Vec<String> {
    match backend {
        GpuBackend::Cuda(arches) => arches.clone(),
        GpuBackend::Metal if target == "aarch64-apple-darwin" => vec!["apple".to_owned()],
        GpuBackend::Metal => Vec::new(),
    }
}

/// Resolves the download URL for a compiled-in [`strassen_kernels::pins::OwnedKernelPin`],
/// honoring an optional `COZY_DOWNLOAD_URL` mirror base override (`cr-404`).
pub fn resolve_pin_download_url(
    pin: &strassen_kernels::pins::OwnedKernelPin,
    download_url_override: Option<&str>,
) -> String {
    if let Some(mirror) = download_url_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let asset = if !pin.asset_name.is_empty() {
            pin.asset_name.as_str()
        } else {
            pin.url
                .rsplit('/')
                .next()
                .filter(|s| !s.is_empty())
                .unwrap_or(pin.local_name.as_str())
        };
        return format!("{}/{asset}", mirror.trim_end_matches('/'));
    }
    pin.url.clone()
}

/// Parses a `0x<16-hex>` (or bare 16-hex) `SIDECAR_SCHEMA_HASH` string from `KernelPinsReport`.
pub fn parse_schema_hash_hex(raw: &str) -> Option<u64> {
    let hex_str = raw
        .trim()
        .strip_prefix("0x")
        .or_else(|| raw.trim().strip_prefix("0X"))
        .unwrap_or_else(|| raw.trim());
    if hex_str.is_empty() || hex_str.len() > 16 {
        return None;
    }
    u64::from_str_radix(hex_str, 16).ok()
}

/// Maps `(target, sm_arch)` to `(remote_release_asset_name, local_installed_filename)`.
pub fn sidecar_asset_and_local_name(target: &str, sm_arch: &str) -> Option<(String, String)> {
    if sm_arch == "apple" && target == "aarch64-apple-darwin" {
        return Some((
            STRASSEN_APPLE_METALLIB.to_owned(),
            STRASSEN_APPLE_METALLIB.to_owned(),
        ));
    }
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

/// Resolves writable destination directories and fallback search directories matching
/// Engine's `local_sidecars::resolve_dirs` conventions for the current binary version.
///
/// Reserves `~/.cozy/sidecars/v<ver>/` strictly for native GPU sidecars on standard user installs
/// (`~/.local/bin/cozy`, legacy `~/.cozy/bin/cozy`, or read-only system installs such as
/// `/usr/local/bin` / Homebrew). Dedicated writable pod/custom prefixes keep their split layout.
pub fn resolve_dirs(home: &Home, installed_exe: Option<&Path>) -> io::Result<SidecarDirs> {
    resolve_dirs_for_version(home, installed_exe, env!("CARGO_PKG_VERSION"))
}

/// Normalizes a `cozy` binary version to its versioned `~/.cozy/sidecars/v<ver>/` directory key.
///
/// Strips `+...` build metadata (`0.29.0-dev+g<sha>` -> `0.29.0-dev`), and maps rolling RC
/// SemVer prereleases (`0.29.0-rc.<N>+g<sha>` -> `0.29.0-dev`) onto the workspace's `-dev`
/// sidecar directory so co-installed GPU kernels match `env!("CARGO_PKG_VERSION")` across
/// `strassen-kernels`, `cozy-runtime`, `engine`, and `api` without duplicating kernel blobs per RC.
pub fn sidecar_dir_version(version: &str) -> std::borrow::Cow<'_, str> {
    let pkg_version = version.split('+').next().unwrap_or(version);
    if crate::prerelease::is_rc_prerelease(pkg_version)
        && let Some((base, _)) = pkg_version.split_once("-rc.")
    {
        return std::borrow::Cow::Owned(format!("{base}-dev"));
    }
    std::borrow::Cow::Borrowed(pkg_version)
}

/// Like [`resolve_dirs`], targeting a specific `cozy` package version (`version`, normalized via
/// [`sidecar_dir_version`] so `0.29.0-dev+g<sha>` and `0.29.0-rc.18+g<sha>` both map to `v0.29.0-dev`).
pub fn resolve_dirs_for_version(
    home: &Home,
    installed_exe: Option<&Path>,
    version: &str,
) -> io::Result<SidecarDirs> {
    let pkg_version = sidecar_dir_version(version);
    let sidecars_dir = home.sidecars_versioned(&pkg_version);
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

/// Standard host system CUDA / cuDNN library search directories for `target`, used so
/// machines and GPU pods with system-installed CUDA 13 + cuDNN 9 are not spuriously marked
/// incomplete when checking runtime libraries alongside Cozy's sidecar directory.
pub fn system_cuda_lib_dirs(target: &str) -> Vec<PathBuf> {
    if target != CURRENT_TARGET {
        return Vec::new();
    }
    match target {
        "x86_64-unknown-linux-gnu" | "aarch64-unknown-linux-gnu" => [
            "/usr/local/cuda/lib64",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib/aarch64-linux-gnu",
            "/usr/lib64",
            "/lib/x86_64-linux-gnu",
            "/lib/aarch64-linux-gnu",
        ]
        .into_iter()
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .collect(),
        "x86_64-pc-windows-msvc" => {
            let mut dirs = Vec::new();
            if let Some(cuda) = std::env::var_os("CUDA_PATH")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
            {
                for sub in [cuda.join("bin").join("x64"), cuda.join("bin")] {
                    if sub.is_dir() && !dirs.contains(&sub) {
                        dirs.push(sub);
                    }
                }
            }
            dirs
        }
        _ => Vec::new(),
    }
}

/// Checks whether any directory in `dirs` contains an exact major-versioned Linux shared library
/// SONAME (e.g. `libcudnn.so.9`) or a patch-versioned sibling (`libcudnn.so.9.29.0`).
pub fn has_versioned_so_major(dirs: &[&Path], soname: &str) -> bool {
    let dot_prefix = format!("{soname}.");
    for dir in dirs {
        if dir.join(soname).is_file() {
            return true;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            let matches = name == soname
                || name
                    .strip_prefix(&dot_prefix)
                    .is_some_and(|ver| {
                        !ver.is_empty() && ver.bytes().all(|b| b.is_ascii_digit() || b == b'.')
                    });
            if matches && entry.path().is_file() {
                return true;
            }
        }
    }
    false
}

/// Checks whether all required native sidecars for `(target, backend)` are installed.
///
/// The Strassen runtime is embedded inside `cozy` (`cozy __cozy_runtime`, `cl-1359`), so only
/// native GPU sidecars (`cozy-llama` + llama/ggml libs, bundled or system CUDA/cuDNN runtime libs,
/// or Apple `.metallib`, and the matching per-SM CUDA kernel library) are required.
pub fn check_completeness_with(
    dirs: &SidecarDirs,
    target: &str,
    backend: &GpuBackend,
) -> CompletenessReport {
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

    match target {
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
        }
        // LEGACY(cr-401): Apple Silicon `cozy-llama` + Metal llama dylibs.
        // Universal `strassen_kernels_apple.metallib` is tracked orthogonally in the kernel
        // sidecars track (`missing_sm_arches` key `"apple"`).
        "aarch64-apple-darwin" => {
            if !has_any_file(&bin_dirs, &["cozy-llama"]) {
                missing_runtime.push("cozy-llama".to_owned());
            }
            for lib in ["libllama", "libggml"] {
                if !has_shared_lib_prefix(&lib_dirs, lib, ".dylib") {
                    missing_runtime.push(format!("{lib}.dylib"));
                }
            }
        }
        _ => {}
    }

    for sm in kernel_pin_targets_for_backend(target, backend) {
        let local_name = strassen_kernels::pins::kernel_pin(target, &sm)
            .map(|p| p.local_name.to_owned())
            .or_else(|| sidecar_asset_and_local_name(target, &sm).map(|(_, local)| local));
        if let Some(local_name) = local_name
            && !has_any_file(&lib_dirs, &[local_name.as_str()])
        {
            missing_sm.push(sm);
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
    let completeness = check_completeness_with(&dirs, CURRENT_TARGET, backend);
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

/// Options controlling explicit local GPU sidecar installation / refresh (`POST /v1/sidecars/provision`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProvisionOptions {
    /// Optional explicit Strassen release tag or version (e.g. `strassen-v0.1.0` or `0.1.0`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_tag: Option<String>,
    /// Optional TensorHub origin for `GET /v1/software` version lookup.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hub_origin: Option<String>,
    /// When true, also re-check installed sidecars against the resolved release and upgrade
    /// any whose digest changed (used by `cozy update --sidecars`).
    pub force: bool,
    /// Whether this build / config tracks RC/dev releases.
    pub dev: bool,
}

/// Outcome classification for CLI / JSON rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProvisionStatus {
    NoGpu,
    UpToDate,
    Installed,
}

/// Structured summary returned by the unified GPU sidecar installer (`cl-1370`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvisionOutcome {
    pub status: ProvisionStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_tag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<GpuBackend>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bin_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lib_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub installed_items: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unavailable_sm_arches: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unsupported_sm_arches: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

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
    fn completeness_report_checks_multi_call_linux_sidecars() {
        for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
            let dir = tempfile::tempdir().unwrap();
            let dirs = SidecarDirs {
                bin_dir: dir.path().to_path_buf(),
                lib_dir: dir.path().to_path_buf(),
                extra_bin_dirs: vec![],
                extra_lib_dirs: vec![],
            };
            let sm89 = GpuBackend::Cuda(vec!["sm89".into()]);
            let empty = check_completeness_with(&dirs, target, &sm89);
            assert!(!empty.is_complete(), "{target}");
            assert!(!empty.missing_runtime_items.contains(&"cozy-runtime".into()), "{target}");
            assert!(!empty.missing_runtime_items.contains(&"libvarena.so".into()), "{target}");
            assert!(empty.missing_runtime_items.contains(&"cozy-llama".into()), "{target}");
            assert!(empty.missing_runtime_items.contains(&"libllama.so".into()), "{target}");
            assert!(empty.missing_runtime_items.contains(&"libggml.so".into()), "{target}");
            assert!(empty.missing_runtime_items.contains(&"libggml-cuda.so".into()), "{target}");
            assert_eq!(empty.missing_sm_arches, vec!["sm89".to_owned()], "{target}");

            // Legacy `cozy-llm` alone does NOT satisfy completeness (cr-361).
            fs::write(dir.path().join("cozy-llm"), b"legacy").unwrap();
            assert!(
                check_completeness_with(&dirs, target, &sm89)
                    .missing_runtime_items
                    .contains(&"cozy-llama".into()),
                "{target}"
            );

            for file in [
                "cozy-llama",
                "libllama.so.0",
                "libggml.so.0",
                "libggml-cuda.so.0",
                "libcudart.so.13",
                "libcublas.so.13",
                "libcublasLt.so.13",
                "libcudnn.so.9",
                "libstrassen_kernels_sm89.so",
            ] {
                fs::write(dir.path().join(file), b"ok").unwrap();
            }
            let full = check_completeness_with(&dirs, target, &sm89);
            assert!(full.is_complete(), "{target}: {full:?}");
        }
    }

    #[test]
    fn provision_wire_types_roundtrip_json_with_defaults() {
        let opts: ProvisionOptions = serde_json::from_str("{}").unwrap();
        assert_eq!(opts, ProvisionOptions::default());

        let outcome = ProvisionOutcome {
            status: ProvisionStatus::UpToDate,
            release_tag: None,
            backend: Some(GpuBackend::Cuda(vec!["sm89".into()])),
            bin_dir: None,
            lib_dir: Some(PathBuf::from("/tmp/sidecars")),
            installed_items: Vec::new(),
            unavailable_sm_arches: Vec::new(),
            unsupported_sm_arches: Vec::new(),
            signer: None,
            note: None,
        };
        let encoded = serde_json::to_string(&outcome).unwrap();
        let decoded: ProvisionOutcome = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, outcome);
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

        assert_eq!(sidecar_dir_version("0.29.0"), "0.29.0");
        assert_eq!(sidecar_dir_version("0.29.0+dev.g12345678"), "0.29.0");
        assert_eq!(sidecar_dir_version("0.29.0-dev+g12345678"), "0.29.0-dev");
        assert_eq!(sidecar_dir_version("0.29.0-rc.18+g12345678"), "0.29.0-dev");
        assert_eq!(sidecar_dir_version("0.29.0-rc.18"), "0.29.0-dev");

        let rc_dirs =
            resolve_dirs_for_version(&home, Some(&local_exe), "0.29.0-rc.18+g12345678").unwrap();
        assert_eq!(rc_dirs.lib_dir, home.sidecars_versioned("0.29.0-dev"));
    }
}
