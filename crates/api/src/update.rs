//! cozy's own update, one path for `cozy update` and Calcifer's update for a package that needs a newer cozy (cl-978): a release's
//! archive for this target fetched, held to its sha256 and its GitHub attestation (`platform::release`), checked to run, and put in
//! place of the installed binary, the one it replaces kept beside it as `.cozy-previous` (design §5). Homebrew's cozy moves by
//! `brew upgrade`. `dir` serves one release's files: GitHub's (`releases/latest/download`, `download/v<version>`), or
//! `download_url`'s (`COZY_DOWNLOAD_URL`, which dist's installers read too).
use std::{
    fs::File,
    io::{self, Seek as _},
    path::{Path, PathBuf},
};

use platform::release::{self, Release, TARGET};

use crate::error::{Error, Kind};

/// A release put in place.
#[derive(Debug)]
pub struct Installed {
    pub to: String,
    pub binary: PathBuf,
    /// The archive and its sha256, and who signed it: none for Homebrew's, which holds its own.
    pub archive: String,
    pub sha256: String,
    pub signer: String,
}

/// One rolling RC prerelease binary for a host platform, parsed from `rc-<ver>`'s `SHA256SUMS`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RcRelease {
    /// Canonical RC version (`0.29.0` for `rc-0.29.0`).
    pub rc: String,
    /// Full version reported by the binary (`0.29.0-dev+g1a2b3c4d`).
    pub version: String,
    /// Asset filename on the prerelease (`cozy-0.29.0-dev+g1a2b3c4d-linux-x86_64`).
    pub file: String,
    /// Lowercase 64-hex SHA-256 digest from `SHA256SUMS`.
    pub sha256: String,
    /// Checksum index file name that supplied this entry (`SHA256SUMS` or `SHA256SUMS.old`).
    pub index: String,
    /// All `cozy` versions listed for this platform in `SHA256SUMS`, newest first.
    pub builds: Vec<String>,
}

/// The open RC minor for a `cozy` version: the minor after a release (`0.28.0` -> `0.29.0`,
/// `0.28.3` -> `0.29.0`), or a `-dev` / `-rc` build's own minor (`0.29.0-dev+g1a2b3c4d` -> `0.29.0`).
pub fn open_rc(version: &str) -> String {
    let release = version
        .split('+')
        .next()
        .unwrap_or(version)
        .trim_start_matches('v');
    let mut parts = release.split(['.', '-']);
    let major = parts.next().unwrap_or("0");
    let minor: u64 = parts
        .next()
        .and_then(|minor| minor.parse().ok())
        .unwrap_or(0);
    format!("{major}.{}.0", minor + u64::from(!release.contains('-')))
}

/// Strictly validates and normalizes an RC prerelease selector (`rc-0.29.0`, `rc/0.29.0`, or
/// `0.29.0`) into its canonical `X.Y.Z` RC version.
pub fn normalize_rc_tag(raw: &str) -> Result<String, Error> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("rc-")
        .or_else(|| trimmed.strip_prefix("rc/"))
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
        return Err(Error::new(
            Kind::Validation,
            "rc_tag_invalid",
            format!(
                "{raw:?} is not a valid RC prerelease tag (expected rc-X.Y.Z or X.Y.Z, e.g. rc-0.29.0)"
            ),
        ));
    }
    Ok(stripped.to_owned())
}

/// Where rolling RC prerelease `rc_version` is served: `download_url`'s, else GitHub's `rc-<ver>`.
pub fn rc_dir(download_url: Option<&str>, rc_version: &str) -> Result<String, Error> {
    let rc = normalize_rc_tag(rc_version)?;
    match download_url {
        Some(url) => Ok(url.trim_end_matches('/').to_owned()),
        None => Ok(crate::prerelease::rc("cozy-creator", &rc)),
    }
}

/// This host's `<os>/<arch>` platform tag as named by `rc-dev.yaml` assets (`linux/x86_64`).
pub fn current_platform() -> String {
    format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH)
}

/// Selects and validates the newest `cozy` build for `platform` from an RC prerelease `SHA256SUMS`.
pub fn parse_rc_release(
    rc_version: &str,
    sums: &str,
    index: &str,
    platform: &str,
) -> Result<RcRelease, Error> {
    let rc = normalize_rc_tag(rc_version)?;
    let all_builds = crate::prerelease::rc_builds(sums, "cozy", platform);
    let Some(build) = all_builds.first() else {
        return Err(Error::new(
            Kind::NotFound,
            "release_not_found",
            format!("rc-{rc} has no cozy build for {platform}"),
        ));
    };
    validate_safe_asset_name(&build.file)?;
    if build.sha256.len() != 64 || !build.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::new(
            Kind::Validation,
            "invalid_checksum",
            format!("invalid sha256 for {} in {index}", build.file),
        ));
    }
    let builds = all_builds.iter().map(|b| b.version.clone()).collect();
    Ok(RcRelease {
        rc,
        version: build.version.clone(),
        file: build.file.clone(),
        sha256: build.sha256.to_ascii_lowercase(),
        index: index.to_owned(),
        builds,
    })
}

/// Reads the rolling RC prerelease `SHA256SUMS` (falling back to `SHA256SUMS.old` while CI swaps
/// the index), verifies its Sigstore attestation bundle (`SHA256SUMS.sigstore.jsonl` signed by
/// `rc-dev.yaml` on `refs/heads/rc/<rc>`), and returns the newest `cozy` build for this host
/// platform (xs-248, CL-9).
pub async fn rc_release(dir: &str, rc_version: &str) -> Result<RcRelease, Error> {
    let rc = normalize_rc_tag(rc_version)?;
    let resolved = crate::prerelease::fetch_verified_rc_sums(dir, &rc, |url| async move {
        match text(&url).await {
            Ok(body) => Ok(Some(body)),
            Err(e) if e.code == "release_not_found" => Ok(None),
            Err(e) => Err(e),
        }
    })
    .await?
    .ok_or_else(|| {
        Error::new(
            Kind::NotFound,
            "release_not_found",
            format!("Cozy couldn't find SHA256SUMS or SHA256SUMS.old at {dir}."),
        )
    })?;
    parse_rc_release(&rc, &resolved.sums, &resolved.index, &current_platform())
}

/// Verifies the per-file Sigstore attestation bundle (`<file>.sigstore.jsonl`, signed by
/// `rc-dev.yaml` on `refs/heads/rc/<rc>` at the build's `+g<sha8>` commit), downloads,
/// SHA-256-verifies, probes (`--version`), and atomically swaps a rolling RC `cozy` binary into
/// `binary`, keeping the previous binary beside it as `.cozy-previous` (xs-248).
pub async fn install_rc(
    dir: &str,
    release: &RcRelease,
    binary: &Path,
    moved: &mut (dyn FnMut(u64) + Send),
) -> Result<Installed, Error> {
    if homebrew(binary).is_some() {
        return Err(Error::new(
            Kind::Conflict,
            "rc_homebrew_unsupported",
            format!(
                "{} is managed by Homebrew, which does not distribute rolling RC builds",
                binary.display()
            ),
        ));
    }
    validate_safe_asset_name(&release.file)?;
    let folder = binary
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if !folder.exists() {
        std::fs::create_dir_all(folder)
            .map_err(|e| unwritable(binary, "create directory for", e))?;
    }
    tempfile::Builder::new()
        .prefix(".cozy-writable-")
        .tempfile_in(folder)
        .map_err(|e| unwritable(binary, "write next to", e))?;
    let url = format!("{dir}/{}", release.file);
    let bundles_url = format!("{dir}/{}", crate::prerelease::rc_build_bundle_asset(&release.file));
    let bundles_text = text(&bundles_url).await.map_err(|e| {
        if e.code == "release_not_found" {
            Error::new(
                Kind::Validation,
                "unattested",
                format!("rolling RC build {} has no Sigstore bundle at {bundles_url}", release.file),
            )
        } else {
            e
        }
    })?;
    let build = crate::prerelease::Build {
        file: release.file.clone(),
        sha256: release.sha256.clone(),
        version: release.version.clone(),
    };
    let verified = crate::prerelease::verify_rc_build(&release.rc, &build, &bundles_url, &bundles_text)?;
    let part =
        part_file(folder, &release.sha256).map_err(|e| unwritable(binary, "write next to", e))?;
    let (archive, sha256) = tensorfs::fetch::get_pinned_into(&url, &part, moved)
        .await
        .map_err(|e| unavailable(&url, e))?;
    let installed = verify_and_install_rc_file(release, archive, &sha256, &url, binary, &verified.signer);
    drop(part);
    installed
}

/// Where release `wanted` (none: the Latest) is served: `download_url`'s, else GitHub's.
pub fn dir(download_url: Option<&str>, wanted: Option<&str>) -> Result<String, Error> {
    match download_url {
        Some(url) => Ok(url.trim_end_matches('/').to_owned()),
        None => release::dir(wanted).map_err(refused),
    }
}

/// The release `dir` serves, for this target; `wanted` when named.
pub async fn release(dir: &str, wanted: Option<&str>) -> Result<Release, Error> {
    let manifest = text(&format!("{dir}/dist-manifest.json")).await?;
    Release::read(dir, &manifest, wanted).map_err(refused)
}

/// Puts `release` (served by `dir`; `download_url`: `dir` is that) in place of `binary`, the installed cozy: Homebrew's by `brew
/// upgrade`, any other fetched, verified and swapped in. `moved`: the archive's bytes so far.
pub async fn install(dir: &str, download_url: bool, release: &Release, binary: &Path, moved: &mut (dyn FnMut(u64) + Send)) -> Result<Installed, Error> {
    if let Some(stable) = homebrew(binary) {
        return brew_upgrade(&stable, &release.version).await;
    }
    // Its folder takes the new binary beside it before anything is fetched: one that isn't this user's says so at once.
    let folder = binary.parent().unwrap_or(Path::new("."));
    tempfile::Builder::new().prefix(".cozy-writable-").tempfile_in(folder).map_err(|e| unwritable(binary, "write next to", e))?;
    let url = match download_url {
        true => format!("{dir}/{}", release.archive),
        false => release.url(),
    };
    let bundles = format!("{url}.sigstore.jsonl");
    let signer = release.signer(&bundles, &text(&bundles).await?).map_err(refused)?;
    let part = part_file(folder, &release.sha256).map_err(|e| unwritable(binary, "write next to", e))?;
    let (archive, sha256) = tensorfs::fetch::get_pinned_into(&url, &part, moved).await.map_err(|e| unavailable(&url, e))?;
    if sha256 != release.sha256 {
        drop(archive);
        return Err(Error::new(Kind::Validation, "checksum_mismatch", format!("The download from {url} doesn't match its release (sha256 {sha256}). Try the update again.")));
    }
    let new = unpack(release, archive, binary).map_err(|e| unwritable(binary, "unpack the update next to", e))?;
    drop(part);
    let version = &release.version;
    let runs = std::process::Command::new(&new).arg("--version").output().map_err(|e| local("run the new binary", e))?;
    if String::from_utf8_lossy(&runs.stdout).trim() != format!("cozy {version}") {
        return Err(Error::new(
            Kind::Validation,
            "new_binary_refused",
            format!("cozy {version} for {TARGET} doesn't run on this computer: {}", String::from_utf8_lossy(&runs.stderr).trim()),
        ));
    }
    keep_previous(binary).map_err(|e| unwritable(binary, "keep a backup next to", e))?;
    platform::durable::replace_program(binary, &new).map_err(|e| unwritable(binary, "replace", e))?;
    Ok(Installed { to: version.clone(), binary: binary.to_owned(), archive: release.archive.clone(), sha256, signer })
}

/// Homebrew's `<prefix>/bin/cozy` for a cozy it installed at `<prefix>/Cellar/<formula>/<version>/bin/cozy`, a path every upgrade
/// moves.
pub fn homebrew(exe: &Path) -> Option<PathBuf> {
    let exe = exe.canonicalize().unwrap_or_else(|_| exe.to_owned());
    let bin = exe.parent()?;
    let cellar = bin.parent()?.parent()?.parent()?;
    if bin.file_name()? != "bin" || cellar.file_name()? != "Cellar" {
        return None;
    }
    Some(cellar.parent()?.join("bin").join(exe.file_name()?))
}

/// Homebrew's cozy at `stable` (`<prefix>/bin/cozy`) moved to `wanted` or newer by `brew upgrade`, as Homebrew updates what it
/// installed. One it holds (`brew pin`) stays, refused naming the commands that move it.
async fn brew_upgrade(stable: &Path, wanted: &str) -> Result<Installed, Error> {
    let formula = stable.canonicalize().ok().and_then(|exe| Some(exe.parent()?.parent()?.parent()?.file_name()?.to_str()?.to_owned())).unwrap_or_else(|| "cozy".into());
    let brew = stable.with_file_name("brew");
    let run = move |args: Vec<String>| {
        let brew = brew.clone();
        async move {
            tokio::task::spawn_blocking(move || std::process::Command::new(&brew).args(&args).env("HOMEBREW_NO_INSTALL_CLEANUP", "1").output())
                .await
                .map_err(|e| io::Error::other(e.to_string()))
                .and_then(|out| out)
        }
    };
    let upgrade = format!("brew upgrade {formula}");
    let pinned = run(vec!["list".into(), "--pinned".into()]).await.map_err(|e| brew_failed(&upgrade, e.to_string()))?;
    if String::from_utf8_lossy(&pinned.stdout).lines().any(|line| line.trim() == formula) {
        return Err(Error::new(Kind::Conflict, "homebrew_pinned", format!("Homebrew has {formula} pinned, so cozy {wanted} wasn't installed. Unpin it, then upgrade."))
            .next(format!("brew unpin {formula} && {upgrade}")));
    }
    let out = run(vec!["upgrade".into(), formula.clone()]).await.map_err(|e| brew_failed(&upgrade, e.to_string()))?;
    if !out.status.success() {
        let said = String::from_utf8_lossy(&out.stderr);
        return Err(brew_failed(&upgrade, said.lines().rev().find(|line| !line.trim().is_empty()).unwrap_or("it failed").trim().to_owned()));
    }
    let runs = std::process::Command::new(stable).arg("--version").output().map_err(|e| local("run Homebrew's cozy", e))?;
    let said = String::from_utf8_lossy(&runs.stdout).trim().trim_start_matches("cozy ").to_owned();
    if !newer(&said, wanted) && said != wanted {
        return Err(brew_failed(&upgrade, format!("it left cozy {said}, not {wanted}; its tap may not have {wanted} yet")));
    }
    Ok(Installed { to: said, binary: stable.to_owned(), archive: String::new(), sha256: String::new(), signer: "Homebrew".into() })
}

fn brew_failed(upgrade: &str, why: String) -> Error {
    Error::new(Kind::Unavailable, "homebrew_upgrade_failed", format!("Homebrew couldn't update cozy: {why}.")).next(upgrade.to_owned())
}

/// Whether release `a` is newer than `b` (`0.26.0` over `0.25.3`), build metadata aside. Unparsable: not newer.
pub fn newer(a: &str, b: &str) -> bool {
    match (semver::Version::parse(a.trim_start_matches('v')), semver::Version::parse(b.trim_start_matches('v'))) {
        (Ok(a), Ok(b)) => a.cmp_precedence(&b).is_gt(),
        _ => false,
    }
}

/// A release's major: across one cozy doesn't update itself (Paul, 11-13). Pre-1.0 a minor is a minor, so `0.x` is major 0.
pub fn major(version: &str) -> u64 {
    semver::Version::parse(version.trim_start_matches('v')).map_or(u64::MAX, |version| version.major)
}

/// Keeps the binary being replaced beside it as `.cozy-previous`, a machine's rollback when the new one never serves.
fn keep_previous(binary: &Path) -> io::Result<()> {
    let previous = binary.with_file_name(".cozy-previous");
    #[cfg(windows)]
    {
        // A detached vault supervisor may still run from the previous image: move aside rather than removing.
        platform::durable::replace_program(&previous, binary)
    }
    #[cfg(not(windows))]
    {
        match std::fs::remove_file(&previous) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
        std::fs::hard_link(binary, &previous).or_else(|_| std::fs::copy(binary, &previous).map(drop))
    }
}

/// Writes the archive's `cozy` beside `binary` (a file there can run, and the swap stays on one disk).
fn unpack(release: &Release, archive: File, binary: &Path) -> io::Result<tempfile::TempPath> {
    let mut file = tempfile::Builder::new()
        .prefix(".cozy-update-")
        .suffix(std::env::consts::EXE_SUFFIX)
        .tempfile_in(binary.parent().unwrap_or(Path::new(".")))?;
    release.unpack(archive, &mut file)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.as_file().set_permissions(std::fs::Permissions::from_mode(0o755))?;
    }
    // Closed: neither OS runs a file another handle still writes.
    Ok(file.into_temp_path())
}

/// Copies a verified raw `cozy` binary beside `binary` with executable permissions and closes
/// the write handle before probing and swapping.
fn stage_binary(mut src: File, binary: &Path) -> io::Result<tempfile::TempPath> {
    src.rewind()?;
    let folder = binary
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = tempfile::Builder::new()
        .prefix(".cozy-update-")
        .suffix(std::env::consts::EXE_SUFFIX)
        .tempfile_in(folder)?;
    io::copy(&mut src, &mut file)?;
    file.as_file().sync_all()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.as_file()
            .set_permissions(std::fs::Permissions::from_mode(0o755))?;
    }
    Ok(file.into_temp_path())
}

fn validate_safe_asset_name(name: &str) -> Result<(), Error> {
    if name.is_empty()
        || name.contains(['/', '\\', '\0'])
        || name.contains("..")
        || name.starts_with('.')
    {
        return Err(Error::new(
            Kind::Validation,
            "invalid_asset_name",
            format!("refusing unsafe RC asset filename {name:?}"),
        ));
    }
    Ok(())
}

/// Verifies a downloaded RC binary's SHA-256 and `--version` output, backs up any existing
/// binary to `.cozy-previous`, and atomically swaps the new binary into `binary`.
fn verify_and_install_rc_file(
    release: &RcRelease,
    downloaded: File,
    actual_sha256: &str,
    url: &str,
    binary: &Path,
    signer: &str,
) -> Result<Installed, Error> {
    if !actual_sha256.eq_ignore_ascii_case(&release.sha256) {
        drop(downloaded);
        return Err(Error::new(
            Kind::Validation,
            "checksum_mismatch",
            format!(
                "The download from {url} doesn't match {} (got sha256 {actual_sha256}, expected {}). Try the update again.",
                release.index, release.sha256
            ),
        ));
    }
    let new = stage_binary(downloaded, binary)
        .map_err(|e| unwritable(binary, "stage the update next to", e))?;
    let version = &release.version;
    let runs = std::process::Command::new(&new)
        .arg("--version")
        .output()
        .map_err(|e| local("run the new binary", e))?;
    if !runs.status.success()
        || String::from_utf8_lossy(&runs.stdout).trim() != format!("cozy {version}")
    {
        return Err(Error::new(
            Kind::Validation,
            "new_binary_refused",
            format!(
                "cozy {version} for {} doesn't run on this computer: {}",
                current_platform(),
                String::from_utf8_lossy(&runs.stderr).trim()
            ),
        ));
    }
    if binary.exists() {
        keep_previous(binary).map_err(|e| unwritable(binary, "keep a backup next to", e))?;
    }
    platform::durable::replace_program(binary, &new)
        .map_err(|e| unwritable(binary, "replace", e))?;
    Ok(Installed {
        to: version.clone(),
        binary: binary.to_owned(),
        archive: release.file.clone(),
        sha256: actual_sha256.to_ascii_lowercase(),
        signer: signer.to_owned(),
    })
}

/// Co-installs any compiled-in pinned kernel sidecars (CUDA `.so`/`.dll` or macOS `.metallib`)
/// required by the newly installed `cozy` binary at `binary` for this host's detected local GPU(s)
/// (`cr-404`).
///
/// - CPU-only hosts: immediate no-op with zero network calls.
/// - Queries `<binary> __cozy_runtime --print-kernel-pins` so the newly installed `cozy` binary's
///   exact pins are honored (never the old updater process's pins).
/// - Warm matches (`file_sha256 == pin.sha256` and passing header/ABI probe) perform zero network
///   calls; missing or mismatched blobs are fetched directly from `pin.url` (honoring
///   `download_url` / `COZY_DOWNLOAD_URL` mirror override if set), verified against `pin.sha256`
///   and `<binary> __cozy_runtime --check-sidecar-abi` (or `MTLB` magic on macOS), and atomically
///   swapped under `~/.cozy/sidecars/.install.lock`.
pub async fn co_install_pinned_kernels(
    home: &platform::paths::Home,
    binary: &Path,
    version: &str,
    download_url: Option<&str>,
) -> Result<Vec<String>, Error> {
    let probe = crate::sidecars::detect_local_gpus();
    let Some(backend) = probe.backend else {
        return Ok(Vec::new());
    };
    let required_sms = crate::sidecars::kernel_pin_targets_for_backend(TARGET, &backend);
    if required_sms.is_empty() {
        return Ok(Vec::new());
    }

    let pins_out = std::process::Command::new(binary)
        .args(["__cozy_runtime", "--print-kernel-pins"])
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| local("query kernel pins from the new cozy binary", e))?;
    if !pins_out.status.success() {
        let stderr = String::from_utf8_lossy(&pins_out.stderr);
        if stderr.contains("--print-kernel-pins")
            && (stderr.contains("unexpected argument")
                || stderr.contains("wasn't expected")
                || stderr.contains("unrecognized")
                || stderr.contains("unknown option"))
        {
            return Ok(Vec::new());
        }
        return Err(Error::new(
            Kind::Validation,
            "kernel_pins_probe_failed",
            format!(
                "{} __cozy_runtime --print-kernel-pins failed: {}",
                binary.display(),
                stderr.trim()
            ),
        ));
    }
    let report: strassen_kernels::pins::KernelPinsReport =
        serde_json::from_slice(&pins_out.stdout).map_err(|e| {
            Error::new(
                Kind::Validation,
                "kernel_pins_probe_failed",
                format!("invalid kernel pins JSON from {}: {e}", binary.display()),
            )
        })?;
    let Some(expected_schema_hash) = crate::sidecars::parse_schema_hash_hex(&report.schema_hash)
    else {
        return Err(Error::new(
            Kind::Validation,
            "kernel_pins_probe_failed",
            format!("unparseable schema_hash {:?} in kernel pins report", report.schema_hash),
        ));
    };

    let dirs = crate::sidecars::resolve_dirs_for_version(home, Some(binary), version)
        .map_err(|e| local("prepare local GPU sidecar directory", e))?;
    let sidecars_root = home.sidecars();
    std::fs::create_dir_all(&sidecars_root)
        .map_err(|e| local("create ~/.cozy/sidecars", e))?;
    let _lock = platform::lock::LockFile::new(sidecars_root.join(".install.lock"))
        .lock(platform::lock::Kind::Exclusive)
        .map_err(|e| local("lock ~/.cozy/sidecars", io::Error::from(e)))?;

    let all_lib_dirs = dirs.all_lib_dirs();
    let mut installed = Vec::new();
    for sm in &required_sms {
        let Some(pin) = report.pins.iter().find(|p| p.target == TARGET && p.sm == *sm) else {
            if report.strict {
                return Err(Error::new(
                    Kind::Validation,
                    "kernel_pin_missing",
                    format!("cozy {version} has no kernel pin for ({TARGET}, {sm})"),
                ));
            }
            continue;
        };
        if !strassen_kernels::pins::is_valid_sha256_hex(&pin.sha256)
            || pin.schema_hash != expected_schema_hash
        {
            if report.strict {
                return Err(Error::new(
                    Kind::Validation,
                    "kernel_pin_invalid",
                    format!(
                        "cozy {version} kernel pin ({TARGET}, {sm}) has invalid sha256 or schema_hash"
                    ),
                ));
            }
            continue;
        }
        let is_metal = pin.local_name == release::STRASSEN_APPLE_METALLIB;
        if !is_metal && !release::is_exact_cuda_sidecar_filename(&pin.local_name) {
            return Err(Error::new(
                Kind::Validation,
                "strassen_sidecar_protected",
                format!("refusing unsafe pinned kernel filename {:?}", pin.local_name),
            ));
        }

        let existing = all_lib_dirs
            .iter()
            .map(|d| d.join(&pin.local_name))
            .find(|p| p.is_file());
        if let Some(ref existing_path) = existing
            && file_sha256_hex(existing_path)
                .ok()
                .is_some_and(|sha| sha.eq_ignore_ascii_case(&pin.sha256))
            && probe_pinned_kernel_file(binary, existing_path, is_metal, &all_lib_dirs).is_ok()
        {
            continue;
        }

        let url = crate::sidecars::resolve_pin_download_url(pin, download_url);
        if url.is_empty() {
            continue;
        }
        let part = part_file(&dirs.lib_dir, &pin.sha256)
            .map_err(|e| local("create temporary kernel download file", e))?;
        let mut noop = |_: u64| {};
        let (downloaded, actual_sha) = tensorfs::fetch::get_pinned_into(&url, &part, &mut noop)
            .await
            .map_err(|e| unavailable(&url, e))?;
        if !actual_sha.eq_ignore_ascii_case(&pin.sha256) {
            drop(downloaded);
            return Err(Error::new(
                Kind::Validation,
                "checksum_mismatch",
                format!(
                    "pinned kernel {} from {url} sha256 {actual_sha} does not match pin {}",
                    pin.local_name, pin.sha256
                ),
            ));
        }
        let staged = stage_binary(downloaded, &dirs.lib_dir.join(&pin.local_name))
            .map_err(|e| local("stage pinned kernel sidecar", e))?;
        drop(part);
        probe_pinned_kernel_file(binary, &staged, is_metal, &all_lib_dirs)?;
        let dest = dirs.lib_dir.join(&pin.local_name);
        platform::durable::replace_program(&dest, &staged)
            .map_err(|e| local(&format!("install {}", dest.display()), e))?;
        installed.push(pin.local_name.clone());
    }

    Ok(installed)
}

fn file_sha256_hex(path: &Path) -> io::Result<String> {
    use io::Read as _;
    use sha2::{Digest as _, Sha256};
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn probe_pinned_kernel_file(
    binary: &Path,
    path: &Path,
    is_metal: bool,
    lib_dirs: &[&Path],
) -> Result<(), Error> {
    if is_metal {
        use io::Read as _;
        let mut magic = [0u8; 4];
        File::open(path)
            .and_then(|mut f| f.read_exact(&mut magic))
            .map_err(|e| local("read staged metallib header", e))?;
        if &magic != b"MTLB" {
            return Err(Error::new(
                Kind::Validation,
                "sidecar_abi_mismatch",
                format!("{} is not a valid Apple Metal library (missing MTLB header)", path.display()),
            ));
        }
        return Ok(());
    }
    let mut cmd = std::process::Command::new(binary);
    cmd.args(["__cozy_runtime", "--check-sidecar-abi"])
        .arg(path)
        .stdin(std::process::Stdio::null());
    if !lib_dirs.is_empty() {
        #[cfg(target_os = "linux")]
        let var = "LD_LIBRARY_PATH";
        #[cfg(target_os = "macos")]
        let var = "DYLD_LIBRARY_PATH";
        #[cfg(windows)]
        let var = "PATH";
        #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
        let var = "LD_LIBRARY_PATH";
        let mut paths: Vec<PathBuf> = lib_dirs.iter().map(|p| (*p).to_path_buf()).collect();
        if let Some(existing) = std::env::var_os(var) {
            paths.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            cmd.env(var, joined);
        }
    }
    let out = cmd
        .output()
        .map_err(|e| local("probe staged kernel sidecar ABI", e))?;
    if !out.status.success() {
        return Err(Error::new(
            Kind::Validation,
            "sidecar_abi_mismatch",
            format!(
                "kernel sidecar {} failed ABI verification: {}",
                path.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            ),
        ));
    }
    Ok(())
}

/// A release document, read whole by TensorFS's one GET rule; the archive it names is held to its digest.
async fn text(url: &str) -> Result<String, Error> {
    let mut body = Vec::new();
    let mut sink = |at: u64, frame: &[u8]| -> tensorfs::err::Result<()> {
        body.truncate(at as usize);
        body.extend_from_slice(frame);
        Ok(())
    };
    match tensorfs::fetch::get_pinned(url, 0, &mut sink).await {
        Ok(()) => String::from_utf8(body).map_err(|e| unavailable(url, e)),
        Err(e) if e.code == tensorfs::err::Code::REF_NOT_FOUND => Err(Error::new(Kind::NotFound, "release_not_found", format!("Cozy couldn't find {url}."))),
        Err(e) => Err(unavailable(url, e)),
    }
}

fn refused(e: release::Refused) -> Error {
    let kind = match e.code {
        "release_not_found" => Kind::NotFound,
        "unattested" => Kind::Validation,
        _ => Kind::Unavailable,
    };
    Error::new(kind, e.code, e.message)
}

fn unavailable(url: &str, error: impl std::fmt::Display) -> Error {
    Error::new(Kind::Unavailable, "release_unavailable", format!("Cozy couldn't download {url}: {error}"))
}

/// The installed binary's folder isn't this user's to write (a system-wide install): its owner updates it.
fn unwritable(binary: &Path, op: &str, error: io::Error) -> Error {
    match error.kind() {
        io::ErrorKind::PermissionDenied | io::ErrorKind::ReadOnlyFilesystem => {
            Error::new(Kind::Conflict, "cozy_unwritable", format!("Cozy doesn't have permission to {op} {}: {error}. Run the update with sudo.", binary.display())).next("sudo cozy update")
        }
        _ => local(&format!("{op} {}", binary.display()), error),
    }
}

/// A unique temporary `.part` path in `folder` so concurrent updates never collide on one name,
/// automatically removed when dropped.
fn part_file(folder: &Path, sha256: &str) -> io::Result<tempfile::TempPath> {
    let prefix = format!(".cozy-{}-", sha256.get(..12).unwrap_or_default());
    Ok(tempfile::Builder::new()
        .prefix(&prefix)
        .suffix(".part")
        .tempfile_in(folder)?
        .into_temp_path())
}

fn local(op: &str, error: io::Error) -> Error {
    Error::new(Kind::Internal, "update_failed", format!("The update couldn't {op}: {error}."))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    #[test]
    fn part_file_uses_unique_names_and_cleans_up_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let sha = "abcdef0123456789abcdef";
        let first = part_file(dir.path(), sha).unwrap();
        let second = part_file(dir.path(), sha).unwrap();
        assert_ne!(first.as_os_str(), second.as_os_str());
        let first_path = first.to_path_buf();
        let second_path = second.to_path_buf();
        assert!(first_path.exists());
        assert!(second_path.exists());
        drop(first);
        drop(second);
        assert!(!first_path.exists());
        assert!(!second_path.exists());
    }

    #[test]
    fn open_rc_computes_next_minor_for_releases_and_keeps_dev_minor() {
        assert_eq!(open_rc("0.28.0"), "0.29.0");
        assert_eq!(open_rc("0.28.3"), "0.29.0");
        assert_eq!(open_rc("0.28.0+dev.g12345678"), "0.29.0");
        assert_eq!(open_rc("0.29.0-dev+gdeadbeef"), "0.29.0");
        assert_eq!(open_rc("0.29.0-dev"), "0.29.0");
        assert_eq!(open_rc("0.29.0-rc.1"), "0.29.0");
    }

    #[test]
    fn normalize_rc_tag_accepts_canonical_forms_and_rejects_invalid() {
        assert_eq!(normalize_rc_tag("rc-0.29.0").unwrap(), "0.29.0");
        assert_eq!(normalize_rc_tag("rc/0.29.0").unwrap(), "0.29.0");
        assert_eq!(normalize_rc_tag("0.29.0").unwrap(), "0.29.0");
        assert_eq!(normalize_rc_tag("  rc-0.30.0  ").unwrap(), "0.30.0");

        for bad in [
            "",
            "rc-0.29",
            "v0.29.0",
            "latest",
            "../rc-0.29.0",
            "rc-0.29.0/evil",
            "rc-0.29.0-dev",
        ] {
            let err = normalize_rc_tag(bad).unwrap_err();
            assert_eq!(err.kind, Kind::Validation, "for {bad:?}");
            assert_eq!(err.code, "rc_tag_invalid", "for {bad:?}");
        }
    }

    #[test]
    fn rc_dir_resolves_github_prerelease_or_download_url() {
        assert_eq!(
            rc_dir(None, "rc-0.29.0").unwrap(),
            "https://github.com/cozy-creator/cozy-creator/releases/download/rc-0.29.0"
        );
        assert_eq!(
            rc_dir(Some("http://127.0.0.1:8080/rc/"), "0.29.0").unwrap(),
            "http://127.0.0.1:8080/rc"
        );
        assert_eq!(rc_dir(None, "../bad").unwrap_err().code, "rc_tag_invalid");
    }

    #[test]
    fn parse_rc_release_selects_newest_matching_platform_and_validates_entries() {
        let newest_sha = "A".repeat(64);
        let older_sha = "b".repeat(64);
        let arm_sha = "c".repeat(64);
        let whl_sha = "d".repeat(64);
        let sums = format!(
            "{whl_sha}  tensorfs-0.29.0.dev3709+g2a1daeb1-cp311-abi3-manylinux_2_28_x86_64.whl\n\
             {arm_sha}  cozy-0.29.0-dev+g11111111-linux-aarch64\n\
             {newest_sha}  cozy-0.29.0-dev+gdeadbeef-linux-x86_64\n\
             {older_sha}  cozy-0.29.0-dev+g00000000-linux-x86_64\n"
        );

        let parsed =
            parse_rc_release("rc-0.29.0", &sums, "SHA256SUMS", "linux/x86_64").unwrap();
        assert_eq!(parsed.rc, "0.29.0");
        assert_eq!(parsed.version, "0.29.0-dev+gdeadbeef");
        assert_eq!(parsed.file, "cozy-0.29.0-dev+gdeadbeef-linux-x86_64");
        assert_eq!(parsed.sha256, "a".repeat(64));
        assert_eq!(parsed.index, "SHA256SUMS");

        let missing =
            parse_rc_release("rc-0.29.0", &sums, "SHA256SUMS", "macos/aarch64").unwrap_err();
        assert_eq!(missing.kind, Kind::NotFound);
        assert_eq!(missing.code, "release_not_found");

        let bad_hex = format!(
            "{}  cozy-0.29.0-dev+gdeadbeef-linux-x86_64\n",
            "z".repeat(64)
        );
        let err = parse_rc_release("0.29.0", &bad_hex, "SHA256SUMS", "linux/x86_64").unwrap_err();
        assert_eq!(err.code, "invalid_checksum");

        let traversal = format!(
            "{}  cozy-../evil-linux-x86_64\n",
            "e".repeat(64)
        );
        let err =
            parse_rc_release("0.29.0", &traversal, "SHA256SUMS", "linux/x86_64").unwrap_err();
        assert_eq!(err.code, "invalid_asset_name");
    }

    #[test]
    fn verify_and_install_rc_file_rejects_sha256_mismatch_without_modifying_binary() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("cozy");
        std::fs::write(&target, b"original-binary").unwrap();

        let mut downloaded = tempfile::tempfile().unwrap();
        downloaded.write_all(b"tampered-bytes").unwrap();
        downloaded.rewind().unwrap();

        let release = RcRelease {
            rc: "0.29.0".into(),
            version: "0.29.0-dev+gdeadbeef".into(),
            file: "cozy-0.29.0-dev+gdeadbeef-linux-x86_64".into(),
            sha256: "a".repeat(64),
            index: "SHA256SUMS".into(),
            builds: vec!["0.29.0-dev+gdeadbeef".into()],
        };

        let err = verify_and_install_rc_file(
            &release,
            downloaded,
            &"b".repeat(64),
            "https://example.invalid/cozy",
            &target,
            "rc-dev.yaml@refs/heads/rc/0.29.0",
        )
        .unwrap_err();
        assert_eq!(err.kind, Kind::Validation);
        assert_eq!(err.code, "checksum_mismatch");
        assert_eq!(std::fs::read(&target).unwrap(), b"original-binary");
        assert!(!dir.path().join(".cozy-previous").exists());
    }

    #[cfg(unix)]
    #[test]
    fn verify_and_install_rc_file_probes_version_and_swaps_atomically() {
        use sha2::{Digest as _, Sha256};

        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("cozy");
        std::fs::write(&target, b"old-cozy-binary").unwrap();

        // Wrong --version output must be rejected without touching the installed binary.
        let wrong_script = b"#!/bin/sh\necho \"cozy 0.28.0\"\n";
        let wrong_sha = hex::encode(Sha256::digest(wrong_script));
        let mut wrong_file = tempfile::tempfile().unwrap();
        wrong_file.write_all(wrong_script).unwrap();
        wrong_file.rewind().unwrap();
        let wrong_release = RcRelease {
            rc: "0.29.0".into(),
            version: "0.29.0-dev+gdeadbeef".into(),
            file: "cozy-0.29.0-dev+gdeadbeef-linux-x86_64".into(),
            sha256: wrong_sha.clone(),
            index: "SHA256SUMS".into(),
            builds: vec!["0.29.0-dev+gdeadbeef".into()],
        };
        let err = verify_and_install_rc_file(
            &wrong_release,
            wrong_file,
            &wrong_sha,
            "https://example.invalid/cozy",
            &target,
            "rc-dev.yaml@refs/heads/rc/0.29.0",
        )
        .unwrap_err();
        assert_eq!(err.kind, Kind::Validation);
        assert_eq!(err.code, "new_binary_refused");
        assert_eq!(std::fs::read(&target).unwrap(), b"old-cozy-binary");

        // Matching SHA-256 and --version swaps atomically and backs up to .cozy-previous.
        let good_script = b"#!/bin/sh\necho \"cozy 0.29.0-dev+gdeadbeef\"\n";
        let good_sha = hex::encode(Sha256::digest(good_script));
        let mut good_file = tempfile::tempfile().unwrap();
        good_file.write_all(good_script).unwrap();
        good_file.rewind().unwrap();
        let good_release = RcRelease {
            rc: "0.29.0".into(),
            version: "0.29.0-dev+gdeadbeef".into(),
            file: "cozy-0.29.0-dev+gdeadbeef-linux-x86_64".into(),
            sha256: good_sha.clone(),
            index: "SHA256SUMS.old".into(),
            builds: vec!["0.29.0-dev+gdeadbeef".into()],
        };
        let installed = verify_and_install_rc_file(
            &good_release,
            good_file,
            &good_sha,
            "https://example.invalid/cozy",
            &target,
            "rc-dev.yaml@refs/heads/rc/0.29.0",
        )
        .unwrap();
        assert_eq!(installed.to, "0.29.0-dev+gdeadbeef");
        assert_eq!(installed.binary, target);
        assert_eq!(installed.archive, "cozy-0.29.0-dev+gdeadbeef-linux-x86_64");
        assert_eq!(installed.sha256, good_sha);
        assert_eq!(installed.signer, "rc-dev.yaml@refs/heads/rc/0.29.0");
        assert_eq!(std::fs::read(&target).unwrap(), good_script);
        assert_eq!(
            std::fs::read(dir.path().join(".cozy-previous")).unwrap(),
            b"old-cozy-binary"
        );
    }
}
