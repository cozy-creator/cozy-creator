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
    /// Pinned GPU kernel sidecars staged & co-installed atomically alongside the new binary.
    pub kernels: Vec<String>,
}

/// One rolling RC prerelease binary for a host platform, parsed from `rc-<ver>`'s `SHA256SUMS`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RcRelease {
    /// Canonical RC version (`0.29.0` for `rc-0.29.0`).
    pub rc: String,
    /// Full version reported by the binary (`0.29.0-rc.18+g1a2b3c4d` or `0.29.0-dev+g1a2b3c4d`).
    pub version: String,
    /// Asset filename on the prerelease (`cozy-0.29.0-rc.18+g1a2b3c4d-linux-x86_64`).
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
/// SHA-256-verifies, probes (`--version`), stages & verifies every required pinned GPU kernel
/// sidecar, and atomically activates both kernels and the rolling RC `cozy` binary into `binary`
/// with rollback on failure, keeping the previous binary beside it as `.cozy-previous` (xs-248,
/// cr-404).
pub async fn install_rc(
    home: &platform::paths::Home,
    dir: &str,
    download_url: Option<&str>,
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
    let required_sms = host_required_kernel_sms();
    verify_and_install_rc_file_with(
        home,
        release,
        tempfile::NamedTempFile::from_parts(archive, part),
        &sha256,
        &url,
        binary,
        &verified.signer,
        TARGET,
        &required_sms,
        download_url,
        fetch_kernel_blob,
    )
    .await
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

/// Puts `release` (served by `dir`; `download_url`: optional mirror base override) in place of
/// `binary`, the installed cozy: Homebrew's by `brew upgrade`, any other fetched, verified,
/// co-staged with every required pinned GPU kernel sidecar, and atomically swapped in with
/// rollback on failure. `moved`: the archive's bytes so far.
pub async fn install(
    home: &platform::paths::Home,
    dir: &str,
    download_url: Option<&str>,
    release: &Release,
    binary: &Path,
    moved: &mut (dyn FnMut(u64) + Send),
) -> Result<Installed, Error> {
    if let Some(stable) = homebrew(binary) {
        brew_fetch(&stable, &release.version).await?;
        return homebrew_install(home, &stable, &release.version, download_url).await;
    }
    stage(home, dir, download_url, release, binary, moved).await?.activate(home).await
}

/// A release beside the installed cozy, fetched, verified and run for its version, of which nothing has changed yet.
pub struct Staged {
    new: tempfile::TempPath,
    kernels: StagedKernels,
    installed: Installed,
    /// Homebrew has fetched it too, and changes its own cozy itself. Its mirror for the kernels, if there's one.
    homebrew: Option<Option<String>>,
}

impl Staged {
    /// Its program, where it is now.
    pub fn program(&self) -> &Path {
        &self.new
    }

    /// Whether it's Homebrew that puts it in place, which takes a while.
    pub fn homebrew(&self) -> bool {
        self.homebrew.is_some()
    }

    /// Takes the kernels' folder for `activate`. False: another cozy has it.
    pub fn ready(&mut self, home: &platform::paths::Home) -> Result<bool, Error> {
        if self.kernels._lock.is_none() {
            self.kernels._lock = sidecars_lock(home)?.try_lock(platform::lock::Kind::Exclusive).map_err(|e| local("lock ~/.cozy/sidecars", io::Error::from(e)))?;
        }
        Ok(self.kernels._lock.is_some())
    }

    /// Puts it in the installed one's place, all of it or nothing.
    pub async fn activate(mut self, home: &platform::paths::Home) -> Result<Installed, Error> {
        if let Some(download_url) = self.homebrew {
            return homebrew_install(home, &self.installed.binary, &self.installed.to, download_url.as_deref()).await;
        }
        if self.kernels._lock.is_none() {
            self.kernels._lock = Some(lock_sidecars(home)?);
        }
        self.installed.kernels = activate_binary_and_kernels(home, &self.installed.binary, &self.new, self.kernels)?;
        Ok(self.installed)
    }
}

async fn homebrew_install(home: &platform::paths::Home, stable: &Path, wanted: &str, download_url: Option<&str>) -> Result<Installed, Error> {
    let mut installed = brew_upgrade(stable, wanted).await?;
    installed.kernels = co_install_pinned_kernels(home, &installed.binary, &installed.to, download_url).await?;
    Ok(installed)
}

/// `install` up to where the installed cozy changes. Of a release that Homebrew installs, its archive lies in cozy's home meanwhile.
pub async fn stage(
    home: &platform::paths::Home,
    dir: &str,
    download_url: Option<&str>,
    release: &Release,
    binary: &Path,
    moved: &mut (dyn FnMut(u64) + Send),
) -> Result<Staged, Error> {
    let stable = homebrew(binary);
    if let Some(stable) = &stable {
        brew_fetch(stable, &release.version).await?;
    }
    let own = home.root().join("cozy");
    let (target, binary) = (stable.as_deref().unwrap_or(binary), if stable.is_some() { &own } else { binary });
    // Its folder takes the new binary beside it before anything is fetched: one that isn't this user's says so at once.
    let folder = binary.parent().unwrap_or(Path::new("."));
    tempfile::Builder::new().prefix(".cozy-writable-").tempfile_in(folder).map_err(|e| unwritable(binary, "write next to", e))?;
    let url = archive_url(dir, download_url, release);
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
    let runs = platform::process::run_staged_command(std::process::Command::new(&new).arg("--version"))
        .map_err(|e| local("run the new binary", e))?;
    if !runs.status.success() || String::from_utf8_lossy(&runs.stdout).trim() != format!("cozy {version}") {
        return Err(Error::new(
            Kind::Validation,
            "new_binary_refused",
            format!("cozy {version} for {TARGET} doesn't run on this computer: {}", String::from_utf8_lossy(&runs.stderr).trim()),
        ));
    }
    let installed = Installed { to: version.clone(), binary: target.to_owned(), archive: release.archive.clone(), sha256, signer, kernels: vec![] };
    if stable.is_some() {
        return Ok(Staged { new, kernels: StagedKernels::empty(), installed, homebrew: Some(download_url.map(str::to_owned)) });
    }
    let required_sms = host_required_kernel_sms();
    let mut kernels = stage_pinned_kernels_for_candidate_with(
        home,
        &new,
        binary,
        version,
        TARGET,
        &required_sms,
        download_url,
        fetch_kernel_blob,
    )
    .await?;
    // Free while the release waits for its turn: what waits for the folder could be what it waits for.
    kernels._lock = None;
    Ok(Staged { new, kernels, installed, homebrew: None })
}

/// Where `release`'s archive is served.
pub fn archive_url(dir: &str, download_url: Option<&str>, release: &Release) -> String {
    match download_url.is_some() {
        true => format!("{dir}/{}", release.archive),
        false => release.url(),
    }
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

/// Homebrew's formula of the cozy at `stable` (`<prefix>/bin/cozy`).
fn brew_formula(stable: &Path) -> String {
    stable.canonicalize().ok().and_then(|exe| Some(exe.parent()?.parent()?.parent()?.file_name()?.to_str()?.to_owned())).unwrap_or_else(|| "cozy".into())
}

async fn brew(stable: &Path, args: &[&str]) -> Result<std::process::Output, Error> {
    let (brew, args) = (stable.with_file_name("brew"), args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>());
    let said = format!("brew {}", args.join(" "));
    let out = tokio::task::spawn_blocking(move || std::process::Command::new(&brew).args(&args).env("HOMEBREW_NO_INSTALL_CLEANUP", "1").output())
        .await
        .map_err(|e| io::Error::other(e.to_string()))
        .and_then(|out| out)
        .map_err(|e| brew_failed(&said, e.to_string()))?;
    if !out.status.success() {
        let why = String::from_utf8_lossy(&out.stderr);
        return Err(brew_failed(&said, why.lines().rev().find(|line| !line.trim().is_empty()).unwrap_or("it failed").trim().to_owned()));
    }
    Ok(out)
}

/// Fetches what `brew_upgrade` installs. One that Homebrew holds (`brew pin`) stays, refused naming the commands that move it.
async fn brew_fetch(stable: &Path, wanted: &str) -> Result<(), Error> {
    let formula = brew_formula(stable);
    let pinned = brew(stable, &["list", "--pinned"]).await?;
    if String::from_utf8_lossy(&pinned.stdout).lines().any(|line| line.trim() == formula) {
        return Err(Error::new(Kind::Conflict, "homebrew_pinned", format!("Homebrew has {formula} pinned, so cozy {wanted} wasn't installed. Unpin it, then upgrade."))
            .next(format!("brew unpin {formula} && brew upgrade {formula}")));
    }
    brew(stable, &["update"]).await?;
    brew(stable, &["fetch", &formula]).await.map(drop)
}

/// Homebrew's cozy at `stable` moved to `wanted` or newer by `brew upgrade`, as Homebrew updates what it installed.
async fn brew_upgrade(stable: &Path, wanted: &str) -> Result<Installed, Error> {
    let formula = brew_formula(stable);
    brew(stable, &["upgrade", &formula]).await?;
    let runs = std::process::Command::new(stable).arg("--version").output().map_err(|e| local("run Homebrew's cozy", e))?;
    let said = String::from_utf8_lossy(&runs.stdout).trim().trim_start_matches("cozy ").to_owned();
    if !newer(&said, wanted) && said != wanted {
        return Err(brew_failed(&format!("brew upgrade {formula}"), format!("it left cozy {said}, not {wanted}; its tap may not have {wanted} yet")));
    }
    Ok(Installed { to: said, binary: stable.to_owned(), archive: String::new(), sha256: String::new(), signer: "Homebrew".into(), kernels: Vec::new() })
}

fn brew_failed(upgrade: &str, why: String) -> Error {
    Error::new(Kind::Unavailable, "homebrew_upgrade_failed", format!("Homebrew couldn't update cozy: {why}.")).next(upgrade.to_owned())
}

/// Whether release `a` is newer than `b` (`0.26.0` over `0.25.3`), build metadata aside. Unparsable: not newer.
pub fn newer(a: &str, b: &str) -> bool {
    match (semver::Version::parse(a.trim_start_matches('v')), semver::Version::parse(b.trim_start_matches('v'))) {
        (Ok(a), Ok(b)) => crate::prerelease::order(&a, &b).is_gt(),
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
    staged(file)
}

/// A copy of the program or kernel library `src` beside `binary`, ready to take its place.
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
    staged(file)
}

/// `file`, executable, on the disk and closed: neither OS runs a file another handle still writes.
fn staged(file: tempfile::NamedTempFile) -> io::Result<tempfile::TempPath> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.as_file()
            .set_permissions(std::fs::Permissions::from_mode(0o755))?;
    }
    file.as_file().sync_all()?;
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

struct StagedKernelItem {
    local_name: String,
    dest: PathBuf,
    staged: tempfile::TempPath,
}

pub struct StagedKernels {
    items: Vec<StagedKernelItem>,
    _lock: Option<platform::lock::Held>,
}

impl StagedKernels {
    fn empty() -> Self {
        Self {
            items: Vec::new(),
            _lock: None,
        }
    }
}

fn sidecars_lock(home: &platform::paths::Home) -> Result<platform::lock::LockFile, Error> {
    std::fs::create_dir_all(home.sidecars()).map_err(|e| local("create ~/.cozy/sidecars", e))?;
    Ok(platform::lock::LockFile::new(home.sidecars().join(".install.lock")))
}

fn lock_sidecars(home: &platform::paths::Home) -> Result<platform::lock::Held, Error> {
    sidecars_lock(home)?
        .lock(platform::lock::Kind::Exclusive)
        .map_err(|e| local("lock ~/.cozy/sidecars", io::Error::from(e)))
}

fn host_required_kernel_sms() -> Vec<String> {
    let probe = crate::sidecars::detect_local_gpus();
    let Some(backend) = probe.backend else {
        return Vec::new();
    };
    crate::sidecars::kernel_pin_targets_for_backend(TARGET, &backend)
}

async fn fetch_kernel_blob(url: String, part_path: PathBuf) -> Result<(File, String), Error> {
    let mut noop = |_: u64| {};
    tensorfs::fetch::get_pinned_into(&url, &part_path, &mut noop)
        .await
        .map_err(|e| unavailable(&url, e))
}

/// Verifies a downloaded RC binary's SHA-256 and `--version` output, stages and verifies every
/// required pinned GPU kernel sidecar for the candidate binary, and atomically activates both
/// kernels and `binary` together with rollback on failure (`cr-404`).
#[allow(clippy::too_many_arguments)]
async fn verify_and_install_rc_file_with<F, Fut>(
    home: &platform::paths::Home,
    release: &RcRelease,
    downloaded: tempfile::NamedTempFile,
    actual_sha256: &str,
    url: &str,
    binary: &Path,
    signer: &str,
    target: &str,
    required_sms: &[String],
    download_url: Option<&str>,
    fetch: F,
) -> Result<Installed, Error>
where
    F: FnMut(String, PathBuf) -> Fut,
    Fut: std::future::Future<Output = Result<(File, String), Error>>,
{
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
    let new = staged(downloaded)
        .map_err(|e| unwritable(binary, "stage the update next to", e))?;
    let version = &release.version;
    let runs = platform::process::run_staged_command(std::process::Command::new(&new).arg("--version"))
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
    let staged_kernels = stage_pinned_kernels_for_candidate_with(
        home,
        &new,
        binary,
        version,
        target,
        required_sms,
        download_url,
        fetch,
    )
    .await?;
    let kernels = activate_binary_and_kernels(home, binary, &new, staged_kernels)?;
    Ok(Installed {
        to: version.clone(),
        binary: binary.to_owned(),
        archive: release.file.clone(),
        sha256: actual_sha256.to_ascii_lowercase(),
        signer: signer.to_owned(),
        kernels,
    })
}

/// Co-installs any compiled-in pinned kernel sidecars (CUDA `.so`/`.dll` or macOS `.metallib`)
/// required by the `cozy` binary at `binary` for this host's detected local GPU(s) (`cr-404`).
///
/// - CPU-only hosts: immediate no-op with zero network calls.
/// - Queries `<binary> __cozy_runtime --print-kernel-pins` so the target `cozy` binary's exact
///   pins are honored (never the old updater process's pins).
/// - Stages and verifies every required kernel (`sha256` + header + `--check-sidecar-abi`) BEFORE
///   swapping any file on disk, reusing valid matching blobs from previous versioned sidecar dirs
///   offline (0 network calls), and rolls back all swapped files if any swap fails.
pub async fn co_install_pinned_kernels(
    home: &platform::paths::Home,
    binary: &Path,
    version: &str,
    download_url: Option<&str>,
) -> Result<Vec<String>, Error> {
    let required_sms = host_required_kernel_sms();
    if required_sms.is_empty() {
        return Ok(Vec::new());
    }
    let staged = stage_pinned_kernels_for_candidate_with(
        home,
        binary,
        binary,
        version,
        TARGET,
        &required_sms,
        download_url,
        fetch_kernel_blob,
    )
    .await?;
    let backups = swap_staged_kernels(&staged.items)?;
    cleanup_kernel_backups(&backups);
    Ok(staged.items.into_iter().map(|i| i.local_name).collect())
}

#[allow(clippy::too_many_arguments)]
async fn stage_pinned_kernels_for_candidate_with<F, Fut>(
    home: &platform::paths::Home,
    candidate_binary: &Path,
    install_binary: &Path,
    version: &str,
    target: &str,
    required_sms: &[String],
    download_url: Option<&str>,
    mut fetch: F,
) -> Result<StagedKernels, Error>
where
    F: FnMut(String, PathBuf) -> Fut,
    Fut: std::future::Future<Output = Result<(File, String), Error>>,
{
    if required_sms.is_empty() {
        return Ok(StagedKernels::empty());
    }

    let mut pins_cmd = std::process::Command::new(candidate_binary);
    pins_cmd
        .args(["__cozy_runtime", "--print-kernel-pins"])
        .stdin(std::process::Stdio::null());
    let pins_out = platform::process::run_staged_command(&mut pins_cmd)
        .map_err(|e| local("query kernel pins from the new cozy binary", e))?;
    if !pins_out.status.success() {
        let stderr = String::from_utf8_lossy(&pins_out.stderr);
        return Err(Error::new(
            Kind::Validation,
            "kernel_pins_probe_failed",
            format!(
                "{} __cozy_runtime --print-kernel-pins failed: {}",
                candidate_binary.display(),
                stderr.trim()
            ),
        ));
    }
    let report: strassen_kernels::pins::KernelPinsReport =
        serde_json::from_slice(&pins_out.stdout).map_err(|e| {
            Error::new(
                Kind::Validation,
                "kernel_pins_probe_failed",
                format!("invalid kernel pins JSON from {}: {e}", candidate_binary.display()),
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

    let sidecars_root = home.sidecars();
    std::fs::create_dir_all(&sidecars_root)
        .map_err(|e| local("create ~/.cozy/sidecars", e))?;
    let lock = lock_sidecars(home)?;
    // If a prior activation was interrupted mid-swap (SIGKILL / power loss), roll it back
    // cleanly before staging the next generation.
    recover_interrupted_activation(home);

    let dirs = crate::sidecars::resolve_dirs_for_version(home, Some(install_binary), version)
        .map_err(|e| local("prepare local GPU sidecar directory", e))?;
    let mut search_dirs: Vec<PathBuf> = dirs
        .all_lib_dirs()
        .into_iter()
        .map(Path::to_path_buf)
        .collect();
    if let Ok(cur_dirs) = crate::sidecars::resolve_dirs(home, Some(install_binary)) {
        for dir in cur_dirs.all_lib_dirs() {
            let p = dir.to_path_buf();
            if !search_dirs.contains(&p) {
                search_dirs.push(p);
            }
        }
    }
    if let Ok(entries) = std::fs::read_dir(&sidecars_root) {
        let mut version_dirs: Vec<PathBuf> = entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name();
                let is_ver = name.to_str().is_some_and(|s| s.starts_with('v'));
                let path = e.path();
                (is_ver && path.is_dir()).then_some(path)
            })
            .collect();
        version_dirs.sort();
        for dir in version_dirs {
            if !search_dirs.contains(&dir) {
                search_dirs.push(dir);
            }
        }
    }
    let probe_lib_dirs: Vec<&Path> = search_dirs.iter().map(PathBuf::as_path).collect();

    let mut staged_items = Vec::new();
    for sm in required_sms {
        let pin = report.pins.iter().find(|p| p.target == target && p.sm == *sm);
        let valid_pin = pin.filter(|p| {
            strassen_kernels::pins::is_valid_sha256_hex(&p.sha256)
                && p.schema_hash == expected_schema_hash
        });

        if let Some(pin) = valid_pin {
            let is_metal = pin.local_name == release::STRASSEN_APPLE_METALLIB;
            if !is_metal && !release::is_exact_cuda_sidecar_filename(&pin.local_name) {
                return Err(Error::new(
                    Kind::Validation,
                    "strassen_sidecar_protected",
                    format!("refusing unsafe pinned kernel filename {:?}", pin.local_name),
                ));
            }

            let dest = dirs.lib_dir.join(&pin.local_name);
            if dest.is_file()
                && file_sha256_hex(&dest)
                    .ok()
                    .is_some_and(|sha| sha.eq_ignore_ascii_case(&pin.sha256))
                && validate_pinned_kernel_file(candidate_binary, &dest, is_metal, &probe_lib_dirs)
                    .is_ok()
            {
                continue;
            }

            // Offline reuse: if a valid matching blob (`actual_sha256 == pin.sha256`) exists in a
            // previous versioned sidecar directory, stage a copy into the candidate's target
            // sidecar directory with zero network calls.
            let reusable = search_dirs
                .iter()
                .map(|d| d.join(&pin.local_name))
                .find(|p| {
                    p.is_file()
                        && *p != dest
                        && file_sha256_hex(p)
                            .ok()
                            .is_some_and(|sha| sha.eq_ignore_ascii_case(&pin.sha256))
                        && validate_pinned_kernel_file(
                            candidate_binary,
                            p,
                            is_metal,
                            &probe_lib_dirs,
                        )
                        .is_ok()
                });
            if let Some(source_path) = reusable {
                let src = File::open(&source_path)
                    .map_err(|e| local(&format!("open {}", source_path.display()), e))?;
                let staged = stage_binary(src, &dest)
                    .map_err(|e| local("stage pinned kernel sidecar", e))?;
                let staged_sha = file_sha256_hex(&staged)
                    .map_err(|e| local("hash staged pinned kernel sidecar", e))?;
                if !staged_sha.eq_ignore_ascii_case(&pin.sha256) {
                    return Err(Error::new(
                        Kind::Validation,
                        "checksum_mismatch",
                        format!(
                            "staged kernel {} sha256 {staged_sha} does not match pin {}",
                            pin.local_name, pin.sha256
                        ),
                    ));
                }
                validate_pinned_kernel_file(candidate_binary, &staged, is_metal, &probe_lib_dirs)?;
                staged_items.push(StagedKernelItem {
                    local_name: pin.local_name.clone(),
                    dest,
                    staged,
                });
                continue;
            }

            let url = crate::sidecars::resolve_pin_download_url(pin, download_url);
            let loopback_ok = download_url.is_some()
                && (url.starts_with("http://127.0.0.1:")
                    || url.starts_with("http://127.0.0.1/")
                    || url.starts_with("http://localhost:")
                    || url.starts_with("http://localhost/"));
            if !(url.starts_with("https://") || loopback_ok) {
                return Err(Error::new(
                    Kind::Validation,
                    "kernel_pin_invalid",
                    format!(
                        "cozy {version} kernel pin ({target}, {sm}) has invalid download URL {url:?}"
                    ),
                ));
            }
            let part = part_file(&dirs.lib_dir, &pin.sha256)
                .map_err(|e| local("create temporary kernel download file", e))?;
            let (downloaded, actual_sha) = fetch(url.clone(), part.to_path_buf()).await?;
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
            let staged = staged(tempfile::NamedTempFile::from_parts(downloaded, part))
                .map_err(|e| local("stage pinned kernel sidecar", e))?;
            validate_pinned_kernel_file(candidate_binary, &staged, is_metal, &probe_lib_dirs)?;
            staged_items.push(StagedKernelItem {
                local_name: pin.local_name.clone(),
                dest,
                staged,
            });
        } else if report.strict {
            return Err(Error::new(
                Kind::Validation,
                if pin.is_none() {
                    "kernel_pin_missing"
                } else {
                    "kernel_pin_invalid"
                },
                format!(
                    "cozy {version} has no valid strict kernel pin for ({target}, {sm})"
                ),
            ));
        } else {
            let Some(local_name) = pin
                .map(|p| p.local_name.clone())
                .or_else(|| crate::sidecars::sidecar_asset_and_local_name(target, sm).map(|(_, l)| l))
            else {
                return Err(Error::new(
                    Kind::Validation,
                    "kernel_pin_missing",
                    format!("cozy {version} has no kernel sidecar mapping for ({target}, {sm})"),
                ));
            };
            let is_metal = local_name == release::STRASSEN_APPLE_METALLIB;
            let dest = dirs.lib_dir.join(&local_name);
            if dest.is_file()
                && validate_pinned_kernel_file(candidate_binary, &dest, is_metal, &probe_lib_dirs)
                    .is_ok()
            {
                continue;
            }
            let existing = search_dirs
                .iter()
                .map(|d| d.join(&local_name))
                .find(|p| p.is_file());
            match existing {
                Some(path) => {
                    validate_pinned_kernel_file(candidate_binary, &path, is_metal, &probe_lib_dirs)?;
                    if path != dest {
                        let src = File::open(&path)
                            .map_err(|e| local(&format!("open {}", path.display()), e))?;
                        let staged = stage_binary(src, &dest)
                            .map_err(|e| local("stage unpinned kernel sidecar", e))?;
                        staged_items.push(StagedKernelItem {
                            local_name,
                            dest,
                            staged,
                        });
                    }
                }
                None => {
                    return Err(Error::new(
                        Kind::Validation,
                        "sidecar_abi_mismatch",
                        format!(
                            "cozy {version} requires kernel sidecar {local_name} for ({target}, {sm}), which is missing"
                        ),
                    ));
                }
            }
        }
    }

    Ok(StagedKernels {
        items: staged_items,
        _lock: Some(lock),
    })
}

#[derive(serde::Serialize, serde::Deserialize)]
struct KernelBackup {
    dest: PathBuf,
    backup: Option<PathBuf>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct ActivationRecoveryRecord {
    binary: PathBuf,
    binary_previous: Option<PathBuf>,
    kernels: Vec<KernelBackup>,
}

const ACTIVATION_RECOVERY_FILE: &str = ".cozy-update-activation.json";

fn recovery_record_path(home: &platform::paths::Home) -> PathBuf {
    home.sidecars().join(ACTIVATION_RECOVERY_FILE)
}

fn write_recovery_record(
    home: &platform::paths::Home,
    record: &ActivationRecoveryRecord,
) -> Result<(), Error> {
    let path = recovery_record_path(home);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| local(&format!("create {}", parent.display()), e))?;
    }
    let bytes = serde_json::to_vec(record)
        .map_err(|e| local("serialize update activation recovery record", io::Error::other(e)))?;
    platform::durable::replace(&path, &bytes, 0o600)
        .map_err(|e| local("write update activation recovery record", e.into()))
}

fn clear_recovery_record(home: &platform::paths::Home) {
    let _ = std::fs::remove_file(recovery_record_path(home));
}

/// Replays rollback of any interrupted activation recorded in `.cozy-update-activation.json`
/// so a crash mid-swap restores the prior binary and kernel generation cleanly.
fn recover_interrupted_activation(home: &platform::paths::Home) {
    let path = recovery_record_path(home);
    let Ok(bytes) = std::fs::read(&path) else {
        return;
    };
    if let Ok(record) = serde_json::from_slice::<ActivationRecoveryRecord>(&bytes) {
        restore_kernel_backups(&record.kernels);
        if let Some(prev) = &record.binary_previous
            && prev.is_file()
        {
            let _ = platform::durable::replace_program(&record.binary, prev);
        }
    }
    let _ = std::fs::remove_file(&path);
}

static KERNEL_BACKUP_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Best-effort cleanup of stale unlocked kernel backup files left beside `local_name`
/// (from previous swaps or loaded Windows DLLs that have since been released). Files still
/// held open by a running process are skipped silently (`cl-1446`).
fn prune_stale_kernel_backups(parent: &Path, local_name: &str) {
    let prev_prefix = format!(".{local_name}.prev-");
    let legacy_backup_prefix = format!(".{local_name}.cozy-backup-");
    let legacy_fixed = format!(".{local_name}-previous");
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with(&prev_prefix)
            || name.starts_with(&legacy_backup_prefix)
            || name == legacy_fixed
        {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

fn prepare_kernel_backups(items: &[StagedKernelItem]) -> Result<Vec<KernelBackup>, Error> {
    let mut backups = Vec::with_capacity(items.len());
    let pid = std::process::id();
    for item in items {
        let Some(parent) = item.dest.parent() else {
            cleanup_kernel_backups(&backups);
            return Err(local(
                &format!("determine parent directory for {}", item.dest.display()),
                io::Error::new(io::ErrorKind::InvalidInput, "missing parent directory"),
            ));
        };
        if let Err(e) = std::fs::create_dir_all(parent) {
            cleanup_kernel_backups(&backups);
            return Err(local(&format!("create {}", parent.display()), e));
        }
        prune_stale_kernel_backups(parent, &item.local_name);
        match std::fs::symlink_metadata(&item.dest) {
            Ok(_) => {
                // Allocate a unique generation-stamped backup path so repeated swaps never
                // collide with a previously mapped Windows DLL backup still held by an executor.
                let bak = loop {
                    let generation =
                        KERNEL_BACKUP_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let candidate =
                        parent.join(format!(".{}.prev-{pid}-{generation}", item.local_name));
                    if std::fs::symlink_metadata(&candidate).is_err() {
                        break candidate;
                    }
                };
                // On Windows, `fs::hard_link` shares the mapped image section lock with any
                // running executor holding the DLL open, preventing cleanup on swap; copy to an
                // independent file instead (`cl-1446`).
                let backup_res = if cfg!(windows) {
                    std::fs::copy(&item.dest, &bak).map(drop)
                } else {
                    std::fs::hard_link(&item.dest, &bak)
                        .or_else(|_| std::fs::copy(&item.dest, &bak).map(drop))
                };
                if let Err(e) = backup_res {
                    cleanup_kernel_backups(&backups);
                    return Err(local(&format!("back up {}", item.dest.display()), e));
                }
                backups.push(KernelBackup {
                    dest: item.dest.clone(),
                    backup: Some(bak),
                });
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                backups.push(KernelBackup {
                    dest: item.dest.clone(),
                    backup: None,
                });
            }
            Err(e) => {
                cleanup_kernel_backups(&backups);
                return Err(local(&format!("inspect {}", item.dest.display()), e));
            }
        }
    }
    Ok(backups)
}

fn swap_staged_kernels_with_backups(
    items: &[StagedKernelItem],
    backups: &[KernelBackup],
) -> Result<(), Error> {
    for (idx, item) in items.iter().enumerate() {
        if let Err(e) = platform::durable::place_program(&item.dest, &item.staged) {
            restore_kernel_backups(&backups[..=idx]);
            cleanup_kernel_backups(&backups[idx + 1..]);
            return Err(local(&format!("install {}", item.dest.display()), e));
        }
    }
    Ok(())
}

fn swap_staged_kernels(items: &[StagedKernelItem]) -> Result<Vec<KernelBackup>, Error> {
    let backups = prepare_kernel_backups(items)?;
    swap_staged_kernels_with_backups(items, &backups)?;
    Ok(backups)
}

fn restore_kernel_backups(backups: &[KernelBackup]) {
    for entry in backups.iter().rev() {
        match &entry.backup {
            Some(bak) => {
                if std::fs::rename(bak, &entry.dest).is_err() {
                    let _ = platform::durable::replace_program(&entry.dest, bak);
                    let _ = std::fs::remove_file(bak);
                }
            }
            None => {
                let _ = std::fs::remove_file(&entry.dest);
            }
        }
    }
}

fn cleanup_kernel_backups(backups: &[KernelBackup]) {
    for entry in backups {
        if let Some(bak) = &entry.backup {
            let _ = std::fs::remove_file(bak);
        }
        if let (Some(parent), Some(name)) = (
            entry.dest.parent(),
            entry.dest.file_name().and_then(|n| n.to_str()),
        ) {
            prune_stale_kernel_backups(parent, name);
        }
    }
}

fn activate_binary_and_kernels(
    home: &platform::paths::Home,
    binary: &Path,
    new_binary: &Path,
    staged: StagedKernels,
) -> Result<Vec<String>, Error> {
    let backups = prepare_kernel_backups(&staged.items)?;
    let binary_previous = if binary.exists() {
        if let Err(e) = keep_previous(binary) {
            cleanup_kernel_backups(&backups);
            return Err(unwritable(binary, "keep a backup next to", e));
        }
        Some(binary.with_file_name(".cozy-previous"))
    } else {
        None
    };

    if !staged.items.is_empty() {
        let record = ActivationRecoveryRecord {
            binary: binary.to_owned(),
            binary_previous: binary_previous.clone(),
            kernels: backups
                .iter()
                .map(|b| KernelBackup {
                    dest: b.dest.clone(),
                    backup: b.backup.clone(),
                })
                .collect(),
        };
        if let Err(err) = write_recovery_record(home, &record) {
            cleanup_kernel_backups(&backups);
            return Err(err);
        }
    }

    if let Err(err) = swap_staged_kernels_with_backups(&staged.items, &backups) {
        clear_recovery_record(home);
        return Err(err);
    }

    if let Err(e) = platform::durable::place_program(binary, new_binary) {
        restore_kernel_backups(&backups);
        clear_recovery_record(home);
        return Err(unwritable(binary, "replace", e));
    }

    clear_recovery_record(home);
    cleanup_kernel_backups(&backups);
    Ok(staged.items.into_iter().map(|i| i.local_name).collect())
}

pub fn file_sha256_hex(path: &Path) -> io::Result<String> {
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

fn native_header_os_arch(head: &[u8]) -> Option<String> {
    let u16le = |at: usize| head.get(at..at + 2).map(|b| u16::from_le_bytes([b[0], b[1]]));
    let u32le = |at: usize| {
        head.get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let (os, arch) = if head.starts_with(b"\x7fELF") {
        ("linux", u32::from(u16le(18)?))
    } else if head.starts_with(&[0xcf, 0xfa, 0xed, 0xfe]) {
        ("macos", u32le(4)?)
    } else if head.starts_with(b"MZ") {
        ("windows", u32::from(u16le(u32le(0x3c)? as usize + 4)?))
    } else {
        return None;
    };
    let arch = match (os, arch) {
        ("linux", 0x3e) | ("macos", 0x0100_0007) | ("windows", 0x8664) => "x86_64".into(),
        ("linux", 0xb7) | ("macos", 0x0100_000c) | ("windows", 0xaa64) => "aarch64".into(),
        (_, other) => format!("machine type {other:#x}"),
    };
    Some(format!("{os} {arch}"))
}

fn check_kernel_header(path: &Path, is_metal: bool) -> Result<(), Error> {
    use io::Read as _;
    if is_metal {
        let mut magic = [0u8; 4];
        File::open(path)
            .and_then(|mut f| f.read_exact(&mut magic))
            .map_err(|e| local("read staged metallib header", e))?;
        if &magic != b"MTLB" {
            return Err(Error::new(
                Kind::Validation,
                "sidecar_abi_mismatch",
                format!(
                    "{} is not a valid Apple Metal library (missing MTLB header)",
                    path.display()
                ),
            ));
        }
        return Ok(());
    }
    let mut head = [0u8; 512];
    let n = File::open(path)
        .and_then(|mut f| f.read(&mut head))
        .map_err(|e| local("read staged kernel sidecar header", e))?;
    let here = format!("{} {}", std::env::consts::OS, std::env::consts::ARCH);
    match native_header_os_arch(&head[..n]) {
        None => Err(Error::new(
            Kind::Validation,
            "binary_incompatible",
            format!(
                "{} is not a valid shared library for this platform (unrecognized binary header)",
                path.display()
            ),
        )),
        Some(built) if built != here => Err(Error::new(
            Kind::Validation,
            "binary_incompatible",
            format!(
                "{} was built for {built}, but this machine is {here}",
                path.display()
            ),
        )),
        Some(_) => Ok(()),
    }
}

fn validate_pinned_kernel_file(
    binary: &Path,
    path: &Path,
    is_metal: bool,
    lib_dirs: &[&Path],
) -> Result<(), Error> {
    check_kernel_header(path, is_metal)?;
    if is_metal {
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
    let out = platform::process::run_staged_command(&mut cmd)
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

/// A unique temporary path in `folder` so concurrent updates never collide on one name, automatically removed when dropped.
/// What's downloaded there may be run from there.
fn part_file(folder: &Path, sha256: &str) -> io::Result<tempfile::TempPath> {
    let prefix = format!(".cozy-{}-", sha256.get(..12).unwrap_or_default());
    Ok(tempfile::Builder::new()
        .prefix(&prefix)
        .suffix(&format!(".part{}", std::env::consts::EXE_SUFFIX))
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
        assert_eq!(open_rc("0.29.0-rc.18+gdeadbeef"), "0.29.0");

        // SemVer ordering across legacy -dev, monotonic -rc.<N>, and final release.
        assert!(newer("0.29.0-rc.18+g22222222", "0.29.0-dev+g11111111"));
        assert!(newer("0.29.0-rc.18+g22222222", "0.29.0-rc.17+g11111111"));
        assert!(newer("0.29.0-rc.10+g22222222", "0.29.0-rc.2+g11111111"));
        assert!(!newer("0.29.0-rc.17+g11111111", "0.29.0-rc.18+g22222222"));
        assert!(newer("0.29.0", "0.29.0-rc.18+g22222222"));
        assert!(!newer("0.29.0-rc.18+g22222222", "0.29.0"));
        // 0.1.0 is the first release: what has a larger number and came before it isn't newer.
        for before in ["0.29.0", "0.30.0-rc.768+g61fd24f7"] {
            assert!(newer("0.1.0", before) && newer("0.1.0-rc.1+g11111111", before) && !newer(before, "0.1.0") && !newer(before, "0.2.0"), "{before}");
        }
        assert!(newer("0.30.0-rc.768+g61fd24f7", "0.29.0") && newer("0.2.0", "0.1.0"));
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

        let rc_sums = format!(
            "{newest_sha}  cozy-0.29.0-rc.18+gdeadbeef-linux-x86_64\n\
             {older_sha}  cozy-0.29.0-rc.17+g00000000-linux-x86_64\n"
        );
        let rc_parsed =
            parse_rc_release("rc-0.29.0", &rc_sums, "SHA256SUMS", "linux/x86_64").unwrap();
        assert_eq!(rc_parsed.version, "0.29.0-rc.18+gdeadbeef");
        assert_eq!(rc_parsed.file, "cozy-0.29.0-rc.18+gdeadbeef-linux-x86_64");
        assert_eq!(
            rc_parsed.builds,
            vec![
                "0.29.0-rc.18+gdeadbeef".to_owned(),
                "0.29.0-rc.17+g00000000".to_owned(),
            ]
        );
    }

    fn test_rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    }

    async fn fail_fetch(url: String, _part: PathBuf) -> Result<(File, String), Error> {
        Err(unavailable(&url, "unexpected network call in test"))
    }

    #[test]
    fn verify_and_install_rc_file_rejects_sha256_mismatch_without_modifying_binary() {
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(&dir.path().join("home"));
        let target = dir.path().join("cozy");
        std::fs::write(&target, b"original-binary").unwrap();

        let mut downloaded = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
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

        let err = test_rt()
            .block_on(verify_and_install_rc_file_with(
                &home,
                &release,
                downloaded,
                &"b".repeat(64),
                "https://example.invalid/cozy",
                &target,
                "rc-dev.yaml@refs/heads/rc/0.29.0",
                TARGET,
                &[],
                None,
                fail_fetch,
            ))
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
        let home = platform::paths::Home::under(&dir.path().join("home"));
        let target = dir.path().join("cozy");
        std::fs::write(&target, b"old-cozy-binary").unwrap();

        // Wrong --version output must be rejected without touching the installed binary.
        let wrong_script = b"#!/bin/sh\necho \"cozy 0.28.0\"\n";
        let wrong_sha = hex::encode(Sha256::digest(wrong_script));
        let mut wrong_file = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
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
        let err = test_rt()
            .block_on(verify_and_install_rc_file_with(
                &home,
                &wrong_release,
                wrong_file,
                &wrong_sha,
                "https://example.invalid/cozy",
                &target,
                "rc-dev.yaml@refs/heads/rc/0.29.0",
                TARGET,
                &[],
                None,
                fail_fetch,
            ))
            .unwrap_err();
        assert_eq!(err.kind, Kind::Validation);
        assert_eq!(err.code, "new_binary_refused");
        assert_eq!(std::fs::read(&target).unwrap(), b"old-cozy-binary");

        // Matching SHA-256 and --version swaps atomically and backs up to .cozy-previous.
        let good_script = b"#!/bin/sh\necho \"cozy 0.29.0-dev+gdeadbeef\"\n";
        let good_sha = hex::encode(Sha256::digest(good_script));
        let mut good_file = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
        good_file.write_all(good_script).unwrap();
        good_file.rewind().unwrap();
        let ino = |path: &Path| std::os::unix::fs::MetadataExt::ino(&std::fs::metadata(path).unwrap());
        let written = ino(good_file.path());
        let good_release = RcRelease {
            rc: "0.29.0".into(),
            version: "0.29.0-dev+gdeadbeef".into(),
            file: "cozy-0.29.0-dev+gdeadbeef-linux-x86_64".into(),
            sha256: good_sha.clone(),
            index: "SHA256SUMS.old".into(),
            builds: vec!["0.29.0-dev+gdeadbeef".into()],
        };
        let installed = test_rt()
            .block_on(verify_and_install_rc_file_with(
                &home,
                &good_release,
                good_file,
                &good_sha,
                "https://example.invalid/cozy",
                &target,
                "rc-dev.yaml@refs/heads/rc/0.29.0",
                TARGET,
                &[],
                None,
                fail_fetch,
            ))
            .unwrap();
        assert_eq!(installed.to, "0.29.0-dev+gdeadbeef");
        assert_eq!(installed.binary, target);
        assert_eq!(installed.archive, "cozy-0.29.0-dev+gdeadbeef-linux-x86_64");
        assert_eq!(installed.sha256, good_sha);
        assert_eq!(installed.signer, "rc-dev.yaml@refs/heads/rc/0.29.0");
        assert!(installed.kernels.is_empty());
        assert_eq!(std::fs::read(&target).unwrap(), good_script);
        assert_eq!(ino(&target), written, "the download itself is installed, no copy of it");
        assert_eq!(
            std::fs::read(dir.path().join(".cozy-previous")).unwrap(),
            b"old-cozy-binary"
        );
    }

    #[cfg(unix)]
    fn make_host_native_blob(payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; 64];
        #[cfg(target_os = "linux")]
        {
            out[0..4].copy_from_slice(b"\x7fELF");
            #[cfg(target_arch = "x86_64")]
            out[18..20].copy_from_slice(&0x003eu16.to_le_bytes());
            #[cfg(target_arch = "aarch64")]
            out[18..20].copy_from_slice(&0x00b7u16.to_le_bytes());
        }
        #[cfg(target_os = "macos")]
        {
            out[0..4].copy_from_slice(&[0xcf, 0xfa, 0xed, 0xfe]);
            #[cfg(target_arch = "aarch64")]
            out[4..8].copy_from_slice(&0x0100_000cu32.to_le_bytes());
            #[cfg(target_arch = "x86_64")]
            out[4..8].copy_from_slice(&0x0100_0007u32.to_le_bytes());
        }
        out.extend_from_slice(payload);
        out
    }

    #[cfg(unix)]
    fn make_mock_candidate_script(version: &str, pins_json: &str, accept_abi: bool) -> Vec<u8> {
        let abi_exit = if accept_abi { "0" } else { "1" };
        format!(
            "#!/bin/sh\n\
             if [ \"$1\" = \"--version\" ]; then\n\
               echo \"cozy {version}\"\n\
               exit 0\n\
             fi\n\
             if [ \"$1\" = \"__cozy_runtime\" ] && [ \"$2\" = \"--print-kernel-pins\" ]; then\n\
               cat <<'JSON'\n\
{pins_json}\n\
JSON\n\
               exit 0\n\
             fi\n\
             if [ \"$1\" = \"__cozy_runtime\" ] && [ \"$2\" = \"--check-sidecar-abi\" ]; then\n\
               if [ \"{abi_exit}\" != \"0\" ]; then echo \"bad abi\" >&2; fi\n\
               exit {abi_exit}\n\
             fi\n\
             exit 2\n"
        )
        .into_bytes()
    }

    #[cfg(unix)]
    #[test]
    fn atomic_update_leaves_old_binary_and_kernels_untouched_when_second_gpu_kernel_fails() {
        use sha2::{Digest as _, Sha256};

        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(&dir.path().join("home"));
        // Place binary in `~/.cozy/bin/cozy` so sidecars resolve to `~/.cozy/sidecars/v<ver>/`.
        let bin_dir = home.root().join("bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        let target_bin = bin_dir.join("cozy");
        std::fs::write(&target_bin, b"old-cozy-0.29.0").unwrap();

        let version = "0.30.0-dev+g12345678";
        let target_sidecars_dir = home.sidecars_versioned("0.30.0-dev");
        std::fs::create_dir_all(&target_sidecars_dir).unwrap();
        // Pre-seed a prior sm89 kernel in the target dir to confirm rollback/untouched preservation.
        let prior_sm89 = b"prior-sm89-untouched";
        std::fs::write(target_sidecars_dir.join("libstrassen_kernels_sm89.so"), prior_sm89)
            .unwrap();

        let schema_hash: u64 = 0x1122_3344_5566_7788;
        let sm89_blob = make_host_native_blob(b"new-sm89-kernel");
        let sm90_blob = make_host_native_blob(b"new-sm90-kernel");
        let sm89_sha = hex::encode(Sha256::digest(&sm89_blob));
        let sm90_sha = hex::encode(Sha256::digest(&sm90_blob));
        let sm89_url = "https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-abc/libstrassen_kernels_sm89-abc.so";
        let sm90_url = "https://github.com/cozy-creator/cozy-creator/releases/download/kernel-blobs-abc/libstrassen_kernels_sm90-abc.so";

        let report = strassen_kernels::pins::KernelPinsReport {
            abi_version: 3,
            schema_hash: format!("0x{schema_hash:016x}"),
            kernel_input_hash: "abc".into(),
            strict: true,
            pins: vec![
                strassen_kernels::pins::OwnedKernelPin {
                    target: TARGET.into(),
                    os: std::env::consts::OS.into(),
                    arch: std::env::consts::ARCH.into(),
                    sm: "sm89".into(),
                    local_name: "libstrassen_kernels_sm89.so".into(),
                    asset_name: "libstrassen_kernels_sm89-abc.so".into(),
                    sha256: sm89_sha.clone(),
                    schema_hash,
                    kernel_input_hash: "abc".into(),
                    url: sm89_url.into(),
                },
                strassen_kernels::pins::OwnedKernelPin {
                    target: TARGET.into(),
                    os: std::env::consts::OS.into(),
                    arch: std::env::consts::ARCH.into(),
                    sm: "sm90".into(),
                    local_name: "libstrassen_kernels_sm90.so".into(),
                    asset_name: "libstrassen_kernels_sm90-abc.so".into(),
                    sha256: sm90_sha.clone(),
                    schema_hash,
                    kernel_input_hash: "abc".into(),
                    url: sm90_url.into(),
                },
            ],
        };
        let pins_json = serde_json::to_string(&report).unwrap();
        let cand_script = make_mock_candidate_script(version, &pins_json, true);
        let cand_sha = hex::encode(Sha256::digest(&cand_script));

        let release = RcRelease {
            rc: "0.30.0".into(),
            version: version.into(),
            file: "cozy-0.30.0-dev+g12345678-linux-x86_64".into(),
            sha256: cand_sha.clone(),
            index: "SHA256SUMS".into(),
            builds: vec![version.into()],
        };

        // 1. First GPU kernel (sm89) downloads & verifies, second GPU kernel (sm90) download fails!
        //    The update MUST fail cleanly, leaving old `cozy` AND prior sm89 kernel 100% untouched!
        let mut downloaded = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
        downloaded.write_all(&cand_script).unwrap();
        downloaded.rewind().unwrap();
        let sm89_blob_clone = sm89_blob.clone();
        let sm89_sha_clone = sm89_sha.clone();
        let err = test_rt()
            .block_on(verify_and_install_rc_file_with(
                &home,
                &release,
                downloaded,
                &cand_sha,
                "https://example.invalid/cozy",
                &target_bin,
                "rc-dev.yaml@refs/heads/rc/0.30.0",
                TARGET,
                &["sm89".into(), "sm90".into()],
                None,
                move |url: String, part: PathBuf| {
                    let sm89_blob = sm89_blob_clone.clone();
                    let sm89_sha = sm89_sha_clone.clone();
                    async move {
                        if url == sm89_url {
                            let mut f = File::options().read(true).write(true).open(&part).unwrap();
                            f.write_all(&sm89_blob).unwrap();
                            f.rewind().unwrap();
                            Ok((f, sm89_sha))
                        } else {
                            Err(unavailable(&url, "simulated second-device download failure"))
                        }
                    }
                },
            ))
            .unwrap_err();
        assert_eq!(err.code, "release_unavailable");
        // Old binary MUST be completely untouched and no `.cozy-previous` created.
        assert_eq!(std::fs::read(&target_bin).unwrap(), b"old-cozy-0.29.0");
        assert!(!bin_dir.join(".cozy-previous").exists());
        // Prior sm89 kernel MUST be untouched and sm90 MUST NOT exist.
        assert_eq!(
            std::fs::read(target_sidecars_dir.join("libstrassen_kernels_sm89.so")).unwrap(),
            prior_sm89
        );
        assert!(!target_sidecars_dir.join("libstrassen_kernels_sm90.so").exists());

        // 2. When BOTH GPU kernels succeed, BOTH kernels and the new binary activate together!
        let mut downloaded_ok = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
        downloaded_ok.write_all(&cand_script).unwrap();
        downloaded_ok.rewind().unwrap();
        let sm89_blob_ok = sm89_blob.clone();
        let sm89_sha_ok = sm89_sha.clone();
        let sm90_blob_ok = sm90_blob.clone();
        let sm90_sha_ok = sm90_sha.clone();
        let installed = test_rt()
            .block_on(verify_and_install_rc_file_with(
                &home,
                &release,
                downloaded_ok,
                &cand_sha,
                "https://example.invalid/cozy",
                &target_bin,
                "rc-dev.yaml@refs/heads/rc/0.30.0",
                TARGET,
                &["sm89".into(), "sm90".into()],
                None,
                move |url: String, part: PathBuf| {
                    let sm89_blob = sm89_blob_ok.clone();
                    let sm89_sha = sm89_sha_ok.clone();
                    let sm90_blob = sm90_blob_ok.clone();
                    let sm90_sha = sm90_sha_ok.clone();
                    async move {
                        let (bytes, sha) = if url == sm89_url {
                            (sm89_blob, sm89_sha)
                        } else {
                            (sm90_blob, sm90_sha)
                        };
                        let mut f = File::options().read(true).write(true).open(&part).unwrap();
                        f.write_all(&bytes).unwrap();
                        f.rewind().unwrap();
                        Ok((f, sha))
                    }
                },
            ))
            .unwrap();
        assert_eq!(
            installed.kernels,
            vec!["libstrassen_kernels_sm89.so", "libstrassen_kernels_sm90.so"]
        );
        assert_eq!(std::fs::read(&target_bin).unwrap(), cand_script);
        assert_eq!(
            std::fs::read(bin_dir.join(".cozy-previous")).unwrap(),
            b"old-cozy-0.29.0"
        );
        assert_eq!(
            std::fs::read(target_sidecars_dir.join("libstrassen_kernels_sm89.so")).unwrap(),
            sm89_blob
        );
        assert_eq!(
            std::fs::read(target_sidecars_dir.join("libstrassen_kernels_sm90.so")).unwrap(),
            sm90_blob
        );

        // 3. Offline upgrade from v0.30.0-dev -> v0.31.0-dev reuses matching blobs from v0.30.0-dev
        //    into v0.31.0-dev with ZERO network calls!
        let next_version = "0.31.0-dev+g99999999";
        let next_script = make_mock_candidate_script(next_version, &pins_json, true);
        let next_sha = hex::encode(Sha256::digest(&next_script));
        let next_release = RcRelease {
            rc: "0.31.0".into(),
            version: next_version.into(),
            file: "cozy-0.31.0-dev+g99999999-linux-x86_64".into(),
            sha256: next_sha.clone(),
            index: "SHA256SUMS".into(),
            builds: vec![next_version.into()],
        };
        let mut next_downloaded = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
        next_downloaded.write_all(&next_script).unwrap();
        next_downloaded.rewind().unwrap();
        let offline_installed = test_rt()
            .block_on(verify_and_install_rc_file_with(
                &home,
                &next_release,
                next_downloaded,
                &next_sha,
                "https://example.invalid/cozy",
                &target_bin,
                "rc-dev.yaml@refs/heads/rc/0.31.0",
                TARGET,
                &["sm89".into(), "sm90".into()],
                None,
                fail_fetch,
            ))
            .expect("offline upgrade must copy matching blobs from previous sidecar dir with 0 network calls");
        assert_eq!(
            offline_installed.kernels,
            vec!["libstrassen_kernels_sm89.so", "libstrassen_kernels_sm90.so"]
        );
        let next_sidecars_dir = home.sidecars_versioned("0.31.0-dev");
        assert_eq!(
            std::fs::read(next_sidecars_dir.join("libstrassen_kernels_sm89.so")).unwrap(),
            sm89_blob
        );
        assert_eq!(
            std::fs::read(next_sidecars_dir.join("libstrassen_kernels_sm90.so")).unwrap(),
            sm90_blob
        );
        // Previous version's sidecars remain intact for rollback!
        assert_eq!(
            std::fs::read(target_sidecars_dir.join("libstrassen_kernels_sm89.so")).unwrap(),
            sm89_blob
        );
    }

    #[cfg(unix)]
    #[test]
    fn activate_binary_and_kernels_rolls_back_kernels_when_binary_swap_fails() {
        let dir = tempfile::tempdir().unwrap();
        let sidecars = dir.path().join("sidecars");
        std::fs::create_dir_all(&sidecars).unwrap();

        let existing_kernel = sidecars.join("libstrassen_kernels_sm89.so");
        let new_kernel_dest = sidecars.join("libstrassen_kernels_sm90.so");
        std::fs::write(&existing_kernel, b"original-sm89").unwrap();

        let mut staged_sm89 = tempfile::NamedTempFile::new_in(&sidecars).unwrap();
        staged_sm89.write_all(b"replacement-sm89").unwrap();
        let mut staged_sm90 = tempfile::NamedTempFile::new_in(&sidecars).unwrap();
        staged_sm90.write_all(b"brand-new-sm90").unwrap();

        let staged = StagedKernels {
            items: vec![
                StagedKernelItem {
                    local_name: "libstrassen_kernels_sm89.so".into(),
                    dest: existing_kernel.clone(),
                    staged: staged_sm89.into_temp_path(),
                },
                StagedKernelItem {
                    local_name: "libstrassen_kernels_sm90.so".into(),
                    dest: new_kernel_dest.clone(),
                    staged: staged_sm90.into_temp_path(),
                },
            ],
            _lock: None,
        };

        // Point `binary` at a directory so `keep_previous` / `replace_program` fails.
        let home = platform::paths::Home::under(&dir.path().join("home"));
        let bad_binary_dir = dir.path().join("cozy-is-a-dir");
        std::fs::create_dir_all(&bad_binary_dir).unwrap();
        let new_bin = dir.path().join("cozy-new");
        std::fs::write(&new_bin, b"new-binary").unwrap();

        assert!(activate_binary_and_kernels(&home, &bad_binary_dir, &new_bin, staged).is_err());
        // Existing kernel MUST be restored to original bytes, and newly added kernel removed!
        assert_eq!(std::fs::read(&existing_kernel).unwrap(), b"original-sm89");
        assert!(!new_kernel_dest.exists());
    }

    #[cfg(unix)]
    #[test]
    fn missing_print_kernel_pins_fails_closed_without_touching_installed_binary() {
        use sha2::{Digest as _, Sha256};

        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(&dir.path().join("home"));
        let bin_dir = home.root().join("bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        let target_bin = bin_dir.join("cozy");
        std::fs::write(&target_bin, b"old-cozy-binary").unwrap();

        // Candidate supports `--version` but fails `--print-kernel-pins` with "unexpected argument".
        let no_pins_script = b"#!/bin/sh\n\
            if [ \"$1\" = \"--version\" ]; then echo \"cozy 0.30.0-dev+g11111111\"; exit 0; fi\n\
            echo \"error: unexpected argument '--print-kernel-pins' found\" >&2\n\
            exit 2\n";
        let sha = hex::encode(Sha256::digest(no_pins_script));
        let mut downloaded = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
        downloaded.write_all(no_pins_script).unwrap();
        downloaded.rewind().unwrap();

        let release = RcRelease {
            rc: "0.30.0".into(),
            version: "0.30.0-dev+g11111111".into(),
            file: "cozy-0.30.0-dev+g11111111-linux-x86_64".into(),
            sha256: sha.clone(),
            index: "SHA256SUMS".into(),
            builds: vec!["0.30.0-dev+g11111111".into()],
        };

        let err = test_rt()
            .block_on(verify_and_install_rc_file_with(
                &home,
                &release,
                downloaded,
                &sha,
                "https://example.invalid/cozy",
                &target_bin,
                "rc-dev.yaml@refs/heads/rc/0.30.0",
                TARGET,
                &["sm89".into()],
                None,
                fail_fetch,
            ))
            .unwrap_err();
        assert_eq!(err.code, "kernel_pins_probe_failed");
        assert_eq!(std::fs::read(&target_bin).unwrap(), b"old-cozy-binary");
    }

    #[cfg(unix)]
    #[test]
    fn interrupted_activation_recovery_restores_prior_binary_and_kernels() {
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(&dir.path().join("home"));
        let bin_dir = home.root().join("bin");
        let sidecars = home.sidecars_versioned("0.30.0");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::create_dir_all(&sidecars).unwrap();

        let target_bin = bin_dir.join("cozy");
        let prev_bin = bin_dir.join(".cozy-previous");
        let k1 = sidecars.join("libstrassen_kernels_sm89.so");
        let k1_bak = sidecars.join(".libstrassen_kernels_sm89.so.cozy-backup-test");
        let k2 = sidecars.join("libstrassen_kernels_sm90.so");

        // Simulate crash mid-activation: binary & k1 partially swapped, k2 newly written,
        // recovery record still present on disk.
        std::fs::write(&prev_bin, b"prior-cozy").unwrap();
        std::fs::write(&target_bin, b"partial-new-cozy").unwrap();
        std::fs::write(&k1_bak, b"prior-sm89").unwrap();
        std::fs::write(&k1, b"partial-new-sm89").unwrap();
        std::fs::write(&k2, b"partial-new-sm90").unwrap();

        write_recovery_record(
            &home,
            &ActivationRecoveryRecord {
                binary: target_bin.clone(),
                binary_previous: Some(prev_bin.clone()),
                kernels: vec![
                    KernelBackup {
                        dest: k1.clone(),
                        backup: Some(k1_bak.clone()),
                    },
                    KernelBackup {
                        dest: k2.clone(),
                        backup: None,
                    },
                ],
            },
        )
        .unwrap();

        recover_interrupted_activation(&home);

        assert_eq!(std::fs::read(&target_bin).unwrap(), b"prior-cozy");
        assert_eq!(std::fs::read(&k1).unwrap(), b"prior-sm89");
        assert!(!k2.exists());
        assert!(!k1_bak.exists());
        assert!(!recovery_record_path(&home).exists());
    }

    #[test]
    fn repeated_kernel_backups_use_unique_generations_and_prune_stale_files() {
        let dir = tempfile::tempdir().unwrap();
        let sidecars = dir.path().join("sidecars");
        let stage = dir.path().join("stage");
        std::fs::create_dir_all(&sidecars).unwrap();
        std::fs::create_dir_all(&stage).unwrap();

        let dest = sidecars.join("strassen_kernels_sm89.dll");
        std::fs::write(&dest, b"dll-v1").unwrap();
        // Simulate a stale fixed legacy backup left behind by an earlier swap.
        let legacy = sidecars.join(".strassen_kernels_sm89.dll-previous");
        std::fs::write(&legacy, b"stale-legacy").unwrap();

        let mut staged1 = tempfile::NamedTempFile::new_in(&stage).unwrap();
        io::Write::write_all(&mut staged1, b"dll-v2").unwrap();
        let items1 = vec![StagedKernelItem {
            local_name: "strassen_kernels_sm89.dll".to_owned(),
            staged: staged1.into_temp_path(),
            dest: dest.clone(),
        }];
        let b1 = prepare_kernel_backups(&items1).unwrap();
        let bak1 = b1[0].backup.clone().unwrap();
        assert!(
            bak1.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(".strassen_kernels_sm89.dll.prev-")
        );
        assert!(!legacy.exists(), "stale legacy backup must be pruned");
        swap_staged_kernels_with_backups(&items1, &b1).unwrap();

        // Simulate Windows holding `bak1` locked (do NOT call cleanup_kernel_backups yet) and
        // immediately run a second backup + swap: must pick a distinct generation path and succeed!
        let mut staged2 = tempfile::NamedTempFile::new_in(&stage).unwrap();
        io::Write::write_all(&mut staged2, b"dll-v3").unwrap();
        let items2 = vec![StagedKernelItem {
            local_name: "strassen_kernels_sm89.dll".to_owned(),
            staged: staged2.into_temp_path(),
            dest: dest.clone(),
        }];
        let b2 = prepare_kernel_backups(&items2).unwrap();
        let bak2 = b2[0].backup.clone().unwrap();
        assert_ne!(bak1, bak2, "repeated swaps must never collide on backup path");
        swap_staged_kernels_with_backups(&items2, &b2).unwrap();
        cleanup_kernel_backups(&b2);

        assert_eq!(std::fs::read(&dest).unwrap(), b"dll-v3");
        assert!(!bak1.exists());
        assert!(!bak2.exists());
    }
}
