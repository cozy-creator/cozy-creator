//! `cozy update [VERSION]` (design §5): replaces this binary with a release's by `api::update`, the path Calcifer's own update for
//! a package takes too (cl-978): verified as `platform::release` verifies one, or Homebrew's by `brew upgrade`. It restarts
//! Calcifer on it; the local machine moves to it once idle. `download_url` (`COZY_DOWNLOAD_URL`, which dist's installers read too)
//! serves one release's files in place of GitHub's.
use std::{
    io::{BufRead as _, Write as _},
    path::{Path, PathBuf},
    process::ExitCode,
    time::{Duration, SystemTime},
};

use api::error::{Error, Kind};
use serde::{Deserialize, Serialize};

use crate::{Context, machine::Adopted};

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    /// Release to install. Without a version, update to the latest release; an older one is installed only when named.
    version: Option<String>,
    /// Install or refresh local GPU runtime sidecars (per-SM CUDA kernels, CUDA runtime
    /// libraries, or Apple Metal shaders) pinned by this cozy binary instead of updating it.
    #[arg(long, conflicts_with = "version")]
    sidecars: bool,
    /// Dev-only: install the latest rolling RC prerelease build (e.g. `rc-0.29.0`). Omit TAG to follow the open RC.
    #[arg(
        long,
        value_name = "TAG",
        num_args = 0..=1,
        default_missing_value = "",
        conflicts_with_all = ["version", "sidecars"]
    )]
    rc: Option<String>,
    /// With `--rc`: leave a build other than the installed one at PATH, a new file, checked but not installed.
    #[arg(long, value_name = "PATH", requires = "rc")]
    to: Option<PathBuf>,
}

#[derive(Serialize)]
struct Updated {
    from: String,
    to: String,
    binary: PathBuf,
    archive: String,
    sha256: String,
    signer: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    channel: Option<String>,
    calcifer: Step,
    machine: Adopted,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    kernels: Vec<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    Restarted,
    NotRunning,
    NotPorted,
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    if let Some(rc_tag) = args.rc {
        let explicit = (!rc_tag.trim().is_empty()).then_some(rc_tag);
        update_rc(ctx, explicit.as_deref(), args.to.as_deref()).await?;
        return Ok(ExitCode::SUCCESS);
    }
    if args.sidecars {
        update_sidecars(ctx).await?;
        return Ok(ExitCode::SUCCESS);
    }
    update(ctx, args.version.as_deref()).await?;
    Ok(ExitCode::SUCCESS)
}

/// `cozy update --sidecars`: verifies and atomically installs/refreshes local GPU sidecars via
/// Calcifer (`POST /v1/sidecars/provision`), sharing Engine's single sidecar installer and lock.
async fn update_sidecars(ctx: &Context) -> Result<(), Error> {
    let opts = api::sidecars::ProvisionOptions { force: true };
    crate::output::say(ctx, "checking and installing local GPU sidecars...");
    let outcome: api::sidecars::ProvisionOutcome = ctx
        .calcifer()
        .await?
        .post("/v1/sidecars/provision", &opts, None)
        .await?;

    if ctx.json {
        crate::output::json(&sidecars_json_document(&outcome));
        return Ok(());
    }
    match outcome.status {
        api::sidecars::ProvisionStatus::NoGpu => {
            println!(
                "{}",
                outcome.note.as_deref().unwrap_or(
                    "no local NVIDIA or Apple Silicon GPU detected; GPU sidecars are not needed on CPU-only machines"
                )
            );
        }
        api::sidecars::ProvisionStatus::UpToDate => {
            println!("local GPU sidecars are up to date");
            if !outcome.unavailable_sm_arches.is_empty() {
                crate::output::warn(&format!(
                    "no prebuilt CUDA kernel sidecar pinned for: {}",
                    outcome.unavailable_sm_arches.join(", ")
                ));
            }
        }
        api::sidecars::ProvisionStatus::Installed => {
            println!(
                "installed local GPU sidecars: {}",
                outcome.installed_items.join(", ")
            );
            if let Some(dir) = outcome.lib_dir.as_deref() {
                println!("  path: {}", dir.display());
            }
            if !outcome.unavailable_sm_arches.is_empty() {
                crate::output::warn(&format!(
                    "no prebuilt CUDA kernel sidecar pinned for: {}",
                    outcome.unavailable_sm_arches.join(", ")
                ));
            }
        }
    }
    Ok(())
}

fn sidecars_json_document(outcome: &api::sidecars::ProvisionOutcome) -> serde_json::Value {
    serde_json::json!({
        "status": outcome.status,
        "changed": outcome.status == api::sidecars::ProvisionStatus::Installed,
        "backend": outcome.backend,
        "bin_dir": outcome.bin_dir,
        "lib_dir": outcome.lib_dir,
        "installed_items": outcome.installed_items,
        "unavailable_sm_arches": outcome.unavailable_sm_arches,
        "unsupported_sm_arches": outcome.unsupported_sm_arches,
        "note": outcome.note,
    })
}

/// `cozy update [wanted]`: the binary it put in place; none when this is the newest release.
async fn update(ctx: &Context, wanted: Option<&str>) -> Result<Option<PathBuf>, Error> {
    // Completion is a convenience: one that can't be written is left out.
    let _ = crate::completion::install(&ctx.user_home);
    let binary = crate::calcifer_client::installed(&ctx.home)?;
    let current = installed_version(&binary);
    if !is_current_exe(&binary) {
        crate::output::say(ctx, &format!("updating installed cozy at {}", binary.display()));
    }
    let wanted = wanted.map(|v| v.trim_start_matches('v'));
    let download_url = ctx.config.download_url.as_ref().map(|url| url.as_str().to_owned());
    let dir = api::update::dir(download_url.as_deref(), wanted)?;
    let release = api::update::release(&dir, wanted).await?;
    let version = release.version.clone();
    if wanted.is_none() {
        match moves(&version, &current) {
            Move::Up => {}
            Move::Stay => {
                if ctx.json {
                    crate::output::json(&up_to_date_document(&current, &version, &binary));
                } else {
                    println!("cozy {current} is the newest release");
                }
                return Ok(None);
            }
            Move::Down => {
                let said = format!("the Latest release, cozy {version}, is older than this cozy {current}: an update never goes back unless the version is named");
                return Err(Error::new(Kind::Conflict, "cozy_downgrade", said).next(format!("cozy update {version}")));
            }
        }
    }
    crate::output::say(ctx, &format!("fetching cozy {version}"));
    let bar = crate::progress::Transfer::stderr(ctx.term.stderr, "Downloading Cozy");
    bar.phase("Downloading and checking archive");
    let mut moved = |at: u64| bar.update(crate::progress::TransferCounts { files_done: 0, files_total: Some(1), bytes_done: at, bytes_total: None, bytes_moved: at });
    let installed = api::update::install(
        &ctx.home,
        &dir,
        download_url.as_deref(),
        &release,
        &binary,
        &mut moved,
    )
    .await;
    bar.finish_and_clear();
    let installed = installed?;
    finish_install(ctx, current, installed, None).await
}

/// `cozy update --rc [TAG]`: dev-only rolling RC prerelease updater. Downloads the newest asset
/// from `rc-<ver>`'s `SHA256SUMS` (with `SHA256SUMS.old` fallback), verifies SHA-256 and
/// `--version`, atomically replaces the home's single installed `cozy` binary, and restarts Calcifer.
/// `to`: the build is left there instead, for `scripts/dev-local.sh`, which swaps it in itself.
async fn update_rc(ctx: &Context, wanted_tag: Option<&str>, to: Option<&Path>) -> Result<Option<PathBuf>, Error> {
    if !ctx.config.dev {
        return Err(Error::new(
            Kind::Usage,
            "dev_only",
            "`cozy update --rc` is dev-only".to_owned(),
        )
        .remedy("put `dev = true` at the top of ~/.cozy/config.toml"));
    }
    let _ = crate::completion::install(&ctx.user_home);
    if let Some(path) = to.filter(|path| path.exists()) {
        return Err(Error::new(Kind::Conflict, "update_target_exists", format!("{} exists already", path.display())));
    }
    let binary = crate::calcifer_client::installed(&ctx.home)?;
    let explicit_tag = wanted_tag.is_some();
    let rc_version = match wanted_tag {
        Some(tag) => api::update::normalize_rc_tag(tag)?,
        None => api::update::open_rc(::api::VERSION),
    };
    let channel = format!("rc-{rc_version}");
    let download_url = ctx
        .config
        .download_url
        .as_ref()
        .map(|url| url.as_str().to_owned());
    let dir = api::update::rc_dir(download_url.as_deref(), &rc_version)?;
    let release = api::update::rc_release(&dir, &rc_version).await?;
    let version = release.version.clone();
    let current = installed_version(&binary);
    if to.is_none() && !is_current_exe(&binary) {
        crate::output::say(ctx, &format!("updating installed cozy at {}", binary.display()));
    }
    if binary.exists() {
        let from_old_index = release.index == api::prerelease::RC_SUMS_OLD;
        // A cozy compiled here says the version of GitHub's build of its commit: only the file tells them apart.
        let compiled_here = version == current && api::update::file_sha256_hex(&binary).is_ok_and(|sum| sum != release.sha256);
        match rc_moves(&version, &current, explicit_tag, &release.builds, from_old_index) {
            Move::Up => {}
            Move::Stay if compiled_here => {}
            Move::Stay => {
                if ctx.json {
                    crate::output::json(&rc_up_to_date_document(
                        &current, &version, &binary, &channel,
                    ));
                } else {
                    println!("cozy {current} is already the newest {channel} build");
                }
                return Ok(None);
            }
            Move::Down => {
                let said = format!(
                    "the {channel} build, cozy {version}, is older than this cozy {current}: an update never goes back unless the RC tag is named"
                );
                return Err(
                    Error::new(Kind::Conflict, "cozy_downgrade", said)
                        .next(format!("cozy update --rc {channel}")),
                );
            }
        }
    }
    crate::output::say(ctx, &format!("fetching cozy {version} ({channel})"));
    let bar = crate::progress::Transfer::stderr(ctx.term.stderr, "Downloading Cozy");
    bar.phase("Downloading and checking RC binary");
    let mut moved = |at: u64| {
        bar.update(crate::progress::TransferCounts {
            files_done: 0,
            files_total: Some(1),
            bytes_done: at,
            bytes_total: None,
            bytes_moved: at,
        });
    };
    let installed = api::update::install_rc(
        &ctx.home,
        &dir,
        download_url.as_deref(),
        &release,
        to.unwrap_or(&binary),
        &mut moved,
    )
    .await;
    bar.finish_and_clear();
    let installed = installed?;
    if to.is_some() {
        let api::update::Installed { to: version, binary, sha256, signer, .. } = installed;
        if ctx.json {
            crate::output::json(&serde_json::json!({"version": version, "path": binary, "sha256": sha256, "signer": signer}));
        } else {
            println!("cozy {version} (sha256 {sha256}, signed by {signer}) is at {}", binary.display());
        }
        return Ok(None);
    }
    finish_install(ctx, current, installed, Some(channel)).await
}

async fn finish_install(
    ctx: &Context,
    from: String,
    installed: api::update::Installed,
    channel: Option<String>,
) -> Result<Option<PathBuf>, Error> {
    let version = installed.to.clone();
    let calcifer = match crate::daemon::restart(ctx).await {
        Ok(true) => Step::Restarted,
        Ok(false) => Step::NotRunning,
        Err(e) if e.code == "not_ported" => Step::NotPorted,
        Err(e) => {
            return Err(e.remedy(format!(
                "{} is cozy {version} now; `cozy doctor` restarts Calcifer on it",
                installed.binary.display()
            )));
        }
    };
    let machine = match crate::machine::adopt(ctx)? {
        Adopted::MovesWhenIdle => match crate::machine::activate(ctx, &version).await {
            Ok(true) => Adopted::Moves,
            Ok(false) => Adopted::MovesWhenIdle,
            // It moves once idle all the same.
            Err(_) => Adopted::MovesWhenIdle,
        },
        adopted => adopted,
    };
    let kernels = installed.kernels;
    let updated = Updated {
        from,
        to: version,
        binary: installed.binary,
        archive: installed.archive,
        sha256: installed.sha256,
        signer: installed.signer,
        channel,
        calcifer,
        machine,
        kernels,
    };
    if ctx.json {
        println!(
            "{}",
            serde_json::to_string(&updated).expect("an update serializes")
        );
    } else {
        println!(
            "cozy {} → {}: {}",
            updated.from,
            updated.to,
            updated.binary.display()
        );
        if !updated.archive.is_empty() {
            if !updated.signer.is_empty() {
                println!(
                    "  {} sha256 {}, signed by {}",
                    updated.archive, updated.sha256, updated.signer
                );
            } else if let Some(channel) = updated.channel.as_deref() {
                println!(
                    "  {} sha256 {} (verified against {channel} SHA256SUMS)",
                    updated.archive, updated.sha256
                );
            } else {
                println!("  {} sha256 {}", updated.archive, updated.sha256);
            }
        }
        println!("  calcifer: {}", step(&updated.calcifer));
        println!("  machine: {}", adopted(&updated.machine));
        if !updated.kernels.is_empty() {
            println!("  kernels: {}", updated.kernels.join(", "));
        }
        if let Adopted::Moves = updated.machine {
            crate::output::next(ctx, &["cozy machine show local"]);
        }
    }
    Ok(Some(updated.binary))
}

/// The newest release as last read, and the one its person declined: kept in Cozy's cache (`update-offer.json`).
#[derive(Serialize, Deserialize, Default)]
struct Offered {
    read_s: u64,
    latest: String,
    declined: String,
}

/// At the start of a command a person runs, a newer patch or minor promoted `master` release is offered (cl-1069, Paul 11-16:
/// "ask them if they want to update, rather than forcibly updating them … that gives them the ability to remain on the older version"):
/// yes installs it as `cozy update` does and the command goes on as it; no keeps this one until the next release. Rolling `rc-*`
/// prereleases are never offered here. The newest is read at most once a day, waiting at most 3 s. A dev build, `--yes`, `--json`,
/// or no terminal on stdin, stdout and stderr is offered nothing.
pub(crate) async fn offer(ctx: &Context) {
    if ::api::prerelease::dev(::api::VERSION) || ctx.yes || !crate::output::can_ask(ctx) || !ctx.term.stdout {
        return;
    }
    let path = ctx.home.update_offer();
    let raw = std::fs::read(&path).ok();
    let mut offered: Offered = raw.and_then(|bytes| serde_json::from_slice(&bytes).ok()).unwrap_or_default();
    let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    if now.abs_diff(offered.read_s) >= 86_400 {
        let download_url = ctx.config.download_url.as_ref().map(|url| url.as_str().to_owned());
        let read = async { api::update::release(&api::update::dir(download_url.as_deref(), None)?, None).await };
        // Read or not, not again for a day: offline, the 3 s are waited once a day.
        offered.read_s = now;
        if let Ok(Ok(release)) = tokio::time::timeout(Duration::from_secs(3), read).await {
            offered.latest = release.version;
        }
        keep(&path, &offered);
    }
    let current = ::api::VERSION;
    let major = |version: &str| semver::Version::parse(version).map(|v| v.major).ok();
    if offered.latest == offered.declined || !matches!(moves(&offered.latest, current), Move::Up) || major(&offered.latest) != major(current) {
        return;
    }
    anstream::eprint!("cozy {} is out (this is {current}). Update now? [Y/n] ", offered.latest);
    let _ = std::io::stderr().flush();
    let mut answer = String::new();
    if !matches!(std::io::stdin().lock().read_line(&mut answer), Ok(1..)) {
        anstream::eprintln!();
        return;
    }
    if !is_yes(&answer) {
        offered.declined = offered.latest.clone();
        keep(&path, &offered);
        anstream::eprintln!("staying on cozy {current}; `cozy update` updates it later");
        return;
    }
    match update(ctx, Some(&offered.latest)).await {
        Ok(Some(binary)) => crate::output::warn(&again(&binary).message),
        Ok(None) => {}
        Err(e) => crate::output::warn(&format!("cozy's update: {}", e.message)),
    }
}

fn keep(path: &Path, offered: &Offered) {
    if let Ok(bytes) = serde_json::to_vec(offered) {
        if let Some(parent) = path.parent() {
            let _ = platform::durable::private_dir(parent);
        }
        let _ = platform::durable::replace(path, &bytes, 0o600);
    }
}

/// This command again as the cozy at `binary`: on Unix this process becomes it; on Windows it runs it and exits as it does. What
/// it answers is why it didn't.
fn again(binary: &Path) -> Error {
    let failed = |e: std::io::Error| Error::new(Kind::Internal, "cozy_continue_failed", format!("{} didn't take this command over: {e}", binary.display()));
    let mut command = std::process::Command::new(binary);
    command.args(std::env::args_os().skip(1));
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        failed(command.exec())
    }
    #[cfg(not(unix))]
    {
        match command.status() {
            Ok(status) => std::process::exit(status.code().unwrap_or(1)),
            Err(e) => failed(e),
        }
    }
}

/// What a command that waited behind cozy's own update (cl-978) does once it ended: completed, this command again on the installed
/// cozy, as that cozy (on Unix this process becomes it; on Windows it runs it and exits as it does), unless this is that cozy; failed,
/// its refusal, whole. Another run: nothing.
pub(crate) fn after_update(ctx: &Context, run: &api::calcifer::Run) -> Result<(), Error> {
    if run.target != api::calcifer::hub::job::COZY_UPDATE {
        return Ok(());
    }
    if run.status != api::calcifer::Status::Completed {
        let kept = run.result.as_ref().and_then(|result| serde_json::from_value::<Error>(result["error"].clone()).ok());
        return Err(kept.unwrap_or_else(|| Error::new(Kind::Unavailable, "cozy_update_failed", "cozy's update didn't finish".to_owned()).next("cozy update")));
    }
    let binary = crate::calcifer_client::installed(&ctx.home)?;
    let said = std::process::Command::new(&binary).arg("--version").output().map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned());
    if said.as_deref().is_ok_and(|said| said == format!("cozy {}", ::api::VERSION)) {
        return Ok(());
    }
    // Calcifer restarts on it once nothing else is going: the new cozy then asks that one. One still busy is waited for by
    // the new cozy, which it refuses until then.
    let record = platform::lock::LockFile::new(ctx.home.calcifer_lock());
    let moved = || {
        record
            .holder()
            .ok()
            .flatten()
            .and_then(|raw| serde_json::from_slice::<api::calcifer::Holder>(&raw).ok())
            .is_some_and(|holder| holder.version != ::api::VERSION)
    };
    let began = std::time::Instant::now();
    while !moved() && began.elapsed() < std::time::Duration::from_secs(30) {
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    Err(again(&binary).next("cozy run ls"))
}

fn is_current_exe(binary: &Path) -> bool {
    std::env::current_exe()
        .and_then(|exe| exe.canonicalize())
        .ok()
        .zip(binary.canonicalize().ok())
        .is_some_and(|(exe, bin)| exe == bin)
}

/// Version currently installed at `binary`, avoiding a subprocess when `binary` is this process.
fn installed_version(binary: &Path) -> String {
    if is_current_exe(binary) {
        return ::api::VERSION.to_owned();
    }
    std::process::Command::new(binary)
        .arg("--version")
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| {
            let stdout = String::from_utf8_lossy(&out.stdout);
            stdout.trim().strip_prefix("cozy ").map(str::to_owned)
        })
        .unwrap_or_else(|| ::api::VERSION.to_owned())
}

#[derive(Debug, PartialEq, Eq)]
enum Move {
    Up,
    Stay,
    Down,
}

/// What release `version` is to `current`: newer, or a release over a dev/RC prerelease build
/// (`0.29.0-rc.18+g<sha>`, `0.29.0-dev+g<sha>`, `+dev.g<sha>`) that doesn't sort below it,
/// moves up; one that sorts below it moves down; anything else stays.
fn moves(version: &str, current: &str) -> Move {
    let (Ok(version), Ok(current)) = (
        semver::Version::parse(version.trim_start_matches('v')),
        semver::Version::parse(current.trim_start_matches('v')),
    ) else {
        return Move::Stay;
    };
    match version.cmp_precedence(&current) {
        std::cmp::Ordering::Less => Move::Down,
        std::cmp::Ordering::Greater => Move::Up,
        std::cmp::Ordering::Equal if !current.build.is_empty() || !current.pre.is_empty() => Move::Up,
        std::cmp::Ordering::Equal => Move::Stay,
    }
}

/// Whether rolling RC build `candidate` replaces `current`.
/// Uses SemVer 2.0.0 precedence (`0.29.0-dev+g... < 0.29.0-rc.17+g... < 0.29.0-rc.18+g... < 0.29.0`)
/// so monotonic `-rc.<N>+g<sha8>` builds order naturally and legacy `-dev+g<sha8>` installs upgrade
/// smoothly; when two builds share identical SemVer precedence and differ only by `+g<sha8>` build
/// metadata, falls back to signed `SHA256SUMS` position (newest first) + `.old` downgrade guard (CL-9).
fn rc_moves(
    candidate: &str,
    current: &str,
    explicit_tag: bool,
    ordered_versions: &[String],
    from_old_index: bool,
) -> Move {
    if candidate == current {
        return Move::Stay;
    }
    if explicit_tag {
        return Move::Up;
    }
    match api::prerelease::compare_rc_build(candidate, current, ordered_versions, from_old_index) {
        api::prerelease::VersionMove::Up => Move::Up,
        api::prerelease::VersionMove::Stay => Move::Stay,
        api::prerelease::VersionMove::Down => Move::Down,
    }
}

fn adopted(adopted: &Adopted) -> String {
    match adopted {
        Adopted::NotRunning => "not running; it starts on the new binary when used".into(),
        Adopted::MovesWhenIdle => {
            "running; it moves to the new binary after 15 minutes idle, or at `cozy machine update local`".into()
        }
        Adopted::Moves => "running; it moves to the new binary once its runs end".into(),
    }
}

fn step(step: &Step) -> &'static str {
    match step {
        Step::Restarted => "restarted on the new binary",
        Step::NotRunning => "not running",
        Step::NotPorted => "not in this build yet",
    }
}

fn up_to_date_document(current: &str, latest: &str, binary: &Path) -> serde_json::Value {
    serde_json::json!({
        "status": "up_to_date",
        "changed": false,
        "from": current,
        "to": latest,
        "binary": binary,
    })
}

fn rc_up_to_date_document(
    current: &str,
    latest: &str,
    binary: &Path,
    channel: &str,
) -> serde_json::Value {
    serde_json::json!({
        "status": "up_to_date",
        "changed": false,
        "from": current,
        "to": latest,
        "binary": binary,
        "channel": channel,
    })
}

fn is_yes(answer: &str) -> bool {
    matches!(answer.trim().to_ascii_lowercase().as_str(), "" | "y" | "yes")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn up_to_date_json_emits_structured_document() {
        let doc = up_to_date_document("0.29.0", "0.29.0", Path::new("/usr/local/bin/cozy"));
        assert_eq!(doc["status"], "up_to_date");
        assert_eq!(doc["changed"], false);
        assert_eq!(doc["from"], "0.29.0");
        assert_eq!(doc["to"], "0.29.0");
        assert_eq!(doc["binary"], "/usr/local/bin/cozy");
    }

    #[test]
    fn update_offer_accepts_case_insensitive_yes() {
        for yes in ["", "\n", "y", "Y", "yes", "Yes", "YES", " yes \n"] {
            assert!(is_yes(yes), "expected yes for {yes:?}");
        }
        for no in ["n", "N", "no", "No", "nope"] {
            assert!(!is_yes(no), "expected no for {no:?}");
        }
    }

    #[test]
    fn sidecars_json_document_reports_changed_flag_accurately() {
        let no_gpu = api::sidecars::ProvisionOutcome {
            status: api::sidecars::ProvisionStatus::NoGpu,
            backend: None,
            bin_dir: None,
            lib_dir: None,
            installed_items: vec![],
            unavailable_sm_arches: vec![],
            unsupported_sm_arches: vec![],
            note: Some("no local GPU".into()),
        };
        let doc = sidecars_json_document(&no_gpu);
        assert_eq!(doc["status"], "no_gpu");
        assert_eq!(doc["changed"], false);

        let installed = api::sidecars::ProvisionOutcome {
            status: api::sidecars::ProvisionStatus::Installed,
            backend: Some(api::sidecars::GpuBackend::Cuda(vec!["sm89".into()])),
            bin_dir: Some(PathBuf::from("/home/u/.cozy/bin")),
            lib_dir: Some(PathBuf::from("/home/u/.cozy/bin")),
            installed_items: vec!["libstrassen_kernels_sm89.so".into(), "libvarena.so".into()],
            unavailable_sm_arches: vec![],
            unsupported_sm_arches: vec![],
            note: None,
        };
        let doc = sidecars_json_document(&installed);
        assert_eq!(doc["status"], "installed");
        assert_eq!(doc["changed"], true);
    }

    #[test]
    fn rc_moves_handles_rolling_commits_same_commit_and_downgrade_guard() {
        let ordered = vec![
            "0.29.0-dev+g22222222".to_owned(),
            "0.29.0-dev+g11111111".to_owned(),
        ];
        // Exact same RC commit is a no-op whether explicit or implicit.
        assert_eq!(
            rc_moves("0.29.0-dev+g11111111", "0.29.0-dev+g11111111", false, &ordered, false),
            Move::Stay
        );
        assert_eq!(
            rc_moves("0.29.0-dev+g11111111", "0.29.0-dev+g11111111", true, &ordered, false),
            Move::Stay
        );

        // Newer commit listed before current in signed SHA256SUMS moves forward.
        assert_eq!(
            rc_moves("0.29.0-dev+g22222222", "0.29.0-dev+g11111111", false, &ordered, false),
            Move::Up
        );

        // Older commit listed after current or served from SHA256SUMS.old refuses implicit downgrade.
        assert_eq!(
            rc_moves("0.29.0-dev+g11111111", "0.29.0-dev+g22222222", false, &ordered, false),
            Move::Down
        );
        assert_eq!(
            rc_moves("0.29.0-dev+g11111111", "0.29.0-dev+g33333333", false, &ordered, true),
            Move::Down
        );

        // Upgrading from a promoted release onto the open RC moves forward.
        assert_eq!(rc_moves("0.29.0-dev+g22222222", "0.28.0", false, &ordered, false), Move::Up);
        assert_eq!(rc_moves("0.29.0-dev+g22222222", "0.28.3", false, &ordered, false), Move::Up);

        // Implicit --rc refuses a downgrade; explicit --rc <TAG> allows switching.
        assert_eq!(
            rc_moves("0.28.0-dev+g22222222", "0.29.0-dev+g11111111", false, &ordered, false),
            Move::Down
        );
        assert_eq!(
            rc_moves("0.29.0-dev+g22222222", "0.29.0", false, &ordered, false),
            Move::Down
        );
        assert_eq!(
            rc_moves("0.28.0-dev+g22222222", "0.29.0-dev+g11111111", true, &ordered, false),
            Move::Up
        );
        assert_eq!(rc_moves("0.29.0-dev+g22222222", "0.29.0", true, &ordered, false), Move::Up);
    }

    #[test]
    fn rc_moves_orders_monotonic_semver_rc_prereleases_and_upgrades_from_dev() {
        let ordered = vec![
            "0.29.0-rc.18+g22222222".to_owned(),
            "0.29.0-rc.17+g11111111".to_owned(),
            "0.29.0-dev+g00000000".to_owned(),
        ];

        // Legacy `-dev+g<sha>` smoothly upgrades to monotonic `-rc.<N>+g<sha>`.
        assert_eq!(
            rc_moves("0.29.0-rc.18+g22222222", "0.29.0-dev+g00000000", false, &ordered, false),
            Move::Up
        );

        // Monotonic SemVer RC progression (`rc.2 < rc.10 < rc.17 < rc.18`).
        assert_eq!(
            rc_moves("0.29.0-rc.18+g22222222", "0.29.0-rc.17+g11111111", false, &ordered, false),
            Move::Up
        );
        assert_eq!(
            rc_moves("0.29.0-rc.10+g22222222", "0.29.0-rc.2+g11111111", false, &ordered, false),
            Move::Up
        );

        // Downgrades (`rc.18 -> rc.17`, `rc.18 -> dev`, `0.29.0 -> rc.18`) refuse implicitly
        // and opt in only with an explicit `--rc <TAG>`.
        assert_eq!(
            rc_moves("0.29.0-rc.17+g11111111", "0.29.0-rc.18+g22222222", false, &ordered, false),
            Move::Down
        );
        assert_eq!(
            rc_moves("0.29.0-dev+g00000000", "0.29.0-rc.18+g22222222", false, &ordered, false),
            Move::Down
        );
        assert_eq!(
            rc_moves("0.29.0-rc.18+g22222222", "0.29.0", false, &ordered, false),
            Move::Down
        );
        assert_eq!(
            rc_moves("0.29.0-rc.17+g11111111", "0.29.0-rc.18+g22222222", true, &ordered, false),
            Move::Up
        );
        assert_eq!(
            rc_moves("0.29.0-rc.18+g22222222", "0.29.0", true, &ordered, false),
            Move::Up
        );

        // Exact match stays; upgrading from prior promoted release moves up.
        assert_eq!(
            rc_moves("0.29.0-rc.18+g22222222", "0.29.0-rc.18+g22222222", false, &ordered, false),
            Move::Stay
        );
        assert_eq!(
            rc_moves("0.29.0-rc.18+g22222222", "0.28.3", false, &ordered, false),
            Move::Up
        );

        // Identical RC number with different commit hash falls back to index order / `.old` guard.
        let same_rc = vec![
            "0.29.0-rc.18+gbbbbbbbb".to_owned(),
            "0.29.0-rc.18+gaaaaaaaa".to_owned(),
        ];
        assert_eq!(
            rc_moves("0.29.0-rc.18+gbbbbbbbb", "0.29.0-rc.18+gaaaaaaaa", false, &same_rc, false),
            Move::Up
        );
        assert_eq!(
            rc_moves("0.29.0-rc.18+gaaaaaaaa", "0.29.0-rc.18+gbbbbbbbb", false, &same_rc, false),
            Move::Down
        );
        assert_eq!(
            rc_moves("0.29.0-rc.18+gaaaaaaaa", "0.29.0-rc.18+gcccccccc", false, &same_rc, true),
            Move::Down
        );
    }

    #[test]
    fn moves_upgrades_rc_build_to_promoted_release_and_blocks_downgrade() {
        assert_eq!(moves("0.29.0", "0.29.0-dev+g11111111"), Move::Up);
        assert_eq!(moves("0.29.0", "0.29.0-rc.18+g11111111"), Move::Up);
        assert_eq!(moves("0.28.0", "0.29.0-dev+g11111111"), Move::Down);
        assert_eq!(moves("0.28.0", "0.29.0-rc.18+g11111111"), Move::Down);
        assert_eq!(moves("0.29.0", "0.29.0"), Move::Stay);
    }

    #[test]
    fn rc_up_to_date_json_includes_channel() {
        let doc = rc_up_to_date_document(
            "0.29.0-dev+gdeadbeef",
            "0.29.0-dev+gdeadbeef",
            Path::new("/home/u/.local/bin/cozy"),
            "rc-0.29.0",
        );
        assert_eq!(doc["status"], "up_to_date");
        assert_eq!(doc["changed"], false);
        assert_eq!(doc["from"], "0.29.0-dev+gdeadbeef");
        assert_eq!(doc["to"], "0.29.0-dev+gdeadbeef");
        assert_eq!(doc["binary"], "/home/u/.local/bin/cozy");
        assert_eq!(doc["channel"], "rc-0.29.0");
    }

    #[test]
    fn update_rc_cli_parsing_supports_optional_tag_and_rejects_conflicts() {
        use clap::Parser as _;

        let open_rc = crate::Cli::try_parse_from(["cozy", "update", "--rc"]).unwrap();
        let Some(crate::Command::Update(open_args)) = open_rc.command else {
            panic!("expected update command");
        };
        assert_eq!(open_args.rc.as_deref(), Some(""));
        assert!(!open_args.sidecars);
        assert!(open_args.version.is_none());

        let tagged = crate::Cli::try_parse_from(["cozy", "update", "--rc", "rc-0.29.0"]).unwrap();
        let Some(crate::Command::Update(tagged_args)) = tagged.command else {
            panic!("expected update command");
        };
        assert_eq!(tagged_args.rc.as_deref(), Some("rc-0.29.0"));

        let eq_tagged = crate::Cli::try_parse_from(["cozy", "update", "--rc=rc-0.29.0"]).unwrap();
        let Some(crate::Command::Update(eq_args)) = eq_tagged.command else {
            panic!("expected update command");
        };
        assert_eq!(eq_args.rc.as_deref(), Some("rc-0.29.0"));

        let with_json = crate::Cli::try_parse_from(["cozy", "update", "--rc", "--json"]).unwrap();
        assert!(with_json.json);
        let Some(crate::Command::Update(json_args)) = with_json.command else {
            panic!("expected update command");
        };
        assert_eq!(json_args.rc.as_deref(), Some(""));

        assert!(crate::Cli::try_parse_from(["cozy", "update", "--rc", "--sidecars"]).is_err());
        assert!(
            crate::Cli::try_parse_from(["cozy", "update", "--rc", "rc-0.29.0", "0.28.0"]).is_err()
        );
    }

    #[tokio::test]
    async fn update_rc_refuses_when_dev_is_false() {
        let dir = tempfile::tempdir().unwrap();
        let loaded = api::config::Loaded {
            config: api::config::Config {
                dev: false,
                ..Default::default()
            },
            home: platform::paths::Home::under(dir.path()),
            user_home: dir.path().to_path_buf(),
            warnings: vec![],
        };
        let ctx = Context::new(false, false, false, loaded, crate::output::Term::detect());
        let err = exec(
            &ctx,
            Args {
                version: None,
                sidecars: false,
                rc: Some(String::new()),
                to: None,
            },
        )
        .await
        .unwrap_err();
        assert_eq!(err.kind, Kind::Usage);
        assert_eq!(err.code, "dev_only");
    }
}

