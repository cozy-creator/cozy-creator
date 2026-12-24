//! The tools cozy runs and never bundles, pinned builds held to their sha256, in `~/.cozy/tools`: ffmpeg (thumbnails, measures,
//! cuts, clips), which the installers fetch (`cozy doctor --fix`) and Calcifer at its start when an install didn't.
use std::path::{Path, PathBuf};

use platform::{
    paths::Home,
    tools::{self, Archive, Install, Tool, install_hint},
};

use crate::error::{Error, Kind};

/// What a fetch says as it goes ("fetching ffmpeg: <url>"): the CLI prints it, Calcifer logs it.
pub type Say<'a> = &'a (dyn Fn(&str) + Sync);

/// What cozy otherwise fetches at its first need, fetched now (`cozy doctor --fix`, which the installers run, cl-1030): each tool and
/// what it came to, its build or why not. ffmpeg that fails is fetched again at Calcifer's next start.
pub async fn prefetch(home: &Home, say: Say<'_>) -> Vec<(&'static str, Result<String, String>)> {
    let ffmpeg = ffmpeg(home, say).await.map(|found| found.build).map_err(|error| error.into_message());
    vec![("ffmpeg", ffmpeg)]
}

/// ffmpeg and ffprobe, with the build that answers (`ffmpeg -version`'s first line).
#[derive(Clone, Debug)]
pub struct Ffmpeg {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
    pub build: String,
}

/// The current process's `PATH` split into directories.
pub fn path() -> Vec<PathBuf> {
    std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default()
}

/// Held by this process's one fetch of each tool: several things want it first at once, one fetches, and the rest wait and find
/// what it fetched (cl-911: a second local code was refused `uv_unavailable` while the first fetched uv).
static FETCHING_FFMPEG: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// ffmpeg for an install that didn't fetch it (Homebrew, a copied binary, CI): fetched once, as Calcifer starts, off every request and
/// every drawing. The fetch's lock is taken here, before anything can want ffmpeg, so what wants it meanwhile waits for this fetch
/// (`ready_ffmpeg`) holding no turn, and nothing fetches ffmpeg on its first need (projectvault red 44170838119: two thumbnail
/// drawers held both turns through a first-need download, and another project's thumbnail waited 30 s).
pub fn install_at_start(home: Home) {
    let Ok(fetching) = FETCHING_FFMPEG.try_lock() else { return };
    tokio::spawn(async move {
        let _fetching = fetching;
        if usable_ffmpeg(&home).await.is_some() {
            return;
        }
        if let Err(error) = fetch_ffmpeg(&home, &|line| tracing::info!("{line}")).await {
            tracing::warn!("installing ffmpeg at start: {}", error.message);
        }
    });
}

/// ffmpeg for work that needs it now (renders, thumbnails, measures, cuts, clips): the one `platform::tools::ffmpeg` answers, never
/// fetched here. While Calcifer's start fetches it this waits for that, so it's found before any turn is taken; with none, a
/// refusal that names the install.
pub async fn ready_ffmpeg(home: &Home) -> Result<Ffmpeg, Error> {
    if let Some(found) = usable_ffmpeg(home).await {
        return Ok(found);
    }
    drop(FETCHING_FFMPEG.lock().await);
    usable_ffmpeg(home).await.ok_or_else(|| {
        Error::new(Kind::Unavailable, "ffmpeg_missing", "Cozy's ffmpeg isn't on this computer, so it can't draw, measure or cut media")
            .remedy("Install what Cozy needs, then try again.")
            .next("cozy doctor --fix")
    })
}

/// Whether Calcifer is fetching ffmpeg now.
pub fn installing_ffmpeg() -> bool {
    FETCHING_FFMPEG.try_lock().is_err()
}

/// Whether a process whose `PATH` is `folders` starts an ffmpeg that works, by its name: a model process, before a video run. While
/// Calcifer's start fetches one this waits for that.
pub async fn starts_ffmpeg(folders: Vec<PathBuf>) -> bool {
    let folders = std::sync::Arc::new(folders);
    let starts = || {
        let folders = folders.clone();
        tokio::task::spawn_blocking(move || {
            let first = tools::on_path("ffmpeg", &folders).and_then(|found| found.path.parent().map(PathBuf::from));
            first.is_some_and(|folder| tools::working_ffmpeg(&[folder]).is_some())
        })
    };
    if starts().await.unwrap_or(false) {
        return true;
    }
    drop(FETCHING_FFMPEG.lock().await);
    starts().await.unwrap_or(false)
}

/// The ffmpeg cozy uses here (`platform::tools::ffmpeg`), looked for in the blocking pool: the first look at each runs it, seconds on a
/// Mac (cl-1054).
async fn usable_ffmpeg(home: &Home) -> Option<Ffmpeg> {
    let tools = home.tools();
    let found = tokio::task::spawn_blocking(move || tools::ffmpeg(&tools, &path())).await.ok().flatten();
    found.map(|(found, ffprobe)| Ffmpeg { ffmpeg: found.path, ffprobe, build: found.version })
}

/// ffmpeg installed now (`cozy doctor --fix`): the one cozy uses here, else the pinned build fetched.
pub async fn ffmpeg(home: &Home, say: Say<'_>) -> Result<Ffmpeg, Error> {
    if let Some(found) = usable_ffmpeg(home).await {
        return Ok(found);
    }
    let _one = FETCHING_FFMPEG.lock().await;
    if let Some(found) = usable_ffmpeg(home).await {
        return Ok(found);
    }
    fetch_ffmpeg(home, say).await
}

/// The pinned ffmpeg fetched, `FETCHING_FFMPEG` held.
async fn fetch_ffmpeg(home: &Home, say: Say<'_>) -> Result<Ffmpeg, Error> {
    let archives = tools::ffmpeg_build();
    if archives.is_empty() {
        return Err(unpinned("ffmpeg"));
    }
    let dir = tools::ffmpeg_dir(&home.tools());
    fetch(say, "ffmpeg", archives, &dir).await?;
    usable_ffmpeg(home).await.ok_or_else(|| {
        let why = tools::failing_ffmpegs(std::slice::from_ref(&dir)).pop().map(|(_, why)| why).unwrap_or_default();
        let system = install_hint(&Tool { install: Install::System("ffmpeg"), ..*tools::tool("ffmpeg") }, &path());
        let message = format!("The ffmpeg Cozy installed in {} doesn't work on this computer: {why}. For your system's own: {system}", dir.display());
        Error::new(Kind::Unavailable, "ffmpeg_unavailable", message)
    })
}

/// No build is pinned for this OS/CPU: the OS's own command installs it.
fn unpinned(name: &'static str) -> Error {
    let tool = tools::tool(name);
    Error::new(
        Kind::Unavailable,
        format!("{name}_unavailable"),
        format!("Cozy has no {name} build for {} {}. Install it with your system's package manager.", std::env::consts::OS, std::env::consts::ARCH),
    )
    .next(install_hint(&Tool { install: Install::System(name), ..*tool }, &path()))
    .next("cozy doctor")
}

/// Downloads `archives`, each held to its sha256, and puts their members into `dir` whole: a
/// staging directory renamed into place, so `dir` is either complete or absent.
async fn fetch(say: Say<'_>, name: &str, archives: &[Archive], dir: &Path) -> Result<(), Error> {
    let failed = |e: String| {
        Error::new(Kind::Unavailable, format!("{name}_unavailable"), e)
            .remedy("Cozy tries to download it again the next time it's needed.")
            .next("cozy doctor")
    };
    let parent = dir.parent().expect("a tool's directory has a parent");
    std::fs::create_dir_all(parent).map_err(|e| failed(format!("{}: {e}", parent.display())))?;
    let staging = tempfile::tempdir_in(parent).map_err(|e| failed(e.to_string()))?;
    for archive in archives {
        say(&format!("fetching {name}: {}", archive.url));
        tracing::info!(target: "cozy.service_health", tool = name, url = archive.url, "fetching a tool");
        let began = std::time::Instant::now();
        let part = parent.join(format!(".{name}-{}.part", &archive.sha256[..12]));
        let (mut download, got) = tensorfs::fetch::get_pinned_into(archive.url, &part, &mut |_| {}).await.map_err(failed)?;
        if got != archive.sha256 {
            let _ = std::fs::remove_file(&part);
            return Err(Error::new(
                Kind::Validation,
                format!("{name}_digest_mismatch"),
                format!("The download from {} doesn't match (sha256:{got}, not sha256:{}).", archive.url, archive.sha256),
            )
            .next("cozy doctor"));
        }
        tools::extract(archive, &mut download, staging.path()).map_err(|e| failed(e.to_string()))?;
        let _ = std::fs::remove_file(&part);
        let ms = began.elapsed().as_millis() as u64;
        say(&format!("fetched {name} in {:.1} s", ms as f64 / 1000.0));
        tracing::info!(target: "cozy.service_health", tool = name, url = archive.url, ms, "fetched a tool");
    }
    place(staging, dir).map_err(|e| failed(format!("{}: {e}", dir.display())))
}

/// Puts `staging` at `dir`. A copy already there is moved aside and dropped: it doesn't work, or it's this same build, which another
/// command installed meanwhile.
fn place(staging: tempfile::TempDir, dir: &Path) -> std::io::Result<()> {
    let aside = tempfile::tempdir_in(dir.parent().expect("a tool's directory has a parent"))?;
    let _ = std::fs::rename(dir, aside.path().join("old"));
    let staged = staging.keep();
    std::fs::rename(&staged, dir).or_else(|error| {
        let _ = std::fs::remove_dir_all(&staged);
        // The one there couldn't be moved, as Windows holds a program that's running.
        if dir.is_dir() { Ok(()) } else { Err(error) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fetched_copy_replaces_the_damaged_one_there() {
        let tools = tempfile::tempdir().unwrap();
        let dir = tools.path().join("9.0.2");
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("ffmpeg"), "damaged").unwrap();
        let staging = tempfile::tempdir_in(tools.path()).unwrap();
        std::fs::write(staging.path().join("ffmpeg"), "whole").unwrap();
        place(staging, &dir).unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("ffmpeg")).unwrap(), "whole");
        assert_eq!(std::fs::read_dir(tools.path()).unwrap().count(), 1, "nothing is left beside it");
    }
}
