//! The tools cozy runs and never bundles, pinned builds held to their sha256, in `~/.cozy/tools`: ffmpeg (thumbnails, measures,
//! cuts, clips), which the installers fetch (`cozy doctor --fix`) and Calcifer at its start when an install didn't, and uv (local
//! code, authoring), fetched on its first need.
use std::path::{Path, PathBuf};

use platform::{
    paths::Home,
    tools::{self, Archive, Found, Install, Tool, install_hint},
};

use crate::error::{Error, Kind};

/// What a fetch says as it goes ("fetching ffmpeg: <url>"): the CLI prints it, Calcifer logs it.
pub type Say<'a> = &'a (dyn Fn(&str) + Sync);

/// What cozy otherwise fetches at its first need, fetched now (`cozy doctor --fix`, which the installers run, cl-1030): each tool and
/// what it came to, its build or why not. ffmpeg that fails is fetched again at Calcifer's next start; uv at its first need.
pub async fn prefetch(home: &Home, say: Say<'_>) -> Vec<(&'static str, Result<String, String>)> {
    let ffmpeg = ffmpeg(home, say).await.map(|found| found.build).map_err(|error| error.into_message());
    let uv = uv(home, say).await.map(|path| path.display().to_string()).map_err(|error| error.into_message());
    vec![("ffmpeg", ffmpeg), ("uv", uv)]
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
static FETCHING_UV: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// The ffmpeg found usable, by the tools folder it was looked for in: finding it runs it twice (`-version`, `-encoders`), seconds on a
/// Mac, so it's found once, not on every thumbnail and measure (cl-1054: that held up every request while 100 pictures were imported).
static USABLE: std::sync::Mutex<Option<(PathBuf, Ffmpeg)>> = std::sync::Mutex::new(None);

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

/// ffmpeg for work that needs it now (thumbnails, measures, cuts, clips): the pinned build, else PATH's when it encodes libx264,
/// never fetched here. While Calcifer's start fetches it this waits for that, so it's found before any turn is taken; with none, a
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

/// An ffmpeg that encodes libx264 here, the pinned build first: the one found before while its files are there, else found now, from
/// the blocking pool.
async fn usable_ffmpeg(home: &Home) -> Option<Ffmpeg> {
    let tools = home.tools();
    let kept = USABLE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some((_, found)) = kept.filter(|(at, found)| *at == tools && found.ffmpeg.is_file() && found.ffprobe.is_file()) {
        return Some(found);
    }
    let found = tokio::task::spawn_blocking(move || {
        let (found, ffprobe) = tools::ffmpeg(&tools, &path())?;
        let usable = tools::ffmpeg_encodes(&found.path, "libx264").then_some(Ffmpeg { ffmpeg: found.path, ffprobe, build: found.version })?;
        *USABLE.lock().unwrap_or_else(|e| e.into_inner()) = Some((tools, usable.clone()));
        Some(usable)
    });
    found.await.ok().flatten()
}

/// ffmpeg installed now (`cozy doctor --fix`): the pinned build, else PATH's when it encodes libx264, else the pinned build fetched.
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
        Error::new(Kind::Internal, "ffmpeg_unavailable", format!("The ffmpeg Cozy installed in {} doesn't run.", dir.display()))
    })
}

/// uv: the pinned build, else PATH's, else the pinned build fetched now.
pub async fn uv(home: &Home, say: Say<'_>) -> Result<PathBuf, Error> {
    if let Some(found) = tools::uv(&home.tools(), &path()) {
        return Ok(found.path);
    }
    let _one = FETCHING_UV.lock().await;
    if let Some(found) = tools::uv(&home.tools(), &path()) {
        return Ok(found.path);
    }
    let Some(archive) = tools::uv_build() else {
        return Err(unpinned("uv"));
    };
    let dir = tools::uv_dir(&home.tools());
    fetch(say, "uv", std::slice::from_ref(&archive), &dir).await?;
    let found: Option<Found> = tools::uv(&home.tools(), &[]);
    found.map(|found| found.path).ok_or_else(|| {
        Error::new(Kind::Internal, "uv_unavailable", format!("The uv Cozy installed in {} doesn't run.", dir.display()))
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
    let staged = staging.keep();
    match std::fs::rename(&staged, dir) {
        Ok(()) => Ok(()),
        // Another command installed it meanwhile: theirs is as good.
        Err(_) if dir.is_dir() => {
            let _ = std::fs::remove_dir_all(&staged);
            Ok(())
        }
        Err(e) => {
            let _ = std::fs::remove_dir_all(&staged);
            Err(failed(format!("{}: {e}", dir.display())))
        }
    }
}
