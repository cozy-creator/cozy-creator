//! cozy updates itself (cl-978). Paul, 11-13: "if they install a package requiring v0.25, do we automatically upgrade their
//! installation, on their local machine, and on a rented remote machine? I feel like we should"; and "patch + minor updates are
//! fine. We probably won't do major updates." A package a person installs on this computer, of which no release runs on this cozy,
//! brings the Latest one first, by `cozy update`'s own path (`api::update`). It's one run of Calcifer's (`cozy/update`): it fetches and
//! checks the release, tries it on a copy of what cozy has here (`try_out`), waits until nothing goes on, puts it in place and starts it;
//! the new Calcifer takes the run up and installs the package.
use std::{path::{Path, PathBuf}, sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}}, time::Duration};

use api::{
    calcifer::{
        OperationKind, Run, RunRequest,
        hub::{CozyUpdate, CozyUpdated, job},
        tool::InstallPackageRequest,
    },
    config::Origin,
    error::{Error, Kind},
};
use platform::{paths::Home, process::{Birth, Exact}};

use crate::{Here, api::Api, lock, store::RunJournal};

pub(crate) use api::update::{major, newer};

/// The code of a package release this cozy doesn't meet (`packages_store::fits_this_cozy`), whose `metadata` says what it asks (`cozy`).
pub(crate) const LACKING: &str = "cozy_version_incompatible";

/// Whether this cozy is one a person keeps up by hand: in development, or a build of no release. It never updates itself.
pub(crate) fn by_hand(api: &Api) -> bool {
    api.machines.dev || crate::update::dev_build() || crate::update::rc_version()
}

/// The update that lets `package` be installed, which `lacking` refused, and then `install` of it, if it's this Calcifer that installs it:
/// the version it comes to and its one run, for as long as it goes on. Err: why there's no update, and nothing has changed.
pub(crate) async fn update(api: &Arc<Api>, package: &str, lacking: Error, install: Option<InstallPackageRequest>) -> Result<(String, Run), Error> {
    match by_hand(api) {
        true => Err(lacking),
        false => update_for(api, package, lacking, install).await,
    }
}

/// `update`, whatever build this is.
pub(crate) async fn update_for(api: &Arc<Api>, package: &str, lacking: Error, install: Option<InstallPackageRequest>) -> Result<(String, Run), Error> {
    let Some(asks) = lacking.metadata.as_ref().and_then(|said| said["cozy"].as_str()).map(str::to_owned) else {
        return Err(lacking);
    };
    let own = ::api::release();
    let needs = ::api::package_manifest::lacked_cozy(&asks, own).unwrap_or(asks.clone());
    let latest = api::update::release(&api::update::dir(api.machines.download_url.as_deref(), None)?, None).await.map_err(|e| {
        let said = format!("{package} needs {needs}, and Cozy couldn't look for it: {} It isn't installed.", sentence(&e.message));
        Error::new(Kind::Unavailable, "cozy_unreachable", said).cause(e.code.clone())
    })?;
    let to = latest.version;
    if ::api::package_manifest::check_cozy_compat(&asks, &to).is_err() {
        let newest = if newer(&to, own) { to.as_str() } else { own };
        return Err(Error::new(Kind::Conflict, "cozy_not_released", format!("{package} needs {needs}, and the newest there is is {newest}. It isn't installed.")));
    }
    if !newer(&to, own) {
        return Err(lacking);
    }
    if major(&to) != major(own) {
        let said = format!("{package} needs {needs}. Cozy {to} is a new major version, which Cozy doesn't update itself to, so {package} isn't installed.");
        return Err(Error::new(Kind::Conflict, "cozy_major_needed", said).remedy("Install it yourself, then install the package again.").next("cozy update"));
    }
    let calcifer = &api.calcifer;
    let store = |e: crate::store::StoreError| Error::internal("calcifer_store", e.to_string());
    let ask = CozyUpdate { from: own.into(), to, needed_by: package.to_owned(), install };
    // Asked again while it goes on: the same.
    for id in calcifer.maintenance_store().unsettled_here().map_err(store)? {
        let kept = calcifer.maintenance_store().job(id.as_str()).map_err(store)?;
        let kept = kept.and_then(|kept| serde_json::from_slice::<RunRequest>(&kept).ok()).filter(|kept| kept.target == job::COZY_UPDATE);
        if kept.and_then(|kept| serde_json::from_value::<CozyUpdate>(kept.input?.into()).ok()).is_some_and(|going| going == ask)
            && let Some(row) = calcifer.store().run(id.as_str()).map_err(store)?
        {
            return Ok((ask.to, calcifer.record(&row).map_err(crate::runs::refused)?));
        }
    }
    let hub = Origin::parse(&api.machines.hubs.default_origin())?;
    let request = RunRequest::job(job::COZY_UPDATE, &ask, None, hub.to_string(), None);
    let kept = serde_json::to_vec(&request).map_err(|e| Error::internal("job_ask", e.to_string()))?;
    let (to, key) = (ask.to.clone(), format!("cozy-update-{}", hex::encode(crate::random())));
    let its = api.clone();
    let work = move |here: Here| async move { run(&its, ask, &here).await };
    let digest = crate::runs::digest(&request);
    let run = calcifer.here(None, &key, &digest, job::COZY_UPDATE.into(), crate::store::Task::Update, &hub, kept, work).await.map_err(crate::runs::refused)?.run;
    Ok((to, run))
}

/// An error's message as a sentence of its own.
fn sentence(message: &str) -> String {
    format!("{}.", message.trim_end().trim_end_matches('.'))
}

/// Carries out `ask` as Calcifer's own run `here`. This one goes no further than the restart; the cozy that starts takes the run up again.
pub(crate) async fn run(api: &Arc<Api>, ask: CozyUpdate, here: &Here) -> Result<serde_json::Value, Error> {
    let (own, home) = (::api::release(), &api.machines.home);
    let CozyUpdate { from, to, needed_by, install } = ask;
    if !newer(&to, own) {
        let installed = match install {
            Some(install) => Some(crate::toolbox::install(api, install).await.map_err(|e| {
                let said = format!("Cozy is now {own}, but {needed_by} couldn't be installed: {}", sentence(&e.message));
                e.with_message(said)
            })?),
            None => None,
        };
        return Ok(serde_json::to_value(CozyUpdated { from, to: own.into(), installed }).unwrap_or_default());
    }
    let not_installed = |e: Error| {
        let said = format!("Cozy couldn't be updated to {to}, so {needed_by} isn't installed: {}", sentence(&e.message));
        e.with_message(said)
    };
    let listed = api.calcifer.listed("local", None, OperationKind::Update, &format!("Cozy {to}"), 0);
    let fetched = async {
        let turn = match api.updating.try_lock() {
            Ok(turn) => turn,
            Err(_) => {
                listed.stage("waits for another update");
                let turn = api.updating.lock().await;
                listed.stage("");
                turn
            }
        };
        let (binary, download) = (installed(home)?, api.machines.download_url.as_deref());
        let dir = api::update::dir(download, Some(&to))?;
        let release = api::update::release(&dir, Some(&to)).await?;
        if api::update::homebrew(&binary).is_none()
            && let Ok(size) = tensorfs::fetch::length_pinned_now(&api::update::archive_url(&dir, download, &release)).await
        {
            listed.sized(size);
        }
        let staged = api::update::stage(home, &dir, download, &release, &binary, &mut |done| listed.moved(done)).await?;
        Ok((turn, Some(staged)))
    };
    let (_turn, mut staged) = here.stopped_at(&listed, async { fetched.await.map_err(not_installed) }).await?;
    listed.sized(0);
    listed.moved(0);
    listed.stage("trying it out");
    let program = staged.as_ref().map(|staged: &api::update::Staged| staged.program().to_owned()).unwrap_or_default();
    if !here.stopped_at(&listed, async { comes_up(api, program).await.map_err(not_installed) }).await? {
        let said = format!("Cozy {to} doesn't start on this computer, so you stay on Cozy {own}, and {needed_by} isn't installed.");
        return Err(Error::new(Kind::Unavailable, "cozy_update_refused", said));
    }
    loop {
        listed.stage("ready, waits for what's running");
        match staged.is_some() {
            true => here.stopped_at(&listed, idle(api)).await?,
            // Homebrew's is in place, and it's too late for a Cancel.
            false => idle(api).await?,
        }
        // A Cancel would leave Homebrew in the middle of it.
        if let Some(homebrews) = staged.take_if(|staged| staged.homebrew() && api.calcifer.past_cancel(&here.id)) {
            listed.stage("Homebrew installs it");
            homebrews.activate(home).await.map_err(not_installed)?;
            continue;
        }
        listed.stage("restarting Cozy");
        if api.restart_on(&mut staged, &here.id).await.map_err(not_installed)? {
            // It ends here with this Calcifer.
            return std::future::pending().await;
        }
    }
}

/// `try_out`, again whenever it was ended. Dropped, it ends.
async fn comes_up(api: &Arc<Api>, program: PathBuf) -> Result<bool, Error> {
    struct Ends(Arc<Api>);
    impl Drop for Ends {
        fn drop(&mut self) {
            self.0.calcifer.store().end_trial();
        }
    }
    let _ends = Ends(api.clone());
    loop {
        let (its, program) = (api.clone(), program.clone());
        let tried = tokio::task::spawn_blocking(move || try_out(its.calcifer.store(), &its.machines.home, &program));
        if let Some(comes_up) = tried.await.map_err(|e| Error::internal("cozy_untried", e.to_string()))?? {
            return Ok(comes_up);
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

/// Once nothing goes on that a restart would interrupt.
async fn idle(api: &Arc<Api>) -> Result<(), Error> {
    loop {
        // What went on a moment ago may have been a request alone.
        tokio::time::sleep(Duration::from_millis(500)).await;
        let mut tail = api.calcifer.subscribe();
        if !api.busy().await? {
            return Ok(());
        }
        // A walk's end, or a request's, says nothing here.
        tokio::select! {
            _ = tail.recv() => {}
            () = tokio::time::sleep(Duration::from_secs(5)) => {}
        }
    }
}

/// A folder a release is tried in, in cozy's home.
const TRIAL: &str = "update-trial-";

/// A release tried on a copy of what cozy has here (`try_out`). It ends at once, its copy gone, when somebody locks a project or something is
/// deleted from the store that must leave no trace (`Store::end_trial`): the copy would keep it.
pub(crate) struct Trial {
    folder: PathBuf,
    over: AtomicBool,
    copying: Mutex<Option<rusqlite::InterruptHandle>>,
    /// The program, once it runs. Held while the copy is made and the program starts.
    running: Mutex<Option<Exact>>,
}

impl Trial {
    /// Nobody writes into its folder any more once this removes it.
    pub(crate) fn end(&self) {
        self.over.store(true, Ordering::Release);
        let running = loop {
            match self.running.try_lock() {
                Ok(running) => break running,
                Err(std::sync::TryLockError::Poisoned(poisoned)) => break poisoned.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {}
            }
            // Again until it's heard: SQLite forgets one that comes before its work.
            if let Some(copying) = lock(&self.copying).as_ref() {
                copying.interrupt();
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        if let Some(program) = running.as_ref() {
            let _ = program.kill();
            while matches!(program.wait_for(Duration::from_secs(1)), Ok(false)) {}
        }
        let _ = std::fs::remove_dir_all(&self.folder);
    }

    pub(crate) fn copies(&self, by: rusqlite::InterruptHandle) {
        *lock(&self.copying) = Some(by);
    }

    pub(crate) fn over(&self) -> bool {
        self.over.load(Ordering::Acquire)
    }
}

/// Whether `program`, a newer cozy, comes up on what this one has here, tried while this one goes on: once, as `cozy calcifer --once`
/// (`serve::once`), in a folder of its own with a copy of the settings and the store, and no login. It reaches nobody and opens no project.
/// Nothing of cozy's own is touched, so there's nothing to undo. None: it was ended before it could say.
pub(crate) fn try_out(store: &crate::store::Store, home: &Home, program: &Path) -> Result<Option<bool>, Error> {
    let failed = |e: std::io::Error| Error::new(Kind::Unavailable, "cozy_untried", format!("Cozy couldn't try it first: {e}"));
    let database = home.calcifer().join("state.db");
    let size: u64 = [database.clone(), home.calcifer().join("state.db-wal")].iter().filter_map(|file| file.metadata().ok()).map(|file| file.len()).sum();
    // The copy, and as much again for what the newer cozy makes of it.
    let (takes, free) = (2 * size + (64 << 20), platform::durable::space(home.root()).map_err(|e| failed(std::io::Error::other(e.to_string())))?.free);
    if free < takes {
        let mb = |bytes: u64| bytes.div_ceil(1_000_000);
        return Err(Error::new(Kind::Capacity, "disk_full", format!("Cozy tries it on a copy first, which takes {} MB on the disk, and {} MB are free.", mb(takes), mb(free))));
    }
    let folder = tempfile::Builder::new().prefix(TRIAL).tempdir_in(home.root()).map_err(failed)?;
    let there = Home::at(folder.path());
    platform::durable::private_dir(&there.calcifer()).map_err(|e| failed(std::io::Error::other(e.to_string())))?;
    let trial = Arc::new(Trial { folder: folder.path().to_owned(), over: AtomicBool::new(false), copying: Mutex::default(), running: Mutex::default() });
    store.begin_trial(&trial);
    let tried = (|| {
        let mut running = lock(&trial.running);
        store.copy_to(&database, &there.calcifer().join("state.db"), &trial).map_err(|e| failed(std::io::Error::other(e.to_string())))?;
        if let Ok(settings) = std::fs::read_to_string(home.config()) {
            platform::durable::replace(&there.config(), api::config::without_logins(&settings)?.as_bytes(), 0o600).map_err(|e| failed(std::io::Error::other(e.to_string())))?;
        }
        if trial.over() {
            return Ok(false);
        }
        let mut child = std::process::Command::new(program).args(["calcifer", "--once", "--home"]).arg(folder.path()).spawn().map_err(failed)?;
        *running = Birth::of(child.id()).ok().and_then(|birth| Exact::open(&birth).ok().flatten());
        drop(running);
        match platform::liveness::supervise_progressing(&mut child, Some(&trial.over), None, platform::liveness::DEFAULT_FLOOR).map_err(failed)? {
            platform::liveness::Supervised::Exited(status) => Ok(status.success()),
            _ => Ok(false),
        }
    })();
    let over = trial.over();
    store.end_trial();
    drop(folder);
    if over { Ok(None) } else { tried.map(Some) }
}

/// What a trial left that the computer went off in.
pub(crate) fn forget_trials(home: &Home) {
    let left = std::fs::read_dir(home.root()).into_iter().flatten().flatten().filter(|file| file.file_name().to_string_lossy().starts_with(TRIAL));
    left.for_each(|folder| drop(std::fs::remove_dir_all(folder.path())));
}

/// The installed `cozy`, the one Calcifer and the machine run (as the CLI records it): what an update replaces and Calcifer then
/// starts. With none recorded, the installer's `<home>/bin/cozy`, else where this one started from (Homebrew's stable path).
pub(crate) fn installed(home: &Home) -> Result<PathBuf, Error> {
    if let Some(found) = home.launcher() {
        return Ok(found);
    }
    let exe = platform::exe::record(::api::version()).map_err(|e| Error::internal("installed_unrecorded", e.to_string()))?.path.clone();
    Ok(api::update::homebrew(&exe).unwrap_or(exe))
}

/// What this cozy says when an update replaced the binary it runs, where it can't start itself again (`platform::exe::running`):
/// the restart that puts it on the new one.
pub(crate) fn updated(e: platform::Error) -> Error {
    match e {
        platform::Error::Updated { .. } => Error::new(Kind::Unavailable, "cozy_updated", e.to_string()).next("cozy restart"),
        other => Error::new(Kind::Unavailable, "cozy_unreadable", format!("Cozy couldn't read its own program file: {other}.")),
    }
}
